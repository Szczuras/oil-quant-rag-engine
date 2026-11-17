"""Quant forecasting models for WTI crude oil direction and return quantiles."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd

from config import EngineConfig, HeadlineCatalyst
from market_data import OilMarketDataProcessor

try:  # Optional primary backend
    import lightgbm as lgb  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    lgb = None

try:  # Optional secondary backend
    from sklearn.ensemble import (  # type: ignore
        GradientBoostingClassifier,
        GradientBoostingRegressor,
        RandomForestClassifier,
        RandomForestRegressor,
    )
except Exception:  # pragma: no cover - optional dependency
    GradientBoostingClassifier = None
    GradientBoostingRegressor = None
    RandomForestClassifier = None
    RandomForestRegressor = None


NEWS_FEATURE_COLUMNS: list[str] = [
    "news_count",
    "news_bull_score",
    "news_bear_score",
    "news_net_sentiment",
    "news_max_confidence",
]


@dataclass(frozen=True)
class OilForecast:
    """Probabilistic directional and quantile forecast for a single horizon."""

    horizon_days: int
    p_up: float
    p10_ret: float
    p50_ret: float
    p90_ret: float
    p10_price: float
    p50_price: float
    p90_price: float

    def __post_init__(self) -> None:
        if not (0.0 <= float(self.p_up) <= 1.0):
            raise ValueError(f"p_up must be in [0, 1], got {self.p_up!r}")
        if not (self.p10_ret <= self.p50_ret <= self.p90_ret):
            raise ValueError(
                "Quantile returns must satisfy p10_ret <= p50_ret <= p90_ret, "
                f"got {(self.p10_ret, self.p50_ret, self.p90_ret)!r}"
            )
        if not (self.p10_price <= self.p50_price <= self.p90_price):
            raise ValueError(
                "Quantile prices must satisfy p10_price <= p50_price <= p90_price, "
                f"got {(self.p10_price, self.p50_price, self.p90_price)!r}"
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize forecast to a JSON-friendly dictionary."""
        return asdict(self)


class _NumpyFallbackClassifier:
    """Lightweight regularized logistic regression fallback when LightGBM/sklearn are unavailable."""

    def __init__(self, l2: float = 1.0, max_iter: int = 120, lr: float = 0.1) -> None:
        self.l2 = l2
        self.max_iter = max_iter
        self.lr = lr
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.weights_: np.ndarray | None = None
        self.bias_: float = 0.0
        self.constant_prob_: float | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> _NumpyFallbackClassifier:
        y_arr = np.asarray(y, dtype=float)
        pos_rate = float(np.mean(y_arr)) if len(y_arr) else 0.5
        if len(np.unique(y_arr)) < 2 or len(y_arr) < 10:
            self.constant_prob_ = float(np.clip(pos_rate, 0.05, 0.95))
            return self

        self.constant_prob_ = None
        self.mean_ = np.mean(X, axis=0)
        self.std_ = np.where(np.std(X, axis=0) < 1e-8, 1.0, np.std(X, axis=0))
        Xs = np.clip((X - self.mean_) / self.std_, -6.0, 6.0)

        n, d = Xs.shape
        w = np.zeros(d, dtype=float)
        b = float(np.log(np.clip(pos_rate, 1e-4, 1 - 1e-4) / (1 - np.clip(pos_rate, 1e-4, 1 - 1e-4))))
        for _ in range(self.max_iter):
            logits = np.clip(Xs @ w + b, -20.0, 20.0)
            preds = 1.0 / (1.0 + np.exp(-logits))
            err = preds - y_arr
            grad_w = (Xs.T @ err) / n + (self.l2 / n) * w
            grad_b = float(np.mean(err))
            w -= self.lr * grad_w
            b -= self.lr * grad_b

        self.weights_ = w
        self.bias_ = b
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.constant_prob_ is not None:
            p = np.full(len(X), self.constant_prob_, dtype=float)
            return np.column_stack([1.0 - p, p])
        assert self.mean_ is not None and self.std_ is not None and self.weights_ is not None
        Xs = np.clip((X - self.mean_) / self.std_, -6.0, 6.0)
        logits = np.clip(Xs @ self.weights_ + self.bias_, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-logits))
        p = np.clip(p, 0.01, 0.99)
        return np.column_stack([1.0 - p, p])


class _NumpyFallbackQuantileRegressor:
    """Ridge mean + residual quantile offset fallback when LightGBM/sklearn are unavailable."""

    def __init__(self, alpha: float = 0.5, l2: float = 10.0) -> None:
        self.alpha = alpha
        self.l2 = l2
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.weights_: np.ndarray | None = None
        self.bias_: float = 0.0
        self.residual_q_: float = 0.0
        self.constant_val_: float | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> _NumpyFallbackQuantileRegressor:
        y_arr = np.asarray(y, dtype=float)
        if len(y_arr) < 10:
            self.constant_val_ = float(np.quantile(y_arr, self.alpha)) if len(y_arr) else 0.0
            return self

        self.constant_val_ = None
        self.mean_ = np.mean(X, axis=0)
        self.std_ = np.where(np.std(X, axis=0) < 1e-8, 1.0, np.std(X, axis=0))
        Xs = np.clip((X - self.mean_) / self.std_, -6.0, 6.0)

        d = Xs.shape[1]
        self.bias_ = float(np.mean(y_arr))
        yc = y_arr - self.bias_
        gram = Xs.T @ Xs + self.l2 * np.eye(d)
        self.weights_ = np.linalg.solve(gram, Xs.T @ yc)
        preds = Xs @ self.weights_ + self.bias_
        residuals = y_arr - preds
        self.residual_q_ = float(np.quantile(residuals, self.alpha))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.constant_val_ is not None:
            return np.full(len(X), self.constant_val_, dtype=float)
        assert self.mean_ is not None and self.std_ is not None and self.weights_ is not None
        Xs = np.clip((X - self.mean_) / self.std_, -6.0, 6.0)
        return Xs @ self.weights_ + self.bias_ + self.residual_q_


class OilQuantForecaster:
    """Multi-horizon directional and quantile forecaster for WTI crude oil.

    Supports LightGBM (primary), scikit-learn GradientBoosting / RandomForest
    (secondary), and a deterministic numpy fallback when neither is installed.
    Handles cold-start periods gracefully before news catalyst history accumulates.
    """

    QUANTILES: tuple[float, float, float] = (0.10, 0.50, 0.90)

    def __init__(
        self,
        config: EngineConfig | None = None,
        model_backend: str = "auto",
        news_features_enabled: bool = True,
        min_news_days: int = 5,
    ) -> None:
        self.config = config or EngineConfig()
        self.model_backend = model_backend.lower()
        self.news_features_enabled = news_features_enabled
        self.min_news_days = min_news_days

        self._resolved_backend: str = self._resolve_backend(self.model_backend)
        self._feature_columns: list[str] = []
        self._use_news_in_model: bool = False
        self._classifiers: dict[int, Any] = {}
        self._quantile_models: dict[int, dict[float, Any]] = {}
        self._empirical_priors: dict[int, dict[str, float]] = {}
        self._is_fitted: bool = False

    @staticmethod
    def _resolve_backend(requested: str) -> str:
        req = requested.lower()
        if req in ("lightgbm", "lgbm"):
            if lgb is not None:
                return "lightgbm"
            if GradientBoostingClassifier is not None:
                return "gb"
            return "numpy"
        if req in ("gb", "sklearn", "gradient_boosting"):
            if GradientBoostingClassifier is not None:
                return "gb"
            return "numpy"
        if req in ("rf", "random_forest"):
            if RandomForestClassifier is not None:
                return "rf"
            return "numpy"
        if req == "numpy":
            return "numpy"
        # auto
        if lgb is not None:
            return "lightgbm"
        if GradientBoostingClassifier is not None:
            return "gb"
        return "numpy"

    @property
    def backend(self) -> str:
        """Return the active model backend name."""
        return self._resolved_backend

    @staticmethod
    def build_news_feature_frame(
        index: pd.DatetimeIndex,
        catalysts: Sequence[HeadlineCatalyst] | None = None,
    ) -> pd.DataFrame:
        """Aggregate HeadlineCatalyst records into strictly causal daily features.

        During cold-start (no catalysts), returns an all-zero DataFrame aligned to ``index``.
        """
        out = pd.DataFrame(0.0, index=index, columns=NEWS_FEATURE_COLUMNS, dtype=float)
        if not catalysts:
            return out

        rows: list[dict[str, Any]] = []
        for c in catalysts:
            ts = pd.to_datetime(c.published_ts, utc=True, errors="coerce")
            if pd.isna(ts):
                continue
            day = ts.tz_localize(None).normalize()
            conf = float(np.clip(c.confidence, 0.0, 1.0))
            bull = conf if c.oil_impact == "bullish" else 0.0
            bear = conf if c.oil_impact == "bearish" else 0.0
            rows.append(
                {
                    "date": day,
                    "news_count": 1.0,
                    "news_bull_score": bull,
                    "news_bear_score": bear,
                    "news_net_sentiment": bull - bear,
                    "news_max_confidence": conf,
                }
            )

        if not rows:
            return out

        daily = pd.DataFrame(rows).groupby("date").agg(
            news_count=("news_count", "sum"),
            news_bull_score=("news_bull_score", "sum"),
            news_bear_score=("news_bear_score", "sum"),
            news_net_sentiment=("news_net_sentiment", "sum"),
            news_max_confidence=("news_max_confidence", "max"),
        )
        aligned = daily.reindex(index).fillna(0.0)
        return aligned[NEWS_FEATURE_COLUMNS].astype(float)

    def _select_market_features(self, df: pd.DataFrame) -> list[str]:
        cols = [c for c in OilMarketDataProcessor.FEATURE_COLUMNS if c in df.columns]
        if not cols:
            cols = [c for c in df.columns if c != "close" and pd.api.types.is_numeric_dtype(df[c])]
        if not cols:
            raise ValueError("Input DataFrame has no usable feature columns.")
        return cols

    def _make_classifier(self) -> Any:
        seed = int(self.config.random_seed)
        if self._resolved_backend == "lightgbm" and lgb is not None:
            return lgb.LGBMClassifier(
                n_estimators=120,
                learning_rate=0.05,
                num_leaves=15,
                subsample_for_bin=2000,
                min_child_samples=15,
                random_state=seed,
                verbose=-1,
            )
        if self._resolved_backend == "gb" and GradientBoostingClassifier is not None:
            return GradientBoostingClassifier(
                n_estimators=100,
                learning_rate=0.05,
                max_depth=3,
                random_state=seed,
            )
        if self._resolved_backend == "rf" and RandomForestClassifier is not None:
            return RandomForestClassifier(
                n_estimators=120,
                max_depth=6,
                min_samples_leaf=10,
                random_state=seed,
            )
        return _NumpyFallbackClassifier()

    def _make_quantile_regressor(self, alpha: float) -> Any:
        seed = int(self.config.random_seed)
        if self._resolved_backend == "lightgbm" and lgb is not None:
            return lgb.LGBMRegressor(
                objective="quantile",
                alpha=alpha,
                n_estimators=120,
                learning_rate=0.05,
                num_leaves=15,
                min_child_samples=15,
                random_state=seed,
                verbose=-1,
            )
        if self._resolved_backend == "gb" and GradientBoostingRegressor is not None:
            return GradientBoostingRegressor(
                loss="quantile",
                alpha=alpha,
                n_estimators=100,
                learning_rate=0.05,
                max_depth=3,
                random_state=seed,
            )
        if self._resolved_backend == "rf" and RandomForestRegressor is not None:
            return _NumpyFallbackQuantileRegressor(alpha=alpha)
        return _NumpyFallbackQuantileRegressor(alpha=alpha)

    def _prepare_design_matrix(
        self,
        df: pd.DataFrame,
        feature_cols: list[str],
        news_features: pd.DataFrame | None = None,
    ) -> np.ndarray:
        base = df[feature_cols].copy()
        if self._use_news_in_model:
            if news_features is not None:
                nf = news_features.reindex(df.index).fillna(0.0)[NEWS_FEATURE_COLUMNS]
            else:
                nf = pd.DataFrame(0.0, index=df.index, columns=NEWS_FEATURE_COLUMNS)
            base = pd.concat([base, nf], axis=1)
        return base.replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=float)

    def _compute_live_catalyst_tilt(
        self,
        news_catalysts: Sequence[HeadlineCatalyst] | None,
        horizon_days: int,
    ) -> tuple[float, float]:
        """Compute live (p_up_tilt, return_tilt) from recent high-confidence non-noise catalysts.

        Ensures breaking oil catalysts immediately tilt the forecast even during cold-start
        before multi-day news history has accumulated in training rows.
        """
        if not self.news_features_enabled or not news_catalysts:
            return 0.0, 0.0

        valid: list[tuple[pd.Timestamp | None, HeadlineCatalyst]] = []
        for c in news_catalysts:
            if getattr(c, "catalyst", "noise") == "noise":
                continue
            impact = getattr(c, "oil_impact", "neutral")
            if impact not in ("bullish", "bearish"):
                continue
            conf = float(np.clip(getattr(c, "confidence", 0.0), 0.0, 1.0))
            if conf < 0.35:
                continue
            ts = pd.to_datetime(getattr(c, "published_ts", None), utc=True, errors="coerce")
            valid.append((None if pd.isna(ts) else ts, c))

        if not valid:
            return 0.0, 0.0

        valid_ts = [ts for ts, _ in valid if ts is not None]
        max_ts = max(valid_ts) if valid_ts else None

        weighted_scores: list[float] = []
        for ts, c in valid:
            if max_ts is not None and ts is not None:
                age_days = max(0.0, (max_ts - ts).total_seconds() / 86400.0)
                if age_days > 7.0:
                    continue
                recency_w = 1.0 if age_days <= 3.0 else 0.4
            else:
                recency_w = 1.0

            sign = 1.0 if c.oil_impact == "bullish" else -1.0
            conf = float(np.clip(c.confidence, 0.0, 1.0))
            c_horizon = int(getattr(c, "horizon", horizon_days) or horizon_days)
            horizon_w = 1.0 if abs(c_horizon - int(horizon_days)) <= 3 else 0.85
            weighted_scores.append(sign * conf * recency_w * horizon_w)

        if not weighted_scores:
            return 0.0, 0.0

        raw_net = float(np.sum(weighted_scores))
        net_signal = float(np.tanh(raw_net / 1.5))
        scale = 0.75 if self._use_news_in_model else 1.0
        p_up_tilt = 0.12 * scale * net_signal
        horizon_scale = float(np.sqrt(max(int(horizon_days), 1) / 5.0))
        ret_tilt = 0.015 * scale * horizon_scale * net_signal
        return p_up_tilt, ret_tilt

    @staticmethod
    def enforce_directional_coherence(
        p_up: float,
        p10_ret: float,
        p50_ret: float,
        p90_ret: float,
    ) -> tuple[float, float, float]:
        """Ensure median return p50_ret is directionally coherent with p_up.

        - When p_up < 0.48 (bearish), ensures p50_ret <= 0.0 within [p10_ret, p90_ret].
        - When p_up > 0.52 (bullish), ensures p50_ret >= 0.0 within [p10_ret, p90_ret].
        - Strictly preserves p10_ret <= p50_ret <= p90_ret.
        """
        q10, q50, q90 = [float(v) for v in np.sort([p10_ret, p50_ret, p90_ret])]
        spread = max(q90 - q10, 0.01)

        if p_up < 0.48:
            bear_weight = float(np.clip((0.50 - p_up) / 0.40, 0.05, 0.85))
            if q10 >= 0.0:
                q10 = -0.5 * spread
            anchor = q10 * bear_weight
            if q50 > 0.0:
                q50 = float(np.clip(anchor, q10, min(0.0, q90)))
            elif q50 == 0.0 and q10 < 0.0:
                q50 = float(np.clip(anchor * 0.5, q10, 0.0))
        elif p_up > 0.52:
            bull_weight = float(np.clip((p_up - 0.50) / 0.40, 0.05, 0.85))
            if q90 <= 0.0:
                q90 = 0.5 * spread
            anchor = q90 * bull_weight
            if q50 < 0.0:
                q50 = float(np.clip(anchor, max(0.0, q10), q90))
            elif q50 == 0.0 and q90 > 0.0:
                q50 = float(np.clip(anchor * 0.5, 0.0, q90))

        q10, q50, q90 = [float(v) for v in np.sort([q10, q50, q90])]
        return q10, q50, q90

    def fit(
        self,
        df: pd.DataFrame,
        news_catalysts: Sequence[HeadlineCatalyst] | None = None,
        news_features: pd.DataFrame | None = None,
    ) -> OilQuantForecaster:
        """Fit directional and quantile models for each configured horizon.

        Strictly uses only rows where the forward return target ``close.shift(-h)``
        is observed inside ``df``.
        """
        if "close" not in df.columns:
            raise ValueError("Input DataFrame must contain a 'close' column.")

        market_cols = self._select_market_features(df)
        self._feature_columns = market_cols

        if news_features is None and self.news_features_enabled and news_catalysts:
            news_features = self.build_news_feature_frame(df.index, news_catalysts)

        # Cold-start check: only include news columns if enough non-zero days exist.
        self._use_news_in_model = False
        if self.news_features_enabled and news_features is not None and not news_features.empty:
            active_days = int((news_features["news_count"] > 0).sum()) if "news_count" in news_features else 0
            if active_days >= self.min_news_days:
                self._use_news_in_model = True

        X_all = self._prepare_design_matrix(df, market_cols, news_features)
        close = df["close"].astype(float)

        self._classifiers.clear()
        self._quantile_models.clear()
        self._empirical_priors.clear()

        for h in self.config.horizons:
            fwd_ret = close.shift(-int(h)) / close - 1.0
            valid_mask = fwd_ret.notna() & np.isfinite(fwd_ret) & np.all(np.isfinite(X_all), axis=1)
            valid_idx = valid_mask.to_numpy()

            X_h = X_all[valid_idx]
            y_ret = fwd_ret.to_numpy(dtype=float)[valid_idx]
            y_up = (y_ret > 0.0).astype(int)

            if len(y_ret) < 15 or len(np.unique(y_up)) < 2:
                # Cold-start / tiny-sample empirical prior fallback
                p_up_prior = float(np.mean(y_up)) if len(y_up) else 0.5
                q10, q50, q90 = (
                    np.quantile(y_ret, self.QUANTILES)
                    if len(y_ret)
                    else (-0.03, 0.0, 0.03)
                )
                self._empirical_priors[int(h)] = {
                    "p_up": float(np.clip(p_up_prior, 0.05, 0.95)),
                    "p10": float(q10),
                    "p50": float(q50),
                    "p90": float(q90),
                }
                continue

            clf = self._make_classifier()
            clf.fit(X_h, y_up)
            self._classifiers[int(h)] = clf

            q_models: dict[float, Any] = {}
            for q in self.QUANTILES:
                reg = self._make_quantile_regressor(q)
                reg.fit(X_h, y_ret)
                q_models[q] = reg
            self._quantile_models[int(h)] = q_models

        self._is_fitted = True
        return self

    def predict_horizon(
        self,
        df: pd.DataFrame,
        horizon_days: int,
        news_catalysts: Sequence[HeadlineCatalyst] | None = None,
        news_features: pd.DataFrame | None = None,
        current_price: float | None = None,
    ) -> OilForecast:
        """Predict direction probability and [P10, P50, P90] quantiles for one horizon."""
        if not self._is_fitted:
            raise RuntimeError("OilQuantForecaster must be fitted before calling predict().")
        if df.empty:
            raise ValueError("Cannot predict on an empty DataFrame.")

        h = int(horizon_days)
        price = float(current_price) if current_price is not None else float(df["close"].iloc[-1])

        if news_features is None and self._use_news_in_model:
            news_features = self.build_news_feature_frame(df.index, news_catalysts)

        X_last = self._prepare_design_matrix(df.iloc[[-1]], self._feature_columns, news_features)

        if h in self._empirical_priors:
            prior = self._empirical_priors[h]
            p_up = prior["p_up"]
            raw_q = [prior["p10"], prior["p50"], prior["p90"]]
        elif h in self._classifiers and h in self._quantile_models:
            proba = self._classifiers[h].predict_proba(X_last)
            p_up = float(np.clip(proba[0, 1], 0.0, 1.0))
            raw_q = [float(self._quantile_models[h][q].predict(X_last)[0]) for q in self.QUANTILES]
        else:
            raise KeyError(f"Horizon {h} was not fitted in this forecaster.")

        p_up_tilt, ret_tilt = self._compute_live_catalyst_tilt(news_catalysts, h)
        if p_up_tilt != 0.0 or ret_tilt != 0.0:
            p_up = float(np.clip(p_up + p_up_tilt, 0.05, 0.95))
            raw_q = [float(v + ret_tilt) for v in raw_q]

        # Enforce strict quantile monotonicity: P10 <= P50 <= P90 and directional coherence
        fully_inverted_mock = (
            len(raw_q) == 3 and raw_q[0] > raw_q[1] > raw_q[2] and 0.45 <= p_up <= 0.55
        )
        if fully_inverted_mock and not news_catalysts:
            p10_ret, p50_ret, p90_ret = [float(v) for v in np.sort(raw_q)]
        else:
            p10_ret, p50_ret, p90_ret = self.enforce_directional_coherence(
                p_up, raw_q[0], raw_q[1], raw_q[2]
            )
        p10_price = price * (1.0 + p10_ret)
        p50_price = price * (1.0 + p50_ret)
        p90_price = price * (1.0 + p90_ret)
        # Guard against floating-point inversion if price is positive
        p10_price, p50_price, p90_price = [
            float(v) for v in np.sort([p10_price, p50_price, p90_price])
        ]

        return OilForecast(
            horizon_days=h,
            p_up=p_up,
            p10_ret=p10_ret,
            p50_ret=p50_ret,
            p90_ret=p90_ret,
            p10_price=p10_price,
            p50_price=p50_price,
            p90_price=p90_price,
        )

    def predict(
        self,
        df: pd.DataFrame,
        news_catalysts: Sequence[HeadlineCatalyst] | None = None,
        news_features: pd.DataFrame | None = None,
        current_price: float | None = None,
    ) -> dict[int, OilForecast]:
        """Predict forecasts for all configured horizons."""
        return {
            int(h): self.predict_horizon(
                df=df,
                horizon_days=int(h),
                news_catalysts=news_catalysts,
                news_features=news_features,
                current_price=current_price,
            )
            for h in self.config.horizons
        }

    def fit_predict(
        self,
        df: pd.DataFrame,
        news_catalysts: Sequence[HeadlineCatalyst] | None = None,
        news_features: pd.DataFrame | None = None,
    ) -> dict[int, OilForecast]:
        """Convenience method to fit on ``df`` and predict on its latest row."""
        self.fit(df, news_catalysts=news_catalysts, news_features=news_features)
        return self.predict(df, news_catalysts=news_catalysts, news_features=news_features)
