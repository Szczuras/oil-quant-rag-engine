"""SQLite state store for engine runs, alert delivery tracking, and headline catalyst cache."""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from config import HeadlineCatalyst
from forecaster import OilForecast


class EngineStateStore:
    """SQLite persistence for forecast runs and deduplicated HeadlineCatalyst records."""

    def __init__(self, db_path: str | Path = "data/oil_engine.db") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            parent = Path(self.db_path).parent
            if str(parent):
                os.makedirs(parent, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS headlines (
                    headline_hash TEXT PRIMARY KEY,
                    source TEXT NOT NULL,
                    text TEXT NOT NULL,
                    published_ts TEXT NOT NULL,
                    catalyst TEXT NOT NULL,
                    oil_impact TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    horizon INTEGER NOT NULL,
                    reason TEXT NOT NULL,
                    url TEXT NOT NULL DEFAULT '',
                    cached_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_headlines_published_ts
                ON headlines (published_ts DESC);

                CREATE TABLE IF NOT EXISTS runs (
                    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    market_date TEXT NOT NULL,
                    current_price REAL NOT NULL,
                    forecasts_json TEXT NOT NULL,
                    delivered INTEGER NOT NULL DEFAULT 0,
                    alert_reasons_json TEXT NOT NULL DEFAULT '[]',
                    metadata_json TEXT NOT NULL DEFAULT '{}'
                );

                CREATE INDEX IF NOT EXISTS idx_runs_created_at
                ON runs (created_at DESC, run_id DESC);

                CREATE INDEX IF NOT EXISTS idx_runs_delivered
                ON runs (delivered, run_id DESC);

                CREATE TABLE IF NOT EXISTS headline_embeddings (
                    headline_hash TEXT NOT NULL,
                    model TEXT NOT NULL,
                    dim INTEGER NOT NULL,
                    vector BLOB NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (headline_hash, model)
                );
                """
            )
            try:
                self._conn.execute("ALTER TABLE headlines ADD COLUMN url TEXT NOT NULL DEFAULT ''")
            except sqlite3.OperationalError:
                pass

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._conn.close()

    def __enter__(self) -> EngineStateStore:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    @staticmethod
    def _utc_now_iso() -> str:
        return datetime.now(timezone.utc).isoformat()

    @staticmethod
    def _row_to_catalyst(row: sqlite3.Row) -> HeadlineCatalyst:
        url = row["url"] if "url" in row.keys() else ""
        return HeadlineCatalyst(
            source=row["source"],
            text=row["text"],
            published_ts=row["published_ts"],
            headline_hash=row["headline_hash"],
            catalyst=row["catalyst"],
            oil_impact=row["oil_impact"],
            confidence=float(row["confidence"]),
            horizon=int(row["horizon"]),
            reason=row["reason"],
            url=url or "",
        )

    def get_cached_catalyst(self, headline_hash: str) -> HeadlineCatalyst | None:
        """Return a cached HeadlineCatalyst by ``headline_hash``, or None if absent."""
        cur = self._conn.execute(
            """
            SELECT headline_hash, source, text, published_ts,
                   catalyst, oil_impact, confidence, horizon, reason, url
            FROM headlines
            WHERE headline_hash = ?
            """,
            (headline_hash,),
        )
        row = cur.fetchone()
        return self._row_to_catalyst(row) if row is not None else None

    def upsert_catalyst(self, catalyst: HeadlineCatalyst) -> None:
        """Insert or update a single HeadlineCatalyst keyed by ``headline_hash``."""
        self.upsert_catalysts([catalyst])

    def upsert_catalysts(self, catalysts: Sequence[HeadlineCatalyst]) -> int:
        """Insert or update multiple HeadlineCatalyst records deduped by ``headline_hash``."""
        if not catalysts:
            return 0
        now = self._utc_now_iso()
        rows = [
            (
                c.headline_hash,
                c.source,
                c.text,
                c.published_ts,
                c.catalyst,
                c.oil_impact,
                float(c.confidence),
                int(c.horizon),
                c.reason,
                str(getattr(c, "url", "") or ""),
                now,
            )
            for c in catalysts
        ]
        with self._conn:
            self._conn.executemany(
                """
                INSERT INTO headlines (
                    headline_hash, source, text, published_ts,
                    catalyst, oil_impact, confidence, horizon, reason, url, cached_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(headline_hash) DO UPDATE SET
                    source = excluded.source,
                    text = excluded.text,
                    published_ts = excluded.published_ts,
                    catalyst = excluded.catalyst,
                    oil_impact = excluded.oil_impact,
                    confidence = excluded.confidence,
                    horizon = excluded.horizon,
                    reason = excluded.reason,
                    url = CASE WHEN excluded.url != '' THEN excluded.url ELSE headlines.url END,
                    cached_at = excluded.cached_at
                """,
                rows,
            )
        return len(rows)

    def get_recent_catalysts(
        self,
        limit: int = 100,
        before_ts: str | None = None,
    ) -> list[HeadlineCatalyst]:
        """Return recent HeadlineCatalyst records ordered newest-first."""
        if before_ts is not None:
            cur = self._conn.execute(
                """
                SELECT headline_hash, source, text, published_ts,
                       catalyst, oil_impact, confidence, horizon, reason, url
                FROM headlines
                WHERE published_ts < ?
                ORDER BY published_ts DESC
                LIMIT ?
                """,
                (before_ts, int(limit)),
            )
        else:
            cur = self._conn.execute(
                """
                SELECT headline_hash, source, text, published_ts,
                       catalyst, oil_impact, confidence, horizon, reason, url
                FROM headlines
                ORDER BY published_ts DESC
                LIMIT ?
                """,
                (int(limit),),
            )
        return [self._row_to_catalyst(r) for r in cur.fetchall()]

    @staticmethod
    def _serialize_forecasts(
        forecasts: dict[int, OilForecast] | Sequence[OilForecast] | dict[str, Any],
    ) -> str:
        if isinstance(forecasts, dict):
            payload = {
                str(k): (v.to_dict() if hasattr(v, "to_dict") else v)
                for k, v in forecasts.items()
            }
        else:
            payload = {
                str(fc.horizon_days): fc.to_dict() for fc in forecasts
            }
        return json.dumps(payload, sort_keys=True)

    def save_run(
        self,
        market_date: str,
        current_price: float,
        forecasts: dict[int, OilForecast] | Sequence[OilForecast] | dict[str, Any],
        delivered: bool = False,
        alert_reasons: Sequence[str] | None = None,
        metadata: dict[str, Any] | None = None,
        created_at: str | None = None,
    ) -> int:
        """Persist a forecast run and return its integer ``run_id``."""
        ts = created_at or self._utc_now_iso()
        forecasts_json = self._serialize_forecasts(forecasts)
        reasons_json = json.dumps(list(alert_reasons or []))
        meta_json = json.dumps(metadata or {}, sort_keys=True)

        with self._conn:
            cur = self._conn.execute(
                """
                INSERT INTO runs (
                    created_at, market_date, current_price,
                    forecasts_json, delivered, alert_reasons_json, metadata_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    str(market_date),
                    float(current_price),
                    forecasts_json,
                    1 if delivered else 0,
                    reasons_json,
                    meta_json,
                ),
            )
            assert cur.lastrowid is not None
            return int(cur.lastrowid)

    def mark_run_delivered(self, run_id: int) -> None:
        """Mark an existing run as delivered."""
        with self._conn:
            self._conn.execute(
                "UPDATE runs SET delivered = 1 WHERE run_id = ?",
                (int(run_id),),
            )

    @staticmethod
    def _row_to_run(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "run_id": int(row["run_id"]),
            "created_at": row["created_at"],
            "market_date": row["market_date"],
            "current_price": float(row["current_price"]),
            "forecasts": json.loads(row["forecasts_json"]),
            "delivered": bool(row["delivered"]),
            "alert_reasons": json.loads(row["alert_reasons_json"]),
            "metadata": json.loads(row["metadata_json"]),
        }

    def last_run(self) -> dict[str, Any] | None:
        """Return the most recent persisted run, or None if no runs exist."""
        cur = self._conn.execute(
            """
            SELECT run_id, created_at, market_date, current_price,
                   forecasts_json, delivered, alert_reasons_json, metadata_json
            FROM runs
            ORDER BY run_id DESC
            LIMIT 1
            """
        )
        row = cur.fetchone()
        return self._row_to_run(row) if row is not None else None

    def last_delivered_run(self) -> dict[str, Any] | None:
        """Return the most recent run with ``delivered = 1``, or None if none exists."""
        cur = self._conn.execute(
            """
            SELECT run_id, created_at, market_date, current_price,
                   forecasts_json, delivered, alert_reasons_json, metadata_json
            FROM runs
            WHERE delivered = 1
            ORDER BY run_id DESC
            LIMIT 1
            """
        )
        row = cur.fetchone()
        return self._row_to_run(row) if row is not None else None

    def get_embeddings(
        self,
        headline_hashes: Sequence[str],
        model: str,
    ) -> dict[str, np.ndarray]:
        """Load cached L2-normalized float32 embeddings for ``headline_hashes`` and ``model``."""
        unique_hashes = list(dict.fromkeys(str(h) for h in headline_hashes if h))
        if not unique_hashes:
            return {}
        out: dict[str, np.ndarray] = {}
        # Chunk SQLite IN clauses to stay safely below SQLITE_MAX_VARIABLE_NUMBER
        chunk_size = 400
        for start in range(0, len(unique_hashes), chunk_size):
            batch = unique_hashes[start : start + chunk_size]
            placeholders = ",".join("?" for _ in batch)
            cur = self._conn.execute(
                f"""
                SELECT headline_hash, dim, vector
                FROM headline_embeddings
                WHERE model = ? AND headline_hash IN ({placeholders})
                """,
                [str(model), *batch],
            )
            for row in cur.fetchall():
                dim = int(row["dim"])
                vec = np.frombuffer(row["vector"], dtype=np.float32).copy()
                if dim > 0 and len(vec) == dim:
                    out[str(row["headline_hash"])] = vec
        return out

    def upsert_embeddings(
        self,
        vectors: Mapping[str, np.ndarray],
        model: str,
    ) -> int:
        """Persist float32 embedding vectors keyed by ``(headline_hash, model)``."""
        if not vectors:
            return 0
        now = self._utc_now_iso()
        rows: list[tuple[str, str, int, bytes, str]] = []
        for h_hash, raw_vec in vectors.items():
            if not h_hash:
                continue
            arr = np.asarray(raw_vec, dtype=np.float32).reshape(-1)
            if arr.size == 0 or not np.all(np.isfinite(arr)):
                continue
            rows.append((str(h_hash), str(model), int(arr.size), arr.tobytes(), now))
        if not rows:
            return 0
        with self._conn:
            self._conn.executemany(
                """
                INSERT INTO headline_embeddings (headline_hash, model, dim, vector, created_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(headline_hash, model) DO UPDATE SET
                    dim = excluded.dim,
                    vector = excluded.vector,
                    created_at = excluded.created_at
                """,
                rows,
            )
        return len(rows)
