"""Lightweight RSS poller for oil/energy news spikes.

Polls configured RSS feeds using stdlib + requests, tracks seen headline
hashes in watcher/watcher_state.json, detects oil news spikes, and triggers
a GitHub Actions workflow via repository_dispatch (event_type="oil-news-spike").
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import logging
import os
import re
import sys
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import requests

logger = logging.getLogger("oil_news_watcher")

DEFAULT_FEEDS: Tuple[str, ...] = (
    "https://www.eia.gov/rss/todayinenergy.xml",
    "https://oilprice.com/rss/main",
    "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=19836768",
    "https://feeds.finance.yahoo.com/rss/2.0/headline?s=CL=F&region=US&lang=en-US",
)

HIGH_IMPACT_KEYWORDS: Tuple[str, ...] = (
    "opec",
    "opec+",
    "eia",
    "hormuz",
    "sanctions",
    "sanction",
    "cut",
    "cuts",
    "embargo",
    "blockade",
    "pipeline",
    "spr",
    "inventory",
    "drawdown",
    "refinery",
    "strait",
)

DEFAULT_STATE_PATH = Path(__file__).resolve().parent / "watcher_state.json"
MAX_SEEN_HASHES = 2000
SPIKE_HEADLINE_THRESHOLD = 3

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")
_KEYWORD_RE = re.compile(
    r"\b(" + "|".join(re.escape(kw) for kw in HIGH_IMPACT_KEYWORDS) + r")\b",
    re.IGNORECASE,
)


def clean_text(raw: Optional[str]) -> str:
    """Strip HTML tags, unescape entities, and normalize whitespace."""
    if not raw:
        return ""
    unescaped = html.unescape(raw)
    stripped = _HTML_TAG_RE.sub(" ", unescaped)
    return _WHITESPACE_RE.sub(" ", stripped).strip()


def compute_headline_hash(title: str, link: str = "") -> str:
    """Return a stable SHA-256 hex digest for a normalized headline."""
    normalized = f"{clean_text(title).lower()}|{link.strip().lower()}"
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def parse_rss_items(xml_text: str, source_url: str = "") -> List[Dict[str, str]]:
    """Parse RSS 2.0 or Atom XML text into a list of headline dicts."""
    items: List[Dict[str, str]] = []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        logger.warning("Failed to parse XML from %s: %s", source_url, exc)
        return items

    # RSS 2.0 <item>
    for item in root.findall(".//item"):
        title = clean_text(item.findtext("title"))
        link = clean_text(item.findtext("link"))
        pub_date = clean_text(item.findtext("pubDate"))
        if title:
            items.append(
                {
                    "title": title,
                    "link": link,
                    "published": pub_date,
                    "source": source_url,
                    "hash": compute_headline_hash(title, link),
                }
            )

    # Atom <entry> fallback
    if not items:
        atom_ns = "{http://www.w3.org/2005/Atom}"
        for entry in root.findall(f".//{atom_ns}entry") + root.findall(".//entry"):
            title_el = entry.find(f"{atom_ns}title")
            if title_el is None:
                title_el = entry.find("title")
            title = clean_text(title_el.text if title_el is not None else "")

            link_el = entry.find(f"{atom_ns}link")
            if link_el is None:
                link_el = entry.find("link")
            link = ""
            if link_el is not None:
                link = link_el.attrib.get("href", "") or clean_text(link_el.text)

            pub_el = entry.find(f"{atom_ns}updated") or entry.find(f"{atom_ns}published")
            if pub_el is None:
                pub_el = entry.find("updated") or entry.find("published")
            pub_date = clean_text(pub_el.text if pub_el is not None else "")

            if title:
                items.append(
                    {
                        "title": title,
                        "link": link,
                        "published": pub_date,
                        "source": source_url,
                        "hash": compute_headline_hash(title, link),
                    }
                )

    return items


def fetch_rss_headlines(
    feeds: Sequence[str],
    timeout: int = 15,
    session: Optional[requests.Session] = None,
) -> List[Dict[str, str]]:
    """Fetch and parse headlines from all configured RSS feeds."""
    http = session or requests.Session()
    headers = {"User-Agent": "OilQuantNewsWatcher/1.0 (+https://github.com)"}
    all_items: List[Dict[str, str]] = []

    for url in feeds:
        try:
            resp = http.get(url, headers=headers, timeout=timeout)
            resp.raise_for_status()
            all_items.extend(parse_rss_items(resp.text, source_url=url))
        except Exception as exc:
            logger.warning("Failed to fetch RSS feed %s: %s", url, exc)

    return all_items


def load_state(state_path: Path) -> Dict[str, Any]:
    """Load watcher state JSON from disk, returning empty defaults if missing."""
    if not state_path.exists():
        return {"seen_hashes": [], "last_poll_utc": None, "last_dispatch_utc": None}
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("State JSON must be an object")
        data.setdefault("seen_hashes", [])
        data.setdefault("last_poll_utc", None)
        data.setdefault("last_dispatch_utc", None)
        return data
    except Exception as exc:
        logger.warning("Corrupt state file %s (%s); resetting.", state_path, exc)
        return {"seen_hashes": [], "last_poll_utc": None, "last_dispatch_utc": None}


def save_state(state_path: Path, state: Dict[str, Any]) -> None:
    """Persist watcher state JSON to disk, capping seen_hashes."""
    state_path.parent.mkdir(parents=True, exist_ok=True)
    seen = list(dict.fromkeys(state.get("seen_hashes", [])))
    if len(seen) > MAX_SEEN_HASHES:
        seen = seen[-MAX_SEEN_HASHES:]
    state["seen_hashes"] = seen
    state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")


def detect_spike(new_items: Sequence[Dict[str, str]]) -> Tuple[bool, Dict[str, Any]]:
    """Determine whether unseen headlines constitute an oil news spike.

    A spike is triggered when:
    - Any new headline matches a high-impact keyword (OPEC, EIA, Hormuz, etc.), OR
    - At least SPIKE_HEADLINE_THRESHOLD (>=3) new headlines arrive in one poll.
    """
    matched_keywords: List[str] = []
    keyword_headlines: List[str] = []

    for item in new_items:
        title = item.get("title", "")
        hits = [m.group(0).lower() for m in _KEYWORD_RE.finditer(title)]
        if hits:
            matched_keywords.extend(hits)
            keyword_headlines.append(title)

    unique_keywords = sorted(set(matched_keywords))
    reasons: List[str] = []
    if unique_keywords:
        reasons.append(f"high_impact_keywords:{','.join(unique_keywords)}")
    if len(new_items) >= SPIKE_HEADLINE_THRESHOLD:
        reasons.append(f"headline_burst:{len(new_items)}")

    is_spike = bool(reasons)
    details = {
        "is_spike": is_spike,
        "reasons": reasons,
        "new_count": len(new_items),
        "matched_keywords": unique_keywords,
        "keyword_headlines": keyword_headlines[:10],
        "sample_headlines": [item.get("title", "") for item in new_items[:10]],
    }
    return is_spike, details


def dispatch_github_event(
    github_repo: str,
    github_token: str,
    payload: Dict[str, Any],
    event_type: str = "oil-news-spike",
    timeout: int = 15,
    session: Optional[requests.Session] = None,
) -> requests.Response:
    """POST a repository_dispatch event to the GitHub REST API."""
    url = f"https://api.github.com/repos/{github_repo}/dispatches"
    headers = {
        "Authorization": f"Bearer {github_token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    body = {
        "event_type": event_type,
        "client_payload": payload,
    }
    http = session or requests.Session()
    resp = http.post(url, headers=headers, json=body, timeout=timeout)
    resp.raise_for_status()
    return resp


def poll_once(
    feeds: Sequence[str] = DEFAULT_FEEDS,
    state_path: Path = DEFAULT_STATE_PATH,
    github_repo: Optional[str] = None,
    github_token: Optional[str] = None,
    dry_run: bool = False,
    session: Optional[requests.Session] = None,
) -> Dict[str, Any]:
    """Run one RSS poll cycle, detect spikes, and dispatch if triggered."""
    now_iso = datetime.now(timezone.utc).isoformat()
    state = load_state(state_path)
    seen_set = set(state.get("seen_hashes", []))

    fetched = fetch_rss_headlines(feeds, session=session)
    new_items: List[Dict[str, str]] = []
    for item in fetched:
        h = item["hash"]
        if h not in seen_set:
            seen_set.add(h)
            new_items.append(item)

    is_spike, details = detect_spike(new_items)
    dispatched = False

    if is_spike:
        repo = github_repo or os.environ.get("GITHUB_REPO", "")
        token = github_token or os.environ.get("GITHUB_TOKEN", "")
        client_payload = {
            "triggered_at": now_iso,
            "reasons": details["reasons"],
            "new_count": details["new_count"],
            "matched_keywords": details["matched_keywords"],
            "headlines": details["sample_headlines"],
        }
        if dry_run:
            logger.info("[DRY-RUN] Would dispatch oil-news-spike to %s: %s", repo or "<unset>", client_payload)
        elif not repo or not token:
            logger.warning("Spike detected but GITHUB_REPO or GITHUB_TOKEN is not set; skipping dispatch.")
        else:
            dispatch_github_event(repo, token, client_payload, session=session)
            dispatched = True
            state["last_dispatch_utc"] = now_iso
            logger.info("Dispatched oil-news-spike to %s (%s)", repo, details["reasons"])

    if not dry_run:
        updated_hashes = list(state.get("seen_hashes", [])) + [item["hash"] for item in new_items]
        state["seen_hashes"] = updated_hashes
        state["last_poll_utc"] = now_iso
        save_state(state_path, state)

    return {
        "timestamp": now_iso,
        "fetched_count": len(fetched),
        "new_count": len(new_items),
        "is_spike": is_spike,
        "dispatched": dispatched,
        "dry_run": dry_run,
        "details": details,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Poll oil/energy RSS feeds and dispatch GitHub spike events.")
    parser.add_argument("--dry-run", action="store_true", help="Poll and evaluate spikes without writing state or calling GitHub.")
    parser.add_argument("--state-file", type=Path, default=DEFAULT_STATE_PATH, help="Path to watcher_state.json.")
    parser.add_argument("--feeds", nargs="*", default=None, help="Override RSS feed URLs.")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    env_feeds = os.environ.get("OIL_RSS_FEEDS", "").strip()
    feeds: Sequence[str]
    if args.feeds:
        feeds = args.feeds
    elif env_feeds:
        feeds = [u.strip() for u in env_feeds.split(",") if u.strip()]
    else:
        feeds = DEFAULT_FEEDS

    result = poll_once(
        feeds=feeds,
        state_path=args.state_file,
        dry_run=args.dry_run,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
