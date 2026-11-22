"""RSS and Atom news ingestion with retries, HTML stripping, deduplication, and UTC timestamps."""

from __future__ import annotations

import html
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import urlparse

import requests

try:
    from defusedxml import ElementTree as SafeET
except ImportError:  # pragma: no cover - defusedxml installed in CI/prod
    SafeET = None

from config import EngineConfig, compute_headline_hash


_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")
_FORBIDDEN_XML_DECL_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)
MAX_FEED_BYTES = 2 * 1024 * 1024  # 2 MB cap per RSS/Atom feed


def _sanitize_link_url(raw_url: str) -> str:
    candidate = str(raw_url or "").strip()
    if not candidate:
        return ""
    try:
        parsed = urlparse(candidate)
    except ValueError:
        return ""
    if parsed.scheme.lower() in ("https", "http") and parsed.netloc:
        return candidate
    return ""


@dataclass(frozen=True)
class RawHeadline:
    """A deduplicated, cleaned news headline ready for catalyst scoring."""

    source: str
    text: str
    published_ts: str
    headline_hash: str
    url: str = ""


def strip_html(raw_text: str) -> str:
    """Remove HTML tags, unescape entities, and collapse whitespace."""
    if not raw_text:
        return ""
    unescaped = html.unescape(raw_text)
    no_tags = _HTML_TAG_RE.sub(" ", unescaped)
    return _WHITESPACE_RE.sub(" ", no_tags).strip()


def parse_utc_timestamp(raw_ts: str | None) -> str:
    """Parse RFC-2822 or ISO-8601 timestamp into UTC ISO-8601 (YYYY-MM-DDTHH:MM:SSZ)."""
    if not raw_ts or not raw_ts.strip():
        return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    candidate = raw_ts.strip()
    dt: datetime | None = None

    try:
        dt = parsedate_to_datetime(candidate)
    except (TypeError, ValueError):
        dt = None

    if dt is None:
        try:
            iso_cand = candidate[:-1] + "+00:00" if candidate.endswith("Z") else candidate
            dt = datetime.fromisoformat(iso_cand)
        except ValueError:
            dt = None

    if dt is None:
        return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


class OilNewsIngestor:
    """Fetches, cleans, deduplicates, and timestamps oil & macro RSS headlines."""

    def __init__(
        self,
        config: EngineConfig | None = None,
        session: requests.Session | None = None,
    ) -> None:
        self.config = config or EngineConfig()
        self.session = session or requests.Session()
        self.session.headers.setdefault(
            "User-Agent",
            "OilQuantRAGEngine/1.0 (+https://localhost)",
        )

    def fetch_all(self, max_items_per_feed: int | None = None) -> list[RawHeadline]:
        """Fetch all configured RSS feeds and return deduplicated headlines sorted newest-first."""
        limit = (
            max_items_per_feed
            if max_items_per_feed is not None
            else self.config.news_max_items_per_feed
        )
        seen_hashes: set[str] = set()
        results: list[RawHeadline] = []

        for source, url in self.config.rss_feeds.items():
            try:
                items = self.fetch_feed(source=source, url=url, max_items=limit)
            except Exception:
                continue
            for item in items:
                if item.headline_hash in seen_hashes:
                    continue
                seen_hashes.add(item.headline_hash)
                results.append(item)

        results.sort(key=lambda h: h.published_ts, reverse=True)
        return results

    def fetch_feed(
        self,
        source: str,
        url: str,
        max_items: int | None = None,
        max_retries: int = 3,
        backoff_sec: float = 0.5,
        timeout_sec: float = 10.0,
    ) -> list[RawHeadline]:
        """Fetch a single RSS/Atom feed with streaming size cap, redirect check, and retries."""
        last_exc: Exception | None = None
        initial_scheme = urlparse(url).scheme.lower()
        for attempt in range(max_retries):
            try:
                resp = self.session.get(url, timeout=timeout_sec, stream=True)
                try:
                    resp.raise_for_status()
                    raw_final_url = getattr(resp, "url", None)
                    final_url = raw_final_url if isinstance(raw_final_url, str) and raw_final_url else url
                    if initial_scheme == "https" and urlparse(final_url).scheme.lower() == "http":
                        raise ValueError("Refused HTTPS-to-HTTP redirect downgrade on RSS feed.")

                    if isinstance(resp, requests.Response):
                        chunks: list[bytes] = []
                        total = 0
                        for chunk in resp.iter_content(chunk_size=65536):
                            if not chunk:
                                continue
                            total += len(chunk)
                            if total > MAX_FEED_BYTES:
                                raise ValueError(
                                    f"RSS feed exceeded maximum allowed size ({MAX_FEED_BYTES} bytes)."
                                )
                            chunks.append(chunk)
                        encoding = resp.encoding or "utf-8"
                        xml_text = b"".join(chunks).decode(encoding, errors="replace")
                    else:
                        xml_text = resp.text
                        if len(xml_text.encode("utf-8", errors="ignore")) > MAX_FEED_BYTES:
                            raise ValueError(
                                f"RSS feed exceeded maximum allowed size ({MAX_FEED_BYTES} bytes)."
                            )
                finally:
                    if hasattr(resp, "close"):
                        resp.close()

                return self.parse_rss_xml(
                    source=source, xml_text=xml_text, max_items=max_items
                )
            except (requests.RequestException, ET.ParseError, ValueError) as exc:
                last_exc = exc
                if attempt < max_retries - 1:
                    time.sleep(backoff_sec * (2**attempt))
        raise RuntimeError(f"Failed to fetch feed {source!r}: {type(last_exc).__name__}")

    def parse_rss_xml(
        self,
        source: str,
        xml_text: str,
        max_items: int | None = None,
    ) -> list[RawHeadline]:
        """Parse RSS 2.0 or Atom XML safely (forbidding DTD/entities) into RawHeadline objects."""
        if _FORBIDDEN_XML_DECL_RE.search(xml_text):
            raise ET.ParseError("XML DTD/ENTITY declarations are forbidden.")
        if SafeET is not None:
            root = SafeET.fromstring(
                xml_text,
                forbid_dtd=True,
                forbid_entities=True,
                forbid_external=True,
            )
        else:
            root = ET.fromstring(xml_text)
        seen_hashes: set[str] = set()
        headlines: list[RawHeadline] = []

        # Support both RSS 2.0 (<item>) and Atom (<entry>)
        entries = root.findall(".//item")
        is_atom = False
        if not entries:
            entries = root.findall(".//{http://www.w3.org/2005/Atom}entry")
            if not entries:
                entries = root.findall(".//entry")
            is_atom = True

        for entry in entries:
            if is_atom:
                title = self._find_text(
                    entry,
                    ["{http://www.w3.org/2005/Atom}title", "title"],
                )
                summary = self._find_text(
                    entry,
                    [
                        "{http://www.w3.org/2005/Atom}summary",
                        "{http://www.w3.org/2005/Atom}content",
                        "summary",
                        "content",
                    ],
                )
                pub_raw = self._find_text(
                    entry,
                    [
                        "{http://www.w3.org/2005/Atom}published",
                        "{http://www.w3.org/2005/Atom}updated",
                        "published",
                        "updated",
                    ],
                )
                link = self._find_atom_link(entry)
            else:
                title = self._find_text(entry, ["title"])
                summary = self._find_text(entry, ["description"])
                pub_raw = self._find_text(
                    entry,
                    ["pubDate", "{http://purl.org/dc/elements/1.1/}date", "published"],
                )
                link = self._find_text(entry, ["link"])

            clean_title = strip_html(title)
            clean_summary = strip_html(summary)
            if not clean_title:
                continue

            if clean_summary and clean_summary.lower() != clean_title.lower():
                # Keep full sentence(s) from summary without cutting mid-word.
                sentences = re.split(r"(?<=[.!?])\s+", clean_summary)
                summary_part = sentences[0].strip() if sentences else clean_summary
                if len(summary_part) > 240:
                    summary_part = summary_part[:237].rsplit(" ", 1)[0].rstrip(" ,;:-") + "..."
                text = f"{clean_title} — {summary_part}"
            else:
                text = clean_title

            headline_hash = compute_headline_hash(text)
            if headline_hash in seen_hashes:
                continue
            seen_hashes.add(headline_hash)

            headlines.append(
                RawHeadline(
                    source=source,
                    text=text,
                    published_ts=parse_utc_timestamp(pub_raw),
                    headline_hash=headline_hash,
                    url=_sanitize_link_url(link),
                )
            )
            if max_items is not None and len(headlines) >= max_items:
                break

        return headlines

    @staticmethod
    def _find_text(element: ET.Element, tags: list[str]) -> str:
        for tag in tags:
            child = element.find(tag)
            if child is not None and child.text:
                return child.text
        return ""

    @staticmethod
    def _find_atom_link(element: ET.Element) -> str:
        for tag in ("{http://www.w3.org/2005/Atom}link", "link"):
            child = element.find(tag)
            if child is not None:
                href = child.attrib.get("href")
                if href:
                    return href
                if child.text:
                    return child.text
        return ""
