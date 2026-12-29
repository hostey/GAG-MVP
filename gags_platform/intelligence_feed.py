"""Read and render GAGS's six-item industry intelligence rail.

The feed is intentionally read-only. Research must be published to the
configured HTTPS JSON endpoint by a separate, scheduled publisher.
"""
from __future__ import annotations

from datetime import datetime, timezone
import html
import json
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

import streamlit as st


ITEMS_PER_PAGE = 6
MAX_FEED_ITEMS = 120
MAX_RESPONSE_BYTES = 1_000_000

# Topic colors are descriptive only. They do not signal validation, urgency,
# confidence or risk.
_SECTOR_PALETTE = (
    (("health", "medical", "clinical"), ("#E6F3F2", "#155F59")),
    (("education", "learning", "school"), ("#EAF0FA", "#2F568C")),
    (("finance", "financial", "bank", "credit", "insurance"), ("#F0ECF7", "#5D467F")),
    (("agri", "farm", "food", "crop", "livestock"), ("#EAF3E9", "#35633B")),
    (("waste", "recycl", "circular", "plastic"), ("#EDF3E7", "#4B652C")),
    (("security", "defen", "cyber", "safety"), ("#FFF1E5", "#8B511D")),
    (("judic", "justice", "legal", "court"), ("#ECEEFA", "#4C568A")),
    (("energy", "power", "electric"), ("#F8F0DE", "#795B1E")),
    (("transport", "mobility", "logistics"), ("#F7EAF0", "#80445F")),
    (("technology", "software", "digital", "ai"), ("#E8F1F5", "#315F72")),
)
_DEFAULT_SECTOR_COLOR = ("#EEF1F4", "#4A5662")


def _valid_https_url(value: object) -> str | None:
    url = str(value or "").strip()
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.netloc:
        return None
    return url


def _parse_time(value: object) -> datetime | None:
    raw = str(value or "").strip()
    if not raw:
        return None
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _clean_text(value: object, limit: int = 1600) -> str:
    return str(value or "").strip()[:limit]


def _normalise_item(raw: object) -> dict | None:
    if not isinstance(raw, dict):
        return None
    item_id = _clean_text(raw.get("id"), 120)
    title = _clean_text(raw.get("title"), 240)
    updated = _parse_time(raw.get("updated_at") or raw.get("published_at"))
    if not item_id or not title or updated is None:
        return None

    sources = []
    raw_sources = raw.get("sources", [])
    if isinstance(raw_sources, list):
        for source in raw_sources[:10]:
            if not isinstance(source, dict):
                continue
            url = _valid_https_url(source.get("url"))
            label = _clean_text(source.get("label") or source.get("title"), 240)
            if url and label:
                sources.append({"label": label, "url": url})

    return {
        "id": item_id,
        "title": title,
        "source_item": raw,
        "sector": _clean_text(raw.get("sector") or "Cross-sector", 100),
        "location": _clean_text(raw.get("location") or "Nigeria", 120),
        "published_at": _parse_time(raw.get("published_at")) or updated,
        "updated_at": updated,
        "summary": _clean_text(raw.get("summary"), 8000),
        "why_it_matters": _clean_text(raw.get("why_it_matters"), 8000),
        "gags_relevance": _clean_text(raw.get("gags_relevance"), 8000),
        "centre_opportunity": _clean_text(raw.get("centre_opportunity"), 12000),
        "confidence": _clean_text(raw.get("confidence") or "Not stated", 40),
        "sources": sources,
    }


@st.cache_data(ttl=300, show_spinner=False)
def _fetch_feed(url: str, token: str, timeout: int) -> dict:
    """Fetch a bounded JSON feed; cache only briefly to reduce requests."""
    headers = {"Accept": "application/json", "User-Agent": "GAGS-Intelligence-Feed/1.0"}
    if token:
        headers["Authorization"] = "Bearer " + token
    request = Request(url, headers=headers, method="GET")
    with urlopen(request, timeout=timeout) as response:
        content_type = response.headers.get_content_type()
        if content_type not in {"application/json", "text/json"}:
            raise ValueError("The feed endpoint did not return JSON.")
        payload = response.read(MAX_RESPONSE_BYTES + 1)
    if len(payload) > MAX_RESPONSE_BYTES:
        raise ValueError("The feed response is larger than the 1 MB limit.")
    data = json.loads(payload.decode("utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("items"), list):
        raise ValueError("The feed must be a JSON object with an items array.")
    items = []
    seen = set()
    for raw in data["items"]:
        item = _normalise_item(raw)
        if item and item["id"] not in seen:
            items.append(item)
            seen.add(item["id"])
    items.sort(key=lambda item: item["updated_at"], reverse=True)
    return {
        "items": items[:MAX_FEED_ITEMS],
        "generated_at": _parse_time(data.get("generated_at")),
        "publisher": _clean_text(data.get("publisher") or "GAGS intelligence publisher", 120),
    }


def _load_config() -> tuple[str, str, int]:
    try:
        config = st.secrets.get("gags_intelligence", {})
        url = _valid_https_url(config.get("feed_url"))
        token = str(config.get("feed_token", "")).strip()
        timeout = max(2, min(20, int(config.get("request_timeout_seconds", 8))))
    except Exception:
        return "", "", 8
    return url or "", token, timeout


def _format_time(value: datetime | None) -> str:
    if value is None:
        return "time not supplied"
    return value.strftime("%d %b %Y, %H:%M UTC")


def _sector_colors(sector: str) -> tuple[str, str]:
    normalized = sector.casefold()
    for terms, colors in _SECTOR_PALETTE:
        if any(term in normalized for term in terms):
            return colors
    return _DEFAULT_SECTOR_COLOR


def _render_feed_tags(item: dict) -> None:
    """Show consistent, safely escaped sector and location labels."""
    background, foreground = _sector_colors(item["sector"])
    sector = html.escape(item["sector"])
    location = html.escape(item["location"])
    st.markdown(
        f'<div style="display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin:0 0 5px">'
        f'<span style="display:inline-block;background:{background};color:{foreground};'
        f'border:1px solid {foreground}22;border-radius:999px;padding:3px 9px;'
        f'font-size:.72rem;font-weight:650;line-height:1.35">{sector}</span>'
        f'<span style="display:inline-block;background:#F4F6F8;color:#566575;'
        f'border:1px solid #E2E7EB;border-radius:999px;padding:3px 9px;'
        f'font-size:.72rem;line-height:1.35">{location}</span></div>',
        unsafe_allow_html=True,
    )


def _render_justified_section(title: str, value: object) -> None:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2)
    text = str(text or "").strip()
    if not text:
        return
    safe_title = html.escape(title)
    safe_text = html.escape(text).replace("\r\n", "\n").replace("\n", "<br>")
    st.markdown(
        f'<section style="border:1px solid #E2E7EB;border-radius:12px;padding:14px 16px;'
        f'margin:10px 0;background:#FFFFFF">'
        f'<h4 style="margin:0 0 8px;color:#173047;font-size:1rem">{safe_title}</h4>'
        f'<div style="color:#34495E;line-height:1.65;text-align:justify;'
        f'text-justify:inter-word;overflow-wrap:anywhere">{safe_text}</div></section>',
        unsafe_allow_html=True,
    )


def _analysis_markdown(item: dict) -> str:
    lines = [
        f"# {item['title']}",
        "",
        f"**Sector:** {item['sector']}  ",
        f"**Location:** {item['location']}  ",
        f"**Updated:** {_format_time(item['updated_at'])}",
        "",
    ]
    for heading, key in (
        ("Brief", "summary"),
        ("Why it matters", "why_it_matters"),
        ("GAGS relevance", "gags_relevance"),
        ("Technology or research opportunity for the Centre", "centre_opportunity"),
    ):
        if item.get(key):
            lines.extend([f"## {heading}", "", str(item[key]), ""])
    source_item = item.get("source_item") if isinstance(item.get("source_item"), dict) else {}
    known = {"id", "title", "sector", "location", "published_at", "updated_at", "summary", "why_it_matters", "gags_relevance", "centre_opportunity", "confidence", "sources"}
    for key, value in source_item.items():
        if key in known or value in (None, "", [], {}):
            continue
        heading = str(key).replace("_", " ").strip().title()
        rendered = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2)
        lines.extend([f"## {heading}", "", str(rendered), ""])
    lines.extend([f"**Publisher confidence:** {item['confidence']}", ""])
    if item["sources"]:
        lines.append("## Sources")
        lines.extend(f"- [{source['label']}]({source['url']})" for source in item["sources"])
    lines.extend(["", "---", "Industry intelligence is a research lead, not evidence for an individual GAGS case until independently checked and attached to that case."])
    return "\n".join(lines)


@st.dialog("Intelligence detail", width="large")
def _show_intelligence_detail(item: dict) -> None:
    """Show a formatted, downloadable analysis view of the complete item."""
    st.markdown(f"## {item['title']}")
    _render_feed_tags(item)
    st.caption("Updated " + _format_time(item["updated_at"]))
    _render_justified_section("Brief", item["summary"])
    _render_justified_section("Why it matters", item["why_it_matters"])
    _render_justified_section("GAGS relevance", item["gags_relevance"])
    _render_justified_section("Technology or research opportunity for the Centre", item["centre_opportunity"])

    source_item = item.get("source_item") if isinstance(item.get("source_item"), dict) else {}
    known = {"id", "title", "sector", "location", "published_at", "updated_at", "summary", "why_it_matters", "gags_relevance", "centre_opportunity", "confidence", "sources"}
    for key, value in source_item.items():
        if key in known or value in (None, "", [], {}):
            continue
        _render_justified_section(str(key).replace("_", " ").strip().title(), value)

    st.caption("Publisher confidence: " + item["confidence"])
    if item["sources"]:
        st.markdown("### Sources")
        for source in item["sources"]:
            st.markdown(f"- [{source['label']}]({source['url']})")
    else:
        st.warning("No source links were supplied. Treat this item as an unverified lead.")

    export_col, json_col = st.columns(2)
    safe_id = "".join(char if char.isalnum() or char in "-_" else "_" for char in item["id"])[:80] or "intelligence_item"
    with export_col:
        st.download_button(
            "Download analysis briefing",
            data=_analysis_markdown(item).encode("utf-8"),
            file_name=f"GAGS_Intelligence_{safe_id}.md",
            mime="text/markdown",
            use_container_width=True,
        )
    with json_col:
        original_json = item.get("source_item") if isinstance(item.get("source_item"), dict) else item
        st.download_button(
            "Download original item JSON",
            data=json.dumps(original_json, ensure_ascii=False, indent=2).encode("utf-8"),
            file_name=f"GAGS_Intelligence_{safe_id}.json",
            mime="application/json",
            use_container_width=True,
        )
    st.caption("Industry intelligence is a research lead. It is not evidence for an individual GAGS case until independently checked and attached to that case.")


def render_intelligence_rail() -> None:
    """Render six feed items at a time, with more items available on demand."""
    st.markdown("### Live Intelligence Feed")

    url, token, timeout = _load_config()
    if not url:
        st.info("The feed source is not connected yet.")
        st.caption("Configure [gags_intelligence].feed_url in Streamlit secrets after the scheduled publisher is ready.")
        return

    refresh = st.button("Refresh feed", key="gags_intelligence_refresh", use_container_width=True)
    if refresh:
        _fetch_feed.clear()
        st.session_state["gags_intelligence_visible_count"] = ITEMS_PER_PAGE

    try:
        feed = _fetch_feed(url, token, timeout)
    except (HTTPError, URLError, TimeoutError, ValueError, json.JSONDecodeError, OSError) as exc:
        st.caption("Feed unavailable")
        st.warning("GAGS could not retrieve the intelligence feed. The assurance workflow is unaffected.")
        st.caption(type(exc).__name__)
        return

    items = feed["items"]
    if not items:
        st.info("No published intelligence items are available yet.")
        return

    count_key = "gags_intelligence_visible_count"
    try:
        visible_count = max(ITEMS_PER_PAGE, int(st.session_state.get(count_key, ITEMS_PER_PAGE)))
    except (TypeError, ValueError):
        visible_count = ITEMS_PER_PAGE
    visible_count = min(visible_count, len(items))
    st.session_state[count_key] = visible_count

    for index, item in enumerate(items[:visible_count], start=1):
        with st.container(border=True):
            _render_feed_tags(item)
            st.markdown(f"**{item['title']}**")
            st.caption("Updated " + _format_time(item["updated_at"]))
            if st.button("Open details", key="gags_intelligence_open_" + item["id"], use_container_width=True):
                _show_intelligence_detail(item)

    remaining = len(items) - visible_count
    if remaining > 0:
        amount = min(ITEMS_PER_PAGE, remaining)
        if st.button(f"Load more ({amount})", key="gags_intelligence_load_more", use_container_width=True):
            st.session_state[count_key] = min(len(items), visible_count + ITEMS_PER_PAGE)
            st.rerun()
    elif visible_count > ITEMS_PER_PAGE:
        if st.button("Show fewer", key="gags_intelligence_show_fewer", use_container_width=True):
            st.session_state[count_key] = ITEMS_PER_PAGE
            st.rerun()
