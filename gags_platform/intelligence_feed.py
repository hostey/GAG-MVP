"""Read and render GAGS's filterable, six-item industry intelligence rail.

The feed is intentionally read-only. Research must be published to the
configured HTTPS JSON endpoint by a separate, scheduled publisher.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import re
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

import streamlit as st


MAX_VISIBLE_ITEMS = 6
LOAD_MORE_ITEMS = 6
MAX_FEED_ITEMS = 100
MAX_RESPONSE_BYTES = 5_000_000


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


def _full_text(value: object) -> str:
    """Keep long narrative fields intact; feed size is bounded at fetch time."""
    if value is None:
        return ""
    return str(value).strip()


def _centre_opportunity(raw: dict) -> str:
    """Read the Centre opportunity field across publisher label variants."""
    aliases = {
        "centre_opportunity",
        "technology_opportunity_for_the_centre",
        "technology opportunity for the centre",
        "technology_opportunity",
    }
    for key, value in raw.items():
        if str(key).strip().lower() in aliases and value:
            return _full_text(value)
    # Ignore punctuation and spacing variations in the human-readable label.
    for key, value in raw.items():
        normalized = "".join(character for character in str(key).lower() if character.isalnum())
        if normalized in {"centreopportunity", "technologyopportunityforthecentre", "technologyopportunity"} and value:
            return _full_text(value)
    return ""


def _full_opportunity_section(full_brief: object, fallback: str) -> str:
    """Prefer the complete [PROPOSED] section in the source brief."""
    text = _full_text(full_brief)
    match = re.search(
        r"(?im)^\s*\[PROPOSED\]\s*Technology opportunity for the Centre\s*:\s*",
        text,
    )
    if not match:
        return fallback
    section = text[match.start():]
    next_section = re.search(r"(?im)^\s*Funding watch\s*:", section)
    if next_section:
        section = section[:next_section.start()]
    return section.strip()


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
        "sector": _clean_text(raw.get("sector") or "Cross-sector", 100),
        "location": _clean_text(raw.get("location") or "Nigeria", 120),
        "published_at": _parse_time(raw.get("published_at")) or updated,
        "updated_at": updated,
        "summary": _clean_text(raw.get("summary"), 2200),
        "why_it_matters": _clean_text(raw.get("why_it_matters"), 1800),
        "gags_relevance": _clean_text(raw.get("gags_relevance"), 1800),
        # Publishers have used both the stable snake_case key and the
        # presentation label. Accept either and do not truncate this field.
        "centre_opportunity": _centre_opportunity(raw),
        "full_brief_markdown": _full_text(raw.get("full_brief_markdown")),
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


@st.dialog("Intelligence detail", width="large")
def _show_intelligence_detail(item: dict) -> None:
    """Show a selected feed item in a centered dialog instead of below the rail."""
    st.markdown(f"### {item['title']}")
    st.caption(f"{item['sector']} · {item['location']} · Updated {_format_time(item['updated_at'])}")

    if item["summary"]:
        st.markdown("#### Brief")
        st.write(item["summary"])
    if item["why_it_matters"]:
        st.markdown("#### Why it matters")
        st.write(item["why_it_matters"])
    if item["gags_relevance"]:
        st.markdown("#### GAGS relevance")
        st.write(item["gags_relevance"])
    opportunity = _full_opportunity_section(
        item.get("full_brief_markdown", ""), item["centre_opportunity"]
    )
    if opportunity:
        st.markdown("#### Technology or research opportunity")
        st.markdown(opportunity)

    st.divider()
    st.caption("Publisher confidence: " + item["confidence"])
    if item["sources"]:
        st.markdown("#### Sources")
        for source in item["sources"]:
            st.markdown(f"- [{source['label']}]({source['url']})")
    else:
        st.warning("No source links were supplied. Treat this item as an unverified lead.")

    st.info(
        "Industry intelligence is a research lead. It is not evidence for an individual "
        "GAGS case until independently checked and attached to that case."
    )
    if st.button("Close details", key="gags_intelligence_close_dialog", type="secondary"):
        st.rerun()


def render_intelligence_rail() -> None:
    """Render six items at a time, with a centered dialog for item details."""
    st.markdown("### Live Intelligence Feed")
    st.caption("Curated industry signals · refreshed on the publisher's six-hour cycle")

    url, token, timeout = _load_config()
    if not url:
        st.info("The feed source is not connected yet.")
        st.caption("Configure [gags_intelligence].feed_url in Streamlit secrets after the scheduled publisher is ready.")
        return

    refresh_col, status_col = st.columns([1, 2])
    with refresh_col:
        refresh = st.button("Refresh feed", key="gags_intelligence_refresh", use_container_width=True)
    if refresh:
        _fetch_feed.clear()
        st.session_state["gags_intelligence_visible_count"] = MAX_VISIBLE_ITEMS

    try:
        feed = _fetch_feed(url, token, timeout)
    except (HTTPError, URLError, TimeoutError, ValueError, json.JSONDecodeError, OSError) as exc:
        with status_col:
            st.caption("Feed unavailable")
        st.warning("GAGS could not retrieve the intelligence feed. The assurance workflow is unaffected.")
        st.caption(type(exc).__name__)
        return

    with status_col:
        st.caption("Publisher update: " + _format_time(feed["generated_at"]))

    items = feed["items"]
    if not items:
        st.info("No published intelligence items are available yet.")
        return

    sectors = sorted({item["sector"] for item in items if item["sector"]})
    regions = sorted({item["location"] for item in items if item["location"]})
    filter_cols = st.columns(2, gap="small")
    with filter_cols[0]:
        selected_sector = st.selectbox(
            "Sector",
            ["All sectors", *sectors],
            key="gags_intelligence_sector_filter",
        )
    with filter_cols[1]:
        selected_region = st.selectbox(
            "Region",
            ["All regions", *regions],
            key="gags_intelligence_region_filter",
        )

    filter_signature = (selected_sector, selected_region)
    if st.session_state.get("gags_intelligence_filter_signature") != filter_signature:
        st.session_state["gags_intelligence_filter_signature"] = filter_signature
        st.session_state["gags_intelligence_visible_count"] = MAX_VISIBLE_ITEMS

    filtered_items = [
        item for item in items
        if (selected_sector == "All sectors" or item["sector"] == selected_sector)
        and (selected_region == "All regions" or item["location"] == selected_region)
    ]
    st.caption(f"{len(filtered_items)} matching intelligence item(s)")
    if not filtered_items:
        st.info("No intelligence items match these filters.")
        return

    try:
        visible_count = int(st.session_state.get("gags_intelligence_visible_count", MAX_VISIBLE_ITEMS))
    except (TypeError, ValueError):
        visible_count = MAX_VISIBLE_ITEMS
    visible_count = max(MAX_VISIBLE_ITEMS, min(visible_count, len(filtered_items)))

    visible_items = filtered_items[:visible_count]
    for index, item in enumerate(visible_items, start=1):
        with st.container(border=True):
            st.caption(f"{index:02d} · {item['sector']} · {item['location']}")
            st.markdown(f"**{item['title']}**")
            st.caption("Updated " + _format_time(item["updated_at"]))
            if st.button("Open details", key="gags_intelligence_open_" + item["id"], use_container_width=True):
                _show_intelligence_detail(item)

    remaining = len(filtered_items) - len(visible_items)
    if remaining > 0:
        load_count = min(LOAD_MORE_ITEMS, remaining)
        if st.button(
            f"Load {load_count} more · {remaining} remaining",
            key="gags_intelligence_load_more",
            use_container_width=True,
        ):
            st.session_state["gags_intelligence_visible_count"] = len(visible_items) + load_count
            st.rerun()
    elif len(visible_items) > MAX_VISIBLE_ITEMS:
        if st.button("Show fewer", key="gags_intelligence_show_fewer", use_container_width=True):
            st.session_state["gags_intelligence_visible_count"] = MAX_VISIBLE_ITEMS
            st.rerun()

