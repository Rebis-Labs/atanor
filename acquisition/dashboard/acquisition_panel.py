"""Streamlit admin panel for acquisition pipeline monitoring.

Displays source status, crawl history, health metrics, and manual
trigger controls. Can be embedded in ATANOR's main app.py via:

    from acquisition.dashboard.acquisition_panel import render_acquisition_panel
    render_acquisition_panel()
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import streamlit as st

from acquisition.models.database import (
    CrawlLog,
    DocumentRegistry,
    SourceHealth,
    get_session,
    init_db,
)


def render_acquisition_panel() -> None:
    """Render the full acquisition dashboard panel."""
    init_db()

    st.header("Acquisition Pipeline")
    st.caption("Automated ETL for Italian legal & regulatory sources")

    # Top-level metrics
    _render_metrics_row()

    st.divider()

    # Tabs for different views
    tab_sources, tab_history, tab_health = st.tabs([
        "Source Status",
        "Crawl History",
        "Source Health",
    ])

    with tab_sources:
        _render_source_table()

    with tab_history:
        _render_crawl_history()

    with tab_health:
        _render_health_panel()

    st.divider()

    # Manual actions
    _render_manual_actions()


# ---------------------------------------------------------------------------
# Metrics row
# ---------------------------------------------------------------------------


def _render_metrics_row() -> None:
    """Top-level KPI cards."""
    session = get_session()
    try:
        total_sources = session.query(DocumentRegistry).count()
        total_chunks = sum(
            (r.chunk_count or 0)
            for r in session.query(DocumentRegistry).all()
        )
        recent_crawls = (
            session.query(CrawlLog)
            .filter(CrawlLog.started_at >= datetime.now(UTC) - timedelta(days=7))
            .count()
        )
        failures = (
            session.query(SourceHealth)
            .filter(SourceHealth.consecutive_failures > 0)
            .count()
        )
    finally:
        session.close()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Indexed Sources", total_sources)
    col2.metric("Total Chunks", f"{total_chunks:,}")
    col3.metric("Crawls (7d)", recent_crawls)
    col4.metric("Failing Sources", failures, delta=None if failures == 0 else f"-{failures}")


# ---------------------------------------------------------------------------
# Source table
# ---------------------------------------------------------------------------


def _render_source_table() -> None:
    """Table of all indexed sources with status."""
    session = get_session()
    try:
        docs = session.query(DocumentRegistry).order_by(DocumentRegistry.domain).all()
    finally:
        session.close()

    if not docs:
        st.info("No sources indexed yet. Run `python -m acquisition crawl --all` to start.")
        return

    rows = []
    for doc in docs:
        last_crawled = doc.last_crawled.strftime("%Y-%m-%d %H:%M") if doc.last_crawled else "never"
        last_changed = doc.last_changed.strftime("%Y-%m-%d %H:%M") if doc.last_changed else "never"
        rows.append({
            "Source ID": doc.source_id,
            "Domain": doc.domain,
            "Type": doc.source_type or "legislation",
            "Chunks": doc.chunk_count or 0,
            "Collection": doc.collection_name or "",
            "Last Crawled": last_crawled,
            "Last Changed": last_changed,
        })

    st.dataframe(rows, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# Crawl history
# ---------------------------------------------------------------------------


def _render_crawl_history() -> None:
    """Recent crawl log entries."""
    session = get_session()
    try:
        logs = (
            session.query(CrawlLog)
            .order_by(CrawlLog.started_at.desc())
            .limit(50)
            .all()
        )
    finally:
        session.close()

    if not logs:
        st.info("No crawl history yet.")
        return

    rows = []
    for log in logs:
        started = log.started_at.strftime("%Y-%m-%d %H:%M") if log.started_at else ""
        status_icon = {
            "success": "OK",
            "no_change": "--",
            "failed": "FAIL",
            "partial": "WARN",
        }.get(log.status, log.status)

        rows.append({
            "Time": started,
            "Source": log.source_id,
            "Status": status_icon,
            "Articles": log.articles_added or 0,
            "Duration (s)": round(log.duration_seconds or 0, 1),
            "Error": (log.error_message or "")[:80],
        })

    st.dataframe(rows, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# Health panel
# ---------------------------------------------------------------------------


def _render_health_panel() -> None:
    """Source health: consecutive failures, last success."""
    session = get_session()
    try:
        health_rows = session.query(SourceHealth).order_by(
            SourceHealth.consecutive_failures.desc()
        ).all()
    finally:
        session.close()

    if not health_rows:
        st.info("No health data yet.")
        return

    rows = []
    for h in health_rows:
        last_ok = h.last_success.strftime("%Y-%m-%d %H:%M") if h.last_success else "never"
        status = "Active" if h.is_active else "Disabled"
        if h.consecutive_failures > 2:
            status = "ALERT"
        elif h.consecutive_failures > 0:
            status = "Warning"

        rows.append({
            "Source": h.source_id,
            "Failures": h.consecutive_failures,
            "Last Success": last_ok,
            "Avg Duration (s)": round(h.avg_crawl_duration or 0, 1),
            "Status": status,
        })

    st.dataframe(rows, use_container_width=True, hide_index=True)

    # Alerts
    alerts = [h for h in health_rows if h.consecutive_failures > 2]
    if alerts:
        st.warning(
            f"{len(alerts)} source(s) have >2 consecutive failures: "
            + ", ".join(h.source_id for h in alerts)
        )


# ---------------------------------------------------------------------------
# Manual actions
# ---------------------------------------------------------------------------


def _render_manual_actions() -> None:
    """Manual crawl trigger and status refresh."""
    st.subheader("Manual Actions")

    col1, col2, col3 = st.columns(3)

    with col1:
        source_id = st.text_input("Source ID", placeholder="normattiva_codice_penale")
        if st.button("Crawl Source", disabled=not source_id):
            _trigger_crawl(source=source_id)

    with col2:
        domain = st.selectbox("Domain", [
            "criminal_law",
            "civil_appellate",
            "admin_tax_law",
            "building_regulations",
            "labor_law",
        ])
        if st.button("Crawl Domain"):
            _trigger_crawl(domain=domain)

    with col3:
        st.write("")  # spacing
        st.write("")
        if st.button("Crawl All Sources"):
            _trigger_crawl(all_sources=True)


def _trigger_crawl(
    source: str | None = None,
    domain: str | None = None,
    all_sources: bool = False,
) -> None:
    """Trigger a crawl and display results."""
    import asyncio
    from acquisition.pipeline import crawl_all, crawl_domain, crawl_source

    with st.spinner("Crawling..."):
        try:
            if source:
                result = asyncio.run(crawl_source(source))
                if result.status.value == "success":
                    st.success(f"Crawled {source}: {result.articles_found} articles")
                else:
                    st.error(f"Failed: {result.error_message}")
            elif domain:
                results = asyncio.run(crawl_domain(domain))
                ok = sum(1 for r in results if r.status.value == "success")
                st.success(f"Domain {domain}: {ok}/{len(results)} sources succeeded")
            elif all_sources:
                results = asyncio.run(crawl_all())
                ok = sum(1 for r in results if r.status.value == "success")
                st.success(f"All sources: {ok}/{len(results)} succeeded")
        except Exception as exc:
            st.error(f"Crawl error: {exc}")
