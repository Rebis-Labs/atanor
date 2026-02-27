"""CLI entry point for the acquisition pipeline.

Usage:
    python -m acquisition crawl --source normattiva_codice_penale
    python -m acquisition crawl --domain criminal_law
    python -m acquisition crawl --all
    python -m acquisition scheduler start
    python -m acquisition status
"""

from __future__ import annotations

import argparse
import asyncio
import sys

from acquisition.models.database import init_db


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m acquisition",
        description="ATANOR Document Acquisition Pipeline",
    )
    sub = parser.add_subparsers(dest="command")

    # --- crawl ---
    crawl_parser = sub.add_parser("crawl", help="Run acquisition pipeline")
    crawl_group = crawl_parser.add_mutually_exclusive_group(required=True)
    crawl_group.add_argument("--source", help="Crawl a single source by ID")
    crawl_group.add_argument("--domain", help="Crawl all sources for a domain")
    crawl_group.add_argument("--all", action="store_true", help="Crawl all sources")

    # --- scheduler ---
    sched_parser = sub.add_parser("scheduler", help="Manage the crawl scheduler")
    sched_parser.add_argument("action", choices=["start", "status"], help="Scheduler action")

    # --- status ---
    sub.add_parser("status", help="Show pipeline status")

    # --- init ---
    sub.add_parser("init", help="Initialize the acquisition database")

    args = parser.parse_args()

    if args.command == "init":
        init_db()
        print("Acquisition database initialized.")

    elif args.command == "crawl":
        init_db()
        _run_crawl(args)

    elif args.command == "scheduler":
        _run_scheduler(args)

    elif args.command == "status":
        _show_status()

    else:
        parser.print_help()


def _run_crawl(args) -> None:
    from acquisition.pipeline import crawl_all, crawl_domain, crawl_source

    if args.source:
        result = asyncio.run(crawl_source(args.source))
        print(f"[{result.status.value}] {result.source_id} — "
              f"articles: {result.articles_found}, duration: {result.duration_seconds}s")
        if result.error_message:
            print(f"  Error: {result.error_message}")

    elif args.domain:
        results = asyncio.run(crawl_domain(args.domain))
        for r in results:
            status_icon = "OK" if r.status.value == "success" else r.status.value.upper()
            print(f"  [{status_icon}] {r.source_id}")

    elif args.all:
        results = asyncio.run(crawl_all())
        success = sum(1 for r in results if r.status.value == "success")
        failed = sum(1 for r in results if r.status.value == "failed")
        print(f"Completed: {success} success, {failed} failed, {len(results)} total")


def _run_scheduler(args) -> None:
    if args.action == "start":
        from acquisition.scheduler.jobs import setup_scheduler

        scheduler = setup_scheduler()
        scheduler.start()
        print("Scheduler started. Press Ctrl+C to stop.")
        try:
            asyncio.get_event_loop().run_forever()
        except (KeyboardInterrupt, SystemExit):
            scheduler.shutdown()
            print("\nScheduler stopped.")

    elif args.action == "status":
        print("Scheduler status: not implemented yet (run 'start' first)")


def _show_status() -> None:
    from acquisition.models.database import CrawlLog, DocumentRegistry, SourceHealth, get_session

    init_db()
    session = get_session()

    try:
        docs = session.query(DocumentRegistry).all()
        if not docs:
            print("No documents indexed yet. Run 'python -m acquisition crawl --all' first.")
            return

        print(f"\n{'Source ID':<40} {'Domain':<20} {'Chunks':>7} {'Last Crawled'}")
        print("-" * 90)
        for doc in docs:
            last = doc.last_crawled.strftime("%Y-%m-%d %H:%M") if doc.last_crawled else "never"
            print(f"{doc.source_id:<40} {doc.domain:<20} {doc.chunk_count:>7} {last}")

        # Health summary
        health = session.query(SourceHealth).filter(SourceHealth.consecutive_failures > 0).all()
        if health:
            print(f"\nSources with failures:")
            for h in health:
                print(f"  {h.source_id}: {h.consecutive_failures} consecutive failures")

    finally:
        session.close()


if __name__ == "__main__":
    main()
