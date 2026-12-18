"""CLI entrypoint for Ingestion, Review, Discovery, Evaluation, Reindexing, and Streamlit UI."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from sia.config import Settings, get_settings
from sia.discovery import DiscoveryService
from sia.eval import evaluate_catalog_and_queries
from sia.ingestion import IngestionService
from sia.llm import build_llm_bundle
from sia.observability import TraceRecorder
from sia.schemas import AssetRecord, IngestionDraft
from sia.store import AssetStore


def build_runtime(
    *,
    config_file: str | None = None,
    db_path: str | None = None,
    provider: str | None = None,
    paid_model: bool | None = None,
) -> tuple[Settings, AssetStore, IngestionService, DiscoveryService]:
    """Instantiate Settings, persistent Store, and both Copilots."""
    overrides: dict[str, Any] = {}
    if config_file:
        overrides["config_file"] = Path(config_file)
    if db_path:
        overrides["db_path"] = Path(db_path)
    if provider:
        overrides["llm_provider"] = provider
    if paid_model is not None:
        overrides["paid_model"] = paid_model

    settings = get_settings(**overrides)
    store = AssetStore(settings.resolved_db_path())
    tracer = TraceRecorder(
        sink=store.record_trace_step,
        est_prompt_usd_per_1m=settings.est_prompt_usd_per_1m,
        est_completion_usd_per_1m=settings.est_completion_usd_per_1m,
    )
    bundle = build_llm_bundle(settings)
    ingestion = IngestionService(
        settings=settings,
        store=store,
        chat_port=bundle.chat,
        vision_port=bundle.vision,
        embed_port=bundle.embed,
        tracer=tracer,
    )
    discovery = DiscoveryService(
        settings=settings,
        store=store,
        chat_port=bundle.chat,
        embed_port=bundle.embed,
        rerank_port=bundle.rerank,
        tracer=tracer,
    )
    return settings, store, ingestion, discovery


def _cmd_ingest(args: argparse.Namespace) -> int:
    settings, store, ingestion, _ = build_runtime(
        config_file=args.config,
        db_path=args.db,
        provider=args.provider,
        paid_model=args.paid_model,
    )
    try:
        target = Path(args.path).resolve()
        if not target.exists():
            print(f"Error: path does not exist: {target}", file=sys.stderr)
            return 2

        if target.is_file() or args.single:
            res = ingestion.ingest_asset(
                target,
                source_location=args.source_location or target.name,
                er_number=args.er_number,
                access_level=args.access_level,
                related_to=args.related_to,
                force=args.force,
                auto_approve=args.auto_approve,
                editor=args.editor,
            )
            if args.json:
                payload = res.model_dump() if isinstance(res, (IngestionDraft, AssetRecord)) else {}
                print(json.dumps(payload, indent=2))
            elif res is not None:
                print(f"{res.asset_id} | {res.common.title} | status={res.review_status}")
            return 0

        summary = ingestion.ingest_folder(
            target,
            source_prefix=args.source_prefix,
            force=args.force,
            auto_approve=args.auto_approve,
            editor=args.editor,
        )
        if args.json:
            print(summary.model_dump_json(indent=2))
        else:
            print(
                f"Scanned: {summary.scanned_assets} | Drafted: {summary.drafted} | "
                f"Approved: {summary.approved} | Skipped: {summary.skipped_unchanged} | "
                f"Failed: {summary.failed}"
            )
            for loc, err in summary.errors.items():
                print(f"  ERROR {loc}: {err}", file=sys.stderr)
        return 1 if summary.failed and not (summary.drafted or summary.skipped_unchanged) else 0
    finally:
        store.close()


def _load_query_items(args: argparse.Namespace) -> list[tuple[str, str]]:
    if args.queries_file:
        qpath = Path(args.queries_file)
        text = qpath.read_text(encoding="utf-8")
        if qpath.suffix.lower() == ".json":
            raw = json.loads(text)
            items: list[tuple[str, str]] = []
            for entry in raw:
                if isinstance(entry, str):
                    items.append((entry, args.user))
                elif isinstance(entry, dict) and "query" in entry:
                    items.append((str(entry["query"]), str(entry.get("user_id") or args.user)))
            return items
        return [(line.strip(), args.user) for line in text.splitlines() if line.strip()]
    if args.text:
        return [(args.text, args.user)]
    raise ValueError("Provide either a query string or --queries-file.")


def _cmd_query(args: argparse.Namespace) -> int:
    _, store, _, discovery = build_runtime(
        config_file=args.config,
        db_path=args.db,
        provider=args.provider,
        paid_model=args.paid_model,
    )
    try:
        items = _load_query_items(args)
        responses = [discovery.query(qtext, user=uid, top_k=args.top_k) for qtext, uid in items]
        if args.json:
            print(json.dumps([r.model_dump() for r in responses], indent=2))
        else:
            for resp in responses:
                print(f"\n=== [{resp.user_id}] {resp.query} ===")
                print(resp.message)
                for rank, card in enumerate(resp.results, start=1):
                    c = card.asset.common
                    b = card.asset.business_context
                    print(
                        f"  {rank}. [{card.match_tier.upper()}] {c.asset_id} | {c.title} "
                        f"({c.asset_type} / {b.asset_purpose} | {c.region} | "
                        f"{c.access_level} | score={card.score:.3f})"
                    )
                    if card.why_matched:
                        print(f"     Why: {'; '.join(card.why_matched)}")
                    if card.related_assets:
                        rels = ", ".join(
                            f"{r.relationship}->{r.asset_id}" for r in card.related_assets[:4]
                        )
                        print(f"     Lineage: {rels}")
        return 0
    finally:
        store.close()


def _cmd_review(args: argparse.Namespace) -> int:
    _, store, ingestion, _ = build_runtime(
        config_file=args.config,
        db_path=args.db,
        provider=args.provider,
        paid_model=args.paid_model,
    )
    try:
        if args.approve:
            rec = ingestion.approve_draft(args.approve, editor=args.editor)
            print(f"Approved {rec.asset_id}: {rec.common.title}")
            return 0
        if args.reject:
            ingestion.reject_draft(args.reject, editor=args.editor)
            print(f"Rejected {args.reject}")
            return 0
        drafts = ingestion.list_pending_drafts()
        if not drafts:
            print("No pending drafts.")
            return 0
        for d in drafts:
            print(
                f"{d.asset_id} | {d.common.asset_type} | {d.common.title} | "
                f"ER={d.common.er_number} | region={d.common.region} | acl={d.common.access_level}"
            )
        return 0
    finally:
        store.close()


def _cmd_eval(args: argparse.Namespace) -> int:
    settings, store, ingestion, discovery = build_runtime(
        config_file=args.config,
        db_path=args.db,
        provider=args.provider,
        paid_model=args.paid_model,
    )
    try:
        if args.ingest_corpus:
            summary = ingestion.ingest_folder(Path(args.ingest_corpus), auto_approve=True)
            print(
                f"Ingested corpus -> scanned={summary.scanned_assets}, "
                f"approved={summary.approved}, skipped={summary.skipped_unchanged}, "
                f"failed={summary.failed}",
                file=sys.stderr,
            )
        gold_dir = (
            Path(args.gold_dir)
            if args.gold_dir
            else (settings.project_root / "SIA_Starter_Pack" / "gold")
        )
        report = evaluate_catalog_and_queries(store=store, discovery=discovery, gold_dir=gold_dir)
        out_json = report.model_dump_json(indent=2)
        if args.out:
            Path(args.out).write_text(out_json, encoding="utf-8")
        if args.json:
            print(out_json)
        else:
            tag_m, lin_m, ret_m = report.tagging, report.lineage, report.retrieval
            print(
                f"Tagging ({tag_m.matched_assets}/{tag_m.total_gold_assets}): "
                f"industry={tag_m.industry_prefix_accuracy:.2%}, "
                f"solution_f1={tag_m.solution_area_f1:.2%}, "
                f"purpose={tag_m.asset_purpose_accuracy:.2%}, "
                f"est_edit_rate={tag_m.estimated_field_edit_rate:.2%}"
            )
            print(
                f"Lineage: TP={lin_m.true_positives}/{lin_m.gold_edges} "
                f"(P={lin_m.precision:.2%}, R={lin_m.recall:.2%})"
            )
            print(
                f"Retrieval ({ret_m.total_queries} queries): "
                f"Recall@5={ret_m.mean_recall_at_5:.4f}, nDCG@5={ret_m.mean_ndcg_at_5:.4f}, "
                f"Variety={ret_m.mean_top5_variety:.2f}, "
                f"VariantDupQueries={ret_m.queries_with_variant_duplicates}, "
                f"PermissionLeaks={ret_m.total_permission_leaks}, "
                f"NoMatchAcc={ret_m.no_match_accuracy:.2%}"
            )
        return 0
    finally:
        store.close()


def _cmd_reindex(args: argparse.Namespace) -> int:
    _, store, ingestion, _ = build_runtime(
        config_file=args.config,
        db_path=args.db,
        provider=args.provider,
        paid_model=args.paid_model,
    )
    try:
        count = ingestion.reindex_embeddings()
        print(f"Re-embedded {count} approved asset(s).")
        return 0
    finally:
        store.close()


def _cmd_ui(args: argparse.Namespace) -> int:
    app_path = Path(__file__).resolve().parent / "ui" / "app.py"
    cmd = [sys.executable, "-m", "streamlit", "run", str(app_path)]
    if args.port:
        cmd.extend(["--server.port", str(args.port)])
    return subprocess.call(cmd)


def _add_common_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--config",
        default=None,
        help="Path to TOML config file (defaults to config.toml).",
    )
    parser.add_argument("--db", default=None, help="Path to SQLite database file.")
    parser.add_argument(
        "--provider",
        choices=["openrouter", "openai", "mock"],
        default=None,
        help="Override provider from config.toml.",
    )
    parser.add_argument(
        "--paid-model",
        action="store_true",
        default=None,
        help="Explicitly allow paid models (overrides paid_model=False).",
    )


def build_parser() -> argparse.ArgumentParser:
    """Create the top-level CLI parser for `sia`."""
    parser = argparse.ArgumentParser(prog="sia", description="Sales Intelligence Agents CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Ingest an asset file/repo or crawl a folder.")
    p_ingest.add_argument("path", help="File, repository root, or folder path to ingest.")
    p_ingest.add_argument("--single", action="store_true", help="Treat directory as one repo.")
    p_ingest.add_argument("--source-location", default=None, help="Canonical external source ID.")
    p_ingest.add_argument("--source-prefix", default="", help="Prefix for crawled source paths.")
    p_ingest.add_argument("--er", dest="er_number", default=None, help="Optional ER# hint.")
    p_ingest.add_argument("--access-level", default=None, help="Optional access_level override.")
    p_ingest.add_argument("--related-to", default=None, help="Link to existing asset_id.")
    p_ingest.add_argument("--auto-approve", action="store_true", help="Skip manual review queue.")
    p_ingest.add_argument("--force", action="store_true", help="Re-ingest even if hash matches.")
    p_ingest.add_argument("--editor", default="U06", help="Reviewer ID for auto-approve.")
    p_ingest.add_argument("--json", action="store_true", help="Output JSON.")
    _add_common_flags(p_ingest)

    p_query = sub.add_parser("query", help="Run natural-language discovery query or batch list.")
    p_query.add_argument("text", nargs="?", default=None, help="Natural-language query text.")
    p_query.add_argument("--queries-file", default=None, help="JSON or TXT list of queries.")
    p_query.add_argument("--user", default="U01", help="User ID from users.csv.")
    p_query.add_argument("--top-k", type=int, default=None, help="Max results per query.")
    p_query.add_argument("--json", action="store_true", help="Output JSON.")
    _add_common_flags(p_query)

    p_review = sub.add_parser("review", help="List, approve, or reject pending drafts.")
    p_review.add_argument("--list", action="store_true", help="List pending drafts.")
    p_review.add_argument("--approve", default=None, help="Approve draft by asset_id.")
    p_review.add_argument("--reject", default=None, help="Reject draft by asset_id.")
    p_review.add_argument("--editor", default="U06", help="Reviewer user ID.")
    _add_common_flags(p_review)

    p_eval = sub.add_parser("eval", help="Evaluate catalog and discovery against gold/.")
    p_eval.add_argument("--gold-dir", default=None, help="Path to gold evaluation directory.")
    p_eval.add_argument("--ingest-corpus", default=None, help="Optionally ingest folder first.")
    p_eval.add_argument("--out", default=None, help="Write JSON evaluation report to file.")
    p_eval.add_argument("--json", action="store_true", help="Print JSON report.")
    _add_common_flags(p_eval)

    p_reindex = sub.add_parser("reindex-embeddings", help="Re-embed all approved assets.")
    _add_common_flags(p_reindex)

    p_ui = sub.add_parser("ui", help="Launch the Streamlit frontend.")
    p_ui.add_argument("--port", type=int, default=None, help="Streamlit server port.")

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "ingest":
        return _cmd_ingest(args)
    if args.command == "query":
        return _cmd_query(args)
    if args.command == "review":
        return _cmd_review(args)
    if args.command == "eval":
        return _cmd_eval(args)
    if args.command == "reindex-embeddings":
        return _cmd_reindex(args)
    if args.command == "ui":
        return _cmd_ui(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
