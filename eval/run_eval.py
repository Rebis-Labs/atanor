"""CLI entry point for the METIS evaluation suite."""

import argparse
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="METIS — ATANOR Evaluation Suite",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m eval.run_eval --dataset eval/data/gold_dataset.jsonl
  python -m eval.run_eval --dataset eval/data/gold_dataset.jsonl --domain labor_law --max 10
        """,
    )
    parser.add_argument(
        "--dataset",
        required=True,
        help="Path to the JSONL gold evaluation dataset.",
    )
    parser.add_argument(
        "--domain",
        default="labor_law",
        help="Domain ID to evaluate against (default: labor_law).",
    )
    parser.add_argument(
        "--tenant",
        default="default",
        help="ChromaDB tenant ID (default: default).",
    )
    parser.add_argument(
        "--max",
        type=int,
        default=None,
        help="Maximum number of items to evaluate (for quick smoke tests).",
    )
    parser.add_argument(
        "--output-dir",
        default="eval/reports",
        help="Directory to write evaluation reports (default: eval/reports).",
    )
    args = parser.parse_args()

    if not Path(args.dataset).exists():
        print(f"❌ Dataset not found: {args.dataset}", file=sys.stderr)
        sys.exit(1)

    from eval.metis import run_evaluation
    from eval.report import generate_report

    print(f"🔬 METIS Evaluation starting…")
    print(f"   Dataset:  {args.dataset}")
    print(f"   Domain:   {args.domain}")
    print(f"   Max items: {args.max or 'all'}")
    print()

    results = run_evaluation(
        dataset_path=args.dataset,
        domain_id=args.domain,
        tenant_id=args.tenant,
        max_items=args.max,
    )

    md_path, json_path = generate_report(
        results=results,
        output_dir=args.output_dir,
        dataset_path=args.dataset,
    )

    # Print summary to console
    answerable = [r for r in results if not r.should_refuse]
    if answerable:
        avg_faith = sum(r.faithfulness for r in answerable) / len(answerable)
        avg_ans_rel = sum(r.answer_relevancy for r in answerable) / len(answerable)
        avg_ctx_rel = sum(r.context_relevancy for r in answerable) / len(answerable)
    else:
        avg_faith = avg_ans_rel = avg_ctx_rel = 0.0

    refusal_acc = sum(float(r.refusal_correct) for r in results) / len(results) if results else 0
    avg_latency = sum(r.latency_ms for r in results) / len(results) if results else 0
    total_cost = sum(r.cost_usd for r in results)
    pass_rate = sum(float(r.overall_pass) for r in results) / len(results) if results else 0

    print("=" * 55)
    print("  METIS Evaluation Results")
    print("=" * 55)
    print(f"  Total questions:    {len(results)}")
    print(f"  Overall pass rate:  {pass_rate:.1%}")
    print()
    print(f"  Faithfulness:       {avg_faith:.1%}   (threshold: 90%)")
    print(f"  Answer Relevancy:   {avg_ans_rel:.1%}   (threshold: 85%)")
    print(f"  Context Relevancy:  {avg_ctx_rel:.1%}   (threshold: 80%)")
    print(f"  Refusal Accuracy:   {refusal_acc:.1%}   (threshold: 90%)")
    print()
    print(f"  Avg latency:        {avg_latency:.0f} ms")
    print(f"  Total API cost:     ${total_cost:.4f}")
    print("=" * 55)
    print(f"\n📄 Reports written:")
    print(f"   Markdown: {md_path}")
    print(f"   JSON:     {json_path}")


if __name__ == "__main__":
    main()
