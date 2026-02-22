"""Generate evaluation reports in Markdown and JSON formats."""

import json
from datetime import datetime
from pathlib import Path
from typing import Optional

from eval.metrics import EvalResult
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _agg(values: list[float]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0


def generate_report(
    results: list[EvalResult],
    output_dir: str = "eval/reports",
    dataset_path: str = "",
) -> tuple[str, str]:
    """
    Write a Markdown and JSON evaluation report.

    Args:
        results: List of EvalResult from run_evaluation().
        output_dir: Directory to write reports.
        dataset_path: Path of the evaluated dataset (for the report header).

    Returns:
        Tuple of (markdown_path, json_path).
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    timestamp = datetime.utcnow().strftime("%Y-%m-%d_%H-%M")
    md_path = str(Path(output_dir) / f"eval_report_{timestamp}.md")
    json_path = str(Path(output_dir) / f"eval_report_{timestamp}.json")

    # ---- Aggregate metrics ----
    answerable = [r for r in results if not r.should_refuse]
    refusable = [r for r in results if r.should_refuse]

    avg_ctx_rel = _agg([r.context_relevancy for r in answerable])
    avg_faith = _agg([r.faithfulness for r in answerable])
    avg_ans_rel = _agg([r.answer_relevancy for r in answerable])
    avg_cit_acc = _agg([r.citation_accuracy for r in answerable])
    refusal_acc = _agg([float(r.refusal_correct) for r in results])
    avg_latency = _agg([r.latency_ms for r in results])
    total_cost = round(sum(r.cost_usd for r in results), 6)
    overall_pass_rate = _agg([float(r.overall_pass) for r in results])

    thresholds = {
        "context_relevancy": 0.80,
        "faithfulness": 0.90,
        "answer_relevancy": 0.85,
        "citation_accuracy": 0.90,
        "refusal_accuracy": 0.90,
    }

    def _status(val: float, key: str) -> str:
        return "✅" if val >= thresholds.get(key, 0.0) else "❌"

    # ---- Markdown report ----
    md_lines = [
        f"# METIS Evaluation Report",
        f"",
        f"**Date:** {datetime.utcnow().strftime('%Y-%m-%d %H:%M')} UTC  ",
        f"**Dataset:** `{dataset_path}`  ",
        f"**Total questions:** {len(results)} ({len(answerable)} answerable, {len(refusable)} refusable)  ",
        f"",
        f"## Summary",
        f"",
        f"| Metric | Score | Threshold | Status |",
        f"|--------|-------|-----------|--------|",
        f"| Context Relevancy | {avg_ctx_rel:.2%} | >80% | {_status(avg_ctx_rel, 'context_relevancy')} |",
        f"| **Faithfulness** | **{avg_faith:.2%}** | >90% | {_status(avg_faith, 'faithfulness')} |",
        f"| Answer Relevancy | {avg_ans_rel:.2%} | >85% | {_status(avg_ans_rel, 'answer_relevancy')} |",
        f"| Citation Accuracy | {avg_cit_acc:.2%} | >90% | {_status(avg_cit_acc, 'citation_accuracy')} |",
        f"| Refusal Accuracy | {refusal_acc:.2%} | >90% | {_status(refusal_acc, 'refusal_accuracy')} |",
        f"",
        f"## Operational Metrics",
        f"",
        f"| Metric | Value |",
        f"|--------|-------|",
        f"| Avg Latency | {avg_latency:.0f} ms |",
        f"| Total API Cost | ${total_cost:.4f} |",
        f"| Overall Pass Rate | {overall_pass_rate:.2%} |",
        f"",
        f"## Per-Question Results",
        f"",
        f"| ID | Question | Faith | AnsRel | CtxRel | CitAcc | Refused | Pass |",
        f"|----|----------|-------|--------|--------|--------|---------|------|",
    ]

    for r in results:
        truncated_q = r.question[:50].replace("|", "\\|")
        if len(r.question) > 50:
            truncated_q += "…"
        md_lines.append(
            f"| {r.question_id} | {truncated_q} "
            f"| {r.faithfulness:.2f} "
            f"| {r.answer_relevancy:.2f} "
            f"| {r.context_relevancy:.2f} "
            f"| {r.citation_accuracy:.2f} "
            f"| {'⛔' if r.refused else '—'} "
            f"| {'✅' if r.overall_pass else '❌'} |"
        )

    # Failure analysis
    failures = [r for r in results if not r.overall_pass]
    if failures:
        md_lines += [
            f"",
            f"## Failure Analysis ({len(failures)} failures)",
            f"",
        ]
        for r in failures:
            md_lines.append(f"### ❌ {r.question_id}: {r.question[:60]}")
            md_lines.append(f"- Faithfulness: {r.faithfulness:.2f}")
            md_lines.append(f"- Answer Relevancy: {r.answer_relevancy:.2f}")
            md_lines.append(f"- Answer: {r.answer[:200]}…")
            if r.errors:
                md_lines.append(f"- Errors: {'; '.join(r.errors)}")
            md_lines.append("")

    md_content = "\n".join(md_lines)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_content)

    # ---- JSON report ----
    json_data = {
        "timestamp": datetime.utcnow().isoformat(),
        "dataset": dataset_path,
        "total_questions": len(results),
        "summary": {
            "context_relevancy": avg_ctx_rel,
            "faithfulness": avg_faith,
            "answer_relevancy": avg_ans_rel,
            "citation_accuracy": avg_cit_acc,
            "refusal_accuracy": refusal_acc,
            "avg_latency_ms": avg_latency,
            "total_cost_usd": total_cost,
            "overall_pass_rate": overall_pass_rate,
        },
        "results": [
            {
                "question_id": r.question_id,
                "question": r.question,
                "answer": r.answer[:500],
                "refused": r.refused,
                "should_refuse": r.should_refuse,
                "context_relevancy": r.context_relevancy,
                "faithfulness": r.faithfulness,
                "answer_relevancy": r.answer_relevancy,
                "citation_accuracy": r.citation_accuracy,
                "refusal_correct": r.refusal_correct,
                "refusal_type": r.refusal_type,
                "latency_ms": r.latency_ms,
                "tokens_used": r.tokens_used,
                "cost_usd": r.cost_usd,
                "overall_pass": r.overall_pass,
                "errors": r.errors,
            }
            for r in results
        ],
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(json_data, f, indent=2, ensure_ascii=False)

    logger.info("report_written", md=md_path, json=json_path)
    return md_path, json_path
