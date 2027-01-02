import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import requests


def main():
    parser = argparse.ArgumentParser(description="Evaluate the Week 18 RAG refusal path.")
    parser.add_argument("--dataset", default="evaluation_dataset.json")
    parser.add_argument("--url", default="http://127.0.0.1:8000/ask")
    parser.add_argument("--output", default="evaluation_report.md")
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        raise SystemExit(
            f"Dataset not found: {dataset_path}. Copy evaluation_dataset.example.json "
            "to evaluation_dataset.json and replace the placeholder questions."
        )

    data = json.loads(dataset_path.read_text(encoding="utf-8"))
    cases = data.get("cases", [])
    if not cases:
        raise SystemExit("The evaluation dataset has no cases.")

    results = []
    for case in cases:
        if "REPLACE_WITH_" in case.get("question", ""):
            raise SystemExit("Replace all placeholder questions before running evaluation.")
        response = requests.post(
            args.url,
            json={"question": case["question"]},
            timeout=240,
        )
        response.raise_for_status()
        actual = response.json()
        expected_refusal = bool(case["expected_refusal"])
        actual_refusal = bool(actual["refused"])
        results.append({
            "id": case.get("id", f"case-{len(results)+1}"),
            "expected_refusal": expected_refusal,
            "actual_refusal": actual_refusal,
            "correct": expected_refusal == actual_refusal,
            "retrieved_chunks": actual.get("retrieved_chunks", 0),
            "refusal_reason": actual.get("refusal_reason"),
        })

    tp = sum(r["expected_refusal"] and r["actual_refusal"] for r in results)
    tn = sum((not r["expected_refusal"]) and (not r["actual_refusal"]) for r in results)
    fp = sum((not r["expected_refusal"]) and r["actual_refusal"] for r in results)
    fn = sum(r["expected_refusal"] and (not r["actual_refusal"]) for r in results)
    total = len(results)
    accuracy = (tp + tn) / total
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    lines = [
        "# Week 18 — RAG Evaluation Report",
        "",
        "**Release:** v0.3.0",
        f"**Generated (UTC):** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## Summary",
        f"- Total test questions: {total}",
        f"- Correct refusal decisions: {tp + tn}/{total}",
        f"- Accuracy: {accuracy:.3f}",
        f"- Refusal precision: {precision:.3f}",
        f"- Refusal recall: {recall:.3f}",
        f"- Refusal F1-score: {f1:.3f}",
        "",
        "## Confusion matrix",
        "| | Predicted refusal | Predicted answer |",
        "|---|---:|---:|",
        f"| Expected refusal | {tp} (TP) | {fn} (FN) |",
        f"| Expected answer | {fp} (FP) | {tn} (TN) |",
        "",
        "## Case results",
        "| Case | Expected refusal | Actual refusal | Correct | Retrieved chunks | Reason |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for r in results:
        lines.append(
            f"| {r['id']} | {r['expected_refusal']} | {r['actual_refusal']} | "
            f"{r['correct']} | {r['retrieved_chunks']} | {r['refusal_reason'] or '—'} |"
        )
    lines += [
        "",
        "## Interpretation",
        "- A false positive means an answerable question was refused.",
        "- A false negative means an unsupported question was answered instead of refused.",
        "- Review false positives and false negatives before changing the retrieval threshold.",
        "- Results depend on the supplied evaluation questions, document collection, embedding model, "
        "Ollama model, and configured Chroma distance metric.",
        "",
        "## Release notes — v0.3.0",
        "- Added a deterministic refusal when no matching chunks are found.",
        "- Added a configurable retrieval-distance threshold (`MAX_DISTANCE`).",
        "- Added a model-level insufficient-context refusal check.",
        "- Removed citations from refused responses.",
        "- Added an evaluation script reporting refusal accuracy, precision, recall, and F1-score.",
        "",
    ]
    Path(args.output).write_text("\n".join(lines), encoding="utf-8")
    print(f"Evaluation complete: {args.output}")
    print(f"Accuracy={accuracy:.3f} | Precision={precision:.3f} | Recall={recall:.3f} | F1={f1:.3f}")


if __name__ == "__main__":
    main()
