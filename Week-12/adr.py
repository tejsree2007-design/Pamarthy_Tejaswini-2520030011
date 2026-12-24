import csv
from datetime import date
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
RAW = RESULTS / "generation_results.csv"
RATINGS = RESULTS / "quality_ratings.csv"
ADR = ROOT / "ADR-001.md"


def _read(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def generate_adr():
    if not RAW.exists():
        raise SystemExit("No experiment results found. Run `py main.py` first.")
    rows = _read(RAW)
    valid = [r for r in rows if not r.get("error") and r.get("empty_output", "").lower() == "false"]
    if not valid:
        raise SystemExit("There are no successful non-empty outputs. Check Ollama and rerun.")

    ratings = {}
    if RATINGS.exists():
        for r in _read(RATINGS):
            try:
                score = float(r.get("quality_score_1_to_5", ""))
                if 1 <= score <= 5:
                    ratings[r["run_id"]] = score
            except (ValueError, KeyError, TypeError):
                pass

    groups = {}
    for r in valid:
        key = (float(r["temperature"]), float(r["top_p"]))
        groups.setdefault(key, []).append(r)
    stats = []
    for (temp, top_p), group in sorted(groups.items()):
        scores = [ratings[r["run_id"]] for r in group if r["run_id"] in ratings]
        stats.append({
            "temperature": temp, "top_p": top_p, "runs": len(group),
            "avg_quality": mean(scores) if scores else None, "rated": len(scores),
            "avg_latency": mean(float(r["latency_seconds"]) for r in group),
            "avg_tokens": mean(float(r["output_tokens"]) for r in group if r["output_tokens"] not in ("", None)),
        })

    all_groups_rated = bool(stats) and all(s["rated"] == s["runs"] for s in stats)
    all_combinations_present = len(stats) == 9
    if all_groups_rated and all_combinations_present:
        selected = sorted(stats, key=lambda s: (-s["avg_quality"], s["avg_latency"]))[0]
        status = "Accepted — evidence-based selection completed"
        decision = (f"Select temperature `{selected['temperature']}` and top-p `{selected['top_p']}`. "
                    "This combination has the highest average human quality score; average latency "
                    "is used only to break a tie.")
        basis = "Complete human ratings are available for all successful runs in all nine configurations."
    else:
        selected = None
        status = "Proposed — pending complete human quality ratings"
        decision = ("No generation default is selected yet. Complete the quality ratings for every "
                    "successful run in `results/quality_ratings.csv`, then rerun `py make_adr.py`.")
        basis = (f"Human ratings currently cover {len(ratings)} successful runs; all nine parameter "
                 "combinations must be present and every successful output must be rated before acceptance.")

    model = rows[0].get("model", "Unknown")
    lines = [
        "# ADR-001 — Select generation defaults from measured evidence", "",
        f"- **Status:** {status}", f"- **Release target:** v0.2", f"- **Decision date:** {date.today().isoformat()}",
        f"- **Provider:** Ollama", f"- **Model used:** `{model}`", "",
        "## Context", "The application needs documented generation defaults. Candidate settings are compared "
        "using the same local model and fixed course-related prompts. The decision must be based on measured "
        "output quality and performance, not an assumed best setting.", "",
        "## Experiment design", "- Temperature: 0.2, 0.7, 1.0", "- Top-p: 0.8, 0.9, 1.0",
        "- Prompts: 3", "- Repetitions per prompt and setting: 2", "- Maximum output tokens: 180",
        "- Planned total: 54 generations (9 combinations × 3 prompts × 2 repetitions)", "",
        "## Measured evidence", "| Temperature | Top-p | Successful runs | Rated runs | Avg quality (1–5) | Avg latency (s) | Avg output tokens |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in stats:
        q = f"{s['avg_quality']:.2f}" if s["avg_quality"] is not None else "Pending"
        lines.append(f"| {s['temperature']} | {s['top_p']} | {s['runs']} | {s['rated']} | {q} | {s['avg_latency']:.3f} | {s['avg_tokens']:.1f} |")
    lines += ["", "## Decision", decision, "", "## Selection rule",
              "1. All nine temperature/top-p combinations must have successful experimental evidence.",
              "2. Each successful response must receive a human quality score from 1 (very poor) to 5 (excellent).",
              "3. Select the combination with the highest mean quality score. Use lower mean latency only to break a tie.",
              "4. If ratings are incomplete, keep this ADR proposed; do not invent a default.", "",
              "## Evidence and limitations", f"- {basis}",
              "- Raw outputs and per-run measurements: `results/generation_results.csv`.",
              "- Aggregated metrics: `results/generation_summary.csv`.",
              "- Human review sheet: `results/quality_ratings.csv`.",
              "- Ollama timings and token counts are reported by the local Ollama API; latency depends on hardware and system load.",
              "- Lexical diversity and repeated-line ratio are descriptive indicators, not measures of factual correctness.",
              "- Human ratings are subjective; review the full responses before scoring.", "",
              "## Consequences", "After the ADR is accepted, record the selected temperature and top-p as the application's v0.2 defaults. "
              "Re-run this experiment if the model, prompt set, hardware, or generation workload changes.", ""]
    ADR.write_text("\n".join(lines), encoding="utf-8")
    return ADR
