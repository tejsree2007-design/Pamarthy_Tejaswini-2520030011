import csv
import itertools
import random
import time
from datetime import datetime
from pathlib import Path

from . import config
from .metrics import text_metrics, seconds_from_ns, tokens_per_second
from .ollama_client import check_connection, generate

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
RAW_FILE = RESULTS / "generation_results.csv"
RATINGS_FILE = RESULTS / "quality_ratings.csv"
FIELDS = [
    "run_id", "timestamp", "model", "temperature", "top_p", "max_output_tokens",
    "prompt_id", "repeat", "prompt", "output", "input_tokens", "output_tokens",
    "latency_seconds", "load_seconds", "prompt_eval_seconds", "generation_seconds",
    "tokens_per_second", "word_count", "lexical_diversity", "repeated_line_ratio",
    "empty_output", "error",
]


def _write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run_experiment():
    RESULTS.mkdir(exist_ok=True)
    model = check_connection()
    print(f"Connected to Ollama. Model: {model}")
    print("Keep the same model and computer conditions for the complete experiment.")

    cases = list(itertools.product(config.TEMPERATURES, config.TOP_P_VALUES,
                                   enumerate(config.PROMPTS, start=1),
                                   range(1, config.REPEATS + 1)))
    random.Random(12).shuffle(cases)  # fixed, reproducible order to reduce order effects
    print(f"\nStarting {len(cases)} generations (9 settings x 3 prompts x 2 repeats).")
    rows = []
    for index, (temperature, top_p, prompt_pair, repeat) in enumerate(cases, start=1):
        prompt_id, prompt = prompt_pair
        run_id = f"R{index:03d}"
        print(f"[{index}/{len(cases)}] {run_id}: temperature={temperature}, top_p={top_p}, prompt={prompt_id}, repeat={repeat}")
        started = time.perf_counter()
        try:
            result = generate(model, prompt, temperature, top_p)
            elapsed = time.perf_counter() - started
            metrics = text_metrics(result["output"])
            row = {
                "run_id": run_id, "timestamp": datetime.now().isoformat(timespec="seconds"),
                "model": model, "temperature": temperature, "top_p": top_p,
                "max_output_tokens": config.MAX_OUTPUT_TOKENS, "prompt_id": prompt_id,
                "repeat": repeat, "prompt": prompt, "output": result["output"],
                "input_tokens": result["input_tokens"], "output_tokens": result["output_tokens"],
                "latency_seconds": round(elapsed, 4),
                "load_seconds": seconds_from_ns(result["load_duration_ns"]),
                "prompt_eval_seconds": seconds_from_ns(result["prompt_eval_duration_ns"]),
                "generation_seconds": seconds_from_ns(result["eval_duration_ns"]),
                "tokens_per_second": tokens_per_second(result["output_tokens"], result["eval_duration_ns"]),
                **metrics, "error": "",
            }
            print(f"    output tokens={row['output_tokens']}; latency={row['latency_seconds']}s")
        except Exception as exc:
            row = {
                "run_id": run_id, "timestamp": datetime.now().isoformat(timespec="seconds"),
                "model": model, "temperature": temperature, "top_p": top_p,
                "max_output_tokens": config.MAX_OUTPUT_TOKENS, "prompt_id": prompt_id,
                "repeat": repeat, "prompt": prompt, "output": "", "input_tokens": "",
                "output_tokens": "", "latency_seconds": round(time.perf_counter() - started, 4),
                "load_seconds": "", "prompt_eval_seconds": "", "generation_seconds": "",
                "tokens_per_second": "", "word_count": 0, "lexical_diversity": 0,
                "repeated_line_ratio": 0, "empty_output": True, "error": str(exc),
            }
            print(f"    ERROR: {exc}")
        rows.append(row)
        # Save after every run so progress is not lost if the process is interrupted.
        _write_csv(RAW_FILE, rows, FIELDS)

    successful = sum(1 for row in rows if not row["error"] and not row["empty_output"])
    print(f"\nFinished: {successful}/{len(rows)} successful generations.")
    print(f"Raw evidence: {RAW_FILE}")
    _write_ratings_template(rows)
    _write_summary(rows)
    print(f"Human-rating sheet: {RATINGS_FILE}")
    print("Next: review outputs, fill quality_score (1-5), then run `py make_adr.py`.")


def _write_ratings_template(rows):
    fields = ["run_id", "temperature", "top_p", "prompt_id", "quality_score_1_to_5", "notes"]
    ratings = [{k: row[k] for k in fields[:4]} | {"quality_score_1_to_5": "", "notes": ""}
               for row in rows if not row["error"] and not row["empty_output"]]
    _write_csv(RATINGS_FILE, ratings, fields)


def _write_summary(rows):
    from statistics import mean
    groups = {}
    for row in rows:
        key = (row["temperature"], row["top_p"])
        groups.setdefault(key, []).append(row)
    summary = []
    for (temperature, top_p), group in sorted(groups.items()):
        good = [r for r in group if not r["error"] and not r["empty_output"]]
        def avg(field):
            values = [float(r[field]) for r in good if r[field] not in ("", None)]
            return round(mean(values), 4) if values else ""
        summary.append({
            "temperature": temperature, "top_p": top_p, "attempted_runs": len(group),
            "successful_runs": len(good), "failed_or_empty": len(group) - len(good),
            "avg_latency_seconds": avg("latency_seconds"),
            "avg_output_tokens": avg("output_tokens"),
            "avg_tokens_per_second": avg("tokens_per_second"),
            "avg_word_count": avg("word_count"),
            "avg_lexical_diversity": avg("lexical_diversity"),
            "avg_repeated_line_ratio": avg("repeated_line_ratio"),
        })
    fields = list(summary[0].keys()) if summary else []
    _write_csv(RESULTS / "generation_summary.csv", summary, fields)
