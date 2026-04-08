#!/usr/bin/env python3
"""Analyze binoculars values across JSONL outputs.

Usage:
    python binoculars_analysis.py

Notes:
    - Checks ID coverage for ids in [0, max_id].
    - Computes stats for available binoculars_value entries within that ID range.
    - For GPT-5o, uses an inner-join with original on id (within range).
    - Saves bar charts ("histograms") for min/max/mean/median/stddev/p5/p25/p75/p95.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean, median, pstdev
from typing import Dict, Iterable, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def iter_jsonl(path: Path) -> Iterable[Dict]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                # Skip malformed lines but keep going
                continue


def percentile(sorted_vals: List[float], p: float) -> Optional[float]:
    if not sorted_vals:
        return None
    if p <= 0:
        return sorted_vals[0]
    if p >= 100:
        return sorted_vals[-1]
    k = (len(sorted_vals) - 1) * (p / 100)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    d0 = sorted_vals[f] * (c - k)
    d1 = sorted_vals[c] * (k - f)
    return d0 + d1


def analyze_file(path: Path, max_id: int) -> Dict:
    expected_ids = set(range(0, max_id + 1))
    values_by_id: Dict[int, float] = {}

    for row in iter_jsonl(path):
        if "id" not in row:
            continue
        try:
            rid = int(row["id"])
        except (TypeError, ValueError):
            continue
        if rid < 0 or rid > max_id:
            continue
        val = row.get("binoculars_value")
        if isinstance(val, (int, float)):
            values_by_id[rid] = float(val)

    seen_ids = set(values_by_id.keys())
    missing_ids = sorted(expected_ids - seen_ids)
    values_sorted = sorted(values_by_id.values())

    stats = {
        "count_values": len(values_sorted),
        "min": min(values_sorted) if values_sorted else None,
        "max": max(values_sorted) if values_sorted else None,
        "mean": mean(values_sorted) if values_sorted else None,
        "median": median(values_sorted) if values_sorted else None,
        "stddev": pstdev(values_sorted) if len(values_sorted) > 1 else 0.0 if values_sorted else None,
        "p5": percentile(values_sorted, 5),
        "p25": percentile(values_sorted, 25),
        "p75": percentile(values_sorted, 75),
        "p95": percentile(values_sorted, 95),
    }

    return {
        "file": path.name,
        "missing_ids": missing_ids,
        "missing_count": len(missing_ids),
        "stats": stats,
    }


def collect_values_by_id(path: Path, max_id: int) -> Dict[int, float]:
    values: Dict[int, float] = {}
    for row in iter_jsonl(path):
        if "id" not in row:
            continue
        try:
            rid = int(row["id"])
        except (TypeError, ValueError):
            continue
        if rid < 0 or rid > max_id:
            continue
        val = row.get("binoculars_value")
        if isinstance(val, (int, float)):
            values[rid] = float(val)
    return values


def compute_stats(values: List[float]) -> Dict[str, Optional[float]]:
    values_sorted = sorted(values)
    return {
        "count_values": len(values_sorted),
        "min": min(values_sorted) if values_sorted else None,
        "max": max(values_sorted) if values_sorted else None,
        "mean": mean(values_sorted) if values_sorted else None,
        "median": median(values_sorted) if values_sorted else None,
        "stddev": pstdev(values_sorted) if len(values_sorted) > 1 else 0.0 if values_sorted else None,
        "p5": percentile(values_sorted, 5),
        "p25": percentile(values_sorted, 25),
        "p75": percentile(values_sorted, 75),
        "p95": percentile(values_sorted, 95),
    }


def print_report(result: Dict) -> None:
    print(f"\n=== {result['file']} ===")
    if result["missing_count"] == 0:
        print("All ids present in range.")
    else:
        print(f"Missing ids ({result['missing_count']}):")
        print(", ".join(str(i) for i in result["missing_ids"]))
    stats = result["stats"]
    print("Stats (binoculars_value):")
    for k in ["count_values", "min", "max", "mean", "median", "stddev", "p5", "p25", "p75", "p95"]:
        print(f"  {k}: {stats[k]}")


def plot_metric_bars(stats_by_model: Dict[str, Dict[str, Optional[float]]], metric: str, out_dir: Path) -> None:
    labels = list(stats_by_model.keys())
    values = [stats_by_model[name].get(metric) for name in labels]
    # Replace None with NaN for plotting
    values = [float("nan") if v is None else v for v in values]

    valid = [v for v in values if not math.isnan(v)]
    y_min = min(valid) if valid else None
    y_max = max(valid) if valid else None

    plt.figure(figsize=(max(6, len(labels) * 0.8), 4))
    bars = plt.bar(labels, values)
    plt.title(f"{metric} by model")
    plt.xlabel("Model")
    plt.ylabel(metric)
    if y_min is not None and y_max is not None:
        if y_max == y_min:
            pad = 0.01 if y_max == 0 else abs(y_max) * 0.05
        else:
            pad = (y_max - y_min) * 0.15
        plt.ylim(y_min - pad, y_max + pad)
    # Add value and count on top of each bar
    for bar, label in zip(bars, labels):
        val = stats_by_model[label].get(metric)
        cnt = stats_by_model[label].get("count_values")
        if val is None:
            continue
        height = bar.get_height()
        txt = f"{val:.4f}\n(n={cnt})" if cnt is not None else f"{val:.4f}"
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            height,
            txt,
            ha="center",
            va="bottom",
            fontsize=8,
        )
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    out_path = out_dir / f"{metric}.png"
    plt.savefig(out_path, dpi=200)
    plt.close()


def model_label(file_name: str) -> str:
    name = file_name.replace(".jsonl", "")
    mapping = {
        "gpt-5o_with_score": "gpt-5o",
        "original_with_score": "original",
        "deepseek-chat-v3_with_score": "deepseek-chat-v3",
        "gemini_with_score": "gemini",
        "llama-3.3-70b_with_score": "llama-3.3-70b",
        "mistral-v1-chat_with_score": "mistral-v1-chat",
    }
    return mapping.get(name, name)


DEFAULT_FOLDER = "datasets/generated_tweets/binoculars_outputs/outputs"
DEFAULT_MAX_ID = 3500
DEFAULT_PATTERN = "*.jsonl"
DEFAULT_PLOTS_DIR = "analysis_plots"


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze binoculars values across JSONL files.")
    parser.add_argument("--folder", default=DEFAULT_FOLDER, help="Folder containing JSONL outputs.")
    parser.add_argument("--max-id", type=int, default=DEFAULT_MAX_ID, help="Maximum id (inclusive) to check.")
    parser.add_argument("--pattern", default=DEFAULT_PATTERN, help="Glob pattern to match files.")
    parser.add_argument("--plots-dir", default=DEFAULT_PLOTS_DIR, help="Output folder for histograms (bar charts).")
    args = parser.parse_args()

    folder = Path(args.folder)
    if not folder.exists() or not folder.is_dir():
        raise SystemExit(f"Folder not found: {folder}")

    files = sorted(folder.glob(args.pattern))
    if not files:
        raise SystemExit(f"No files matching pattern {args.pattern} in {folder}")

    results: List[Dict] = []
    for path in files:
        result = analyze_file(path, args.max_id)
        results.append(result)

    # Build two plot sets:
    # 1) GPT-5o + original with inner-join IDs
    # 2) Other models + original using full-range stats
    gpt_key = "gpt-5o_with_score.jsonl"
    orig_key = "original_with_score.jsonl"
    gpt_path = folder / gpt_key
    orig_path = folder / orig_key

    joined_results: List[Dict] = []
    if gpt_path.exists() and orig_path.exists():
        gpt_vals = collect_values_by_id(gpt_path, args.max_id)
        orig_vals = collect_values_by_id(orig_path, args.max_id)
        joined_ids = sorted(set(gpt_vals) & set(orig_vals))
        gpt_joined = [gpt_vals[i] for i in joined_ids]
        orig_joined = [orig_vals[i] for i in joined_ids]

        joined_results = [
            {
                "file": gpt_key,
                "missing_ids": sorted(set(range(0, args.max_id + 1)) - set(joined_ids)),
                "missing_count": len(set(range(0, args.max_id + 1)) - set(joined_ids)),
                "stats": compute_stats(gpt_joined),
                "note": f"GPT-5o stats computed on inner-join with {orig_key} (ids matched).",
            },
            {
                "file": orig_key,
                "missing_ids": sorted(set(range(0, args.max_id + 1)) - set(joined_ids)),
                "missing_count": len(set(range(0, args.max_id + 1)) - set(joined_ids)),
                "stats": compute_stats(orig_joined),
                "note": f"Original stats computed on inner-join with {gpt_key} (ids matched).",
            },
        ]

    # Print reports (full-range stats)
    for result in sorted(results, key=lambda r: r["file"]):
        print_report(result)

    # Print joined reports for GPT-5o/original
    for result in joined_results:
        print_report(result)
        if result.get("note"):
            print(f"Note: {result['note']}")

    # Plot bar charts for metrics across models (full-range)
    out_dir_all = Path(args.plots_dir) / "all_models"
    out_dir_all.mkdir(parents=True, exist_ok=True)
    stats_by_model_all = {
        model_label(r["file"]): r["stats"]
        for r in results
        if model_label(r["file"]) != "gpt-5o"
    }
    for metric in ["count_values", "min", "max", "mean", "median", "stddev", "p5", "p25", "p75", "p95"]:
        plot_metric_bars(stats_by_model_all, metric, out_dir_all)

    # Plot bar charts for GPT-5o vs original (joined IDs)
    if joined_results:
        out_dir_joined = Path(args.plots_dir) / "gpt5o_vs_original_joined"
        out_dir_joined.mkdir(parents=True, exist_ok=True)
        stats_by_model_joined = {model_label(r["file"]): r["stats"] for r in joined_results}
        for metric in ["count_values", "min", "max", "mean", "median", "stddev", "p5", "p25", "p75", "p95"]:
            plot_metric_bars(stats_by_model_joined, metric, out_dir_joined)


if __name__ == "__main__":
    main()
