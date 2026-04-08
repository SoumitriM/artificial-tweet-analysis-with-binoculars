#!/usr/bin/env python3
"""Compare GPT-5o binoculars values with original using inner-join on id.

Usage:
    python gpt5o_binoculars_analysis.py
    python gpt5o_binoculars_analysis.py --max-id 3500
    python gpt5o_binoculars_analysis.py \
        --gpt-file datasets/generated_tweets/binoculars_outputs/outputs/gpt_5o_latest_train_generated_no_emoji_processed_gpt_5o_generated_with_binoculars.jsonl \
        --orig-file datasets/generated_tweets/binoculars_outputs/outputs/original_with_binoculars.jsonl \
        --max-id 3500
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean, median, pstdev
from typing import Dict, Iterable, List, Optional, Tuple


def iter_jsonl(path: Path) -> Iterable[Dict]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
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


def stats(values: List[float]) -> Dict[str, Optional[float]]:
    values_sorted = sorted(values)
    return {
        "count": len(values_sorted),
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare GPT-5o vs original binoculars values (inner join on id).")
    parser.add_argument(
        "--gpt-file",
        default="datasets/generated_tweets/binoculars_outputs/outputs/gpt_5o_latest_train_generated_no_emoji_processed_gpt_5o_generated_with_binoculars.jsonl",
        help="GPT-5o binoculars JSONL file.",
    )
    parser.add_argument(
        "--orig-file",
        default="datasets/generated_tweets/binoculars_outputs/outputs/original_with_binoculars.jsonl",
        help="Original binoculars JSONL file.",
    )
    parser.add_argument("--max-id", type=int, default=3500, help="Maximum id (inclusive) to consider.")
    args = parser.parse_args()

    gpt_path = Path(args.gpt_file)
    orig_path = Path(args.orig_file)

    gpt_vals = collect_values_by_id(gpt_path, args.max_id)
    orig_vals = collect_values_by_id(orig_path, args.max_id)

    joined_ids = sorted(set(gpt_vals) & set(orig_vals))
    gpt_joined = [gpt_vals[i] for i in joined_ids]
    orig_joined = [orig_vals[i] for i in joined_ids]
    diffs = [g - o for g, o in zip(gpt_joined, orig_joined)]

    print(f"Joined IDs: {len(joined_ids)}")
    print(f"GPT-only IDs (within range): {len(set(gpt_vals) - set(orig_vals))}")
    print(f"Original-only IDs (within range): {len(set(orig_vals) - set(gpt_vals))}")

    print("\nGPT-5o stats (joined IDs):")
    for k, v in stats(gpt_joined).items():
        print(f"  {k}: {v}")

    print("\nOriginal stats (joined IDs):")
    for k, v in stats(orig_joined).items():
        print(f"  {k}: {v}")

    print("\nDiff stats (GPT - Original, joined IDs):")
    for k, v in stats(diffs).items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
