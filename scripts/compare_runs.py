#!/usr/bin/env python3
"""Compare Before (baseline) vs After (SFT/GRPO) evaluation summaries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare two eval_model.py summary.json files.")
    parser.add_argument("--before", required=True, help="Path to baseline summary.json")
    parser.add_argument("--after", required=True, help="Path to trained summary.json")
    args = parser.parse_args()

    b = json.loads(Path(args.before).read_text(encoding="utf-8"))
    a = json.loads(Path(args.after).read_text(encoding="utf-8"))

    print(f"## Before vs. After Comparison\n")
    print(f"- **Before**: `{b['run_name']}` ({b['model']})")
    print(f"- **After**:  `{a['run_name']}` ({a['model']})\n")
    print("| Metric | Before | After | Delta |")
    print("| :--- | :---: | :---: | :---: |")
    for key, label in [
        ("export_success_rate", "Export Success Rate"),
        ("mean_reward", "Mean Reward"),
        ("mean_r_geo", "Mean Geometry Score"),
        ("mean_r_topo", "Mean Topology Score"),
        ("mean_turns", "Mean Turns"),
    ]:
        bv, av = b[key], a[key]
        delta = av - bv
        sign = "+" if delta >= 0 else ""
        print(f"| {label} | {bv:.4f} | {av:.4f} | {sign}{delta:.4f} |")

    b_map = {e["asset_id"]: e for e in b["episodes"]}
    a_map = {e["asset_id"]: e for e in a["episodes"]}
    common = [aid for aid in b_map if aid in a_map]
    if common:
        print("\n### Per-Asset Breakdown\n")
        print("| Asset | Before Reward | After Reward | Delta | After GLB |")
        print("| :--- | :---: | :---: | :---: | :--- |")
        for aid in common:
            br = b_map[aid]["reward"]
            ar = a_map[aid]["reward"]
            sign = "+" if (ar - br) >= 0 else ""
            print(f"| `{aid}` | {br:.4f} | {ar:.4f} | {sign}{ar - br:.4f} | `{a_map[aid]['final_model']}` |")


if __name__ == "__main__":
    main()
