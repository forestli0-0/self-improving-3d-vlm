"""Print 3-stage progression table: Base -> Cold-Start SFT -> Self-Improved RFT."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--sft", required=True)
    parser.add_argument("--rft", required=True)
    args = parser.parse_args()

    s_base = json.loads(Path(args.base).read_text(encoding="utf-8"))
    s_sft = json.loads(Path(args.sft).read_text(encoding="utf-8"))
    s_rft = json.loads(Path(args.rft).read_text(encoding="utf-8"))

    print("## 3-Stage Self-Improving Progression (Strict v2 Evaluator, Unseen Test Split)\n")
    print("| Metric | Base 8B | Cold-Start SFT-v5 | Self-Improved RFT-v1 | SFT→RFT Delta | Total Delta |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: |")
    metrics = [
        ("Export Success Rate", "export_success_rate"),
        ("Mean Reward (v2)", "mean_reward"),
        ("Mean Geometry Score", "mean_r_geo"),
        ("Mean Topology Score", "mean_r_topo"),
        ("Mean Turns", "mean_turns"),
    ]
    for label, key in metrics:
        vb, vs, vr = s_base[key], s_sft[key], s_rft[key]
        print(f"| {label} | {vb:.4f} | {vs:.4f} | {vr:.4f} | {vr - vs:+.4f} | {vr - vb:+.4f} |")

    ep_b = {e["asset_id"]: e["reward"] for e in s_base["episodes"]}
    ep_s = {e["asset_id"]: e["reward"] for e in s_sft["episodes"]}
    ep_r = {e["asset_id"]: e["reward"] for e in s_rft["episodes"]}
    print("\n### Per-Asset Unseen Test Rewards\n")
    print("| Asset | Base 8B | SFT-v5 | RFT-v1 | SFT→RFT Delta |")
    print("| :--- | :---: | :---: | :---: | :---: |")
    for aid in sorted(ep_r.keys()):
        vb, vs, vr = ep_b.get(aid, 0.0), ep_s.get(aid, 0.0), ep_r.get(aid, 0.0)
        print(f"| `{aid}` | {vb:.4f} | {vs:.4f} | {vr:.4f} | {vr - vs:+.4f} |")


if __name__ == "__main__":
    main()
