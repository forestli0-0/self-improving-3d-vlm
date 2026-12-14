"""Re-score an existing experiment directory with the strict v2 Evaluator (zero GPU cost)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluator.reward.scorer import score_episode


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-dir", required=True)
    parser.add_argument("--out-summary", default=None)
    args = parser.parse_args()

    manifest = json.loads((ROOT / "dataset/manifest.json").read_text(encoding="utf-8"))
    gt_map = {a["asset_id"]: ROOT / a["glb_path"] for a in manifest["assets"]}

    exp_dir = Path(args.exp_dir)
    old_summary = json.loads((exp_dir / "summary.json").read_text(encoding="utf-8"))
    results = []
    for line in (exp_dir / "episodes.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        ep = json.loads(line)
        aid = ep["asset_id"]
        score = score_episode(
            pred_glb=ep.get("final_model"),
            gt_glb=gt_map[aid],
            invalid_tool_calls=ep.get("invalid_calls", 0),
            total_turns=ep.get("turns", 12),
            max_turns=12,
        )
        ep["reward"] = score["reward"]
        ep["r_geo"] = score["r_geo"]
        ep["r_topo"] = score["r_topo"]
        ep["r_eff"] = score["r_eff"]
        ep["export_ok"] = score["export_ok"]
        results.append(ep)
        print(f"  {aid:22s}: export={score['export_ok']} reward={score['reward']:.4f} r_geo={score['r_geo']:.4f}")

    n = max(len(results), 1)
    new_summary = {
        **old_summary,
        "evaluator_version": "v2_anti_reward_hack",
        "export_success_rate": round(sum(1 for r in results if r["export_ok"]) / n, 4),
        "mean_reward": round(sum(r["reward"] for r in results) / n, 4),
        "mean_r_geo": round(sum(r["r_geo"] for r in results) / n, 4),
        "mean_r_topo": round(sum(r["r_topo"] for r in results) / n, 4),
        "mean_turns": round(sum(r.get("turns", 12) for r in results) / n, 2),
        "episodes": results,
    }
    out_path = Path(args.out_summary) if args.out_summary else (exp_dir / "summary_v2.json")
    out_path.write_text(json.dumps(new_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] Saved v2 summary -> {out_path} (mean_reward={new_summary['mean_reward']:.4f})")


if __name__ == "__main__":
    main()
