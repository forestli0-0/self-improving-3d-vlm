#!/usr/bin/env python3
"""Unified Before/After evaluation runner for Self-Improving 3D Modeling VLM.

Runs the exact same MinimalVLMAgentHarness on a fixed set of reference images
from dataset/manifest.json, scores every generated 3D GLB with the gated
Evaluator, and writes experiments/<run_name>/summary.json.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.harness import MinimalVLMAgentHarness


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a VLM checkpoint on 3D modeling tasks.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--run-name", required=True, help="e.g. baseline_qwen3_vl_8b or trained_grpo_v1")
    parser.add_argument("--split", default="test", choices=["test", "train", "all"])
    parser.add_argument("--asset-ids", default="", help="Optional comma-separated subset of asset_ids")
    parser.add_argument("--view", default="view_045.png", help="Reference view filename inside dataset/images/<id>/")
    parser.add_argument("--max-turns", type=int, default=10)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--no-native-tools", action="store_true")
    parser.add_argument("--mock", action="store_true", help="Run deterministic mock policy (CPU smoke test)")
    args = parser.parse_args()

    manifest = json.loads((ROOT / "dataset" / "manifest.json").read_text(encoding="utf-8"))
    assets = manifest["assets"]
    if args.asset_ids:
        wanted = {x.strip() for x in args.asset_ids.split(",") if x.strip()}
        assets = [a for a in assets if a["asset_id"] in wanted]
    elif args.split != "all":
        assets = [a for a in assets if a["split"] == args.split]

    run_dir = ROOT / "experiments" / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    harness = MinimalVLMAgentHarness(
        base_url=args.base_url,
        model=args.model,
        api_key=args.api_key,
        max_turns=args.max_turns,
        temperature=args.temperature,
        use_native_tools=not args.no_native_tools,
        mock=args.mock,
    )

    results = []
    for item in assets:
        aid = item["asset_id"]
        gt_glb = ROOT / item["glb_path"]
        ref_img = ROOT / "dataset" / "images" / aid / args.view
        if not ref_img.exists():
            print(f"[SKIP] Missing reference view {ref_img}. Run scripts/render_dataset_views.py first.")
            continue

        print(f"[EVAL] {args.run_name} | asset={aid} | view={args.view} ...")
        res = harness.run_episode(
            asset_id=aid,
            input_image=ref_img,
            gt_glb=gt_glb,
            episodes_root=run_dir,
            model_version=args.run_name,
        )
        results.append(res)
        print(
            f"  -> export_ok={res['export_ok']} turns={res['turns']} "
            f"reward={res['reward']:.4f} r_geo={res['r_geo']:.4f} fscore={res['fscore']}"
        )

    if not results:
        raise SystemExit("No assets were evaluated. Make sure reference views are rendered.")

    summary = {
        "run_name": args.run_name,
        "model": args.model,
        "split": args.split,
        "view": args.view,
        "num_episodes": len(results),
        "export_success_rate": round(sum(1 for r in results if r["export_ok"]) / len(results), 4),
        "mean_reward": round(statistics.mean(r["reward"] for r in results), 5),
        "mean_r_geo": round(statistics.mean(r["r_geo"] for r in results), 5),
        "mean_r_topo": round(statistics.mean(r["r_topo"] for r in results), 5),
        "mean_turns": round(statistics.mean(r["turns"] for r in results), 2),
        "episodes": results,
    }
    summary_path = run_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Saved summary to {summary_path}")
    print(
        f"Summary: export_rate={summary['export_success_rate']*100:.1f}% | "
        f"mean_reward={summary['mean_reward']:.4f} | mean_r_geo={summary['mean_r_geo']:.4f}"
    )


if __name__ == "__main__":
    main()
