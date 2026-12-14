"""Self-Improving Online Rollout & Rejection Sampling Fine-Tuning (RFT) Pipeline.

Implements the genuine self-improving closed loop:
1. Serves the current policy (e.g. `Qwen3-VL-8B-SFT-v5`) and runs K stochastic
   multi-turn rollouts (`temperature=0.7`) per train-split asset across multiple
   camera viewpoints inside the real headless Blender environment.
2. Scores every rollout with the strict anti-reward-hacking Evaluator v2.
3. Applies Best-of-K group-relative filtering (export_ok, 0 invalid calls,
   reward >= min_reward, top-k per asset) to harvest high-reward self-generated
   trajectories.
4. Converts harvested trajectories into ms-swift native `tool_call`/`tool_response`
   JSONL format (optionally mixed with a replay buffer of cold-start SFT data)
   for the next LoRA policy update (`rft_v1`).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.harness import MinimalVLMAgentHarness, SYSTEM_PROMPT
from environment.tools.schema import TOOL_SCHEMAS

DEFAULT_ROLLOUT_VIEWS = [
    "view_045.png",
    "view_135.png",
    "view_225.png",
    "view_315.png",
]


def trajectory_to_swift_sample(
    traj_path: Path,
    image_rel_path: str,
    max_turns: int,
) -> dict[str, Any]:
    """Convert a saved BlenderModelingEnv trajectory.json to ms-swift tool SFT format."""
    traj = json.loads(traj_path.read_text(encoding="utf-8"))
    asset_id = traj["asset_id"]
    initial_scene = traj.get("initial_scene", {})

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"<image>\nModel the 3D object shown in the reference image using Blender tools.\n"
                f"Target asset_id: {asset_id}\n"
                f"Initial scene: {json.dumps(initial_scene)}\n"
                f"You have up to {max_turns} turns. Call export_model when finished."
            ),
        },
    ]

    actions = traj.get("action_history", [])
    results = traj.get("tool_results", [])
    for act, res in zip(actions, results):
        tool_call = act["tool_call"]
        turn_idx = act["turn"]
        messages.append(
            {
                "role": "tool_call",
                "content": json.dumps(tool_call, ensure_ascii=False),
            }
        )
        obs = {k: v for k, v in res.items() if k != "turn"}
        obs_payload = {"turn": turn_idx, "max_turns": max_turns, **obs}
        messages.append(
            {
                "role": "tool_response",
                "content": json.dumps(obs_payload, ensure_ascii=False),
            }
        )

    messages.append(
        {
            "role": "assistant",
            "content": "The 3D model has been built, visually verified, and exported to final_model.glb.",
        }
    )

    return {
        "messages": messages,
        "images": [image_rel_path],
        "tools": [entry["function"] for entry in TOOL_SCHEMAS],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="Qwen3-VL-8B-SFT-v5")
    parser.add_argument("--split", default="train", choices=["train"])
    parser.add_argument("--assets", nargs="*", default=None, help="Optional subset of train asset_ids")
    parser.add_argument("--num-samples", type=int, default=4, help="Rollouts K per asset")
    parser.add_argument("--top-k-per-asset", type=int, default=2, help="Best-of-K kept per asset")
    parser.add_argument("--min-reward", type=float, default=0.42, help="Minimum v2 reward to accept")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-turns", type=int, default=12)
    parser.add_argument("--rollout-dir", default="experiments/rft_v1_rollouts")
    parser.add_argument("--out-jsonl", default="dataset/processed/rft_v1_self_improved.jsonl")
    parser.add_argument(
        "--replay-sft-jsonl",
        default="dataset/processed/sft_expert_v5.jsonl",
        help="Optional cold-start SFT replay buffer to prevent forgetting (pass '' to disable)",
    )
    parser.add_argument("--mock", action="store_true", help="Run with local CPU mock server for smoke testing")
    args = parser.parse_args()

    manifest = json.loads((ROOT / "dataset/manifest.json").read_text(encoding="utf-8"))
    assets = [
        a for a in manifest["assets"]
        if a["split"] == args.split and (not args.assets or a["asset_id"] in args.assets)
    ]
    if not assets:
        sys.exit("No matching train assets found.")

    rollout_root = ROOT / args.rollout_dir
    rollout_root.mkdir(parents=True, exist_ok=True)

    harness = MinimalVLMAgentHarness(
        base_url=args.base_url,
        model=args.model,
        max_turns=args.max_turns,
        temperature=args.temperature,
        mock=args.mock,
    )

    all_episodes: list[dict[str, Any]] = []
    by_asset: dict[str, list[dict[str, Any]]] = defaultdict(list)

    print(
        f"[RFT Rollout] model={args.model} | assets={len(assets)} | K={args.num_samples} "
        f"| T={args.temperature} | min_reward={args.min_reward}"
    )

    for asset in assets:
        aid = asset["asset_id"]
        gt_glb = ROOT / asset["glb_path"]

        for k in range(args.num_samples):
            view_name = DEFAULT_ROLLOUT_VIEWS[k % len(DEFAULT_ROLLOUT_VIEWS)]
            img_rel = f"dataset/images/{aid}/{view_name}"
            img_abs = ROOT / img_rel
            if not img_abs.exists():
                # Fallback to view_045.png if multi-view render not present locally
                img_rel = f"dataset/images/{aid}/view_045.png"
                img_abs = ROOT / img_rel
                if not img_abs.exists():
                    print(f"[SKIP] Missing image for {aid}: {img_abs}")
                    continue

            ep = harness.run_episode(
                asset_id=aid,
                input_image=img_abs,
                gt_glb=gt_glb,
                episodes_root=rollout_root,
                model_version=f"{args.model}_rollout_k{k}",
            )
            ep["image_rel_path"] = img_rel
            ep["rollout_idx"] = k
            all_episodes.append(ep)
            by_asset[aid].append(ep)
            print(
                f"  {aid:22s} [k={k} {view_name}] | export={str(ep['export_ok']):5s} "
                f"inv={ep['invalid_calls']} turns={ep['turns']:2d} | "
                f"reward={ep['reward']:.4f} r_geo={ep['r_geo']:.4f}"
            )

    # Best-of-K group-relative rejection sampling
    selected_eps: list[dict[str, Any]] = []
    for aid, eps in by_asset.items():
        valid = [
            e for e in eps
            if e["export_ok"] and e["invalid_calls"] == 0 and e["reward"] >= args.min_reward
        ]
        valid.sort(key=lambda e: e["reward"], reverse=True)
        chosen = valid[: args.top_k_per_asset]
        selected_eps.extend(chosen)
        best_r = chosen[0]["reward"] if chosen else -1.0
        mean_r = float(np.mean([e["reward"] for e in eps])) if eps else 0.0
        print(
            f"[SELECT] {aid:22s}: kept {len(chosen)}/{len(eps)} | "
            f"group_mean={mean_r:.4f} | best={best_r:.4f}"
        )

    # Build RFT dataset JSONL
    rft_samples: list[dict[str, Any]] = []
    for ep in selected_eps:
        sample = trajectory_to_swift_sample(
            traj_path=Path(ep["trajectory_json"]),
            image_rel_path=ep["image_rel_path"],
            max_turns=args.max_turns,
        )
        rft_samples.append(sample)

    replay_count = 0
    if args.replay_sft_jsonl:
        replay_path = ROOT / args.replay_sft_jsonl
        if replay_path.exists():
            for line in replay_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rft_samples.append(json.loads(line))
                    replay_count += 1

    out_jsonl = ROOT / args.out_jsonl
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as f:
        for s in rft_samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    all_mean_r = float(np.mean([e["reward"] for e in all_episodes])) if all_episodes else 0.0
    sel_mean_r = float(np.mean([e["reward"] for e in selected_eps])) if selected_eps else 0.0
    summary = {
        "policy_model": args.model,
        "total_rollouts": len(all_episodes),
        "export_rate": round(sum(1 for e in all_episodes if e["export_ok"]) / max(len(all_episodes), 1), 4),
        "all_rollouts_mean_reward": round(all_mean_r, 4),
        "selected_rollouts": len(selected_eps),
        "selected_mean_reward": round(sel_mean_r, 4),
        "selection_advantage": round(sel_mean_r - all_mean_r, 4),
        "replay_sft_samples": replay_count,
        "total_rft_train_samples": len(rft_samples),
        "out_jsonl": str(out_jsonl),
        "episodes": all_episodes,
    }
    (rollout_root / "rollout_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"\n[DONE] Rollouts={len(all_episodes)} (mean_R={all_mean_r:.4f}) -> "
        f"Selected={len(selected_eps)} (mean_R={sel_mean_r:.4f}, advantage=+{sel_mean_r - all_mean_r:.4f})"
    )
    print(f"Wrote {len(rft_samples)} samples ({len(selected_eps)} self-generated + {replay_count} replay) -> {out_jsonl}")


if __name__ == "__main__":
    main()
