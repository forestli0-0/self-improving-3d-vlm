"""Convert 13-field episodes.jsonl trajectories into ms-swift multi-turn multimodal SFT JSONL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from environment.tools.schema import TOOL_SCHEMAS

SYSTEM_PROMPT = (
    "You are an autonomous 3D modeling Vision-Language Agent operating Blender via structured tool calls. "
    "Analyze the target reference image, plan geometric components, invoke atomic modeling tools iteratively, "
    "inspect intermediate renders to refine proportions and topology, and call export_model when finished."
)


def episode_to_sft_sample(ep: dict, min_reward: float = 0.0) -> dict | None:
    if ep.get("reward") is not None and float(ep["reward"]) < min_reward:
        return None
    if not ep.get("action_history"):
        return None

    images = [ep["input_image"]]
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                "<image>\nModel the 3D object shown in the reference image using Blender tools. "
                f"Target asset_id: {ep['asset_id']}."
            ),
        },
    ]

    results_by_turn = {r["turn"]: r for r in ep.get("tool_results", [])}
    for act in ep["action_history"]:
        turn = act["turn"]
        thought = act.get("thought", "").strip()
        tool_call = act["tool_call"]
        assistant_content = ""
        if thought:
            assistant_content += f"<think>{thought}</think>\n"
        assistant_content += f"<tool_call>{json.dumps(tool_call, ensure_ascii=False)}</tool_call>"
        messages.append({"role": "assistant", "content": assistant_content})

        res = results_by_turn.get(turn, {})
        obs_text = json.dumps({k: v for k, v in res.items() if k != "traceback"}, ensure_ascii=False)
        if res.get("ok") and tool_call.get("name") == "render_scene":
            view_paths = list(res.get("data", {}).get("views", {}).values())
            img_tags = "".join("<image>\n" for _ in view_paths)
            images.extend(view_paths)
            messages.append({"role": "user", "content": f"{img_tags}<tool_response>{obs_text}</tool_response>"})
        else:
            messages.append({"role": "user", "content": f"<tool_response>{obs_text}</tool_response>"})

    return {
        "messages": messages,
        "images": images,
        "tools": TOOL_SCHEMAS,
        "meta": {
            "episode_id": ep["episode_id"],
            "asset_id": ep["asset_id"],
            "reward": ep.get("reward"),
            "model_version": ep.get("model_version"),
        },
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=str, default="dataset/trajectories/episodes.jsonl")
    p.add_argument("--out", type=str, default="dataset/processed/sft_multiturn.jsonl")
    p.add_argument("--min-reward", type=float, default=0.0)
    args = p.parse_args()

    in_path = Path(args.episodes)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    kept = 0
    with in_path.open(encoding="utf-8") as fin, out_path.open("w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            sample = episode_to_sft_sample(json.loads(line), min_reward=args.min_reward)
            if sample is not None:
                fout.write(json.dumps(sample, ensure_ascii=False) + "\n")
                kept += 1

    print(f"[OK] Wrote {kept} multi-turn SFT samples to {out_path}")


if __name__ == "__main__":
    main()
