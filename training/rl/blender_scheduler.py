"""ms-swift MultiTurnScheduler & Reward plugin connecting BlenderModelingEnv
and Evaluator into real multi-turn GRPO policy optimization on GPU nodes.

Reference: https://swift.readthedocs.io/en/latest/Instruction/GRPO/DeveloperGuide/multi_turn.html
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from environment.scene_manager.env import BlenderModelingEnv
from evaluator.reward.scorer import score_episode

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def extract_tool_call(text: str) -> dict[str, Any] | None:
    m = TOOL_CALL_RE.search(text)
    if not m:
        return None
    try:
        return json.loads(m.group(1))
    except json.JSONDecodeError:
        return None


class BlenderMultiTurnEnvAdapter:
    """Framework-agnostic multi-turn rollout & reward adapter for ms-swift GRPO.

    On a GPU node with ms-swift installed, subclass swift.plugin.MultiTurnScheduler
    and delegate step() / check_finished() to this adapter so every rollout executes
    real Blender actions, injects rendered PNG feedback, and computes real geometric rewards.
    """

    def __init__(self, episodes_root: str = "dataset/trajectories/rl_rollouts", max_turns: int = 8) -> None:
        self.episodes_root = Path(episodes_root)
        self.max_turns = max_turns
        self.active_envs: dict[str, BlenderModelingEnv] = {}

    def start_episode(self, rollout_id: str, asset_id: str, input_image: str, model_version: str) -> dict[str, Any]:
        env = BlenderModelingEnv(episodes_root=self.episodes_root, max_turns=self.max_turns)
        init_state = env.reset(asset_id=asset_id, input_image=input_image, model_version=model_version, episode_id=rollout_id)
        self.active_envs[rollout_id] = env
        return init_state

    def step_from_completion(self, rollout_id: str, completion_text: str) -> tuple[str, list[str], bool]:
        env = self.active_envs[rollout_id]
        tool_call = extract_tool_call(completion_text)
        if tool_call is None:
            res, done = env.step({"name": "__parse_error__", "arguments": {}}, assistant_thought=completion_text[:300])
            return f"<tool_response>{json.dumps(res, ensure_ascii=False)}</tool_response>", [], done

        res, done = env.step(tool_call, assistant_thought=completion_text[:300])
        new_images: list[str] = []
        if res.get("ok") and tool_call.get("name") == "render_scene":
            new_images = list(res.get("data", {}).get("views", {}).values())
        obs_str = f"<tool_response>{json.dumps({k: v for k, v in res.items() if k != 'traceback'}, ensure_ascii=False)}</tool_response>"
        return obs_str, new_images, done

    def compute_terminal_reward(self, rollout_id: str, gt_glb_path: str) -> float:
        env = self.active_envs.pop(rollout_id)
        invalid_calls = sum(1 for r in env.record["tool_results"] if not r.get("ok"))
        eval_res = score_episode(
            pred_glb=env.record.get("final_model"),
            gt_glb=gt_glb_path,
            invalid_tool_calls=invalid_calls,
            total_turns=env.turn_idx,
            max_turns=self.max_turns,
        )
        env.finalize_and_save(geometry_metrics=eval_res["metrics"], reward=eval_res["reward"])
        return float(eval_res["reward"])
