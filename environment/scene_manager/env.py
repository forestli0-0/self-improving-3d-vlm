"""Multi-turn Blender RL Environment & 13-field Trajectory Recorder.

Manages isolated per-turn Blender execution via .blend checkpoints and persists
every episode in the standardized 13-field trajectory JSONL format.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any

from environment.tools.schema import validate_tool_call


def find_blender_binary() -> str:
    for cand in [shutil.which("blender"), str(Path.home() / ".local" / "bin" / "blender")]:
        if cand and Path(cand).exists():
            return cand
    raise FileNotFoundError("Blender binary not found. Run scripts/setup_env.sh first.")


class BlenderModelingEnv:
    def __init__(
        self,
        episodes_root: str | Path = "dataset/trajectories",
        max_turns: int = 12,
        blender_bin: str | None = None,
    ) -> None:
        self.episodes_root = Path(episodes_root).resolve()
        self.episodes_root.mkdir(parents=True, exist_ok=True)
        self.max_turns = max_turns
        self.blender_bin = blender_bin or find_blender_binary()
        self.worker_script = Path(__file__).resolve().parent.parent / "blender" / "worker.py"

        self.episode_id: str = ""
        self.episode_dir: Path = self.episodes_root
        self.state_blend: Path | None = None
        self.turn_idx: int = 0
        self.done: bool = False
        self.record: dict[str, Any] = {}

    def reset(
        self,
        asset_id: str,
        input_image: str,
        model_version: str = "untrained_test",
        episode_id: str | None = None,
    ) -> dict[str, Any]:
        self.episode_id = episode_id or f"ep_{uuid.uuid4().hex[:10]}"
        self.episode_dir = self.episodes_root / self.episode_id
        self.episode_dir.mkdir(parents=True, exist_ok=True)
        self.state_blend = None
        self.turn_idx = 0
        self.done = False

        # Initialize empty scene state
        init_res = self._invoke_worker({"name": "get_scene_state", "arguments": {}, "step_tag": "init"})
        initial_scene = init_res.get("data", {})

        self.record = {
            "episode_id": self.episode_id,
            "asset_id": asset_id,
            "input_image": str(input_image),
            "initial_scene": initial_scene,
            "observation_history": [{"turn": 0, "scene_state": initial_scene, "renders": []}],
            "action_history": [],
            "tool_results": [],
            "intermediate_renders": [],
            "final_model": None,
            "geometry_metrics": None,
            "reward": None,
            "termination_reason": None,
            "model_version": model_version,
        }
        return initial_scene

    def _invoke_worker(self, action_payload: dict[str, Any]) -> dict[str, Any]:
        step_dir = self.episode_dir / "steps"
        step_dir.mkdir(parents=True, exist_ok=True)
        tag = action_payload["step_tag"]
        action_json = step_dir / f"{tag}_action.json"
        result_json = step_dir / f"{tag}_result.json"
        next_blend = step_dir / f"{tag}_state.blend"

        action_json.write_text(json.dumps(action_payload, indent=2), encoding="utf-8")

        cmd = [
            self.blender_bin,
            "--background",
            "--factory-startup",
            "--python",
            str(self.worker_script),
            "--",
            "--state-in",
            str(self.state_blend) if self.state_blend else "",
            "--state-out",
            str(next_blend),
            "--action-json",
            str(action_json),
            "--result-json",
            str(result_json),
            "--work-dir",
            str(self.episode_dir),
        ]
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        elapsed = round(time.perf_counter() - t0, 3)

        if proc.returncode != 0 or not result_json.exists():
            return {
                "ok": False,
                "tool": action_payload["name"],
                "error": f"Blender worker failed (rc={proc.returncode})",
                "stderr_tail": proc.stderr[-500:],
                "elapsed_sec": elapsed,
            }

        res = json.loads(result_json.read_text(encoding="utf-8"))
        res["elapsed_sec"] = elapsed
        if next_blend.exists():
            self.state_blend = next_blend
        return res

    def step(self, tool_call: dict[str, Any], assistant_thought: str = "") -> tuple[dict[str, Any], bool]:
        if self.done:
            raise RuntimeError("Episode already terminated. Call reset() first.")

        self.turn_idx += 1
        step_tag = f"turn_{self.turn_idx:03d}"

        valid, msg = validate_tool_call(tool_call)
        if not valid:
            res = {"ok": False, "tool": tool_call.get("name"), "error": msg, "elapsed_sec": 0.0}
        else:
            payload = {
                "name": tool_call["name"],
                "arguments": tool_call.get("arguments", {}),
                "step_tag": step_tag,
            }
            res = self._invoke_worker(payload)

        self.record["action_history"].append(
            {
                "turn": self.turn_idx,
                "thought": assistant_thought,
                "tool_call": tool_call,
            }
        )
        self.record["tool_results"].append({"turn": self.turn_idx, **res})

        new_renders: list[str] = []
        if res.get("ok") and tool_call.get("name") == "render_scene":
            views = res.get("data", {}).get("views", {})
            new_renders = list(views.values())
            self.record["intermediate_renders"].extend(new_renders)

        self.record["observation_history"].append(
            {
                "turn": self.turn_idx,
                "tool_ok": res.get("ok", False),
                "renders": new_renders,
            }
        )

        if res.get("ok") and tool_call.get("name") == "export_model":
            self.record["final_model"] = res["data"]["glb_path"]
            self.record["termination_reason"] = "export_model"
            self.done = True
        elif self.turn_idx >= self.max_turns:
            self.record["termination_reason"] = "max_turns_reached"
            self.done = True

        return res, self.done

    def finalize_and_save(
        self,
        geometry_metrics: dict[str, Any] | None = None,
        reward: float | None = None,
        jsonl_path: str | Path | None = None,
    ) -> Path:
        self.record["geometry_metrics"] = geometry_metrics
        self.record["reward"] = reward
        if not self.record["termination_reason"]:
            self.record["termination_reason"] = "manual_stop"

        ep_json = self.episode_dir / "trajectory.json"
        ep_json.write_text(json.dumps(self.record, indent=2, ensure_ascii=False), encoding="utf-8")

        out_jsonl = Path(jsonl_path) if jsonl_path else (self.episodes_root / "episodes.jsonl")
        with out_jsonl.open("a", encoding="utf-8") as f:
            f.write(json.dumps(self.record, ensure_ascii=False) + "\n")
        return ep_json
