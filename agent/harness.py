"""Minimal OpenAI/vLLM-compatible Multi-Turn VLM Agent Harness for Blender.

Zero heavy framework dependencies (uses Python stdlib urllib). Works identically
for any base VLM (Before) and any SFT/GRPO fine-tuned VLM (After) served via
vLLM, SGLang, or any OpenAI-compatible endpoint.
"""

from __future__ import annotations

import base64
import json
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from environment.scene_manager.env import BlenderModelingEnv
from environment.tools.schema import TOOL_SCHEMAS, VALID_TOOL_NAMES
from evaluator.reward.scorer import score_episode

SYSTEM_PROMPT = (
    "You are an autonomous 3D modeling Vision-Language Agent operating Blender via "
    "12 atomic modeling tools. Given a reference image of a 3D object:\n"
    "1. Analyze the object's overall proportions, major sub-parts, and spatial layout.\n"
    "2. Build it step-by-step using create_primitive, create_mesh, set_transform, "
    "extrude_face, bevel, boolean_difference, add_modifier, or delete_object.\n"
    "3. Call render_scene (e.g. views=['iso', 'side']) to visually inspect your progress "
    "and fix proportion/alignment errors.\n"
    "4. When finished, call export_model to export the final GLB.\n"
    "Always emit one valid tool call per turn. If your endpoint does not use native "
    "function calling, wrap your JSON call in <tool_call>{\"name\": ..., \"arguments\": {...}}</tool_call>."
)

TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def encode_image_data_url(image_path: str | Path) -> str:
    p = Path(image_path)
    mime = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def parse_tool_call_from_response(message: dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
    """Extract (tool_call_dict, thought_text) from OpenAI chat completion message."""
    content = message.get("content") or ""
    if isinstance(content, list):
        content = "\n".join(
            part.get("text", "") for part in content if isinstance(part, dict) and part.get("type") == "text"
        )

    # 1. Native OpenAI / vLLM tool_calls
    tool_calls = message.get("tool_calls") or []
    if tool_calls:
        fn = tool_calls[0].get("function", {})
        name = fn.get("name")
        raw_args = fn.get("arguments", "{}")
        if isinstance(raw_args, str):
            try:
                args = json.loads(raw_args) if raw_args.strip() else {}
            except json.JSONDecodeError:
                return None, content
        elif isinstance(raw_args, dict):
            args = raw_args
        else:
            args = {}
        return {"name": name, "arguments": args}, content

    # 2. Fallback: <tool_call>{...}</tool_call> or ```json {...} ```
    for pattern in (TOOL_CALL_TAG_RE, JSON_FENCE_RE):
        m = pattern.search(content)
        if m:
            try:
                obj = json.loads(m.group(1))
                if isinstance(obj, dict) and "name" in obj:
                    return {"name": obj["name"], "arguments": obj.get("arguments", {})}, content
            except json.JSONDecodeError:
                pass

    return None, content


def call_openai_chat(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    api_key: str = "EMPTY",
    temperature: float = 0.2,
    max_tokens: int = 1024,
    use_native_tools: bool = True,
    timeout: int = 180,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if use_native_tools:
        payload["tools"] = TOOL_SCHEMAS
        payload["tool_choice"] = "auto"

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "self-improving-3d-vlm-harness/1.0",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"LLM API HTTP {exc.code}: {body}") from exc


class MockPolicy:
    """Deterministic 3-step mock policy for CPU smoke-testing the harness without a GPU."""

    def __call__(self, turn: int, _messages: list[dict[str, Any]]) -> dict[str, Any]:
        if turn == 0:
            return {
                "content": "Mock plan: create base block, render to inspect, then export.",
                "tool_calls": [
                    {
                        "id": "mock_1",
                        "type": "function",
                        "function": {
                            "name": "create_primitive",
                            "arguments": json.dumps(
                                {
                                    "primitive_type": "cube",
                                    "name": "base_body",
                                    "location": [0.0, 0.0, 0.5],
                                    "scale": [1.8, 0.7, 0.5],
                                    "color": [0.85, 0.7, 0.15, 1.0],
                                }
                            ),
                        },
                    }
                ],
            }
        if turn == 1:
            return {
                "content": "Inspecting current 3D scene via render_scene.",
                "tool_calls": [
                    {
                        "id": "mock_2",
                        "type": "function",
                        "function": {
                            "name": "render_scene",
                            "arguments": json.dumps({"views": ["iso"], "resolution": 256, "samples": 8}),
                        },
                    }
                ],
            }
        return {
            "content": "Scene verified, exporting final GLB.",
            "tool_calls": [
                {
                    "id": "mock_3",
                    "type": "function",
                    "function": {
                        "name": "export_model",
                        "arguments": json.dumps({"filename": "final_model.glb"}),
                    },
                }
            ],
        }


class MinimalVLMAgentHarness:
    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000/v1",
        model: str = "Qwen/Qwen3-VL-8B-Instruct",
        api_key: str = "EMPTY",
        max_turns: int = 10,
        temperature: float = 0.2,
        use_native_tools: bool = True,
        mock: bool = False,
    ) -> None:
        self.base_url = base_url
        self.model = model
        self.api_key = api_key
        self.max_turns = max_turns
        self.temperature = temperature
        self.use_native_tools = use_native_tools
        self.mock = mock
        self._mock_policy = MockPolicy()

    def run_episode(
        self,
        asset_id: str,
        input_image: str | Path,
        gt_glb: str | Path,
        episodes_root: str | Path,
        model_version: str | None = None,
    ) -> dict[str, Any]:
        env = BlenderModelingEnv(episodes_root=episodes_root, max_turns=self.max_turns)
        initial_scene = env.reset(
            asset_id=asset_id,
            input_image=str(input_image),
            model_version=model_version or self.model,
        )

        ref_data_url = encode_image_data_url(input_image)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": ref_data_url}},
                    {
                        "type": "text",
                        "text": (
                            f"Model the 3D object shown in the reference image using Blender tools.\n"
                            f"Target asset_id: {asset_id}\n"
                            f"Initial scene: {json.dumps(initial_scene)}\n"
                            f"You have up to {self.max_turns} turns. Remember to call export_model when done."
                        ),
                    },
                ],
            },
        ]

        invalid_calls = 0
        for turn in range(self.max_turns):
            if self.mock:
                reply = self._mock_policy(turn, messages)
            else:
                reply = call_openai_chat(
                    base_url=self.base_url,
                    model=self.model,
                    messages=messages,
                    api_key=self.api_key,
                    temperature=self.temperature,
                    use_native_tools=self.use_native_tools,
                )

            tool_call, thought = parse_tool_call_from_response(reply)
            messages.append({"role": "assistant", "content": thought or json.dumps(tool_call)})

            if tool_call is None or tool_call.get("name") not in VALID_TOOL_NAMES:
                invalid_calls += 1
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "No valid tool call detected. Please emit one valid tool call from "
                            f"{sorted(VALID_TOOL_NAMES)}."
                        ),
                    }
                )
                continue

            res, done = env.step(tool_call, assistant_thought=thought)
            if not res.get("ok"):
                invalid_calls += 1

            # Build multimodal observation feedback for the next turn
            obs_parts: list[dict[str, Any]] = [
                {
                    "type": "text",
                    "text": (
                        f"Turn {turn + 1}/{self.max_turns} tool result for `{tool_call['name']}`:\n"
                        f"{json.dumps(res, ensure_ascii=False)}"
                    ),
                }
            ]
            if res.get("ok") and tool_call["name"] == "render_scene":
                for view_name, img_path in res.get("data", {}).get("views", {}).items():
                    if Path(img_path).exists():
                        obs_parts.append({"type": "text", "text": f"Rendered view `{view_name}`:"})
                        obs_parts.append(
                            {"type": "image_url", "image_url": {"url": encode_image_data_url(img_path)}}
                        )

            messages.append({"role": "user", "content": obs_parts})
            if done:
                break

        score = score_episode(
            pred_glb=env.record.get("final_model"),
            gt_glb=gt_glb,
            invalid_tool_calls=invalid_calls,
            total_turns=env.turn_idx,
            max_turns=self.max_turns,
        )
        ep_json = env.finalize_and_save(
            geometry_metrics=score.get("metrics"),
            reward=score["reward"],
        )

        return {
            "episode_id": env.episode_id,
            "asset_id": asset_id,
            "model_version": model_version or self.model,
            "turns": env.turn_idx,
            "invalid_calls": invalid_calls,
            "export_ok": score["export_ok"],
            "reward": score["reward"],
            "r_geo": score["r_geo"],
            "r_topo": score["r_topo"],
            "r_eff": score["r_eff"],
            "chamfer_l1": score.get("metrics", {}).get("geometry", {}).get("chamfer_l1"),
            "fscore": score.get("metrics", {}).get("geometry", {}).get("fscore"),
            "final_model": env.record.get("final_model"),
            "intermediate_renders": env.record.get("intermediate_renders", []),
            "trajectory_json": str(ep_json),
        }
