"""OpenAI Agents SDK-powered Multi-Turn VLM Agent Harness for Blender.

Built on the official `openai-agents` SDK (`Agent`, `Runner`, `FunctionTool`,
`OpenAIChatCompletionsModel`, `ToolOutputImage`, `StopAtTools`).
Connects to any OpenAI-compatible vLLM / SGLang endpoint (Base model or LoRA
fine-tuned checkpoint) and shares the exact 12-tool JSON schema from
`environment/tools/schema.py` for 100% train-eval consistency with `ms-swift`.
"""

from __future__ import annotations

import asyncio
import base64
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

from agents.exceptions import MaxTurnsExceeded
from agents import (
    Agent,
    FunctionTool,
    ModelSettings,
    OpenAIChatCompletionsModel,
    RunContextWrapper,
    Runner,
    StopAtTools,
    ToolOutputImage,
    ToolOutputText,
    set_tracing_disabled,
)
from openai import AsyncOpenAI

from environment.scene_manager.env import BlenderModelingEnv
from environment.tools.schema import TOOL_SCHEMAS
from evaluator.reward.scorer import score_episode

# Disable OpenAI cloud tracing when serving local vLLM models
set_tracing_disabled(True)

SYSTEM_PROMPT = (
    "You are an autonomous 3D modeling Vision-Language Agent operating Blender via "
    "12 atomic modeling tools. Given a reference image of a 3D object:\n"
    "1. Analyze the object's overall proportions, major sub-parts, and spatial layout.\n"
    "2. Build it step-by-step using create_primitive, create_mesh, set_transform, "
    "extrude_face, bevel, boolean_difference, add_modifier, or delete_object.\n"
    "3. Call render_scene (e.g. views=['iso', 'side']) to visually inspect your progress "
    "and fix proportion/alignment errors.\n"
    "4. When finished, call export_model to export the final GLB."
)


def encode_image_data_url(image_path: str | Path) -> str:
    p = Path(image_path)
    mime = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def build_blender_function_tools(
    env: BlenderModelingEnv,
    counters: dict[str, int],
) -> list[FunctionTool]:
    """Bind all 12 schemas in TOOL_SCHEMAS directly as OpenAI Agents FunctionTools."""
    tools: list[FunctionTool] = []

    for schema_entry in TOOL_SCHEMAS:
        fn_spec = schema_entry["function"]
        tool_name = fn_spec["name"]
        tool_desc = fn_spec["description"]
        params_schema = fn_spec["parameters"]

        def _make_handler(name: str):
            async def _on_invoke(ctx: RunContextWrapper[Any], args_json: str) -> Any:
                try:
                    args = json.loads(args_json) if args_json and args_json.strip() else {}
                except json.JSONDecodeError as exc:
                    counters["invalid_calls"] += 1
                    return json.dumps({"ok": False, "tool": name, "error": f"Invalid JSON args: {exc}"})

                if env.done:
                    return json.dumps({"ok": False, "tool": name, "error": "Episode already finished."})

                res, _done = env.step({"name": name, "arguments": args}, assistant_thought="")
                if not res.get("ok"):
                    counters["invalid_calls"] += 1

                # Return multimodal ToolOutputImage list when render_scene succeeds
                obs_payload = {"turn": env.turn_idx, "max_turns": env.max_turns, **res}
                if res.get("ok") and name == "render_scene":
                    outputs: list[Any] = [ToolOutputText(text=json.dumps(obs_payload, ensure_ascii=False))]
                    for _view_name, img_path in res.get("data", {}).get("views", {}).items():
                        if Path(img_path).exists():
                            outputs.append(ToolOutputImage(image_url=encode_image_data_url(img_path), detail="auto"))
                    return outputs

                return json.dumps(obs_payload, ensure_ascii=False)

            return _on_invoke

        tools.append(
            FunctionTool(
                name=tool_name,
                description=tool_desc,
                params_json_schema=params_schema,
                on_invoke_tool=_make_handler(tool_name),
                strict_json_schema=False,
            )
        )

    return tools


class _LocalMockOpenAIServer:
    """In-process mock /v1/chat/completions server to test the full openai-agents HTTP stack on CPU."""

    def __init__(self) -> None:
        self._turn = 0
        self._server: HTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.base_url: str = ""

    def __enter__(self) -> "_LocalMockOpenAIServer":
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                turn = outer._turn
                outer._turn += 1

                if turn == 0:
                    tool_call = {
                        "id": "call_mock_1",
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
                    content = "Creating base geometry."
                elif turn == 1:
                    tool_call = {
                        "id": "call_mock_2",
                        "type": "function",
                        "function": {
                            "name": "render_scene",
                            "arguments": json.dumps({"views": ["iso"], "resolution": 256, "samples": 8}),
                        },
                    }
                    content = "Rendering scene to inspect proportions."
                else:
                    tool_call = {
                        "id": "call_mock_3",
                        "type": "function",
                        "function": {
                            "name": "export_model",
                            "arguments": json.dumps({"filename": "final_model.glb"}),
                        },
                    }
                    content = "Exporting final GLB."

                resp = {
                    "id": f"chatcmpl-mock-{turn}",
                    "object": "chat.completion",
                    "created": 1700000000,
                    "model": "mock-vlm",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": content,
                                "tool_calls": [tool_call],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 30, "total_tokens": 130},
                }
                body = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self._server = HTTPServer(("127.0.0.1", 0), Handler)
        port = self._server.server_address[1]
        self.base_url = f"http://127.0.0.1:{port}/v1"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_exc: Any) -> None:
        if self._server:
            self._server.shutdown()
            self._server.server_close()


class MinimalVLMAgentHarness:
    """OpenAI Agents SDK harness wrapping BlenderModelingEnv + gated Evaluator."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000/v1",
        model: str = "Qwen/Qwen3-VL-8B-Instruct",
        api_key: str = "EMPTY",
        max_turns: int = 10,
        temperature: float = 0.2,
        use_native_tools: bool = True,  # kept for CLI compatibility
        mock: bool = False,
    ) -> None:
        self.base_url = base_url
        self.model = model
        self.api_key = api_key
        self.max_turns = max_turns
        self.temperature = temperature
        self.mock = mock

    async def _run_agent_async(
        self,
        env: BlenderModelingEnv,
        counters: dict[str, int],
        asset_id: str,
        input_image: str | Path,
        initial_scene: dict[str, Any],
        effective_base_url: str,
    ) -> None:
        client = AsyncOpenAI(base_url=effective_base_url, api_key=self.api_key)
        model = OpenAIChatCompletionsModel(model=self.model, openai_client=client)
        tools = build_blender_function_tools(env, counters)

        agent = Agent(
            name="BlenderModelingVLM",
            instructions=SYSTEM_PROMPT,
            model=model,
            model_settings=ModelSettings(temperature=self.temperature, max_tokens=1024),
            tools=tools,
            tool_use_behavior=StopAtTools(stop_tool_names=["export_model"]),
        )

        ref_data_url = encode_image_data_url(input_image)
        user_input = [
            {
                "role": "user",
                "content": [
                    {"type": "input_image", "image_url": ref_data_url},
                    {
                        "type": "input_text",
                        "text": (
                            f"Model the 3D object shown in the reference image using Blender tools.\n"
                            f"Target asset_id: {asset_id}\n"
                            f"Initial scene: {json.dumps(initial_scene)}\n"
                            f"You have up to {self.max_turns} turns. Call export_model when finished."
                        ),
                    },
                ],
            }
        ]

        try:
            await Runner.run(agent, input=user_input, max_turns=self.max_turns)
        except MaxTurnsExceeded:
            pass
        finally:
            await client.close()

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
        counters = {"invalid_calls": 0}

        if self.mock:
            with _LocalMockOpenAIServer() as srv:
                asyncio.run(
                    self._run_agent_async(
                        env=env,
                        counters=counters,
                        asset_id=asset_id,
                        input_image=input_image,
                        initial_scene=initial_scene,
                        effective_base_url=srv.base_url,
                    )
                )
        else:
            asyncio.run(
                self._run_agent_async(
                    env=env,
                    counters=counters,
                    asset_id=asset_id,
                    input_image=input_image,
                    initial_scene=initial_scene,
                    effective_base_url=self.base_url,
                )
            )

        score = score_episode(
            pred_glb=env.record.get("final_model"),
            gt_glb=gt_glb,
            invalid_tool_calls=counters["invalid_calls"],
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
            "invalid_calls": counters["invalid_calls"],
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
