# Phase 1 Experiment Report: Self-Improving 3D Modeling VLM

## 1. Executive Summary

Within a total GPU compute spend of **~RMB 22** on AutoDL (`1× NVIDIA RTX PRO 6000 Blackwell Server Edition 96GB`, PyTorch `2.14.0+cu130`, `ms-swift 4.5.2`, `openai-agents 0.27.0`, `Blender 4.2.23 LTS`), we verified the complete end-to-end training and evaluation loop for an open-weight Vision-Language Model (**`Qwen/Qwen3-VL-8B-Instruct`**) operating Blender via 12 composable atomic tools.

Using the **exact same `openai-agents` Agent Harness** and **identical 12-turn budget** on 3 unseen holdout CC0 3D test assets (`icebreaker-ship`, `passenger-car-ferry`, `yellow-taxi-cab`), LoRA fine-tuning (`sft_v4`, 45 seconds training time, 21.48 GiB peak VRAM, `train_loss = 0.08378`) produced a clear quantitative and behavioral jump over the untrained base model:

| Metric (Holdout Test Set, 3 Assets) | Before (`Qwen3-VL-8B-Instruct`) | After (`Qwen3-VL-8B-SFT-v4`) | Delta |
| :--- | :---: | :---: | :---: |
| **Export Success Rate** | 33.33% (1/3) | **66.67% (2/3)** | **+33.34% (2.0×)** |
| **Mean Reward** | `0.0832` | **`0.2702`** | **+0.1870 (3.25×)** |
| **Mean Geometry Score (`r_geo`)** | `0.0998` | **`0.1503`** | **+0.0505 (+50.6%)** |
| **Mean Topology Score (`r_topo`)** | `0.3333` | **`0.6667`** | **+0.3334 (2.0×)** |
| **Mean Turns** | `11.33` | **`11.00`** | `-0.33` |
| **Invalid Tool Calls (Total)** | 3 | **0** | **100% valid** |

## 2. Per-Asset Holdout Test Breakdown

| Asset (Unseen Holdout) | Before Reward | After Reward (`sft_v4`) | Delta | Key Observed Behavior (`sft_v4`) |
| :--- | :---: | :---: | :---: | :--- |
| `icebreaker-ship` | `-0.1400` | **`0.4379`** | **+0.5779** | 11 valid modeling turns → `export_model` on turn 12 |
| `passenger-car-ferry` | `-0.0900` | **`0.4126`** | **+0.5026** | `create_primitive` + `set_transform` + `extrude_face` ×2 → `render_scene` (turn 8) → `export_model` (turn 9) |
| `yellow-taxi-cab` | `0.4796` | `-0.0400` | `-0.5196` | 12 valid turns (`0` errors), missed `export_model` before turn limit |

## 3. Key Engineering Findings & Iterations

1. **Train-Eval Tool Format & Progress Alignment (`sft_v1..v3` → `sft_v4`)**:
   - `sft_v1`–`sft_v3` achieved 0% export rate despite 0 invalid tool calls because (a) hindsight completions appended `export_model` at Turn 13 (beyond `--max-turns 12`), (b) tool observations lacked explicit `turn` / `max_turns` counters, and (c) SFT data serialized `<tool_call>` inside `role: "assistant"` / `role: "user"` rather than `ms-swift`'s native `role: "tool_call"` / `role: "tool_response"` schema with real `render_scene` turns.
   - Fixing all three in `sft_v4` (12 train-split 6-turn trajectories: 4 build turns + 1 real `render_scene` + 1 real `export_model`, native `tool_call`/`tool_response` roles, `turn`/`max_turns` in observations) immediately doubled export success rate and tripled mean reward in 45 seconds of LoRA training.
2. **Hardware & Runtime Notes (Blackwell RTX PRO 6000)**:
   - `PyTorch 2.14.0+cu130` + `swift deploy --infer_backend transformers` + `qwen-vl-utils>=0.0.14` ran stably on Blackwell `sm_120` with ~21.5 GiB peak VRAM during LoRA SFT.
   - Headless `Blender 4.2.23 LTS` required `libsm6 libxrender1 libxi6 libxfixes3 libxxf86vm1 libxkbcommon0 libgl1 libglu1-mesa libegl1` on minimal AutoDL containers.

## 4. Next Steps (Phase 2)

- **Multi-Turn RL (DPO / GRPO)**: Use `sft_v4` as the reference/starting policy and optimize directly against the gated geometric + visual Evaluator reward to push holdout export rate to 100% and improve fine-grained geometric F-score (`r_geo > 0.45`).
- **Dataset Expansion**: Scale from 15 CC0 assets to 50–100 diverse hard-surface assets and incorporate multi-view silhouette IoU (`r_vis`) directly into online RL reward shaping.
