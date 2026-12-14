# Self-Improving 3D Modeling VLM

Train an open-weight Vision-Language Model (**`Qwen/Qwen3-VL-8B-Instruct`**) via **Cold-Start LoRA SFT + Online Best-of-K RFT** to autonomously plan and execute 3D modeling actions in headless **Blender 4.2.23 LTS** from reference images, guided by an anti-reward-hacking geometric and topological Evaluator.

## Architecture

```text
Reference Image -> VLM Policy (Qwen3-VL-8B-Instruct + LoRA via ms-swift)
                        |  (structured tool calls: 12 atomic Blender tools via openai-agents)
                        v
               Blender 4.2.23 LTS Headless Env (.blend checkpoints)
                        |  (intermediate renders + scene state JSON + final_model.glb)
                        v
               Anti-Reward-Hacking Evaluator v2 (Multiplicative Topology Gate x Geometry Score)
                        |
                        v
               Category-Agnostic Cold-Start SFT -> Online Best-of-K Self-Improving RFT
```

## Final Verified Results (Evaluator v2, 3 Unseen Holdout Test Assets)

All runs used the exact same minimal `openai-agents` harness, 12 atomic Blender tools (no category templates), and 3 unseen holdout test assets (`icebreaker-ship`, `passenger-car-ferry`, `yellow-taxi-cab`) on 1× RTX PRO 6000 (96 GB). Full analysis in [`docs/final_report.md`](docs/final_report.md).

| Metric | Base 8B | Cold-Start SFT-v5 | Self-Improved RFT-v1 | Total Delta |
| :--- | :---: | :---: | :---: | :---: |
| **Export Success Rate** | 33.3% (1/3) | **100.0% (3/3)** | **100.0% (3/3)** | **+66.7%** |
| **Mean Reward (v2)** | 0.0395 | **0.4755** | 0.4660 | **+0.4265 (11.8×)** |
| **Mean Geometry Score (`r_geo`)** | 0.0795 | **0.5155** | 0.4927 | **+0.4132 (6.2×)** |
| **Mean Topology Score (`r_topo`)** | 0.3333 | **1.0000** | **1.0000** | **+0.6667** |
| **Mean Turns** | 12.00 | 12.00 | **9.33** | **-2.67** |

## Completed Milestones

- [x] **Headless Blender 4.2.23 LTS + 12 Atomic Tools + 13-Field Trajectory Recorder** (`environment/`)
- [x] **Anti-Reward-Hacking Evaluator v2** (`evaluator/reward/scorer.py`, `scripts/rescore_run_v2.py`)
- [x] **15 CC0 Hard-Surface Assets (12 Train / 3 Holdout Test) + 8-View Cycles Renders** (`dataset/manifest.json`, `scripts/render_dataset_views.py`)
- [x] **OpenAI Agents SDK Multi-Turn Harness & Studio GLB Previewer** (`agent/harness.py`, `scripts/render_glb_preview.py`)
- [x] **Category-Agnostic 3D Geometric Decomposition Cold-Start SFT (`sft_v5`)** (`training/sft/generate_expert_trajectories.py`, `dataset/processed/sft_expert_v5.jsonl`)
- [x] **Online Best-of-K Self-Improving RFT Pipeline (`rft_v1`) & 3-Stage Progression Benchmark** (`training/rft/run_self_improving_rollout.py`, `scripts/compare_progression.py`)
- [x] **Full Technical Report & Lessons Learned** ([`docs/final_report.md`](docs/final_report.md))

## Quick Start

```bash
# 1. Install official Blender 4.2.23 LTS (non-root)
bash scripts/setup_env.sh

# 2. Verify Blender headless smoke test & Evaluator
python3 scripts/run_smoke_test.py
python3 scripts/test_env_and_evaluator.py

# 3. Generate category-agnostic 3D decomposition expert SFT dataset (CPU + Blender)
python3 training/sft/generate_expert_trajectories.py --split train

# 4. Smoke-test the Self-Improving RFT rollout pipeline locally (CPU mock)
python3 training/rft/run_self_improving_rollout.py --mock --assets cargo-container-ship --num-samples 2 --min-reward 0.0
```
