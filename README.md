# Self-Improving 3D Modeling VLM

Train an open-weight Vision-Language Model (VLM) via **SFT + Multi-Turn RL (GRPO)** to autonomously plan and execute 3D modeling actions in **Blender** from reference images, guided by multi-view geometric, visual, and topological rewards.

## Architecture

```text
Reference Image -> VLM Policy (Qwen3-VL / Qwen3.6)
                        |  (structured tool calls: 12 atomic Blender tools)
                        v
               Blender Headless Env (.blend checkpoints)
                        |  (intermediate renders + scene state JSON)
                        v
               Multi-Turn Trajectory Recorder (13-field JSONL)
                        |
                        v
               Gated Evaluator (Chamfer / F-score / IoU / Topology)
                        |
                        v
               LoRA SFT -> Multi-Turn GRPO Policy Optimization
```

## Current Phase 1 Status

- [x] **Environment & Blender 4.2.23 LTS Headless Verification** (`docs/environment_report.md`, `scripts/setup_env.sh`)
- [x] **VLM 3D RL Feasibility Report & Budget Plan** (`docs/vlm_3d_rl_feasibility_report.md`)
- [x] **12 Atomic Blender Tools + Multi-Turn Env + 13-Field Trajectory Recorder** (`environment/`)
- [x] **Hard-Gated Geometric / Topological / Visual Evaluator** (`evaluator/`, verified Spearman $\rho = 1.0$)
- [ ] **Step 4**: 15 Hard-Surface Assets (12 Train / 3 Test) + 8-View Renders + Cold-Start Trajectories + `ms-swift` SFT/GRPO Configs
- [ ] **Step 5–7**: External 1× 80GB GPU Baseline, LoRA SFT, and Multi-Turn GRPO Training

## Quick Start

```bash
# 1. Install official Blender 4.2.23 LTS (non-root)
bash scripts/setup_env.sh

# 2. Verify Blender headless smoke test
python3 scripts/run_smoke_test.py

# 3. Run 12-tool environment & Evaluator integration test
python3 scripts/test_env_and_evaluator.py
```
