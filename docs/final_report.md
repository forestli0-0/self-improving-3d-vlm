# Self-Improving 3D Modeling VLM — Final Technical Report (Phases 1–3)

## 1. Executive Summary

This project built and verified an end-to-end **Self-Improving 3D Modeling Vision-Language Model** system from scratch using an open-weight VLM (**`Qwen/Qwen3-VL-8B-Instruct`**, Apache-2.0), a headless **Blender 4.2.23 LTS** execution environment with **12 composable atomic modeling tools**, an **`openai-agents`** multi-turn harness, an **anti-reward-hacking 3D geometric/topological Evaluator (v2)**, a **category-agnostic 3D geometric decomposition cold-start SFT pipeline**, and an **online Best-of-K Rejection Sampling Fine-Tuning (RFT)** self-improving loop.

All training and evaluation runs were executed on a single rented **NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB VRAM)** on AutoDL with a total compute spend of **~RMB 33**. Every Before vs. After comparison used the **exact same minimal Agent Harness**, the **exact same 12 atomic Blender tools** (zero hardcoded category templates), and the **exact same 3 unseen holdout test assets** (`icebreaker-ship`, `passenger-car-ferry`, `yellow-taxi-cab`).

### Headline Results (Strict Anti-Reward-Hacking Evaluator v2, Unseen Test Split)

| Metric | Base 8B | Cold-Start SFT-v5 | Self-Improved RFT-v1 | Base → SFT-v5 | Base → RFT-v1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Export Success Rate** | 33.3% (1/3) | **100.0% (3/3)** | **100.0% (3/3)** | +66.7% | +66.7% |
| **Mean Reward (v2)** | 0.0395 | **0.4755** | 0.4660 | **+0.4360 (12.0×)** | **+0.4265 (11.8×)** |
| **Mean Geometry Score (`r_geo`)** | 0.0795 | **0.5155** | 0.4927 | **+0.4360 (6.5×)** | **+0.4132 (6.2×)** |
| **Mean Topology Score (`r_topo`)** | 0.3333 | **1.0000** | **1.0000** | +0.6667 | +0.6667 |
| **Mean Turns** | 12.00 | 12.00 | **9.33** | 0.00 | **-2.67 turns** |

### Per-Asset Unseen Holdout Test Breakdown (Evaluator v2)

| Unseen Test Asset | Base 8B | SFT-v5 | RFT-v1 | Visual & Behavioral Notes |
| :--- | :---: | :---: | :---: | :--- |
| `icebreaker-ship` | -0.0400 | **0.3933** | 0.3373 | Learned upright pink/red segmented hull + dark superstructure; RFT-v1 streamlined hull but omitted tall upper mast. |
| `passenger-car-ferry` | -0.0400 | **0.6395** | 0.5250 | Learned upright light-blue segmented hull + deckhouse (vs. SFT-v4 toothpick at `0.1221`). |
| `yellow-taxi-cab` | 0.1986 | 0.3936 | **0.5357** | **+0.1421 gain from RFT-v1**: evolved from overhanging block to clear 3-box sedan silhouette (chassis + hood + centered cabin roof). |

---

## 2. System Architecture

```text
Reference Image (CC0 3D Asset Render)
        │
        ▼
Qwen3-VL-8B Policy (Base / LoRA SFT-v5 / LoRA RFT-v1 via ms-swift)
        │  Structured multi-turn tool calls (openai-agents SDK, max 12 turns)
        ▼
Headless Blender 4.2.23 LTS Env (12 atomic tools, per-turn .blend checkpoints)
        │  JSON tool observations + intermediate Cycles renders + final_model.glb
        ▼
Strict Evaluator v2 (Multiplicative Topology Gate × Geometry Score: Chamfer L1, F-score, BBox, Centroid)
        │
        ▼
Online Best-of-K RFT Rollout & Filter (48 multi-view rollouts -> Top-K + SFT Replay -> LoRA Update)
```

### Key Components
- **Dataset (`dataset/manifest.json`)**: 15 CC0 1.0 hard-surface 3D models (10 ships, 5 vehicles) from `mintdotgg/free-3d-models`, strictly split into **12 train / 3 holdout test** with 8-view Cycles renders (120 images total).
- **12 Atomic Blender Tools (`environment/tools/schema.py`, `environment/blender/worker.py`)**: `create_primitive`, `create_mesh`, `set_transform`, `extrude_face`, `bevel`, `boolean_difference`, `add_modifier`, `delete_object`, `inspect_mesh`, `get_scene_state`, `render_scene`, `export_model`.
- **Agent Harness (`agent/harness.py`)**: Built on `openai-agents` (`Agent`, `Runner.run`, `FunctionTool`, `ToolOutputImage`, `StopAtTools(stop_tool_names=["export_model"])`) with explicit `turn`/`max_turns` state in every tool response.
- **Anti-Reward-Hacking Evaluator v2 (`evaluator/reward/scorer.py`)**: Multiplicative topology gate (`topo_gate = 0.5 + 0.5 * r_topo`), steep Chamfer L1 decay (`exp(-5 * cd)`), BBox ratio penalty (`exp(-2.5 * bbox_err)`), and centroid offset penalty (`exp(-2.5 * centroid_err)`).
- **Category-Agnostic 3D Decomposition (`training/sft/generate_expert_trajectories.py`)**: Aligns glTF Y-up `(gx, gy, gz)` → Blender Z-up `(gx, -gz, gy)`, normalizes max extent to `2.0`, slices normalized surface point clouds into 3 vertical tiers with longitudinal base segmentation and 2D XY connected-component clustering, samples median RGB colors, and verifies every trajectory in real Blender (`mean v2 reward = 0.6647` across all 12 train assets, 5 parts / 7 turns per episode).
- **Online Self-Improving RFT (`training/rft/run_self_improving_rollout.py`)**: Runs `K=4` stochastic multi-view rollouts (`T=0.7`) per train asset (48 real Blender episodes), scores with Evaluator v2, selects top-K valid rollouts above threshold, mixes with cold-start replay buffer, and updates LoRA weights via `ms-swift`.

---

## 3. Iteration Log & Engineering Lessons Learned

1. **Tool-Calling Format Alignment (`sft_v1..v3` → `sft_v4`)**:
   - Early SFT runs (`sft_v1..v3`) scored 0% export rate because `<tool_call>` JSON was placed inside `role: "assistant"` instead of `ms-swift`'s native `role: "tool_call"` / `role: "tool_response"` schema, and eval observations lacked `turn`/`max_turns`. Fixing both immediately raised export rate from 33.3% → 66.7% (`sft_v4`) with 0 invalid calls.
2. **Catching Reward Hacking via Visual Audits (`sft_v4` → `Evaluator v2`)**:
   - Visual inspection of `sft_v4` GLBs revealed that a flat vertical red slab (`icebreaker-ship`) and a 100m flat blue toothpick (`passenger-car-ferry`) scored `0.4379` and `0.4126` under Evaluator v1 because v1 awarded `+0.30` additive points for any watertight mesh.
   - Upgrading to **Evaluator v2** (multiplicative topology gate + stricter geometry decay) immediately dropped those same degenerate meshes to **`0.1623`** and **`0.1221`**, closing the reward-hacking loophole.
3. **Coordinate Convention & Category-Agnostic Cold-Start (`sft_v5`)**:
   - Mapping glTF Y-up accurately to Blender Z-up and generating 24 verified 7-turn expert trajectories (`sft_expert_v5.jsonl`, mean v2 reward `0.6647`) drove `Qwen3-VL-8B-SFT-v5` to **100% export rate** and **`0.4755` mean v2 reward (12× over Base)** on unseen test assets, producing upright multi-part 3D ships and vehicles with reference-conditioned hull colors.
4. **Online Self-Improving RFT Diagnostics (`sft_v5` → `rft_v1`)**:
   - `rft_v1` reduced average episode length from **12.00 → 9.33 turns** (`-2.67` turns) at 100% export rate and lifted the weakest unseen asset (`yellow-taxi-cab`) by **`+0.1421`** (`0.3936 → 0.5357`), transforming its geometry into a recognizable 3-box sedan.
   - Overall mean reward stayed near parity (`0.4755 → 0.4660`) because accepting rollouts down to `--min-reward 0.42` (below the `0.6647` cold-start expert mean) diluted ship geometry quality, and positive-only RFT applies no negative gradient to suboptimal trajectories.

---

## 4. Recommended Next Steps (Future Work)

1. **Zero-Rollout DPO / GRPO**: Reuse the 48 scored trajectories in `experiments/rft_v1_rollouts/` to form `(chosen, rejected)` preference pairs per asset and train with `swift rlhf --rlhf_type dpo` (or online multi-turn GRPO) so the model receives explicit negative gradients against flat decks, missing upper structures, and dark upper-block colors.
2. **Richer Primitives & Multi-View Self-Correction**: Extend the category-agnostic decomposer to emit `bevel`, `cylinder`, and a post-`render_scene` corrective `set_transform` turn, plus brighten upper-tier albedo sampling to eliminate pitch-black upper blocks.
3. **Larger Holdout Benchmark**: Expand from 15 CC0 assets to 100+ diverse multi-category assets (furniture, architecture, machinery, vehicles, vessels) to reduce test-set variance and measure cross-category generalization.
