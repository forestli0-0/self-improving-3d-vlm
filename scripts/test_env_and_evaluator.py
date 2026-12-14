"""End-to-end integration test for Step 2 (12 atomic Blender tools + 13-field trajectory)
and Step 3 (Geometry/Topology/Visual Evaluator & Reward monotonicity check).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from environment.scene_manager.env import BlenderModelingEnv
from evaluator.reward.scorer import score_episode


def main() -> None:
    gt_glb = REPO_ROOT / "experiments" / "smoke_test" / "ship_model.glb"
    assert gt_glb.exists(), f"Missing ground truth GLB: {gt_glb}"

    test_root = REPO_ROOT / "experiments" / "env_eval_test"
    env = BlenderModelingEnv(episodes_root=test_root, max_turns=16)

    # --- Test 1: Exercise all 12 atomic tools in a single multi-turn episode ---
    env.reset(
        asset_id="ship_demo_001",
        input_image="experiments/smoke_test/ship_render.png",
        model_version="unit_test_v0",
        episode_id="ep_all_12_tools",
    )

    actions = [
        ("create_primitive", {"primitive_type": "cube", "name": "HullBase", "location": [0, 0, 0.5], "scale": [4.0, 1.4, 0.8], "color": [0.1, 0.2, 0.4]}),
        ("extrude_face", {"name": "HullBase", "selector": "front", "distance": 1.2, "scale_factor": 0.25}),
        ("bevel", {"name": "HullBase", "width": 0.08, "segments": 2}),
        ("create_mesh", {
            "name": "DeckBlock",
            "vertices": [[-1, -0.5, 0.9], [1, -0.5, 0.9], [1, 0.5, 0.9], [-1, 0.5, 0.9], [-1, -0.5, 1.5], [1, -0.5, 1.5], [1, 0.5, 1.5], [-1, 0.5, 1.5]],
            "faces": [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]],
            "color": [0.85, 0.85, 0.85],
        }),
        ("create_primitive", {"primitive_type": "cylinder", "name": "CutterHole", "location": [0.0, 0.0, 1.2], "scale": [0.4, 0.4, 1.0]}),
        ("boolean_difference", {"target": "DeckBlock", "cutter": "CutterHole", "delete_cutter": True}),
        ("create_primitive", {"primitive_type": "cylinder", "name": "Funnel", "location": [-1.2, 0.0, 1.8], "scale": [0.35, 0.35, 0.9], "color": [0.7, 0.1, 0.1]}),
        ("set_transform", {"name": "Funnel", "rotation": [0, -10, 0]}),
        ("add_modifier", {"name": "Funnel", "modifier_type": "SUBSURF", "params": {"levels": 1}, "apply": True}),
        ("create_primitive", {"primitive_type": "sphere", "name": "TempObj", "location": [5, 5, 5]}),
        ("delete_object", {"name": "TempObj"}),
        ("inspect_mesh", {"name": "HullBase"}),
        ("get_scene_state", {}),
        ("render_scene", {"views": ["iso"], "resolution": 256, "samples": 8}),
        ("export_model", {"filename": "pred_ship.glb"}),
    ]

    for idx, (tool_name, tool_args) in enumerate(actions, start=1):
        res, done = env.step({"name": tool_name, "arguments": tool_args}, assistant_thought=f"Step {idx}: {tool_name}")
        assert res.get("ok"), f"Tool {tool_name} failed: {res}"
        print(f"  [Turn {idx:02d}] {tool_name:20s} -> OK ({res.get('elapsed_sec')}s)")
        if done:
            break

    pred_glb = Path(env.record["final_model"])
    eval_res = score_episode(pred_glb=pred_glb, gt_glb=gt_glb, total_turns=env.turn_idx)
    traj_path = env.finalize_and_save(geometry_metrics=eval_res["metrics"], reward=eval_res["reward"])

    # Verify all 13 required trajectory fields exist
    required_13 = [
        "episode_id", "asset_id", "input_image", "initial_scene",
        "observation_history", "action_history", "tool_results",
        "intermediate_renders", "final_model", "geometry_metrics",
        "reward", "termination_reason", "model_version",
    ]
    saved_traj = json.loads(traj_path.read_text(encoding="utf-8"))
    for k in required_13:
        assert k in saved_traj, f"Missing required trajectory field: {k}"
    print(f"[PASS] All 12 tools executed & 13-field trajectory saved to {traj_path}")

    # --- Test 2: Evaluator monotonicity check (Exact > Constructed Ship > Rough Cube > Missing Export) ---
    # Create a rough single-cube baseline GLB
    env2 = BlenderModelingEnv(episodes_root=test_root, max_turns=4)
    env2.reset(asset_id="ship_demo_001", input_image="experiments/smoke_test/ship_render.png", episode_id="ep_rough_cube")
    env2.step({"name": "create_primitive", "arguments": {"primitive_type": "cube", "name": "JustACube", "scale": [1, 1, 1]}})
    res_cube, _ = env2.step({"name": "export_model", "arguments": {"filename": "rough_cube.glb"}})
    cube_glb = Path(res_cube["data"]["glb_path"])

    s_exact = score_episode(pred_glb=gt_glb, gt_glb=gt_glb, total_turns=4)
    s_ship = eval_res
    s_cube = score_episode(pred_glb=cube_glb, gt_glb=gt_glb, total_turns=2)
    s_empty = score_episode(pred_glb=None, gt_glb=gt_glb, invalid_tool_calls=2, total_turns=4)

    ranking = [
        ("exact_gt", s_exact["reward"]),
        ("procedural_ship", s_ship["reward"]),
        ("rough_cube", s_cube["reward"]),
        ("failed_export", s_empty["reward"]),
    ]
    print("\n=== Reward Calibration Monotonicity Check ===")
    for name, score in ranking:
        print(f"  {name:18s}: reward = {score:.5f}")

    scores = [x[1] for x in ranking]
    human_order = [4, 3, 2, 1]
    rho, _ = spearmanr(human_order, scores)
    print(f"  Spearman rho = {rho:.4f}")
    assert scores[0] > scores[1] > scores[2] > scores[3], f"Reward ordering broken: {ranking}"
    print("[PASS] Evaluator reward ranking is strictly monotonic (rho = 1.0)!")


if __name__ == "__main__":
    main()
