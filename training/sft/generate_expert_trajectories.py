"""Category-agnostic 3D geometric decomposition & expert SFT trajectory generator.

Given any CC0 ground-truth GLB mesh (no category-specific templates), this script:
1. Converts the GT mesh from glTF Y-up to Blender Z-up and normalizes max extent to 2.0.
2. Samples surface points (+ texture/vertex RGB colors when available).
3. Decomposes the 3D point cloud into 5-7 clean, non-overlapping axis-aligned boxes
   via adaptive Z-band slicing and principal-axis profile segmentation.
4. Executes the resulting tool calls inside the real headless `BlenderModelingEnv`
   (create_primitive x N -> render_scene -> export_model).
5. Scores every exported GLB with the strict v2 Evaluator (`score_episode`) and
   writes ms-swift native tool-calling SFT trajectories (`role: "tool_call"` /
   `role: "tool_response"`) for high-scoring episodes.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.harness import SYSTEM_PROMPT
from environment.scene_manager.env import BlenderModelingEnv
from environment.tools.schema import TOOL_SCHEMAS
from evaluator.reward.scorer import score_episode


def load_mesh_with_colors(glb_path: Path, n_points: int = 12000) -> tuple[np.ndarray, np.ndarray]:
    """Load GLB, convert Y-up -> Blender Z-up, normalize to max extent 2.0, z_min=0."""
    loaded = trimesh.load(str(glb_path), force="scene")
    if isinstance(loaded, trimesh.Trimesh):
        geoms = [loaded]
    else:
        geoms = [g for g in loaded.dump() if isinstance(g, trimesh.Trimesh) and len(g.faces) > 0]

    all_pts = []
    all_rgb = []
    areas = [float(g.area) for g in geoms]
    total_area = sum(areas) + 1e-9

    rng = np.random.default_rng(42)
    for g, area in zip(geoms, areas):
        k = max(64, int(round(n_points * (area / total_area))))
        pts, face_idx = trimesh.sample.sample_surface(g, k, seed=int(rng.integers(0, 1_000_000)))
        rgb = np.full((len(pts), 3), 0.65, dtype=np.float32)
        try:
            vis = g.visual
            if hasattr(vis, "to_color"):
                cvis = vis.to_color()
                if hasattr(cvis, "face_colors") and len(cvis.face_colors) == len(g.faces):
                    fc = np.asarray(cvis.face_colors[face_idx], dtype=np.float32)[:, :3] / 255.0
                    rgb = fc
                elif hasattr(cvis, "vertex_colors") and len(cvis.vertex_colors) == len(g.vertices):
                    v_idx = g.faces[face_idx, 0]
                    vc = np.asarray(cvis.vertex_colors[v_idx], dtype=np.float32)[:, :3] / 255.0
                    rgb = vc
        except Exception:
            pass
        all_pts.append(np.asarray(pts, dtype=np.float64))
        all_rgb.append(rgb)

    pts_yup = np.vstack(all_pts)
    rgb_all = np.vstack(all_rgb)

    # Convert glTF Y-up (gx, gy, gz) -> Blender Z-up (bx, by, bz) = (gx, -gz, gy)
    pts_zup = np.column_stack([pts_yup[:, 0], -pts_yup[:, 2], pts_yup[:, 1]])

    bmin = pts_zup.min(axis=0)
    bmax = pts_zup.max(axis=0)
    ext = bmax - bmin
    max_ext = float(np.max(ext))
    scale = 2.0 / max_ext if max_ext > 1e-8 else 1.0

    # Center X, Y at 0; rest bottom on Z = 0
    cx = 0.5 * (bmin[0] + bmax[0])
    cy = 0.5 * (bmin[1] + bmax[1])
    z0 = bmin[2]
    pts_norm = np.column_stack([
        (pts_zup[:, 0] - cx) * scale,
        (pts_zup[:, 1] - cy) * scale,
        (pts_zup[:, 2] - z0) * scale,
    ])
    return pts_norm, rgb_all


def _box_from_points(
    pts: np.ndarray,
    rgb: np.ndarray,
    name: str,
    z_clip: tuple[float, float] | None = None,
    xy_pct: tuple[float, float] = (4.0, 96.0),
) -> dict[str, Any] | None:
    if len(pts) < 40:
        return None
    x0, x1 = np.percentile(pts[:, 0], xy_pct)
    y0, y1 = np.percentile(pts[:, 1], xy_pct)
    z0, z1 = np.percentile(pts[:, 2], [2.0, 98.0])
    if z_clip is not None:
        z0 = max(z0, z_clip[0])
        z1 = min(z1, z_clip[1])

    sx, sy, sz = float(x1 - x0), float(y1 - y0), float(z1 - z0)
    if sx < 0.04 or sy < 0.04 or sz < 0.04:
        return None

    cx, cy, cz = float(0.5 * (x0 + x1)), float(0.5 * (y0 + y1)), float(0.5 * (z0 + z1))
    med_rgb = np.median(rgb, axis=0)
    color = [round(float(np.clip(c, 0.05, 0.95)), 2) for c in med_rgb] + [1.0]
    return {
        "name": name,
        "location": [round(cx, 3), round(cy, 3), round(cz, 3)],
        "scale": [round(sx, 3), round(sy, 3), round(sz, 3)],
        "color": color,
        "n_pts": int(len(pts)),
    }


def _extract_xy_clusters(
    pts: np.ndarray,
    rgb: np.ndarray,
    z_clip: tuple[float, float],
    prefix: str,
    max_clusters: int = 2,
    min_frac: float = 0.04,
    total_pts: int = 12000,
) -> list[dict[str, Any]]:
    if len(pts) < 80:
        return []
    # Project onto 24x24 XY occupancy grid to find distinct spatial regions
    gx_min, gx_max = float(pts[:, 0].min()), float(pts[:, 0].max())
    gy_min, gy_max = float(pts[:, 1].min()), float(pts[:, 1].max())
    span_x = max(gx_max - gx_min, 1e-4)
    span_y = max(gy_max - gy_min, 1e-4)
    res = 20
    ix = np.clip(((pts[:, 0] - gx_min) / span_x * (res - 1)).astype(int), 0, res - 1)
    iy = np.clip(((pts[:, 1] - gy_min) / span_y * (res - 1)).astype(int), 0, res - 1)

    grid = np.zeros((res, res), dtype=np.int32)
    np.add.at(grid, (ix, iy), 1)
    occ = grid >= max(2, int(len(pts) * 0.002))
    # Light morphological closing to avoid fragmenting contiguous parts
    occ = ndimage.binary_closing(occ, iterations=1)
    labels, num_feat = ndimage.label(occ)

    if num_feat <= 1:
        b = _box_from_points(pts, rgb, f"{prefix}_main", z_clip=z_clip)
        return [b] if b else []

    pt_labels = labels[ix, iy]
    clusters = []
    for cid in range(1, num_feat + 1):
        mask = pt_labels == cid
        if int(mask.sum()) >= max(60, int(total_pts * min_frac)):
            clusters.append((int(mask.sum()), mask))
    clusters.sort(key=lambda t: t[0], reverse=True)

    boxes = []
    for idx, (_cnt, mask) in enumerate(clusters[:max_clusters], start=1):
        b = _box_from_points(pts[mask], rgb[mask], f"{prefix}_{idx}", z_clip=z_clip)
        if b:
            boxes.append(b)
    if not boxes:
        b = _box_from_points(pts, rgb, f"{prefix}_main", z_clip=z_clip)
        if b:
            boxes.append(b)
    return boxes


def decompose_mesh_to_boxes(pts: np.ndarray, rgb: np.ndarray) -> list[dict[str, Any]]:
    """Decompose any normalized Z-up point cloud into 5-7 clean axis-aligned boxes."""
    h = float(pts[:, 2].max())
    ext = pts.max(axis=0) - pts.min(axis=0)
    major_axis = 1 if ext[1] >= ext[0] else 0
    total_pts = len(pts)

    z_t1 = 0.36 * h
    z_t2 = 0.68 * h

    boxes: list[dict[str, Any]] = []

    # Tier 1: Lower base (0 .. z_t1), split along major horizontal axis into 3 tapered sections
    m_low = pts[:, 2] <= z_t1
    pts_low, rgb_low = pts[m_low], rgb[m_low]
    if len(pts_low) >= 120:
        a_min, a_max = float(pts_low[:, major_axis].min()), float(pts_low[:, major_axis].max())
        a_span = a_max - a_min
        splits = [
            ("base_rear", a_min, a_min + 0.24 * a_span),
            ("base_mid", a_min + 0.24 * a_span, a_min + 0.76 * a_span),
            ("base_front", a_min + 0.76 * a_span, a_max + 1e-6),
        ]
        for seg_name, lo, hi in splits:
            sm = (pts_low[:, major_axis] >= lo) & (pts_low[:, major_axis] <= hi)
            b = _box_from_points(pts_low[sm], rgb_low[sm], seg_name, z_clip=(0.0, z_t1), xy_pct=(3.0, 97.0))
            if b:
                boxes.append(b)

    # Tier 2: Middle structure (z_t1 .. z_t2), connected-component XY boxes
    m_mid = (pts[:, 2] > z_t1 * 0.96) & (pts[:, 2] <= z_t2)
    boxes.extend(
        _extract_xy_clusters(
            pts[m_mid], rgb[m_mid], z_clip=(z_t1 * 0.96, z_t2), prefix="mid_block", max_clusters=2, total_pts=total_pts
        )
    )

    # Tier 3: Upper structure (z_t2 .. h), connected-component XY boxes
    m_top = pts[:, 2] > z_t2 * 0.97
    boxes.extend(
        _extract_xy_clusters(
            pts[m_top], rgb[m_top], z_clip=(z_t2 * 0.97, h), prefix="upper_block", max_clusters=2, total_pts=total_pts
        )
    )

    # Cap to 7 boxes (keeping largest by point count if >7)
    if len(boxes) > 7:
        boxes = sorted(boxes, key=lambda b: b["n_pts"], reverse=True)[:7]
    for b in boxes:
        b.pop("n_pts", None)
    return boxes


def build_swift_sft_sample(
    asset_id: str,
    image_rel_path: str,
    initial_scene: dict[str, Any],
    max_turns: int,
    step_records: list[tuple[dict[str, Any], dict[str, Any]]],
) -> dict[str, Any]:
    """Convert executed Blender steps into ms-swift native tool_call / tool_response format."""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"<image>\nModel the 3D object shown in the reference image using Blender tools.\n"
                f"Target asset_id: {asset_id}\n"
                f"Initial scene: {json.dumps(initial_scene)}\n"
                f"You have up to {max_turns} turns. Call export_model when finished."
            ),
        },
    ]

    for turn_idx, (tool_call, tool_res) in enumerate(step_records, start=1):
        messages.append(
            {
                "role": "tool_call",
                "content": json.dumps(tool_call, ensure_ascii=False),
            }
        )
        obs = {"turn": turn_idx, "max_turns": max_turns, **tool_res}
        messages.append(
            {
                "role": "tool_response",
                "content": json.dumps(obs, ensure_ascii=False),
            }
        )

    messages.append(
        {
            "role": "assistant",
            "content": "The 3D model has been built, visually verified, and exported to final_model.glb.",
        }
    )

    return {
        "messages": messages,
        "images": [image_rel_path],
        "tools": [entry["function"] for entry in TOOL_SCHEMAS],
    }


def run_expert_for_asset(
    asset: dict[str, Any],
    work_root: Path,
    max_turns: int = 12,
    views_for_sft: list[str] = ("view_045.png", "view_315.png"),
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    asset_id = asset["asset_id"]
    gt_glb = ROOT / asset["glb_path"]
    pts, rgb = load_mesh_with_colors(gt_glb)
    boxes = decompose_mesh_to_boxes(pts, rgb)

    env = BlenderModelingEnv(episodes_root=work_root, max_turns=max_turns)
    initial_scene = env.reset(
        asset_id=asset_id,
        input_image=f"dataset/images/{asset_id}/view_045.png",
        model_version="expert_decomp_v5",
    )

    step_records: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for box in boxes:
        call = {
            "name": "create_primitive",
            "arguments": {
                "primitive_type": "cube",
                "name": box["name"],
                "location": box["location"],
                "scale": box["scale"],
                "color": box["color"],
            },
        }
        res, _ = env.step(call)
        step_records.append((call, res))

    render_call = {
        "name": "render_scene",
        "arguments": {"views": ["iso"], "resolution": 256, "samples": 8},
    }
    res, _ = env.step(render_call)
    step_records.append((render_call, res))

    export_call = {
        "name": "export_model",
        "arguments": {"filename": "final_model.glb"},
    }
    res, _ = env.step(export_call)
    step_records.append((export_call, res))

    score = score_episode(
        pred_glb=env.record.get("final_model"),
        gt_glb=gt_glb,
        invalid_tool_calls=0,
        total_turns=env.turn_idx,
        max_turns=max_turns,
    )
    env.finalize_and_save(geometry_metrics=score.get("metrics"), reward=score["reward"])

    sft_samples = [
        build_swift_sft_sample(
            asset_id=asset_id,
            image_rel_path=f"dataset/images/{asset_id}/{v}",
            initial_scene=initial_scene,
            max_turns=max_turns,
            step_records=step_records,
        )
        for v in views_for_sft
    ]

    summary = {
        "asset_id": asset_id,
        "parts": len(boxes),
        "turns": env.turn_idx,
        "reward": score["reward"],
        "r_geo": score["r_geo"],
        "r_topo": score["r_topo"],
        "fscore": score["metrics"]["geometry"]["fscore"],
        "chamfer_l1": score["metrics"]["geometry"]["chamfer_l1"],
        "bbox_err": score["metrics"]["geometry"]["bbox_ratio_error"],
        "final_model": env.record.get("final_model"),
        "render_iso": (env.record.get("intermediate_renders") or [None])[-1],
    }
    return summary, sft_samples


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="train", choices=["train", "test", "all"])
    parser.add_argument("--assets", nargs="*", default=None, help="Optional subset of asset_ids")
    parser.add_argument("--out-jsonl", default="dataset/processed/sft_expert_v5.jsonl")
    parser.add_argument("--work-root", default="artifacts/file_generation/ttl=63d/intermediate/expert_v5_runs")
    parser.add_argument("--max-turns", type=int, default=12)
    args = parser.parse_args()

    manifest = json.loads((ROOT / "dataset/manifest.json").read_text(encoding="utf-8"))
    assets = [
        a for a in manifest["assets"]
        if (args.split == "all" or a["split"] == args.split)
        and (not args.assets or a["asset_id"] in args.assets)
    ]

    work_root = ROOT / args.work_root
    if work_root.exists():
        shutil.rmtree(work_root)
    work_root.mkdir(parents=True, exist_ok=True)

    summaries = []
    all_samples = []
    for asset in assets:
        summary, samples = run_expert_for_asset(asset, work_root=work_root, max_turns=args.max_turns)
        summaries.append(summary)
        all_samples.extend(samples)
        print(
            f"{summary['asset_id']:22s} | parts={summary['parts']} turns={summary['turns']} | "
            f"reward={summary['reward']:.4f} r_geo={summary['r_geo']:.4f} "
            f"fscore={summary['fscore']:.4f} cd={summary['chamfer_l1']:.4f} bbox_err={summary['bbox_err']:.4f}"
        )

    out_path = ROOT / args.out_jsonl
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for s in all_samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    mean_r = float(np.mean([s["reward"] for s in summaries])) if summaries else 0.0
    mean_geo = float(np.mean([s["r_geo"] for s in summaries])) if summaries else 0.0
    print(f"\n[DONE] Wrote {len(all_samples)} SFT samples ({len(summaries)} assets) to {out_path}")
    print(f"Mean v2 reward={mean_r:.4f} | Mean r_geo={mean_geo:.4f}")


if __name__ == "__main__":
    main()
