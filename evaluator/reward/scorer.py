"""Hard-gated composite reward scorer for VLM 3D Modeling RL (v2 — anti-reward-hacking).

Key v2 anti-hacking design:
  - Topology (`r_topo`) is a multiplicative quality gate in [0.5, 1.0], NEVER a free
    additive bonus (prevents flat slabs / raw cubes from scoring 0.30+ for free).
  - Stronger BBox aspect-ratio and Chamfer penalties inside `r_geo` so stretched
    100m toothpicks or vertical walls are heavily penalized.
  - Formula:
      If multi-view visual renders supplied:
        R_main = (0.55 * r_geo + 0.45 * r_vis) * (0.5 + 0.5 * r_topo)
      Else:
        R_main = r_geo * (0.5 + 0.5 * r_topo)
      R_total = I(export_ok and non_empty) * R_main + R_eff
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from evaluator.geometry.metrics import compute_geometry_metrics
from evaluator.rendering.metrics import compute_multiview_visual_metrics
from evaluator.topology.metrics import compute_topology_metrics


def score_episode(
    pred_glb: str | Path | None,
    gt_glb: str | Path,
    pred_views: dict[str, str | Path] | None = None,
    gt_views: dict[str, str | Path] | None = None,
    invalid_tool_calls: int = 0,
    total_turns: int = 1,
    max_turns: int = 12,
) -> dict[str, Any]:
    # Efficiency shaping term in [-0.30, 0.0]
    r_eff = max(-0.30, -0.05 * invalid_tool_calls - 0.005 * max(0, total_turns - 4))

    if pred_glb is None or not Path(pred_glb).exists() or Path(pred_glb).stat().st_size < 100:
        return {
            "export_ok": False,
            "r_geo": 0.0,
            "r_vis": 0.0,
            "r_topo": 0.0,
            "r_eff": round(r_eff, 5),
            "reward": round(r_eff, 5),
            "metrics": {},
        }

    try:
        geo = compute_geometry_metrics(pred_glb, gt_glb)
        topo = compute_topology_metrics(pred_glb)
    except Exception as exc:
        return {
            "export_ok": False,
            "error": str(exc),
            "r_geo": 0.0,
            "r_vis": 0.0,
            "r_topo": 0.0,
            "r_eff": round(r_eff, 5),
            "reward": round(r_eff, 5),
            "metrics": {},
        }

    # Strict Geometry sub-score in [0, 1]
    cd_score = math.exp(-5.0 * geo["chamfer_l1"])
    bbox_score = math.exp(-2.5 * geo["bbox_ratio_error"])
    centroid_score = math.exp(-2.5 * geo["centroid_error"])
    r_geo = (
        0.40 * geo["fscore"]
        + 0.30 * cd_score
        + 0.20 * bbox_score
        + 0.10 * centroid_score
    )

    # Topology quality gate in [0, 1] (multiplicative, not free additive points)
    nm_penalty = min(1.0, topo["non_manifold_ratio"] * 5.0)
    deg_penalty = min(0.5, topo["degenerate_faces"] / max(1, topo["faces"]))
    face_ok = 1.0 if 24 <= topo["faces"] <= 50000 else 0.5
    r_topo = max(0.0, (1.0 - 0.5 * nm_penalty - 0.3 * deg_penalty) * face_ok)
    topo_gate = 0.5 + 0.5 * r_topo

    # Visual sub-score in [0, 1] if multi-view renders supplied
    has_vis = bool(pred_views and gt_views)
    if has_vis:
        vis = compute_multiview_visual_metrics(pred_views, gt_views)  # type: ignore[arg-type]
        r_vis = vis["mean_silhouette_iou"]
        main_score = (0.55 * r_geo + 0.45 * r_vis) * topo_gate
    else:
        vis = {}
        r_vis = 0.0
        main_score = r_geo * topo_gate

    r_total = main_score + r_eff
    return {
        "export_ok": True,
        "r_geo": round(r_geo, 5),
        "r_vis": round(r_vis, 5),
        "r_topo": round(r_topo, 5),
        "r_eff": round(r_eff, 5),
        "reward": round(r_total, 5),
        "metrics": {
            "geometry": geo,
            "topology": topo,
            "visual": vis,
        },
    }
