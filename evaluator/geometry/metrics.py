"""3D Geometry quality metrics: Chamfer Distance, F-score, BBox aspect ratio, and centroid error."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from scipy.spatial import cKDTree


def load_merged_mesh(path: str | Path) -> trimesh.Trimesh:
    loaded = trimesh.load(str(path), force="scene")
    if isinstance(loaded, trimesh.Trimesh):
        return loaded
    if isinstance(loaded, trimesh.Scene):
        geoms = [g for g in loaded.dump() if isinstance(g, trimesh.Trimesh) and len(g.faces) > 0]
        if not geoms:
            raise ValueError(f"No valid triangle meshes in {path}")
        return trimesh.util.concatenate(geoms)
    raise ValueError(f"Unsupported mesh type from {path}: {type(loaded)}")


def normalize_mesh(mesh: trimesh.Trimesh) -> tuple[trimesh.Trimesh, np.ndarray, float]:
    """Translate bbox center to origin and scale max extent to 2.0 (fits in [-1, 1]^3)."""
    m = mesh.copy()
    bmin, bmax = m.bounds
    center = 0.5 * (bmin + bmax)
    extents = bmax - bmin
    max_ext = float(np.max(extents))
    scale = 2.0 / max_ext if max_ext > 1e-8 else 1.0
    m.apply_translation(-center)
    m.apply_scale(scale)
    return m, center, scale


def sample_surface(mesh: trimesh.Trimesh, n_points: int = 4096, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pts, _ = trimesh.sample.sample_surface(mesh, n_points, seed=int(rng.integers(0, 1_000_000)))
    return np.asarray(pts, dtype=np.float64)


def compute_geometry_metrics(
    pred_path: str | Path,
    gt_path: str | Path,
    n_points: int = 4096,
    fscore_threshold: float = 0.05,
) -> dict[str, Any]:
    pred_raw = load_merged_mesh(pred_path)
    gt_raw = load_merged_mesh(gt_path)

    pred_norm, _, _ = normalize_mesh(pred_raw)
    gt_norm, _, _ = normalize_mesh(gt_raw)

    pts_pred = sample_surface(pred_norm, n_points=n_points, seed=42)
    pts_gt = sample_surface(gt_norm, n_points=n_points, seed=43)

    tree_pred = cKDTree(pts_pred)
    tree_gt = cKDTree(pts_gt)

    d_pred_to_gt, _ = tree_gt.query(pts_pred)
    d_gt_to_pred, _ = tree_pred.query(pts_gt)

    chamfer_l2 = float(np.mean(d_pred_to_gt**2) + np.mean(d_gt_to_pred**2))
    chamfer_l1 = float(0.5 * (np.mean(d_pred_to_gt) + np.mean(d_gt_to_pred)))

    precision = float(np.mean(d_pred_to_gt < fscore_threshold))
    recall = float(np.mean(d_gt_to_pred < fscore_threshold))
    fscore = float(2 * precision * recall / (precision + recall)) if (precision + recall) > 1e-8 else 0.0

    # BBox aspect ratio error (normalized extents sorted or aligned along X,Y,Z)
    pred_ext = pred_norm.bounds[1] - pred_norm.bounds[0]
    gt_ext = gt_norm.bounds[1] - gt_norm.bounds[0]
    bbox_ratio_error = float(np.mean(np.abs(pred_ext - gt_ext)))

    # Centroid offset in normalized space
    centroid_error = float(np.linalg.norm(pts_pred.mean(axis=0) - pts_gt.mean(axis=0)))

    return {
        "chamfer_l1": round(chamfer_l1, 5),
        "chamfer_l2": round(chamfer_l2, 5),
        "fscore": round(fscore, 5),
        "precision": round(precision, 5),
        "recall": round(recall, 5),
        "bbox_ratio_error": round(bbox_ratio_error, 5),
        "centroid_error": round(centroid_error, 5),
    }
