"""Multi-view visual evaluation metrics (Silhouette IoU and foreground RGB similarity)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np


def _load_rgba(path: str | Path, size: tuple[int, int] = (256, 256)) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
    elif img.shape[2] == 3:
        alpha = np.full((size[1], size[0], 1), 255, dtype=np.uint8)
        img = np.concatenate([img, alpha], axis=2)
    return img


def compute_silhouette_iou(pred_img_path: str | Path, gt_img_path: str | Path) -> float:
    pred = _load_rgba(pred_img_path)
    gt = _load_rgba(gt_img_path)

    mask_pred = pred[:, :, 3] > 16
    mask_gt = gt[:, :, 3] > 16

    union = np.logical_or(mask_pred, mask_gt).sum()
    if union == 0:
        return 0.0
    inter = np.logical_and(mask_pred, mask_gt).sum()
    return float(inter / union)


def compute_multiview_visual_metrics(
    pred_views: dict[str, str | Path],
    gt_views: dict[str, str | Path],
) -> dict[str, Any]:
    common = sorted(set(pred_views.keys()) & set(gt_views.keys()))
    if not common:
        return {"mean_silhouette_iou": 0.0, "per_view_iou": {}}
    per_view = {v: round(compute_silhouette_iou(pred_views[v], gt_views[v]), 5) for v in common}
    return {
        "mean_silhouette_iou": round(float(np.mean(list(per_view.values()))), 5),
        "per_view_iou": per_view,
    }
