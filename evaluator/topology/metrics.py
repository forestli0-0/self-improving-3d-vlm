"""Mesh topology and structural integrity metrics."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from evaluator.geometry.metrics import load_merged_mesh


def compute_topology_metrics(mesh_path: str | Path) -> dict[str, Any]:
    mesh = load_merged_mesh(mesh_path)
    n_verts = int(len(mesh.vertices))
    n_faces = int(len(mesh.faces))

    # Count edge incidences (manifold closed edge appears twice; boundary=1; non-manifold>2)
    edges = np.sort(mesh.edges_sorted, axis=1)
    edge_counts = Counter(map(tuple, edges.tolist()))
    total_unique_edges = max(1, len(edge_counts))
    non_manifold_edges = sum(1 for c in edge_counts.values() if c > 2)
    boundary_edges = sum(1 for c in edge_counts.values() if c == 1)

    components = mesh.split(only_watertight=False)
    n_components = len(components)

    # Degenerate zero-area faces
    areas = mesh.area_faces
    degenerate_faces = int(np.sum(areas < 1e-10))

    return {
        "vertices": n_verts,
        "faces": n_faces,
        "unique_edges": total_unique_edges,
        "non_manifold_edges": int(non_manifold_edges),
        "non_manifold_ratio": round(non_manifold_edges / total_unique_edges, 5),
        "boundary_edges": int(boundary_edges),
        "degenerate_faces": degenerate_faces,
        "connected_components": int(n_components),
        "is_winding_consistent": bool(mesh.is_winding_consistent),
    }
