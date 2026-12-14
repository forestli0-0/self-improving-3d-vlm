"""Render 8 standardized viewpoints (every 45 deg azimuth) for CC0 GLB assets in dataset/manifest.json.

Usage:
  blender --background --factory-startup --python scripts/render_dataset_views.py -- \
      --manifest dataset/manifest.json --out-dir dataset/images --resolution 384 --samples 16 --limit 2
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=str, default="dataset/manifest.json")
    p.add_argument("--out-dir", type=str, default="dataset/images")
    p.add_argument("--resolution", type=int, default=384)
    p.add_argument("--samples", type=int, default=16)
    p.add_argument("--limit", type=int, default=0, help="0 = render all assets")
    p.add_argument("--asset-ids", type=str, default="", help="Comma-separated subset of asset_ids")
    p.add_argument("--device", type=str, default="CPU", choices=["CPU", "GPU"])
    return p.parse_args(argv)


def setup_scene(res: int, samples: int, device: str) -> bpy.types.Object:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene

    world = bpy.data.worlds.new("RenderWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.92, 0.94, 0.96, 1.0)
        bg.inputs["Strength"].default_value = 0.85

    # 3-point studio lighting
    sun_d = bpy.data.lights.new("SunKey", type="SUN")
    sun_d.energy = 2.6
    sun_o = bpy.data.objects.new("SunKey", sun_d)
    bpy.context.collection.objects.link(sun_o)
    sun_o.rotation_euler = (math.radians(50), math.radians(15), math.radians(-35))

    fill_d = bpy.data.lights.new("SunFill", type="SUN")
    fill_d.energy = 1.0
    fill_o = bpy.data.objects.new("SunFill", fill_d)
    bpy.context.collection.objects.link(fill_o)
    fill_o.rotation_euler = (math.radians(35), math.radians(-20), math.radians(145))

    cam_d = bpy.data.cameras.new("OrbitCam")
    cam_d.lens = 48.0
    cam_o = bpy.data.objects.new("OrbitCam", cam_d)
    bpy.context.collection.objects.link(cam_o)
    scene.camera = cam_o

    scene.render.engine = "CYCLES"
    scene.cycles.device = device
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.max_bounces = 3
    scene.render.resolution_x = res
    scene.render.resolution_y = res
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    return cam_o


def compute_bounds(meshes: list[bpy.types.Object]) -> tuple[Vector, Vector]:
    pts = [o.matrix_world @ Vector(c) for o in meshes for c in o.bound_box]
    bmin = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    bmax = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    return bmin, bmax


def render_asset_8_views(glb_path: Path, asset_out_dir: Path, res: int, samples: int, device: str) -> list[str]:
    cam = setup_scene(res, samples, device)
    bpy.ops.import_scene.gltf(filepath=str(glb_path))
    bpy.context.view_layer.update()

    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    bmin, bmax = compute_bounds(meshes)
    center = (bmin + bmax) * 0.5
    radius = max(0.25, (bmax - bmin).length * 0.5)
    dist = radius * 2.55
    elev = math.radians(22.0)

    asset_out_dir.mkdir(parents=True, exist_ok=True)
    rendered = []
    for deg in range(0, 360, 45):
        az = math.radians(deg)
        cam.location = center + Vector((
            dist * math.cos(elev) * math.cos(az),
            dist * math.cos(elev) * math.sin(az),
            dist * math.sin(elev),
        ))
        cam.rotation_euler = (center - cam.location).to_track_quat("-Z", "Y").to_euler()
        out_png = asset_out_dir / f"view_{deg:03d}.png"
        bpy.context.scene.render.filepath = str(out_png)
        bpy.ops.render.render(write_still=True)
        rendered.append(str(out_png))
    return rendered


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parent.parent
    manifest_path = (repo_root / args.manifest).resolve()
    out_root = (repo_root / args.out_dir).resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assets = manifest["assets"]
    if args.asset_ids:
        wanted = set(x.strip() for x in args.asset_ids.split(",") if x.strip())
        assets = [a for a in assets if a["asset_id"] in wanted]
    if args.limit > 0:
        assets = assets[: args.limit]

    for a in assets:
        glb_path = (repo_root / a["glb_path"]).resolve()
        asset_dir = out_root / a["asset_id"]
        print(f"[RENDER] {a['asset_id']} (8 views @ {args.resolution}px, {args.samples} samples)...", flush=True)
        views = render_asset_8_views(glb_path, asset_dir, args.resolution, args.samples, args.device)
        print(f"  -> saved {len(views)} views to {asset_dir}", flush=True)


if __name__ == "__main__":
    main()
