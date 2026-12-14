"""Render bright white-background studio isometric previews of generated GLB files."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

BLENDER_SCRIPT = r"""
import math, sys, bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
glb_path, out_png = argv[0], argv[1]
res = int(argv[2]) if len(argv) > 2 else 512

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=glb_path)

meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
if not meshes:
    raise RuntimeError(f"No mesh objects in {glb_path}")

# Compute combined world bbox
mins = Vector((1e9, 1e9, 1e9))
maxs = Vector((-1e9, -1e9, -1e9))
for obj in meshes:
    for corner in obj.bound_box:
        w = obj.matrix_world @ Vector(corner)
        mins.x, mins.y, mins.z = min(mins.x, w.x), min(mins.y, w.y), min(mins.z, w.z)
        maxs.x, maxs.y, maxs.z = max(maxs.x, w.x), max(maxs.y, w.y), max(maxs.z, w.z)

center = 0.5 * (mins + maxs)
extent = max((maxs - mins).length, 0.5)

scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
scene.cycles.samples = 16
scene.render.resolution_x = res
scene.render.resolution_y = res
scene.render.image_settings.file_format = "PNG"

world = bpy.data.worlds.new("StudioWorld")
scene.world = world
world.use_nodes = True
bg = world.node_tree.nodes.get("Background")
if bg:
    bg.inputs[0].default_value = (0.95, 0.96, 0.98, 1.0)
    bg.inputs[1].default_value = 1.1

key_data = bpy.data.lights.new("KeySun", type="SUN")
key_data.energy = 3.0
key = bpy.data.objects.new("KeySun", key_data)
scene.collection.objects.link(key)
key.rotation_euler = (math.radians(50), math.radians(15), math.radians(35))

cam_data = bpy.data.cameras.new("Cam")
cam = bpy.data.objects.new("Cam", cam_data)
scene.collection.objects.link(cam)
scene.camera = cam
cam.location = center + Vector((1.0, -1.0, 0.75)).normalized() * (extent * 1.6)
cam.rotation_euler = (center - cam.location).to_track_quat("-Z", "Y").to_euler()

scene.render.filepath = out_png
bpy.ops.render.render(write_still=True)
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-dir", required=True, help="Experiment directory containing episodes.jsonl")
    parser.add_argument("--resolution", type=int, default=512)
    args = parser.parse_args()

    blender = shutil.which("blender") or str(Path.home() / ".local/bin/blender")
    exp_dir = Path(args.exp_dir)
    previews_dir = exp_dir / "previews"
    previews_dir.mkdir(parents=True, exist_ok=True)

    import json
    ep_jsonl = exp_dir / "episodes.jsonl"
    if not ep_jsonl.exists():
        sys.exit(f"Not found: {ep_jsonl}")

    script_tmp = previews_dir / "_render_tmp.py"
    script_tmp.write_text(BLENDER_SCRIPT, encoding="utf-8")

    for line in ep_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        ep = json.loads(line)
        glb = ep.get("final_model")
        aid = ep["asset_id"]
        if not glb or not Path(glb).exists():
            print(f"[SKIP] {aid}: no exported GLB")
            continue
        out_png = previews_dir / f"{aid}.png"
        subprocess.run(
            [blender, "--background", "--python", str(script_tmp), "--", str(glb), str(out_png), str(args.resolution)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        print(f"[OK] Rendered {aid} -> {out_png}")

    script_tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
