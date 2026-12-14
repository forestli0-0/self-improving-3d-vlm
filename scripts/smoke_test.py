"""Deterministic Blender Python smoke test for Phase 1 feasibility verification.

Creates:
  1. A procedural ship hull Mesh (via bmesh) with tapered bow, flat stern, and deck.
  2. A Cube (cargo container on deck).
  3. A Cylinder (ship funnel / smokestack).
  4. PBR materials (Principled BSDF) and a calm water reference plane.
  5. Camera and studio/daylight three-point lighting.
  6. Renders a PNG preview using headless Cycles CPU.
  7. Saves a .blend scene file.
  8. Exports a .glb (glTF 2.0 binary) asset.

Usage:
  blender --background --factory-startup --python scripts/smoke_test.py -- \
      --output-dir experiments/smoke_test
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import bmesh
import bpy
from mathutils import Vector


def parse_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []

    parser = argparse.ArgumentParser(description="Blender headless smoke test")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="experiments/smoke_test",
        help="Directory for rendered PNG, .blend, .glb, and metadata JSON.",
    )
    parser.add_argument("--width", type=int, default=960, help="Render width in px.")
    parser.add_argument("--height", type=int, default=540, help="Render height in px.")
    parser.add_argument("--samples", type=int, default=32, help="Cycles CPU samples.")
    return parser.parse_args(argv)


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def make_material(
    name: str,
    base_color: tuple[float, float, float, float],
    roughness: float = 0.45,
    metallic: float = 0.0,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = base_color
        bsdf.inputs["Roughness"].default_value = roughness
        bsdf.inputs["Metallic"].default_value = metallic
    return mat


def create_ship_hull_mesh(name: str = "ShipHull") -> bpy.types.Object:
    """Create a deterministic lofted ship hull mesh using bmesh.

    Coordinate convention:
      +X: forward (bow)
      -X: aft (stern)
      Y: beam (port/starboard)
      Z: vertical (keel at z=0.0, deck sheer around z=1.15..1.45)
    """
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)

    bm = bmesh.new()

    # Longitudinal stations: (x, half_beam_deck, half_beam_bilge, half_beam_keel, z_keel, z_bilge, z_deck)
    stations = [
        (-4.0, 1.05, 0.85, 0.45, 0.15, 0.45, 1.20),  # Stern transom
        (-3.0, 1.35, 1.15, 0.55, 0.02, 0.38, 1.16),
        (-1.5, 1.50, 1.32, 0.60, 0.00, 0.35, 1.15),  # Midships
        (0.5, 1.48, 1.28, 0.55, 0.00, 0.35, 1.18),
        (2.2, 1.22, 0.95, 0.35, 0.02, 0.38, 1.25),
        (3.5, 0.72, 0.48, 0.14, 0.08, 0.45, 1.34),
        (4.4, 0.24, 0.12, 0.03, 0.22, 0.58, 1.44),
        (5.0, 0.02, 0.01, 0.005, 0.55, 0.88, 1.55),  # Sharp bow stem
    ]

    rings = []
    for x, hb_deck, hb_bilge, hb_keel, z_keel, z_bilge, z_deck in stations:
        # Cross-section loop around the hull (7 vertices, port deck -> keel -> starboard deck)
        pts = [
            (x, -hb_deck, z_deck),
            (x, -hb_bilge, z_bilge),
            (x, -hb_keel, z_keel),
            (x, 0.0, z_keel - 0.04),
            (x, hb_keel, z_keel),
            (x, hb_bilge, z_bilge),
            (x, hb_deck, z_deck),
        ]
        ring = [bm.verts.new(p) for p in pts]
        rings.append(ring)

    # Loft hull outer skin between consecutive stations
    n_pts = len(rings[0])
    for i in range(len(rings) - 1):
        r0 = rings[i]
        r1 = rings[i + 1]
        for j in range(n_pts - 1):
            bm.faces.new((r0[j], r1[j], r1[j + 1], r0[j + 1]))
        # Deck strip closing port deck (0) to starboard deck (n_pts - 1)
        bm.faces.new((r0[n_pts - 1], r1[n_pts - 1], r1[0], r0[0]))

    # Cap stern transom and bow tip
    bm.faces.new(list(reversed(rings[0])))
    bm.faces.new(rings[-1])

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()

    # Smooth shading on hull side faces, flat on deck/transom via smooth_by_angle equivalent
    for poly in mesh.polygons:
        poly.use_smooth = abs(poly.normal.z) < 0.85 and abs(poly.normal.x) < 0.92

    return obj


def create_superstructure(mat_white: bpy.types.Material, mat_glass: bpy.types.Material) -> list[bpy.types.Object]:
    """Create a simple bridge cabin on the aft deck to make the vessel silhouette unmistakable."""
    objs = []

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(-2.0, 0.0, 1.65))
    cabin = bpy.context.active_object
    cabin.name = "BridgeCabin"
    cabin.scale = (1.6, 1.8, 0.95)
    bpy.ops.object.transform_apply(scale=True)
    cabin.data.materials.append(mat_white)
    objs.append(cabin)

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(-1.65, 0.0, 2.35))
    wheelhouse = bpy.context.active_object
    wheelhouse.name = "Wheelhouse"
    wheelhouse.scale = (1.05, 1.45, 0.55)
    bpy.ops.object.transform_apply(scale=True)
    wheelhouse.data.materials.append(mat_white)
    objs.append(wheelhouse)

    # Bridge window band
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(-1.18, 0.0, 2.40))
    window = bpy.context.active_object
    window.name = "BridgeWindow"
    window.scale = (0.14, 1.32, 0.22)
    bpy.ops.object.transform_apply(scale=True)
    window.data.materials.append(mat_glass)
    objs.append(window)

    return objs


def create_cube_cargo(mat_cargo: bpy.types.Material) -> bpy.types.Object:
    """Task 3.1: Create a Cube (placed as a cargo container on the foredeck)."""
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.85, 0.0, 1.68))
    cube = bpy.context.active_object
    cube.name = "CargoCube"
    cube.scale = (1.9, 1.35, 0.95)
    bpy.ops.object.transform_apply(scale=True)
    cube.data.materials.append(mat_cargo)
    return cube


def create_cylinder_funnel(mat_funnel: bpy.types.Material) -> bpy.types.Object:
    """Task 3.2: Create a Cylinder (placed as the ship smokestack/funnel)."""
    bpy.ops.mesh.primitive_cylinder_add(
        vertices=32,
        radius=0.30,
        depth=1.25,
        location=(-2.45, 0.0, 2.65),
        rotation=(0.0, math.radians(-10.0), 0.0),
    )
    cyl = bpy.context.active_object
    cyl.name = "FunnelCylinder"
    cyl.data.materials.append(mat_funnel)
    return cyl


def create_water_plane(mat_water: bpy.types.Material) -> bpy.types.Object:
    bpy.ops.mesh.primitive_plane_add(size=60.0, location=(0.0, 0.0, 0.42))
    water = bpy.context.active_object
    water.name = "WaterPlane"
    water.data.materials.append(mat_water)
    return water


def setup_camera_and_lighting() -> None:
    # World sky gradient
    world = bpy.data.worlds.new("StudioOceanWorld")
    bpy.context.scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (0.58, 0.74, 0.90, 1.0)
    bg.inputs["Strength"].default_value = 0.75
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    # Key sunlight
    sun_data = bpy.data.lights.new(name="KeySun", type="SUN")
    sun_data.energy = 3.2
    sun_data.angle = math.radians(2.0)
    sun_obj = bpy.data.objects.new(name="KeySun", object_data=sun_data)
    bpy.context.collection.objects.link(sun_obj)
    sun_obj.rotation_euler = (math.radians(48), math.radians(15), math.radians(-38))

    # Soft fill area light
    fill_data = bpy.data.lights.new(name="FillArea", type="AREA")
    fill_data.energy = 450.0
    fill_data.size = 6.0
    fill_data.color = (0.85, 0.92, 1.0)
    fill_obj = bpy.data.objects.new(name="FillArea", object_data=fill_data)
    bpy.context.collection.objects.link(fill_obj)
    fill_obj.location = (5.0, -9.0, 5.5)
    direction = Vector((0.0, 0.0, 1.2)) - fill_obj.location
    fill_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()

    # Rim light from aft-port
    rim_data = bpy.data.lights.new(name="RimArea", type="AREA")
    rim_data.energy = 300.0
    rim_data.size = 4.0
    rim_data.color = (1.0, 0.95, 0.88)
    rim_obj = bpy.data.objects.new(name="RimArea", object_data=rim_data)
    bpy.context.collection.objects.link(rim_obj)
    rim_obj.location = (-7.0, 7.0, 5.0)
    rim_dir = Vector((0.0, 0.0, 1.2)) - rim_obj.location
    rim_obj.rotation_euler = rim_dir.to_track_quat("-Z", "Y").to_euler()

    # Camera framed on 3/4 bow-starboard view
    cam_data = bpy.data.cameras.new(name="MainCamera")
    cam_data.lens = 42.0
    cam_obj = bpy.data.objects.new(name="MainCamera", object_data=cam_data)
    bpy.context.collection.objects.link(cam_obj)
    cam_obj.location = (8.8, -7.8, 4.4)
    cam_target = Vector((0.1, 0.0, 1.25))
    cam_obj.rotation_euler = (cam_target - cam_obj.location).to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.camera = cam_obj


def configure_render(width: int, height: int, samples: int, render_path: Path) -> None:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2

    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = str(render_path)


def main() -> None:
    t0 = time.perf_counter()
    args = parse_args()
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    render_path = out_dir / "ship_render.png"
    blend_path = out_dir / "ship_scene.blend"
    glb_path = out_dir / "ship_model.glb"
    meta_path = out_dir / "smoke_test_meta.json"

    clear_scene()

    # Materials
    mat_hull = make_material("HullNavySteel", (0.06, 0.14, 0.24, 1.0), roughness=0.38, metallic=0.25)
    mat_white = make_material("SuperstructureWhite", (0.86, 0.88, 0.90, 1.0), roughness=0.40, metallic=0.05)
    mat_glass = make_material("BridgeGlass", (0.04, 0.09, 0.14, 1.0), roughness=0.08, metallic=0.15)
    mat_cargo = make_material("CargoOrange", (0.76, 0.24, 0.07, 1.0), roughness=0.45, metallic=0.15)
    mat_funnel = make_material("FunnelRed", (0.62, 0.09, 0.08, 1.0), roughness=0.35, metallic=0.20)
    mat_water = make_material("OceanWater", (0.03, 0.16, 0.25, 1.0), roughness=0.12, metallic=0.05)

    # Geometry
    hull = create_ship_hull_mesh("ShipHull")
    hull.data.materials.append(mat_hull)

    create_superstructure(mat_white, mat_glass)
    cargo_cube = create_cube_cargo(mat_cargo)
    funnel_cyl = create_cylinder_funnel(mat_funnel)
    water = create_water_plane(mat_water)

    # Camera & Lighting
    setup_camera_and_lighting()

    # Configure & Render
    t_build = time.perf_counter()
    configure_render(args.width, args.height, args.samples, render_path)
    bpy.ops.render.render(write_still=True)
    t_render = time.perf_counter()

    # Save .blend (includes full scene with water, lights, camera)
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
    t_blend = time.perf_counter()

    # Export .glb (exclude WaterPlane so the GLB is a clean ship asset)
    bpy.ops.object.select_all(action="DESELECT")
    for obj in bpy.context.scene.objects:
        if obj.type == "MESH" and obj.name != "WaterPlane":
            obj.select_set(True)

    bpy.ops.export_scene.gltf(
        filepath=str(glb_path),
        export_format="GLB",
        use_selection=True,
        export_materials="EXPORT",
    )
    t_glb = time.perf_counter()

    mesh_stats = {
        obj.name: {
            "vertices": len(obj.data.vertices),
            "polygons": len(obj.data.polygons),
        }
        for obj in bpy.context.scene.objects
        if obj.type == "MESH"
    }

    meta = {
        "blender_version": bpy.app.version_string,
        "render_engine": bpy.context.scene.render.engine,
        "resolution": [args.width, args.height],
        "samples": args.samples,
        "mesh_stats": mesh_stats,
        "outputs": {
            "render_png": str(render_path),
            "blend_file": str(blend_path),
            "glb_file": str(glb_path),
        },
        "timings_sec": {
            "scene_build": round(t_build - t0, 3),
            "render": round(t_render - t_build, 3),
            "save_blend": round(t_blend - t_render, 3),
            "export_glb": round(t_glb - t_blend, 3),
            "total_in_blender": round(t_glb - t0, 3),
        },
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("SMOKE_TEST_SUCCESS", json.dumps(meta["timings_sec"]))


if __name__ == "__main__":
    main()
