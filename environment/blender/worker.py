"""Headless Blender worker executing a single structured tool action on a .blend state.

Usage (called by environment/scene_manager/env.py):
  blender --background --factory-startup --python environment/blender/worker.py -- \
      --state-in <in.blend or empty> \
      --state-out <out.blend> \
      --action-json <action.json> \
      --result-json <result.json> \
      --work-dir <episode_dir>
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import traceback
from pathlib import Path
from typing import Any

import bmesh
import bpy
from mathutils import Vector

INTERNAL_OBJECTS = {"__EnvCamera", "__EnvSun", "__EnvFill", "__EnvRim"}


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--state-in", type=str, default="")
    p.add_argument("--state-out", type=str, required=True)
    p.add_argument("--action-json", type=str, required=True)
    p.add_argument("--result-json", type=str, required=True)
    p.add_argument("--work-dir", type=str, required=True)
    return p.parse_args(argv)


def _clamp_vec3(v: list[float] | None, default: tuple[float, float, float], lo: float = -50.0, hi: float = 50.0) -> tuple[float, float, float]:
    if not v or len(v) != 3:
        return default
    return tuple(max(lo, min(hi, float(x))) for x in v)  # type: ignore[return-value]


def _apply_color(obj: bpy.types.Object, color: list[float] | None) -> None:
    if not color or len(color) not in (3, 4):
        return
    rgba = tuple(max(0.0, min(1.0, float(c))) for c in color)
    if len(rgba) == 3:
        rgba = (*rgba, 1.0)
    mat = bpy.data.materials.new(name=f"Mat_{obj.name}")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = rgba
        bsdf.inputs["Roughness"].default_value = 0.45
    obj.data.materials.clear()
    obj.data.materials.append(mat)


def _user_meshes() -> list[bpy.types.Object]:
    return [o for o in bpy.context.scene.objects if o.type == "MESH" and o.name not in INTERNAL_OBJECTS]


def _world_bbox(obj: bpy.types.Object) -> dict[str, Any]:
    corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    xs = [c.x for c in corners]
    ys = [c.y for c in corners]
    zs = [c.z for c in corners]
    return {
        "min": [round(min(xs), 4), round(min(ys), 4), round(min(zs), 4)],
        "max": [round(max(xs), 4), round(max(ys), 4), round(max(zs), 4)],
        "size": [round(max(xs) - min(xs), 4), round(max(ys) - min(ys), 4), round(max(zs) - min(zs), 4)],
    }


def _scene_bbox() -> tuple[Vector, Vector]:
    meshes = _user_meshes()
    if not meshes:
        return Vector((-1, -1, 0)), Vector((1, 1, 2))
    mins, maxs = [], []
    for o in meshes:
        for c in o.bound_box:
            wc = o.matrix_world @ Vector(c)
            mins.append(wc)
            maxs.append(wc)
    bmin = Vector((min(v.x for v in mins), min(v.y for v in mins), min(v.z for v in mins)))
    bmax = Vector((max(v.x for v in maxs), max(v.y for v in maxs), max(v.z for v in maxs)))
    return bmin, bmax


def _get_mesh_obj(name: str) -> bpy.types.Object:
    obj = bpy.data.objects.get(name)
    if obj is None or obj.type != "MESH":
        raise ValueError(f"Mesh object '{name}' not found")
    return obj


def tool_create_primitive(args: dict[str, Any]) -> dict[str, Any]:
    ptype = args["primitive_type"]
    name = str(args["name"])
    loc = _clamp_vec3(args.get("location"), (0.0, 0.0, 0.0))
    rot_deg = _clamp_vec3(args.get("rotation"), (0.0, 0.0, 0.0), -360.0, 360.0)
    rot_rad = tuple(math.radians(a) for a in rot_deg)
    scale = _clamp_vec3(args.get("scale"), (1.0, 1.0, 1.0), 0.01, 50.0)

    if ptype == "cube":
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc, rotation=rot_rad)
    elif ptype == "cylinder":
        bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.5, depth=1.0, location=loc, rotation=rot_rad)
    elif ptype == "sphere":
        bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=16, radius=0.5, location=loc, rotation=rot_rad)
    elif ptype == "cone":
        bpy.ops.mesh.primitive_cone_add(vertices=24, radius1=0.5, radius2=0.0, depth=1.0, location=loc, rotation=rot_rad)
    elif ptype == "plane":
        bpy.ops.mesh.primitive_plane_add(size=1.0, location=loc, rotation=rot_rad)
    elif ptype == "torus":
        bpy.ops.mesh.primitive_torus_add(major_radius=0.5, minor_radius=0.15, location=loc, rotation=rot_rad)
    else:
        raise ValueError(f"Unsupported primitive_type '{ptype}'")

    obj = bpy.context.active_object
    obj.name = name
    obj.scale = scale
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    _apply_color(obj, args.get("color"))
    return {"name": obj.name, "bbox": _world_bbox(obj), "polygons": len(obj.data.polygons)}


def tool_create_mesh(args: dict[str, Any]) -> dict[str, Any]:
    name = str(args["name"])
    verts = [tuple(float(c) for c in v) for v in args["vertices"]]
    faces = [tuple(int(i) for i in f) for f in args["faces"]]
    if len(verts) > 256 or len(faces) > 256:
        raise ValueError("create_mesh exceeded max limit (256 verts/faces)")

    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()

    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.location = _clamp_vec3(args.get("location"), (0.0, 0.0, 0.0))
    _apply_color(obj, args.get("color"))
    return {"name": obj.name, "vertices": len(mesh.vertices), "polygons": len(mesh.polygons), "bbox": _world_bbox(obj)}


def tool_set_transform(args: dict[str, Any]) -> dict[str, Any]:
    obj = _get_mesh_obj(args["name"])
    if "location" in args:
        obj.location = _clamp_vec3(args["location"], tuple(obj.location))
    if "rotation" in args:
        rot_deg = _clamp_vec3(args["rotation"], (0.0, 0.0, 0.0), -360.0, 360.0)
        obj.rotation_euler = tuple(math.radians(a) for a in rot_deg)
    if "scale" in args:
        obj.scale = _clamp_vec3(args["scale"], tuple(obj.scale), 0.01, 50.0)
    bpy.context.view_layer.update()
    return {"name": obj.name, "bbox": _world_bbox(obj)}


def tool_extrude_face(args: dict[str, Any]) -> dict[str, Any]:
    obj = _get_mesh_obj(args["name"])
    selector = args["selector"]
    dist = max(-20.0, min(20.0, float(args["distance"])))
    scale_factor = max(0.05, min(5.0, float(args.get("scale_factor", 1.0))))

    dir_map = {
        "top": Vector((0, 0, 1)),
        "bottom": Vector((0, 0, -1)),
        "front": Vector((1, 0, 0)),
        "back": Vector((-1, 0, 0)),
        "left": Vector((0, 1, 0)),
        "right": Vector((0, -1, 0)),
    }
    target_dir = dir_map[selector]

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.faces.ensure_lookup_table()
    selected = [f for f in bm.faces if f.normal.dot(target_dir) > 0.7]
    if not selected:
        # fallback to best aligned face
        selected = [max(bm.faces, key=lambda f: f.normal.dot(target_dir))]

    res = bmesh.ops.extrude_face_region(bm, geom=selected)
    extruded_verts = [g for g in res["geom"] if isinstance(g, bmesh.types.BMVert)]
    bmesh.ops.translate(bm, verts=extruded_verts, vec=target_dir * dist)
    if abs(scale_factor - 1.0) > 1e-4 and extruded_verts:
        center = sum((v.co for v in extruded_verts), Vector((0, 0, 0))) / len(extruded_verts)
        for v in extruded_verts:
            v.co = center + (v.co - center) * scale_factor

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    return {"name": obj.name, "extruded_faces": len(selected), "polygons": len(obj.data.polygons), "bbox": _world_bbox(obj)}


def tool_bevel(args: dict[str, Any]) -> dict[str, Any]:
    obj = _get_mesh_obj(args["name"])
    width = max(0.001, min(5.0, float(args["width"])))
    segments = max(1, min(8, int(args.get("segments", 2))))

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.bevel(
        bm,
        geom=list(bm.edges),
        offset=width,
        segments=segments,
        affect="EDGES",
        clamp_overlap=True,
    )
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    return {"name": obj.name, "vertices": len(obj.data.vertices), "polygons": len(obj.data.polygons)}


def tool_boolean_difference(args: dict[str, Any]) -> dict[str, Any]:
    target = _get_mesh_obj(args["target"])
    cutter = _get_mesh_obj(args["cutter"])
    delete_cutter = bool(args.get("delete_cutter", True))

    mod = target.modifiers.new(name="BoolDiff", type="BOOLEAN")
    mod.operation = "DIFFERENCE"
    mod.solver = "EXACT"
    mod.object = cutter

    bpy.ops.object.select_all(action="DESELECT")
    target.select_set(True)
    bpy.context.view_layer.objects.active = target
    bpy.ops.object.modifier_apply(modifier=mod.name)

    if delete_cutter:
        bpy.data.objects.remove(cutter, do_unlink=True)

    return {"target": target.name, "vertices": len(target.data.vertices), "polygons": len(target.data.polygons)}


def tool_add_modifier(args: dict[str, Any]) -> dict[str, Any]:
    obj = _get_mesh_obj(args["name"])
    mtype = args["modifier_type"]
    params = args.get("params", {}) or {}
    apply_mod = bool(args.get("apply", True))

    mod = obj.modifiers.new(name=f"Mod_{mtype}", type=mtype)
    for k, v in params.items():
        if hasattr(mod, k):
            setattr(mod, k, v)

    if apply_mod:
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.modifier_apply(modifier=mod.name)

    return {"name": obj.name, "modifier_type": mtype, "applied": apply_mod, "polygons": len(obj.data.polygons)}


def tool_delete_object(args: dict[str, Any]) -> dict[str, Any]:
    obj = _get_mesh_obj(args["name"])
    bpy.data.objects.remove(obj, do_unlink=True)
    return {"deleted": args["name"]}


def tool_inspect_mesh(args: dict[str, Any]) -> dict[str, Any]:
    obj = _get_mesh_obj(args["name"])
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    non_manifold_edges = sum(1 for e in bm.edges if not e.is_manifold)
    volume = bm.calc_volume()
    bm.free()
    return {
        "name": obj.name,
        "vertices": len(obj.data.vertices),
        "edges": len(obj.data.edges),
        "polygons": len(obj.data.polygons),
        "non_manifold_edges": non_manifold_edges,
        "approx_volume": round(abs(volume), 5),
        "bbox": _world_bbox(obj),
    }


def tool_get_scene_state(_args: dict[str, Any]) -> dict[str, Any]:
    objs = []
    for o in _user_meshes():
        objs.append({
            "name": o.name,
            "vertices": len(o.data.vertices),
            "polygons": len(o.data.polygons),
            "bbox": _world_bbox(o),
        })
    bmin, bmax = _scene_bbox()
    return {
        "object_count": len(objs),
        "objects": objs,
        "scene_bbox": {
            "min": [round(x, 4) for x in bmin],
            "max": [round(x, 4) for x in bmax],
            "size": [round(bmax[i] - bmin[i], 4) for i in range(3)],
        },
    }


def _ensure_render_rig() -> bpy.types.Object:
    # World
    if bpy.context.scene.world is None:
        world = bpy.data.worlds.new("__EnvWorld")
        bpy.context.scene.world = world
    world = bpy.context.scene.world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.82, 0.86, 0.92, 1.0)
        bg.inputs["Strength"].default_value = 0.8

    if "__EnvSun" not in bpy.data.objects:
        sd = bpy.data.lights.new("__EnvSun", type="SUN")
        sd.energy = 2.8
        so = bpy.data.objects.new("__EnvSun", sd)
        bpy.context.collection.objects.link(so)
        so.rotation_euler = (math.radians(45), math.radians(20), math.radians(-35))

    cam = bpy.data.objects.get("__EnvCamera")
    if cam is None:
        cd = bpy.data.cameras.new("__EnvCamera")
        cd.lens = 45.0
        cam = bpy.data.objects.new("__EnvCamera", cd)
        bpy.context.collection.objects.link(cam)
    bpy.context.scene.camera = cam
    return cam


def tool_render_scene(args: dict[str, Any], work_dir: Path, step_tag: str) -> dict[str, Any]:
    views = args.get("views") or ["iso"]
    res = max(128, min(1024, int(args.get("resolution", 384))))
    samples = max(4, min(64, int(args.get("samples", 12))))

    cam = _ensure_render_rig()
    bmin, bmax = _scene_bbox()
    center = (bmin + bmax) * 0.5
    radius = max(1.0, (bmax - bmin).length * 0.5)
    dist = radius * 2.8

    view_dirs = {
        "iso": Vector((1.0, -1.0, 0.72)).normalized(),
        "front": Vector((1.0, 0.0, 0.15)).normalized(),
        "side": Vector((0.0, -1.0, 0.15)).normalized(),
        "top": Vector((0.0, -0.05, 1.0)).normalized(),
    }

    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.max_bounces = 2
    scene.render.resolution_x = res
    scene.render.resolution_y = res
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"

    renders_dir = work_dir / "renders"
    renders_dir.mkdir(parents=True, exist_ok=True)
    rendered_paths: dict[str, str] = {}

    for v in views:
        if v not in view_dirs:
            continue
        cam.location = center + view_dirs[v] * dist
        cam.rotation_euler = (center - cam.location).to_track_quat("-Z", "Y").to_euler()
        out_png = renders_dir / f"{step_tag}_{v}.png"
        scene.render.filepath = str(out_png)
        bpy.ops.render.render(write_still=True)
        rendered_paths[v] = str(out_png)

    return {"views": rendered_paths, "resolution": res, "samples": samples}


def tool_export_model(args: dict[str, Any], work_dir: Path) -> dict[str, Any]:
    filename = args.get("filename") or "final_model.glb"
    if not filename.endswith(".glb"):
        filename += ".glb"
    out_glb = work_dir / filename

    meshes = _user_meshes()
    if not meshes:
        raise ValueError("Cannot export empty scene (no mesh objects)")

    bpy.ops.object.select_all(action="DESELECT")
    for o in meshes:
        o.select_set(True)

    bpy.ops.export_scene.gltf(
        filepath=str(out_glb),
        export_format="GLB",
        use_selection=True,
        export_materials="EXPORT",
    )
    return {"glb_path": str(out_glb), "mesh_count": len(meshes), "size_bytes": out_glb.stat().st_size}


def main() -> None:
    args = parse_args()
    work_dir = Path(args.work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    if args.state_in and Path(args.state_in).exists():
        bpy.ops.wm.open_mainfile(filepath=args.state_in)
    else:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    action_payload = json.loads(Path(args.action_json).read_text(encoding="utf-8"))
    tool_name = action_payload["name"]
    tool_args = action_payload.get("arguments", {})
    step_tag = action_payload.get("step_tag", "step")

    result: dict[str, Any] = {"ok": True, "tool": tool_name}
    try:
        dispatch = {
            "create_primitive": lambda a: tool_create_primitive(a),
            "create_mesh": lambda a: tool_create_mesh(a),
            "set_transform": lambda a: tool_set_transform(a),
            "extrude_face": lambda a: tool_extrude_face(a),
            "bevel": lambda a: tool_bevel(a),
            "boolean_difference": lambda a: tool_boolean_difference(a),
            "add_modifier": lambda a: tool_add_modifier(a),
            "delete_object": lambda a: tool_delete_object(a),
            "inspect_mesh": lambda a: tool_inspect_mesh(a),
            "get_scene_state": lambda a: tool_get_scene_state(a),
            "render_scene": lambda a: tool_render_scene(a, work_dir, step_tag),
            "export_model": lambda a: tool_export_model(a, work_dir),
        }
        if tool_name not in dispatch:
            raise ValueError(f"Unknown tool '{tool_name}'")
        result["data"] = dispatch[tool_name](tool_args)
    except Exception as exc:
        result["ok"] = False
        result["error"] = str(exc)
        result["traceback"] = traceback.format_exc(limit=4)

    bpy.ops.wm.save_as_mainfile(filepath=args.state_out)
    Path(args.result_json).write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
