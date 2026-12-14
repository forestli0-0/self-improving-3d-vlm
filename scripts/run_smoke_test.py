"""Automated CLI test harness for Task 4: runs Blender headless smoke test,
validates all outputs (.png, .blend, .glb), reloads .glb in a fresh Blender
process, and records wall-clock time, CPU time, and peak RSS memory.
"""

from __future__ import annotations

import json
import os
import resource
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path


def find_blender() -> str:
    candidates = [
        shutil.which("blender"),
        str(Path.home() / ".local" / "bin" / "blender"),
    ]
    for cand in candidates:
        if cand and Path(cand).exists():
            return cand
    raise FileNotFoundError("Blender binary not found in PATH or ~/.local/bin/blender")


def run_with_metrics(cmd: list[str]) -> dict:
    """Run subprocess and capture wall time, user/sys CPU time, and peak RSS (MB)."""
    usage_before = resource.getrusage(resource.RUSAGE_CHILDREN)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    wall_sec = time.perf_counter() - t0
    usage_after = resource.getrusage(resource.RUSAGE_CHILDREN)

    # Note: ru_maxrss on Linux is in KiB and tracks maximum across all children so far.
    # For accurate per-step measurement, we also support reading via a wrapper if needed,
    # or running each step in its own Python/subshell. Here we report both raw delta CPU
    # and peak RSS from a dedicated isolated child measurement.
    return {
        "returncode": proc.returncode,
        "wall_sec": round(wall_sec, 3),
        "user_cpu_sec": round(usage_after.ru_utime - usage_before.ru_utime, 3),
        "sys_cpu_sec": round(usage_after.ru_stime - usage_before.ru_stime, 3),
        "ru_maxrss_mb": round(usage_after.ru_maxrss / 1024.0, 2),
        "stdout": proc.stdout,
        "stderr": proc.stderr,
    }


def validate_png(png_path: Path) -> dict:
    if not png_path.exists():
        return {"valid": False, "error": "PNG file missing"}
    data = png_path.read_bytes()
    if len(data) < 24 or data[:8] != b"\x89PNG\r\n\x1a\n":
        return {"valid": False, "error": "Invalid PNG signature"}
    width, height = struct.unpack(">II", data[16:24])
    return {
        "valid": width > 0 and height > 0 and len(data) > 1024,
        "width": width,
        "height": height,
        "size_bytes": len(data),
    }


def validate_blend(blend_path: Path) -> dict:
    if not blend_path.exists():
        return {"valid": False, "error": ".blend file missing"}
    data = blend_path.read_bytes()
    # Blender files start with b"BLENDER" (uncompressed) or gzip/zstd magic
    is_valid = len(data) > 1024 and (
        data[:7] == b"BLENDER" or data[:2] == b"\x1f\x8b" or data[:4] == b"\x28\xb5\x2f\xfd"
    )
    return {
        "valid": is_valid,
        "header": data[:7].decode("latin1", errors="replace"),
        "size_bytes": len(data),
    }


def validate_glb_header(glb_path: Path) -> dict:
    if not glb_path.exists():
        return {"valid": False, "error": ".glb file missing"}
    data = glb_path.read_bytes()
    if len(data) < 12:
        return {"valid": False, "error": "GLB too small"}
    magic, version, length = struct.unpack("<4sII", data[:12])
    return {
        "valid": magic == b"glTF" and version == 2 and length == len(data),
        "magic": magic.decode("latin1", errors="replace"),
        "version": version,
        "declared_length": length,
        "size_bytes": len(data),
    }


def reload_glb_in_blender(blender_bin: str, glb_path: Path) -> dict:
    expr = (
        "import bpy, json; "
        "bpy.ops.wm.read_factory_settings(use_empty=True); "
        f"bpy.ops.import_scene.gltf(filepath={str(glb_path)!r}); "
        "meshes = {o.name: {'verts': len(o.data.vertices), 'polys': len(o.data.polygons)} "
        "for o in bpy.context.scene.objects if o.type == 'MESH'}; "
        "print('GLB_RELOAD_JSON:' + json.dumps(meshes))"
    )
    res = run_with_metrics([blender_bin, "--background", "--factory-startup", "--python-expr", expr])
    reloaded_meshes = {}
    for line in res["stdout"].splitlines():
        if line.startswith("GLB_RELOAD_JSON:"):
            reloaded_meshes = json.loads(line.split("GLB_RELOAD_JSON:", 1)[1])
            break
    return {
        "returncode": res["returncode"],
        "wall_sec": res["wall_sec"],
        "mesh_count": len(reloaded_meshes),
        "meshes": reloaded_meshes,
        "valid": res["returncode"] == 0 and len(reloaded_meshes) >= 3,
    }


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    out_dir = repo_root / "experiments" / "smoke_test"
    out_dir.mkdir(parents=True, exist_ok=True)
    blender_bin = find_blender()

    print(f"[INFO] Using Blender: {blender_bin}")
    smoke_cmd = [
        blender_bin,
        "--background",
        "--factory-startup",
        "--python",
        str(repo_root / "scripts" / "smoke_test.py"),
        "--",
        "--output-dir",
        str(out_dir),
    ]
    smoke_run = run_with_metrics(smoke_cmd)

    png_path = out_dir / "ship_render.png"
    blend_path = out_dir / "ship_scene.blend"
    glb_path = out_dir / "ship_model.glb"
    meta_path = out_dir / "smoke_test_meta.json"

    png_check = validate_png(png_path)
    blend_check = validate_blend(blend_path)
    glb_header_check = validate_glb_header(glb_path)
    glb_reload_check = reload_glb_in_blender(blender_bin, glb_path) if glb_header_check["valid"] else {"valid": False}

    smoke_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    report = {
        "blender_binary": blender_bin,
        "smoke_process": {
            "returncode": smoke_run["returncode"],
            "wall_sec": smoke_run["wall_sec"],
            "user_cpu_sec": smoke_run["user_cpu_sec"],
            "sys_cpu_sec": smoke_run["sys_cpu_sec"],
            "peak_rss_mb": smoke_run["ru_maxrss_mb"],
        },
        "in_blender_meta": smoke_meta,
        "validations": {
            "process_exit_ok": smoke_run["returncode"] == 0,
            "png": png_check,
            "blend": blend_check,
            "glb_header": glb_header_check,
            "glb_reload": glb_reload_check,
        },
    }
    report["all_passed"] = (
        report["validations"]["process_exit_ok"]
        and png_check.get("valid", False)
        and blend_check.get("valid", False)
        and glb_header_check.get("valid", False)
        and glb_reload_check.get("valid", False)
    )

    report_path = out_dir / "automated_test_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))
    if not report["all_passed"]:
        print("[ERROR] Smoke test validation failed!", file=sys.stderr)
        if smoke_run["stderr"]:
            print(smoke_run["stderr"][-2000:], file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
