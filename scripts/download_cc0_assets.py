"""Download 15 curated, free CC0 1.0 hard-surface 3D GLB assets (10 ships + 5 cars)
from the mintdotgg/free-3d-models CC0 catalog, verify each GLB with trimesh,
and write dataset/manifest.json with strict train/test split (12 train / 3 test).
"""

from __future__ import annotations

import json
import struct
import subprocess
from pathlib import Path

import trimesh

UA = "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
CATALOG_URL = "https://raw.githubusercontent.com/mintdotgg/free-3d-models/main/catalog.json"

# 15 curated hard-surface assets: 12 train (8 ships + 4 cars) + 3 independent holdout test (2 ships + 1 car)
CURATED_ASSETS = [
    # --- Train Ships (8) ---
    ("cargo-container-ship", "ship", "train"),
    ("harbor-tugboat", "ship", "train"),
    ("cruise-ship", "ship", "train"),
    ("oil-tanker-ship", "ship", "train"),
    ("fishing-trawler", "ship", "train"),
    ("coast-guard-cutter", "ship", "train"),
    ("luxury-motor-yacht", "ship", "train"),
    ("red-speedboat", "ship", "train"),
    # --- Train Cars (4) ---
    ("red-sedan-car", "car", "train"),
    ("blue-pickup-truck", "car", "train"),
    ("black-suv", "car", "train"),
    ("white-delivery-van", "car", "train"),
    # --- Strict Holdout Test (3: 2 ships + 1 car) ---
    ("icebreaker-ship", "ship", "test"),
    ("passenger-car-ferry", "ship", "test"),
    ("yellow-taxi-cab", "car", "test"),
]


def download_file(url: str, dest: Path) -> int:
    subprocess.run(
        ["curl", "-fSL", "--silent", "--show-error", "--retry", "3", "-A", UA, "-o", str(dest), url],
        check=True,
    )
    return dest.stat().st_size


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    assets_dir = repo_root / "dataset" / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    catalog_cache = Path("/tmp/catalog.json")

    if not catalog_cache.exists():
        print(f"[INFO] Downloading CC0 catalog from {CATALOG_URL}...")
        download_file(CATALOG_URL, catalog_cache)

    raw = json.loads(catalog_cache.read_text(encoding="utf-8"))
    items = raw.get("models") if isinstance(raw, dict) else raw
    by_slug = {x["slug"]: x for x in items if "slug" in x}

    manifest = {
        "source": "https://github.com/mintdotgg/free-3d-models",
        "license": "CC0-1.0",
        "splits": {"train": 0, "test": 0},
        "assets": [],
    }

    for slug, domain, split in CURATED_ASSETS:
        meta = by_slug.get(slug)
        if not meta:
            raise KeyError(f"Slug '{slug}' not found in CC0 catalog")

        glb_path = assets_dir / f"{slug}.glb"
        if not glb_path.exists():
            print(f"[DL] {slug} ({domain}/{split})...", flush=True)
            download_file(meta["glbUrl"], glb_path)
        else:
            print(f"[SKIP] {slug} already downloaded", flush=True)

        # Validate GLB binary magic + load with trimesh
        raw_bytes = glb_path.read_bytes()
        magic, version, length = struct.unpack("<4sII", raw_bytes[:12])
        assert magic == b"glTF" and version == 2 and length == len(raw_bytes), f"Invalid GLB: {slug}"

        scene = trimesh.load(str(glb_path), force="scene")
        geoms = [g for g in scene.dump() if isinstance(g, trimesh.Trimesh) and len(g.faces) > 0]
        merged = trimesh.util.concatenate(geoms)
        extents = [round(float(x), 4) for x in (merged.bounds[1] - merged.bounds[0])]

        manifest["splits"][split] += 1
        manifest["assets"].append(
            {
                "asset_id": slug,
                "name": meta["name"],
                "domain": domain,
                "split": split,
                "license": "CC0-1.0",
                "source_url": meta["glbUrl"],
                "glb_path": f"dataset/assets/{slug}.glb",
                "size_bytes": len(raw_bytes),
                "vertices": int(len(merged.vertices)),
                "triangles": int(len(merged.faces)),
                "bbox_extents": extents,
            }
        )

    manifest_path = repo_root / "dataset" / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    total_mb = sum(a["size_bytes"] for a in manifest["assets"]) / (1024 * 1024)
    print(f"\n[OK] Downloaded & verified {len(manifest['assets'])} CC0 assets ({total_mb:.2f} MB total).")
    print(f"     Train: {manifest['splits']['train']}, Test: {manifest['splits']['test']}")
    print(f"     Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
