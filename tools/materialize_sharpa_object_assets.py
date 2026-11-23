"""Copy benchmark50 object assets and build fixed/dynamic BlinkMimic MJCF files."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from build_oakink2_object_mjcf import main as build_object_cli


def _copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    shutil.copy2(source, temporary)
    temporary.replace(destination)


def _object_ids(manifest: dict[str, object]) -> list[str]:
    ids = set(str(value) for value in manifest.get("phase1_right_object_ids_train", []))
    ids.update(str(value) for value in manifest.get("phase1_right_object_ids_holdout", []))
    if not ids:
        raise ValueError("candidate manifest has no phase1 object IDs")
    return sorted(ids)


def materialize_one(source_root: Path, output_root: Path, object_id: str) -> dict[str, object]:
    source = source_root / object_id
    source_urdf = source / ".isaac_usd/object.urdf"
    if not source_urdf.is_file():
        raise FileNotFoundError(source_urdf)
    if not (source / "visual.obj").is_file():
        raise FileNotFoundError(source / "visual.obj")
    convex_meshes = sorted((source / "convex").glob("*.obj"))
    if not convex_meshes:
        raise FileNotFoundError(f"{source}: no convex meshes")

    output = output_root / object_id
    output.mkdir(parents=True, exist_ok=True)
    _copy(source / "visual.obj", output / "visual.obj")
    for material in sorted(source.glob("material*")):
        if material.is_file():
            _copy(material, output / material.name)
    for mesh in convex_meshes:
        _copy(mesh, output / "convex" / mesh.name)
    _copy(source_urdf, output / ".isaac_usd/source_object.urdf")

    # Reuse the checked-in object builder while giving it the staged URDF path.
    import sys

    old_argv = sys.argv
    try:
        sys.argv = [
            "build_oakink2_object_mjcf.py",
            "--urdf",
            str(output / ".isaac_usd/source_object.urdf"),
            "--out",
            str(output / ".isaac_usd/blinkmimic_reference.xml"),
            "--object_id",
            object_id,
        ]
        build_object_cli()
        sys.argv = [
            "build_oakink2_object_mjcf.py",
            "--urdf",
            str(output / ".isaac_usd/source_object.urdf"),
            "--out",
            str(output / ".isaac_usd/blinkmimic_dynamic.xml"),
            "--object_id",
            object_id,
            "--dynamic",
        ]
        build_object_cli()
    finally:
        sys.argv = old_argv

    return {
        "object_id": object_id,
        "source_dir": str(source),
        "source_urdf": str(source_urdf),
        "output_dir": str(output),
        "reference_mjcf": str(output / ".isaac_usd/blinkmimic_reference.xml"),
        "dynamic_mjcf": str(output / ".isaac_usd/blinkmimic_dynamic.xml"),
        "collision_meshes": [str(output / "convex" / mesh.name) for mesh in convex_meshes],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=None)
    args = parser.parse_args()
    manifest_path = args.manifest or args.data_dir / "right_hand_candidate_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    output_root = args.data_dir / "objects"
    rows = [materialize_one(args.source_root, output_root, object_id) for object_id in _object_ids(manifest)]
    result = {
        "source_root": str(args.source_root),
        "data_dir": str(args.data_dir),
        "manifest": str(manifest_path),
        "objects": rows,
        "count": len(rows),
    }
    (output_root / "asset_manifest.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
