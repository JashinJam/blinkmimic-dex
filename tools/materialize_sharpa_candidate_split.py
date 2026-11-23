"""Materialize the benchmark50 right-hand candidate train and holdout splits."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def materialize(data_dir: Path, manifest: dict[str, object], source_key: str, split: str) -> list[str]:
    clips = sorted(str(clip) for clip in manifest.get(source_key, []))
    if not clips:
        raise ValueError(f"candidate manifest key {source_key!r} is empty")
    target = data_dir / split
    target.mkdir(parents=True, exist_ok=True)
    expected = {f"{clip}.npz" for clip in clips}
    existing = {path.name for path in target.glob("*.npz")}
    unexpected = existing - expected
    if unexpected:
        raise ValueError(f"{target}: unexpected existing files {sorted(unexpected)}")
    for clip in clips:
        source = data_dir / f"{clip}.npz"
        if not source.is_file():
            raise FileNotFoundError(source)
        destination = target / source.name
        temporary = destination.with_name(destination.name + ".tmp")
        shutil.copy2(source, temporary)
        temporary.replace(destination)
    split_manifest = {
        "format_version": manifest.get("format_version", 1),
        "parent_manifest": str(data_dir / "right_hand_candidate_manifest.json"),
        "robot": manifest.get("robot"),
        "split": split,
        "clips": clips,
        "right_object_ids": sorted(
            str(row["right_object_id"])
            for row in manifest["records"]
            if row["clip"] in clips
        ),
        "interpretation": manifest.get("interpretation"),
    }
    (target / "dataset_manifest.json").write_text(json.dumps(split_manifest, indent=2, sort_keys=True) + "\n")
    return clips


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=None)
    args = parser.parse_args()
    manifest_path = args.manifest or args.data_dir / "right_hand_candidate_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    train = materialize(args.data_dir, manifest, "phase1_train", "train")
    holdout = materialize(args.data_dir, manifest, "phase1_holdout", "holdout")
    print(json.dumps({"data_dir": str(args.data_dir), "train": train, "holdout": holdout}, indent=2))


if __name__ == "__main__":
    main()
