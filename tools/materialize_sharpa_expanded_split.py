"""Materialize a reproducible expanded Sharpa train/holdout split."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def _copy_split(data_dir: Path, output_dir: Path, manifest: dict[str, object], key: str, name: str) -> list[str]:
    clips = sorted(str(clip) for clip in manifest[key])
    target = output_dir / name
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
    objects = sorted(
        str(record["right_object_id"])
        for record in manifest["records"]
        if str(record["clip"]) in set(clips)
    )
    (target / "dataset_manifest.json").write_text(
        json.dumps(
            {
                "format_version": manifest.get("format_version", 1),
                "parent_manifest": manifest.get("parent_manifest"),
                "robot": manifest.get("robot"),
                "split": name,
                "clips": clips,
                "right_object_ids": objects,
                "interpretation": manifest.get("interpretation"),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    return clips


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    train = _copy_split(args.data_dir, args.output_dir, manifest, "expanded_train", "train")
    holdout = _copy_split(args.data_dir, args.output_dir, manifest, "expanded_holdout", "holdout")
    print(json.dumps({"output_dir": str(args.output_dir), "train": train, "holdout": holdout}, indent=2))


if __name__ == "__main__":
    main()
