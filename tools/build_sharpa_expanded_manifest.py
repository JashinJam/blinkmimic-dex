"""Build the expanded right-hand training split for benchmark50 Sharpa.

The strict phase-1 split stays immutable.  This tool adds scene/taco records
whose right object moves enough and whose retarget report has no reject or
quality flag.  Low wrist approach is retained as a record field so it can be
analyzed as a separate training tier.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def _is_scene_taco(clip: str) -> bool:
    return clip.startswith("scene_") or clip.startswith("taco_")


def _as_float(value: object) -> float:
    return float(value)


def _write_csv(path: Path, records: list[dict[str, object]]) -> None:
    fields = sorted(
        key
        for record in records
        for key, value in record.items()
        if not isinstance(value, list)
    )
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: record.get(field) for field in fields} for record in records)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--base-manifest", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-right-motion-m", type=float, default=0.05)
    parser.add_argument(
        "--exclude-object-id",
        action="append",
        default=[],
        help="exclude records whose right-hand object has failed a separately recorded dynamic-physics check",
    )
    args = parser.parse_args()

    base_path = args.base_manifest or args.data_dir / "right_hand_candidate_manifest.json"
    base = json.loads(base_path.read_text())
    records = [dict(record) for record in base["records"]]
    phase1_train = [str(clip) for clip in base["phase1_train"]]
    phase1_holdout = [str(clip) for clip in base["phase1_holdout"]]
    holdout_names = set(phase1_holdout)
    holdout_objects = {str(value) for value in base["phase1_right_object_ids_holdout"]}
    phase1_train_names = set(phase1_train)
    excluded_object_ids = {str(value) for value in args.exclude_object_id}

    extras: list[dict[str, object]] = []
    for record in records:
        clip = str(record["clip"])
        reasons: list[str] = []
        if clip in holdout_names:
            reasons.append("fixed_phase1_holdout")
        elif clip in phase1_train_names:
            reasons.append("already_phase1_train")
        elif not _is_scene_taco(clip):
            reasons.append("source_not_scene_taco")
        if bool(record["shared_right_left_object"]):
            reasons.append("shared_right_left_object")
        if str(record.get("retarget_reject", "")):
            reasons.append("retarget_reject")
        if list(record.get("retarget_flags", [])):
            reasons.append("quality_flags")
        if _as_float(record["right_object_max_displacement_m"]) < args.min_right_motion_m:
            reasons.append("right_object_motion_below_threshold")
        if str(record["right_object_id"]) in holdout_objects:
            reasons.append("right_object_id_in_fixed_holdout")
        if str(record["right_object_id"]) in excluded_object_ids:
            reasons.append("excluded_dynamic_physics_object")
        record["expanded_split"] = "holdout" if clip in holdout_names else (
            "phase1_train" if clip in phase1_train_names else "excluded"
        )
        record["expanded_exclusion_reasons"] = reasons
        if not reasons:
            extras.append(record)

    extras.sort(
        key=lambda record: (
            _as_float(record["left_object_max_displacement_m"]),
            -_as_float(record["right_wrist_approach_delta_m"]),
            -_as_float(record["right_object_path_m"]),
            str(record["clip"]),
        )
    )
    expanded_train = phase1_train + [
        str(record["clip"]) for record in extras if str(record["clip"]) not in phase1_train_names
    ]
    expanded_holdout = phase1_holdout
    expanded_train_objects = [
        str(record["right_object_id"])
        for record in records
        if str(record["clip"]) in set(expanded_train)
    ]
    if set(expanded_train_objects) & holdout_objects:
        raise ValueError("expanded training object IDs overlap the fixed holdout")

    for record in records:
        clip = str(record["clip"])
        if clip in set(expanded_train):
            record["expanded_split"] = "train"
        elif clip in holdout_names:
            record["expanded_split"] = "holdout"
    excluded_count = sum(str(record["expanded_split"]) == "excluded" for record in records)

    manifest = {
        "format_version": 1,
        "robot": base.get("robot", "sharpa_right"),
        "source": base.get("source"),
        "raw_dir": base.get("raw_dir"),
        "converted_dir": base.get("converted_dir"),
        "parent_manifest": str(base_path),
        "interpretation": base.get("interpretation"),
        "selection_rule": {
            "source_prefixes": ["scene_", "taco_"],
            "right_and_left_object_ids_must_differ": True,
            "retarget_reject_must_be_empty": True,
            "retarget_flags_must_be_empty": True,
            "right_object_max_displacement_min_m": args.min_right_motion_m,
            "right_wrist_approach_delta_is_not_a_filter": True,
            "fixed_holdout": phase1_holdout,
            "excluded_dynamic_physics_object_ids": sorted(excluded_object_ids),
        },
        "phase1_train": sorted(phase1_train),
        "phase1_holdout": sorted(phase1_holdout),
        "expanded_train": sorted(expanded_train),
        "expanded_holdout": sorted(expanded_holdout),
        "expanded_added_train": sorted(
            str(record["clip"])
            for record in extras
            if str(record["clip"]) not in phase1_train_names
        ),
        "expanded_right_object_ids_train": sorted(set(expanded_train_objects)),
        "expanded_right_object_ids_holdout": sorted(holdout_objects),
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    _write_csv(args.output.with_suffix(".csv"), records)
    print(
        json.dumps(
            {
                "records": len(records),
                "phase1_train": len(phase1_train),
                "expanded_added_train": len(manifest["expanded_added_train"]),
                "expanded_train": len(expanded_train),
                "expanded_holdout": len(expanded_holdout),
                "expanded_train_objects": len(set(expanded_train_objects)),
                "excluded": excluded_count,
                "excluded_dynamic_physics_object_ids": sorted(excluded_object_ids),
                "output": str(args.output),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
