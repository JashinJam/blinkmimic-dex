"""Build a reproducible right-hand subset manifest from benchmark50 Sharpa clips.

The source records contain both hands and one object per side.  This tool keeps
the raw evidence visible and selects right-hand clips whose right and left
objects are distinct.  The selection is a data split for the right-hand
projection, not evidence that the original recording was physically single
handed.  Left-hand activity is recorded for later controls and exclusions.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def _max_displacement(points: np.ndarray) -> float:
    return float(np.linalg.norm(points - points[0], axis=1).max())


def _path_length(points: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())


def _report_rows(path: Path) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}
    with path.open(newline="") as stream:
        return {row["clip"]: row for row in csv.DictReader(stream)}


def _record(raw_path: Path, converted_path: Path, report: dict[str, str]) -> dict[str, object]:
    with np.load(raw_path, allow_pickle=False) as data:
        right_object = np.asarray(data["obj_right_pose"], dtype=np.float64)[:, :3, 3]
        left_object = np.asarray(data["obj_left_pose"], dtype=np.float64)[:, :3, 3]
        right_wrist = np.asarray(data["mano_right_wrist_pos"], dtype=np.float64)
        left_wrist = np.asarray(data["mano_left_wrist_pos"], dtype=np.float64)
        right_id = str(np.asarray(data["obj_right_id"]).item())
        left_id = str(np.asarray(data["obj_left_id"]).item())
        fps = float(np.asarray(data["fps"]).item())

    right_wrist_distance = np.linalg.norm(right_wrist - right_object, axis=1)
    left_wrist_distance = np.linalg.norm(left_wrist - left_object, axis=1)
    flags = [flag for flag in (report.get("flags", "") or "").split(";") if flag]
    reject = report.get("reject", "") or ""
    approach_delta = float(right_wrist_distance[0] - right_wrist_distance.min())
    right_motion = _max_displacement(right_object)
    left_motion = _max_displacement(left_object)
    reasons: list[str] = []
    if right_id == left_id:
        reasons.append("shared_right_left_object")
    if reject:
        reasons.append("retarget_reject")
    if flags:
        reasons.append("quality_flags")
    if right_motion < 0.05:
        reasons.append("right_object_motion_below_5cm")
    if approach_delta < 0.03:
        reasons.append("right_wrist_approach_below_3cm")
    eligible = not reasons
    return {
        "clip": raw_path.stem,
        "raw_path": str(raw_path),
        "converted_path": str(converted_path),
        "frames": int(len(right_object)),
        "fps": fps,
        "right_object_id": right_id,
        "left_object_id": left_id,
        "shared_right_left_object": right_id == left_id,
        "right_object_max_displacement_m": right_motion,
        "left_object_max_displacement_m": left_motion,
        "right_object_path_m": _path_length(right_object),
        "left_object_path_m": _path_length(left_object),
        "right_wrist_object_distance_start_m": float(right_wrist_distance[0]),
        "right_wrist_object_distance_min_m": float(right_wrist_distance.min()),
        "right_wrist_approach_delta_m": approach_delta,
        "left_wrist_object_distance_start_m": float(left_wrist_distance[0]),
        "left_wrist_object_distance_min_m": float(left_wrist_distance.min()),
        "retarget_flags": flags,
        "retarget_reject": reject,
        "right_hand_projection_candidate": eligible,
        "eligibility_reasons": reasons,
    }


def _select(records: list[dict[str, object]], count: int) -> list[dict[str, object]]:
    eligible = [row for row in records if row["right_hand_projection_candidate"]]
    eligible.sort(
        key=lambda row: (
            float(row["left_object_max_displacement_m"]),
            -float(row["right_wrist_approach_delta_m"]),
            -float(row["right_object_path_m"]),
            str(row["clip"]),
        )
    )
    selected: list[dict[str, object]] = []
    seen_objects: set[str] = set()
    for row in eligible:
        object_id = str(row["right_object_id"])
        if object_id in seen_objects:
            continue
        selected.append(row)
        seen_objects.add(object_id)
        if len(selected) == count:
            break
    if len(selected) < count:
        selected_names = {str(row["clip"]) for row in selected}
        selected.extend(row for row in eligible if str(row["clip"]) not in selected_names)
        selected = selected[:count]
    return selected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--converted-dir", type=Path, required=True)
    parser.add_argument("--report-csv", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase1-count", type=int, default=16)
    args = parser.parse_args()
    if args.phase1_count < 4:
        raise ValueError("--phase1-count must leave room for a four-clip holdout")

    report_path = args.report_csv or args.raw_dir.parent / "report.csv"
    reports = _report_rows(report_path)
    raw_paths = sorted(args.raw_dir.glob("*.npz"))
    if not raw_paths:
        raise SystemExit(f"no raw clips found in {args.raw_dir}")
    records = [
        _record(path, args.converted_dir / path.name, reports.get(path.stem, {}))
        for path in raw_paths
    ]
    selected = _select(records, args.phase1_count)
    if len(selected) < args.phase1_count:
        raise ValueError(
            f"only {len(selected)} eligible clips available, requested {args.phase1_count}"
        )

    selected_by_object = sorted(selected, key=lambda row: (str(row["right_object_id"]), str(row["clip"])))
    holdout_count = args.phase1_count // 4
    holdout = selected_by_object[:holdout_count]
    holdout_names = {str(row["clip"]) for row in holdout}
    train = [row for row in selected if str(row["clip"]) not in holdout_names]
    selected_names = {str(row["clip"]) for row in selected}
    for row in records:
        name = str(row["clip"])
        row["phase1_split"] = "train" if name in {str(x["clip"]) for x in train} else (
            "holdout" if name in holdout_names else ("candidate_pool" if row["right_hand_projection_candidate"] else "excluded")
        )

    manifest = {
        "format_version": 1,
        "robot": "sharpa_right",
        "source": "benchmark50 Sharpa retargeted records already present on the server",
        "raw_dir": str(args.raw_dir),
        "converted_dir": str(args.converted_dir),
        "report_csv": str(report_path),
        "interpretation": "right_hand_projection_with_left_context_annotations",
        "selection_rule": {
            "right_and_left_object_ids_must_differ": True,
            "retarget_reject_must_be_empty": True,
            "retarget_flags_must_be_empty": True,
            "right_object_max_displacement_min_m": 0.05,
            "right_wrist_approach_delta_min_m": 0.03,
            "selection_order": "left_object_motion, right_wrist_approach_delta, right_object_path, clip",
            "phase1_count": args.phase1_count,
            "holdout_count": holdout_count,
        },
        "phase1_train": sorted(str(row["clip"]) for row in train),
        "phase1_holdout": sorted(str(row["clip"]) for row in holdout),
        "phase1_right_object_ids_train": sorted(str(row["right_object_id"]) for row in train),
        "phase1_right_object_ids_holdout": sorted(str(row["right_object_id"]) for row in holdout),
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    csv_path = args.output.with_suffix(".csv")
    fields = sorted({key for row in records for key, value in row.items() if not isinstance(value, list)})
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in records:
            writer.writerow({key: row.get(key) for key in fields})
    print(json.dumps({"clips": len(records), "eligible": sum(row["right_hand_projection_candidate"] for row in records), "phase1_train": len(train), "phase1_holdout": len(holdout), "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
