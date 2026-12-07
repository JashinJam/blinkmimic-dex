"""Audit disjoint Phase 4 capacity before committing any GPU training budget."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path


SOURCES = ("dexycb_lifted", "hot3d_v2", "hrdexdb_24f", "oakink_lifted")
LIMITS = (
    ("fk_tip_max_err_mm", .1),
    ("max_hand_object_penetration_mm", 15.),
    ("p95_second_diff_deg", 2.5),
    ("max_hand_support_penetration_mm", 20.),
)
EXCLUSIONS = ("articulated_or_precision_task", "incomplete_or_short_motion")


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def at_most(row, field, limit):
    try:
        actual = float(row[field])
    except (ValueError, TypeError):
        return False
    return math.isfinite(actual) and 0 <= actual <= limit


def static_rejection(row, canonical):
    if exclusions := [reason for reason in EXCLUSIONS if reason in row["excluded_reason"]]:
        return exclusions
    for key, name in (("source_motion_path", "trajectory_mjwp.npz"), ("kinematic_npz_path", "trajectory_kinematic.npz")):
        original = Path(row[key])
        if original.name != name or not original.is_file() or not original.resolve().is_relative_to(canonical.resolve()):
            return ["missing_canonical_" + name]
    if not Path(row["motion_path"]).is_file() or row["o1_lineage_status"] != "verified":
        return ["missing_verified_conversion"]
    return [name for name, limit in LIMITS if not at_most(row, name, limit)]


def audit(catalog, canonical, continuity, min_holdout=35):
    source_manifest = canonical / "manifest.json"
    with source_manifest.open() as stream:
        official = [row for row in json.load(stream)["runs"] if row["robot_type"] == "sharpa"]
    official_keys = {(row["dataset"], row["task"]) for row in official}
    rows = [row for row in read_rows(catalog) if row["source_dataset"] in SOURCES]
    keys = {(row["source_dataset"], row["source_task"]) for row in rows}
    if len(official) != len(official_keys) or len(rows) != len(keys) or keys != official_keys:
        raise ValueError("conversion catalog disagrees with the official Sharpa clip inventory")
    counts = defaultdict(Counter)
    candidates = []
    excluded = []
    for row in rows:
        reasons = static_rejection(row, canonical)
        if reasons:
            excluded.append(dict(clip=row["clip"], object_id=row["object_id"], reasons=reasons))
            counts[row["source_dataset"]].update(reasons)
        else:
            candidates.append(row)
    candidates_by_clip = {r["clip"]: r["object_id"] for r in candidates}
    continuity_by_split = {}
    for split in ("train", "holdout"):
        originals = read_rows(continuity / f"{split}_candidates.csv")
        continuity_by_split[split] = {
            "clips": len(originals), "objects": len({r["object_id"] for r in originals}),
            "missing": [r["clip"] for r in originals if candidates_by_clip.get(r["clip"]) != r["object_id"]],
        }
    by_source = {}
    for source in SOURCES:
        chosen = [r for r in candidates if r["source_dataset"] == source]
        by_source[source] = dict(official_clips=sum(r["source_dataset"] == source for r in rows),
                                 clips=len(chosen), objects=len({r["object_id"] for r in chosen}),
                                 rejections=dict(counts[source]))
    objects = set(candidates_by_clip.values())
    report = {
        "official_clips": len(rows),
        "official_manifest_sha256": hashlib.sha256(source_manifest.read_bytes()).hexdigest(),
        "candidate_catalog_sha256": hashlib.sha256(catalog.read_bytes()).hexdigest(),
        "static_gate_clips": len(candidates), "static_gate_objects": len(objects),
        "minimum_holdout_objects": min_holdout,
        "maximum_disjoint_training_objects": max(0, len(objects) - min_holdout),
        "by_source": by_source, "continuity": continuity_by_split, "static_rejections": excluded,
    }
    return report, candidates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("catalog", "canonical", "continuity", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    report, candidates = audit(args.catalog, args.canonical, args.continuity)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "static_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    with (args.output / "static_candidates.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(candidates[0]))
        writer.writeheader()
        writer.writerows(candidates)
    print(json.dumps({key: value for key, value in report.items() if key != "static_rejections"},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
