"""Build and freeze Phase 4 from two physically verified, disjoint source manifests."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import numpy as np

from audit_spider_scale import EXCLUSIONS, LIMITS, SOURCES, at_most, read_rows
from blinkmimic.object_sdf import ObjectSDF
from build_spider_o1_commands import (
    HOLD_FRAMES, FoldedHand, future_perturbation_difference, hold_command_cache, hold_teacher, motion_summary,
    sample, sha256, wrist_dynamics, write_rows,
)
from convert_spider_sharpa import FULL_ROOT, read_json, require, writable_output


ALPHA = .35
TRAIN_OBJECTS = 96
TRAIN_CLIP_RANGE = range(200, 241)
HOLDOUT_OBJECTS = 30
COMMAND_FIELDS = ("command_root_pos", "command_root_quat_wxyz", "command_q_geo", "human_source_frame", "control_tick")


def make_clip(row, split, output, temporary, hand, release, release_root):
    """Use official wrist FK, then extend the last raw sample before causal smoothing."""
    name = row["clip"]
    filename = f"{name}.npz"
    direct, _ = sample(row, temporary, hand, release, release_root=release_root)
    with np.load(temporary / "commands" / filename, allow_pickle=False) as stream:
        raw = dict(stream)
    wrist = np.column_stack((raw["command_root_pos"], raw["command_root_quat_wxyz"]))
    causal = future_perturbation_difference(wrist, raw["command_q_geo"], raw["human_source_frame"], ALPHA)
    require(causal == 0., f"{name}: future source sample affects current commands")
    nominal = hold_command_cache(raw, ALPHA)
    require(all(np.isfinite(nominal[field]).all() for field in COMMAND_FIELDS), f"{name}: invalid nominal command")
    require(all(np.array_equal(nominal[field][0], raw[field][0]) for field in COMMAND_FIELDS),
            f"{name}: the smoother must preserve frame zero")
    source_motion = Path(row["motion_path"]).resolve()
    eval_motion = output / split / "motions_eval" / filename
    eval_cache = output / split / "commands_eval" / filename
    eval_motion.symlink_to(source_motion)
    np.savez_compressed(eval_cache, **nominal)
    n = len(nominal["control_tick"])
    report = dict(row, nominal_frames=n, future_difference=causal, alpha=ALPHA, eval_command_sha256=sha256(eval_cache),
                  kinematic_sha256=direct["kinematic_sha256"], scene_sha256=direct["scene_sha256"],
                  q_geo0_object_penetration_mm=direct["q_geo0_object_penetration_mm"],
                  q_geo0_support_penetration_mm=direct["q_geo0_support_penetration_mm"])
    if split == "train":
        command = hold_command_cache(raw, ALPHA, HOLD_FRAMES)
        for key in COMMAND_FIELDS:
            require(command[key][:n].tobytes() == nominal[key].tobytes(), f"{name}: extended command prefix differs")
        require(all(np.isfinite(command[key]).all() for key in COMMAND_FIELDS), f"{name}: invalid hold command")
        train_cache = output / "commands_train_hold50" / filename
        np.savez_compressed(train_cache, **command)
        train_motion = output / "motions_train_hold50" / filename
        with np.load(source_motion, allow_pickle=False) as teacher:
            np.savez_compressed(train_motion, **hold_teacher(teacher, n))
        report.update(training_frames=n + HOLD_FRAMES, training_command_sha256=sha256(train_cache),
                      training_motion_sha256=sha256(train_motion))
    return report, wrist_dynamics(nominal["command_root_pos"])


def verify_partition(rows, continuity):
    train, holdout = rows["train"], rows["holdout"]
    per_object = Counter(r["object_id"] for r in train)
    holdout_objects = {r["object_id"] for r in holdout}
    require(not set(per_object) & holdout_objects, "training and holdout have shared physical object identities")
    require(len(train) in TRAIN_CLIP_RANGE and len(per_object) == TRAIN_OBJECTS and max(per_object.values()) <= 3,
            "training requires 200–240 clips, 96 objects and at most three clips per object")
    require(len(holdout) == HOLDOUT_OBJECTS == len(holdout_objects), "holdout needs 30 clips from 30 unique objects")
    require(set(SOURCES) <= {r["source_dataset"] for r in holdout}, "holdout must cover all four official sources")
    for split, data in rows.items():
        originals = {r["clip"]: r["object_id"] for r in read_rows(continuity / f"{split}_candidates.csv")}
        chosen = {r["clip"]: r["object_id"] for r in data}
        require(len(chosen) == len(data) and originals.items() <= chosen.items(), f"{split}: clip coverage or continuity")
        for row in data:
            require(not any(reason in row["excluded_reason"] for reason in EXCLUSIONS)
                    and all(at_most(row, key, maximum) for key, maximum in LIMITS),
                    f"{row['clip']}: hard source and geometry gates required")
            require(row["physical_sanity_passed"] == "true" and float(row["hand_contact_frac"]) >= .10,
                    f"{row['clip']}: native physical sanity evidence required")


def choose_partition(candidates, continuity, train_clips, holdout_clips, min_objects=TRAIN_OBJECTS, max_objects=TRAIN_OBJECTS):
    """Maximize distinct training objects, preserving the two continuity cohorts."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import lil_matrix

    rows = sorted((row for row in candidates if row["physical_sanity_passed"] == "true"), key=lambda row: row["clip"])
    groups = defaultdict(list)
    indices = {}
    for i, row in enumerate(rows):
        groups[row["object_id"]].append(i)
        indices[row["clip"]] = i
    n, m = len(rows), len(groups)
    require(len(indices) == n, "duplicate clip names in the physical candidate inputs")
    require(m >= min_objects + holdout_clips,
            f"{m} independent objects pass replay, at least {min_objects + holdout_clips} required")
    rules, lower, upper = [], [], []

    def add(terms, lo=-np.inf, hi=np.inf):
        rules.append(terms)
        lower.append(lo)
        upper.append(hi)

    for i in range(n):
        add({i: 1, n+i: 1}, hi=1)
    for j, group in enumerate(groups.values()):
        train, holdout = 2*n+j, 2*n+m+j
        add({train: 1, holdout: 1}, hi=1)
        add({**dict.fromkeys(group, 1), train: -1}, lo=0)
        add({**dict.fromkeys(group, 1), train: -3}, hi=0)
        add({**{n+i: 1 for i in group}, holdout: -1}, lo=0, hi=0)
    add({i: 1 for i in range(n)}, lo=train_clips, hi=train_clips)
    add({n+i: 1 for i in range(n)}, lo=holdout_clips, hi=holdout_clips)
    add({2*n+j: 1 for j in range(m)}, lo=min_objects, hi=max_objects)
    for offset, split in ((0, "train"), (n, "holdout")):
        for original in read_rows(continuity / f"{split}_candidates.csv"):
            i = indices.get(original["clip"])
            require(i is not None and rows[i]["object_id"] == original["object_id"],
                    f"{split}: continuity clip failed earlier checks ({original['clip']})")
            add({offset+i: 1}, lo=1, hi=1)
    per_source, remainder = divmod(holdout_clips, len(SOURCES))
    for source in SOURCES:
        add({n+i: 1 for i, row in enumerate(rows) if row["source_dataset"] == source},
            lo=per_source, hi=per_source + bool(remainder))
    size = 2*(n+m)
    coefficients = lil_matrix((len(rules), size))
    for i, terms in enumerate(rules):
        for j, value in terms.items():
            coefficients[i, j] = value
    weights = np.zeros(size)
    weights[:n] = weights[n:2*n] = [-float(row["hand_contact_frac"]) for row in rows]
    weights[2*n:2*n+m] = -(train_clips + holdout_clips + 1.)
    result = milp(weights, integrality=np.ones(size), bounds=Bounds(0, 1),
                  constraints=LinearConstraint(coefficients.tocsc(), lower, upper))
    require(result.success and result.x is not None,
            "no clip assignment satisfies exact counts, disjoint object identities and continuity")
    return {split: [row for i, row in enumerate(rows) if result.x[offset+i] >= .5]
            for offset, split in ((0, "train"), (n, "holdout"))}


def validate_sdfs(rows, cache):
    paths = {r["object_asset_id"]: r["object_mjcf"] for split in rows.values() for r in split}
    for name, path in sorted(paths.items()):
        try:
            sdf = ObjectSDF([path], cache, "cpu")
            require(all(tensor.isfinite().all() for tensor in sdf.buffers()) and (sdf.lower < sdf.upper).all(),
                    "nonfinite table or invalid SDF bounds")
        except (OSError, ValueError) as error:
            raise ValueError(f"{name}: collision XML or SDF validation failed ({error})") from error


def build(rows, continuity, output, release_roots):
    verify_partition(rows, continuity)
    require(not output.exists(), "choose a fresh output directory")
    release = {
        root: {row["path"]: row for row in read_json(root / "manifest.json")["runs"] if row["robot_type"] == "sharpa"}
        for root in release_roots
    }
    hand = FoldedHand.native()
    with TemporaryDirectory(dir=output.parent, prefix=".spider-scale-inputs-") as staging:
        root = Path(staging) / "build"
        scratch = Path(staging) / "raw"
        for folder in ("motions", "commands"):
            (scratch / folder).mkdir(parents=True)
        for folder in ("train/motions_eval", "train/commands_eval", "holdout/motions_eval", "holdout/commands_eval",
                       "motions_train_hold50", "commands_train_hold50", "objects"):
            (root / folder).mkdir(parents=True, exist_ok=True)
        validate_sdfs(rows, root / "cache")
        required_files = set()
        dynamics = []
        summaries = {}
        for split, data in rows.items():
            records = []
            for row in data:
                source = Path(row["kinematic_npz_path"])
                release_root = next((base for base in release if source.is_relative_to(base)), None)
                require(release_root is not None, f"{row['clip']}: source outside the declared releases")
                info, motion = make_clip(row, split, root, scratch, hand, release[release_root], release_root)
                records.append(info)
                dynamics.append(motion)
                obj = Path(row["object_mjcf"])
                asset = root / "objects" / row["object_asset_id"]
                if not asset.exists():
                    asset.symlink_to(obj.parent.parent.resolve(), target_is_directory=True)
                required_files.update(Path(row[key]).resolve() for key in ("source_motion_path", "kinematic_npz_path", "source_scene") if row[key])
                for geometry in (obj, Path(row["context_xml"]) if row["context_xml"] else None):
                    if geometry is not None:
                        required_files.add(geometry.resolve())
                        for mesh in ET.parse(geometry).iter("mesh"):
                            if file := mesh.get("file"):
                                required_files.add((geometry.parent / file).resolve())
            write_rows(root / f"{split}_manifest.csv", records)
            write_rows(root / split / "context_manifest.csv", records, ("clip", "context_xml"))
            durations = [(row["nominal_frames"] - 1) / 50 for row in records]
            summaries[split] = dict(clips=len(records), objects=len({row["object_id"] for row in records}),
                                    collision_assets=len({row["object_asset_id"] for row in records}),
                                    sources=dict(Counter(row["source_dataset"] for row in records)),
                                    duration_s=[min(durations), median(durations), max(durations)])
        metrics = motion_summary(dynamics)
        require(metrics["mod4_ratio"] is not None and metrics["mod4_ratio"] < 1.5,
                f"fixed alpha={ALPHA} command gate failed: {metrics}")
        details = dict(alpha=ALPHA, future_difference=0., **metrics, **summaries)
        (root / "curation_summary.json").write_text(json.dumps(details, indent=2, allow_nan=False) + "\n")
        lines = ["# Phase 4 冻结数据审计", "",
                 "训练和留出按独立物体身份划分。两组身份交集为零，保留原 29 条训练与 6 条留出。",
                 f"使用官方几何腕指命令和固定系数 {ALPHA} 的两级因果平滑，扰动未来帧的最大差为 0.0，"
                 f"四相位步长比为 {metrics['mod4_ratio']:.3f}。只有训练文件追加 50 帧。", "",
                 "| 集合 | 片段 | 物体身份 | 碰撞资产 | 时长最小 / 中位 / 最大（秒） | 来源 |",
                 "|---|---:|---:|---:|---:|---|"]
        for split, d in summaries.items():
            length = " / ".join(f"{x:.2f}" for x in d["duration_s"])
            sources = "、".join(f"{key} {value}" for key, value in sorted(d["sources"].items()))
            lines.append(f"| {split} | {d['clips']} | {d['objects']} | {d['collision_assets']} | {length} | {sources} |")
        (root / "curation_report.md").write_text("\n".join(lines) + "\n")
        hashes = [f"{sha256(p)}  {p}" for p in sorted(required_files)]
        hashes.extend(f"{sha256(p)}  {output / p.relative_to(root)}" for p in sorted(root.rglob("*")) if p.is_file())
        (root / "input.sha256").write_text("\n".join(hashes) + "\n")
        root.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("continuity", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--train_manifest", type=Path)
    parser.add_argument("--holdout_manifest", type=Path)
    parser.add_argument("--screened_manifest", action="append", type=Path)
    parser.add_argument("--train_clips", type=int, default=200)
    parser.add_argument("--release_root", action="append", type=Path)
    args = parser.parse_args()
    if args.train_clips not in TRAIN_CLIP_RANGE:
        parser.error("--train_clips must be between 200 and 240")
    if args.screened_manifest and not (args.train_manifest or args.holdout_manifest):
        rows = choose_partition([r for path in args.screened_manifest for r in read_rows(path)], args.continuity,
                                args.train_clips, HOLDOUT_OBJECTS)
    elif args.train_manifest and args.holdout_manifest and not args.screened_manifest:
        rows = {split: read_rows(getattr(args, f"{split}_manifest")) for split in ("train", "holdout")}
    else:
        parser.error("choose screened candidates or supply both selected split manifests")
    build(rows, args.continuity, writable_output(args.output), args.release_root or [FULL_ROOT])


if __name__ == "__main__":
    main()
