"""Run a full-length, unassisted physical sanity replay on Phase 4 candidates."""

import argparse
import csv
import gc
import json
from pathlib import Path

import torch

from audit_spider_scale import read_rows
from blinkmimic.dr import XiLayout
from blinkmimic.env import TrackingSim, make_sim, resolve_object_mjcfs
from blinkmimic.kinematics import Kinematics
from blinkmimic.mdp import MDP, RewardCfg
from blinkmimic.robot import get_robot
from convert_spider_sharpa import writable_output
from replay_spider_sharpa import ACTION_CLIP, ACTION_SCALE, load_aligned_motions, replay


def run(rows, object_root):
    robot = get_robot("sharpa")
    dev = "cuda:0"
    kin = Kinematics(robot, dev)
    files = sorted(row["motion_path"] for row in rows)
    motion, teacher, ctrl, frames = load_aligned_motions(files, robot, kin, dev, "spider_ctrl")
    objects = resolve_object_mjcfs(str(object_root), motion.clip_object_ids, True)
    fixtures = {row["clip"]: row["context_xml"] for row in rows if row["context_xml"]}
    mdp = MDP(kin, motion, torch.tensor(robot.default_joint_pos_list(), device=dev),
              XiLayout(robot, dev).dim, robot.sensing, cfg=RewardCfg(profile="wuji_v1"),
              include_root_position_error=True, wrist_residual=True)
    sim = TrackingSim(make_sim(robot, object_count=len(objects) + len(set(fixtures.values()))),
                      len(files), robot, motion, mdp, dev, eval_mode=True, randomize=False,
                      dynamic_object=True, object_mjcfs=objects, object_ref_velocity=True,
                      action_mode="dex_residual", residual_scale=ACTION_SCALE, residual_clip=ACTION_CLIP,
                      residual_ema=1., context_mjcfs=fixtures)
    evidence, _ = replay(sim, kin, teacher, ctrl, frames, "spider_ctrl", stability_only=True)
    if set(evidence) != {row["clip"] for row in rows}:
        raise ValueError("native replay did not cover the supplied candidate clips")
    return evidence


def physical_verdict(metrics):
    if metrics["nonfinite_native"] or not metrics["full_replay"]:
        return "nonfinite_or_incomplete_native_integration"
    # A one-step ejection of one metre is a numerical blow-up at 50 Hz. Total
    # deviation from the teacher is diagnostic only, including drift past 20 cm.
    if metrics["peak_object_displacement_per_step_m"] >= 1.:
        return "one_step_object_ejection_at_least_one_metre"
    if metrics["hand_contact_frac"] < .10:
        return "less_than_ten_percent_object_contact"
    return ""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("candidates", "object_root", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--assets_per_scene", type=int, default=20)
    args = parser.parse_args()
    if not 1 <= args.assets_per_scene <= 25:
        parser.error("--assets_per_scene must be between 1 and 25")
    root = writable_output(args.output)
    root.mkdir(parents=True, exist_ok=True)
    rows = read_rows(args.candidates)
    rows.sort(key=lambda row: (int(row["frames"]), row["clip"]))
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = True
    results = {}
    for begin in range(0, len(rows), args.assets_per_scene):
        evidence = run(rows[begin:begin + args.assets_per_scene], args.object_root)
        results.update(evidence)
        history = root / "physical_evidence.tmp"
        history.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
        history.replace(root / "physical_evidence.json")
        print(f"{len(results)}/{len(rows)} candidate clips replayed", flush=True)
        gc.collect()
        torch.cuda.empty_cache()
    output = [{**row, "hand_contact_frac": results[row["clip"]]["hand_contact_frac"],
               "physical_sanity_passed": str(not physical_verdict(results[row["clip"]])).lower(),
               "physical_excluded_reason": physical_verdict(results[row["clip"]])} for row in rows]
    with (root / "physically_screened_candidates.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)


if __name__ == "__main__":
    main()
