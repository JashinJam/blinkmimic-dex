"""Fold the frozen SPIDER kinematic hand poses and sample past commands at 50 Hz."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from convert_spider_sharpa import FULL_ROOT, FoldedHand, canonical_file, read_json, require, sha256, writable_output
from curate_clean_dataset import penetration


KINEMATIC_HZ = 12.5
CONTROL_HZ = 50


def causal_indices(frames: int, source_frames: int) -> np.ndarray:
    """The two aligned clocks share time zero. Integer ticks avoid boundary rounding."""
    require(frames > 0 and source_frames > 0, "empty_command_clock")
    return np.minimum(np.arange(frames, dtype=np.int64) // 4, source_frames - 1)


def fold_commands(hand: FoldedHand, model, qpos: np.ndarray, frames: int):
    require(qpos.ndim == 2 and qpos.shape[1] == model.nq and np.isfinite(qpos[:, :28]).all(),
            "invalid_SPIDER_kinematic_hand_poses")
    hand_only = np.broadcast_to(model.qpos0, qpos.shape).copy()
    hand_only[:, :28] = qpos[:, :28]
    wrist, fingers, error, _, _ = hand.fold(model, hand_only)
    indices = causal_indices(frames, len(qpos))
    return wrist[indices], fingers[indices], indices, error


def sample(source: dict, out: Path, hand: FoldedHand, release):
    clip = source["clip"]
    ik, scene, mano = (canonical_file(source[key]) for key in ("kinematic_npz_path","source_scene","mano_path"))
    require(all(path.is_relative_to(FULL_ROOT) for path in (ik, scene, mano)), "not_a_verified_SPIDER_release")
    source_row = release[str(ik.parent.relative_to(FULL_ROOT))]
    require(source_row["ref_dt"] == 1 / KINEMATIC_HZ, f"unexpected_release_reference_dt:{ik}")
    motion = Path(source["motion_path"])
    require(sha256(motion) == source["motion_sha256"], f"teacher_hash_mismatch:{clip}")
    with np.load(motion, allow_pickle=False) as ref:
        require(float(ref["fps"]) == CONTROL_HZ, "teacher_is_not_50hz")
        # Match the exact frozen O2 MotionLib clock, including its floor on the last frame.
        n = int(np.floor((len(ref["joint_pos"]) - 1) / CONTROL_HZ / .02)) + 1
        p, R, q = ref["root_pos"][:n], ref["root_quat_wxyz"][:n], ref["joint_pos"][:n]
        obj = np.r_[ref["object_pos"][0], ref["object_quat_wxyz"][0]]
    model = mujoco.MjModel.from_xml_path(str(scene))
    with np.load(ik, allow_pickle=False) as data:
        published_frequency = float(data["frequency"])
        qpos = data["qpos"]
    wrist, q_geo, indices, fk = fold_commands(hand, model, qpos, n)
    output = out / "commands" / f"{clip}.npz"
    np.savez_compressed(output, command_rate_hz=CONTROL_HZ, command_source_rate_hz=KINEMATIC_HZ,
                        source_frame_count=len(qpos), control_tick=np.arange(n, dtype=np.int64),
                        human_source_frame=indices, command_root_pos=wrist[:, :3],
                        command_root_quat_wxyz=wrist[:, 3:], command_q_geo=q_geo)
    link = out / "motions" / f"{clip}.npz"
    if not link.exists():
        link.symlink_to(motion)
    require(link.resolve() == motion.resolve(), f"teacher_path_mismatch:{clip}")
    depth_obj, depth_table = penetration(np.r_[wrist[0], q_geo[0], obj][None], source["object_mjcf"],
                                         source["context_xml"])
    translation = wrist[:, :3].astype(np.float64) - p
    rotation = Rotation.from_quat(wrist[:, [4,5,6,3]]) * Rotation.from_quat(R[:, [1,2,3,0]]).inv()
    fingers = q_geo.astype(np.float64) - q
    def differences(p, r, f):
        return dict(wrist_mm=np.linalg.norm(p, axis=-1)*1000, wrist_deg=np.rad2deg(r.magnitude()),
                    finger_deg=np.abs(np.rad2deg(f)).ravel())
    metrics = {
        "total": differences(translation, rotation, fingers),
        "initial": differences(translation[:1], rotation[:1], fingers[:1]),
        "dynamic": differences((translation-translation[0])[1:], rotation[1:] * rotation[0].inv(),
                               (fingers-fingers[0])[1:]),
    }
    row = dict(clip=clip, frames=n, source_frames=len(qpos), fk_tip_max_mm=fk*1000,
               q_geo0_object_penetration_mm=depth_obj*1000, q_geo0_support_penetration_mm=depth_table*1000,
               command_sha256=sha256(output), kinematic_sha256=sha256(ik), scene_sha256=sha256(scene),
               release_ref_dt=source_row["ref_dt"], npz_frequency_metadata=published_frequency,
               hold_last_frames=int(np.count_nonzero(np.arange(n)//4 >= len(qpos))))
    print(clip, f"FK={row['fk_tip_max_mm']:.6f}mm", f"initial={1000*depth_obj:.2f}/{1000*depth_table:.2f}mm",
          flush=True)
    return row, metrics


def write_rows(path, rows, fields=None):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = writable_output(args.output)
    split_rows = {}
    for split, expected, n_objects in (("train",29,24),("holdout",6,6)):
        with (args.frozen / f"{split}_candidates.csv").open(newline="") as stream:
            rows = [row for row in csv.DictReader(stream) if row["o1_lineage_status"] == "verified"]
        require(len(rows) == expected and len({row["clip"] for row in rows}) == expected
                and len({row["object_id"] for row in rows}) == n_objects, f"{split}_frozen_coverage_mismatch")
        split_rows[split] = rows
    require({r["object_id"] for r in split_rows["train"]}.isdisjoint(r["object_id"] for r in split_rows["holdout"]),
            "holdout_object_overlap")
    if not (root/"objects").exists():
        (root/"objects").symlink_to(args.frozen/"objects", target_is_directory=True)
    require((root/"objects").resolve() == (args.frozen/"objects").resolve(), "object_root_mismatch")
    report = ["# O1 人手几何命令与第 0 帧碰撞体检", "",
              "训练集 29 条、24 种物体，留出 6 条、6 种物体，物体 ID 完全互斥。",
              "命令只用源运动学文件的手腕与手指姿态，按源场景的前向运动学折叠自由腕。"
              "两个时钟以各自首帧为零，控制端每四个 50 Hz 时刻更新一次 12.5 Hz 命令，片尾继续保持最近的源命令。",
              "源文件的 `frequency` 字段记录为 50 Hz，发布清单的 `ref_dt=0.08 s` 定义几何姿态行的时间间隔。逐条保存两个来源字段。",
              "动态偏差扣除每条第 0 帧的平移、旋转及手指偏置。腕部统计按帧汇总，手指统计覆盖每帧的 22 个关节。",
              "", "| 集合 | 偏差分量 | 腕平移（mm） | 腕旋转（°） | 手指（°） |",
              "|---|---|---:|---:|---:|"]
    release = {row["path"]: row for row in read_json(FULL_ROOT/"manifest.json")["runs"]
               if row["robot_type"] == "sharpa"}
    hand = FoldedHand.native()
    summary, all_rows = {}, []
    for split, rows in split_rows.items():
        folder = root/split
        for name in ("motions","commands"):
            (folder/name).mkdir(parents=True, exist_ok=True)
        write_rows(root/f"{split}_candidates.csv", rows)
        write_rows(folder/"context_manifest.csv", rows, ("clip","context_xml"))
        results, metrics = zip(*(sample(row, folder, hand, release) for row in rows))
        all_rows.extend(dict(row, split=split) for row in results)
        summary[split] = dict(clips=len(rows), objects=len({r["object_id"] for r in rows}),
                              fk_tip_max_mm=max(r["fk_tip_max_mm"] for r in results),
                              max_object_penetration_mm=max(r["q_geo0_object_penetration_mm"] for r in results),
                              max_support_penetration_mm=max(r["q_geo0_support_penetration_mm"] for r in results),
                              object_over_15mm=sum(r["q_geo0_object_penetration_mm"]>15 for r in results),
                              support_over_5mm=sum(r["q_geo0_support_penetration_mm"]>5 for r in results))
        for key, label in (("total","全程"),("initial","第 0 帧常量偏差"),("dynamic","去常量后动态偏差")):
            stats = [np.percentile(np.concatenate([m[key][unit] for m in metrics]), [50,90,100])
                     for unit in ("wrist_mm","wrist_deg","finger_deg")]
            report.append(f"| {split} | {label} | "+" | ".join(" / ".join(f"{v:.2f}" for v in values)
                                                               for values in stats)+" |")
    report.extend(("", "各单元格依次给出中位数、第 90 百分位和最大值。","",
                   "第 0 帧保留场景物体原始位姿，在目标碰撞几何下检查命令手姿。"))
    for split, val in summary.items():
        report.append(f"- {split} 的同名五指尖前向运动学最大误差 {val['fk_tip_max_mm']:.6f} mm。"
                      f"手物 / 手与支承面最大穿透 {val['max_object_penetration_mm']:.2f} / "
                      f"{val['max_support_penetration_mm']:.2f} mm，分别有 "
                      f"{val['object_over_15mm']} 条超过 15 mm、{val['support_over_5mm']} 条超过 5 mm。")
    report.extend(("", "[逐条碰撞与哈希](o1_command_metrics.csv)"))
    write_rows(root/"o1_command_metrics.csv", all_rows)
    (root/"o1_command_summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    (root/"o1_command_report.md").write_text("\n".join(report)+"\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
