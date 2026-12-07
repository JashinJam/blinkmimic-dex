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
HOLD_FRAMES = 50
HOLD_ALPHAS = (.35, .30, .28, .25)
TEACHER_POSES = ("root_pos", "root_quat_wxyz", "joint_pos", "object_pos", "object_quat_wxyz")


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


def shortest_slerp(start, target, alpha):
    dot = np.dot(start, target)
    if dot < 0:
        target, dot = -target, -dot
    tangent = target - dot * start
    length = np.linalg.norm(tangent)
    if length <= np.finfo(start.dtype).eps:
        return start
    angle = alpha * np.arctan2(length, dot)
    result = np.cos(angle) * start + np.sin(angle) * (tangent / length)
    return result / np.linalg.norm(result)


def smooth_commands(wrist, fingers, alpha):
    """Two causal EMA stages. Rotation stages interpolate on the shortest arc."""
    if not 0 < alpha <= 1:
        raise ValueError("causal filter alpha must be in (0, 1]")
    positions_and_joints = np.concatenate((wrist[:, :3], fingers), axis=1).astype(np.float64)
    raw_quats = wrist[:, 3:].astype(np.float64)
    raw_quats /= np.linalg.norm(raw_quats, axis=1, keepdims=True)
    smooth = positions_and_joints.copy()
    smooth_quats = raw_quats.copy()
    stage1 = stage2 = smooth[0].copy()
    rotation1 = rotation2 = smooth_quats[0].copy()
    for frame in range(1, len(wrist)):
        stage1 = stage1 + alpha * (positions_and_joints[frame] - stage1)
        stage2 = stage2 + alpha * (stage1 - stage2)
        rotation1 = shortest_slerp(rotation1, raw_quats[frame], alpha)
        rotation2 = shortest_slerp(rotation2, rotation1, alpha)
        smooth[frame] = stage2
        smooth_quats[frame] = rotation2
    result = np.column_stack((smooth[:, :3], smooth_quats)).astype(wrist.dtype)
    joints = smooth[:, 3:].astype(fingers.dtype)
    result[0] = wrist[0]
    joints[0] = fingers[0]
    return result, joints


def future_perturbation_difference(wrist, fingers, indices, alpha):
    expected = smooth_commands(wrist, fingers, alpha)
    difference = 0.
    for cutoff in {0, len(wrist) // 2, len(wrist) - 2}:
        future = indices > indices[cutoff]
        shifted_wrist = wrist.copy()
        shifted_fingers = fingers.copy()
        shifted_wrist[future, :3] += .5
        shifted_wrist[future, 3:] = np.roll(shifted_wrist[future, 3:], 1, axis=1)
        shifted_fingers[future] -= .5
        shifted = smooth_commands(shifted_wrist, shifted_fingers, alpha)
        difference = max(difference, *(float(np.abs(a[:cutoff+1] - b[:cutoff+1]).max())
                                       for a, b in zip(expected, shifted)))
    return difference


def wrist_dynamics(position):
    """Use the destination control tick for each displacement's modulo group."""
    position = position.astype(np.float64)
    step = np.linalg.norm(np.diff(position, axis=0), axis=1) * 1000
    phase = np.arange(1, len(position)) % 4
    return (np.linalg.norm(np.diff(position, n=2, axis=0), axis=1) * 1000,
            [step[phase == i] for i in range(4)])


def motion_summary(values):
    d2, phase_steps = zip(*values)
    phases = [float(np.concatenate(phase).mean()) for phase in zip(*phase_steps)]
    return dict(wrist_d2_mm=float(np.concatenate(d2).mean()), mod4_step_mean_mm=phases,
                mod4_ratio=max(phases) / min(phases) if min(phases) else None)


def append_static_tail(values, frames=HOLD_FRAMES):
    return np.concatenate((values, np.repeat(values[-1:], frames, axis=0)))


def hold_command_cache(raw, alpha, hold_frames=0):
    wrist = np.column_stack((raw["command_root_pos"], raw["command_root_quat_wxyz"]))
    fingers = raw["command_q_geo"]
    source_count = int(raw["source_frame_count"])
    if hold_frames:
        # The extension is a pause of the last *observed* sample, even if the
        # actual source file contains additional samples past the physical clip.
        source_count = int(raw["human_source_frame"][-1]) + 1
        wrist = append_static_tail(wrist, hold_frames)
        fingers = append_static_tail(fingers, hold_frames)
    poses, joints = smooth_commands(wrist, fingers, alpha)
    return dict(
        command_rate_hz=raw["command_rate_hz"], command_source_rate_hz=raw["command_source_rate_hz"],
        source_frame_count=np.array(source_count), original_source_frame_count=raw["source_frame_count"],
        control_tick=np.arange(len(poses), dtype=np.int64),
        human_source_frame=causal_indices(len(poses), source_count),
        command_root_pos=poses[:, :3], command_root_quat_wxyz=poses[:, 3:], command_q_geo=joints,
        causal_filter="cascaded_ema", causal_filter_alpha=alpha,
        nominal_control_frames=len(raw["control_tick"]), hold_frames=hold_frames,
    )


def hold_teacher(teacher, nominal_frames):
    fps = float(teacher["fps"])
    require(fps == CONTROL_HZ, "hold teacher must be 50 Hz")
    result = {key: teacher[key] for key in teacher.files if key not in (*TEACHER_POSES, "finger_ctrl", "source_fps_time")}
    result.update({key: append_static_tail(teacher[key][:nominal_frames]) for key in TEACHER_POSES})
    ticks = int(np.floor((len(result["joint_pos"]) - 1) / fps / .02)) + 1
    require(ticks == nominal_frames + HOLD_FRAMES, "hold extension does not match native MotionLib clock")
    result.update(nominal_control_frames=nominal_frames, hold_frames=HOLD_FRAMES)
    return result


def scan_and_build_hold(frozen, root):
    entries = []
    with (frozen/"o1_command_metrics.csv").open(newline="") as stream:
        raw_hashes = {(r["split"], r["clip"]): r["command_sha256"] for r in csv.DictReader(stream)}
    for split, count, objects in (("train", 29, 24), ("holdout", 6, 6)):
        with (frozen/f"{split}_candidates.csv").open(newline="") as stream:
            sources = list(csv.DictReader(stream))
        require(len(sources) == len({r["clip"] for r in sources}) == count
                and len({r["object_id"] for r in sources}) == objects
                and all(r["o1_lineage_status"] == "verified" for r in sources), f"{split} coverage")
        write_rows(root/f"{split}_candidates.csv", sources)
        (root/split).mkdir(exist_ok=True)
        write_rows(root/split/"context_manifest.csv", sources, ("clip", "context_xml"))
        for row in sources:
            name = row["clip"]
            path = frozen/split/"commands"/f"{name}.npz"
            motion_path = (frozen/split/"motions"/path.name).resolve()
            require(sha256(path) == raw_hashes[split, name] and sha256(motion_path) == row["motion_sha256"],
                    f"{name}: frozen input identity")
            with np.load(path, allow_pickle=False) as archive:
                raw = dict(archive)
            n = len(raw["control_tick"])
            wrist = np.column_stack((raw["command_root_pos"], raw["command_root_quat_wxyz"]))
            with np.load(motion_path, allow_pickle=False) as teacher:
                ref = teacher["root_pos"][:n]
                obj = np.r_[teacher["object_pos"][0], teacher["object_quat_wxyz"][0]]
            depths = penetration(np.r_[wrist[0], raw["command_q_geo"][0], obj][None],
                                 row["object_mjcf"], row["context_xml"])
            entries.append(dict(split=split, row=row, raw=raw, wrist=wrist, ref=ref,
                                motion_path=motion_path, depths_mm=np.asarray(depths) * 1000))
    ids = [{e["row"]["object_id"] for e in entries if e["split"] == split} for split in ("train", "holdout")]
    require(ids[0].isdisjoint(ids[1]), "holdout_object_overlap")
    depth_obj, depth_table = np.max([e["depths_mm"] for e in entries], axis=0)
    raw_dynamics = motion_summary([wrist_dynamics(e["wrist"][:, :3]) for e in entries])
    candidates = []
    for alpha in HOLD_ALPHAS:
        distances, dynamics = [], []
        causal, initial = 0., 0.
        for e in entries:
            raw, wrist = e["raw"], e["wrist"]
            out = hold_command_cache(raw, alpha)
            p = out["command_root_pos"]
            distances.extend(np.linalg.norm(p.astype(np.float64) - e["ref"], axis=1) * 1000)
            dynamics.append(wrist_dynamics(p))
            causal = max(causal, future_perturbation_difference(wrist, raw["command_q_geo"],
                                                               raw["human_source_frame"], alpha))
            for field in ("command_root_pos", "command_root_quat_wxyz", "command_q_geo"):
                initial = max(initial, float(np.abs(out[field][0] - raw[field][0]).max()))
        metrics = motion_summary(dynamics)
        p90 = float(np.percentile(distances, 90))
        ratio = metrics["mod4_ratio"]
        passed = (causal == 0. and metrics["wrist_d2_mm"] < 2. and ratio is not None and ratio < 1.5
                  and p90 <= 80. and initial == 0. and depth_obj <= 1.32 and depth_table == 0.)
        candidates.append(dict(alpha=alpha, future_max_diff=causal, initial_max_diff=initial,
                               wrist_teacher_p90_mm=p90, **metrics, passed=bool(passed)))
    winner = next((r for r in candidates if r["passed"]), None)
    summary = dict(raw=raw_dynamics, candidates=candidates, selected=winner, released=winner is not None,
                   max_initial_hand_object_mm=float(depth_obj), max_initial_support_mm=float(depth_table))
    (root/"o1_command_summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    report = [
        "# O1-Smooth+Hold 命令验收", "",
        "扫描在 29 条训练与 6 条互斥留出原长命令上完成。步长按到达帧号对 4 取余，统计按帧汇总。"
        "使用原始 SPIDER 官方运动学姿态生成的 50 Hz 零阶保持命令。", "",
        "| 系数 α | 未来帧扰动最大差 | 腕二阶差分 mm | 模 4 步长比 | 腕偏差 p90 mm | 第 0 帧最大差 | 放行 |",
        "|---:|---:|---:|---:|---:|---:|:---|",
    ]
    for row in candidates:
        report.append(f"| {row['alpha']:.2f} | {row['future_max_diff']:.1f} | {row['wrist_d2_mm']:.3f} | "
                      f"{row['mod4_ratio']:.3f}× | {row['wrist_teacher_p90_mm']:.2f} | "
                      f"{row['initial_max_diff']:.1f} | {'通过' if row['passed'] else '未通过'} |")
    report.extend(("", f"第 0 帧手物最大穿透 {depth_obj:.3f} mm，穿桌 {depth_table:.3f} mm。",
                   f"原始零阶保持命令的腕二阶差分均值 {raw_dynamics['wrist_d2_mm']:.3f} mm。"))
    if winner is None:
        (root/"o1_command_report.md").write_text("\n".join(report + ["", "四档均未通过。"])+"\n")
        return
    alpha = winner["alpha"]
    report.extend(("", f"锁定通过门槛的最大系数 **{alpha:.2f}**。模 4 位移均值依次为 "
                   + " / ".join(f"{x:.3f}" for x in winner["mod4_step_mean_mm"]) + " mm。",
                   "训练用物理参考重复末姿态 50 帧。几何腕指命令先重复原始末帧 50 次再整体平滑，"
                   "前段与原长评测命令逐字节一致。评测仍使用原长度。"))
    (root/"objects").symlink_to((frozen/"objects").resolve(), target_is_directory=True)
    for folder in ("train/motions_eval", "train/commands_eval", "holdout/motions_eval", "holdout/commands_eval",
                   "motions_train_hold50", "commands_train_hold50"):
        (root/folder).mkdir()
    manifest = []
    for e in entries:
        split, name, raw = e["split"], e["row"]["clip"], e["raw"]
        file = f"{name}.npz"
        eval_cache, eval_motion = root/split/"commands_eval"/file, root/split/"motions_eval"/file
        eval_motion.symlink_to(e["motion_path"])
        nominal = hold_command_cache(raw, alpha)
        np.savez_compressed(eval_cache, **nominal)
        n = len(raw["control_tick"])
        row = dict(split=split, clip=name, object_id=e["row"]["object_id"], nominal_frames=n,
                   evaluation_cache_sha256=sha256(eval_cache), source_motion_sha256=e["row"]["motion_sha256"],
                   training_frames="", training_cache_sha256="", training_motion_sha256="")
        if split == "train":
            train_cache, train_motion = root/"commands_train_hold50"/file, root/"motions_train_hold50"/file
            extended = hold_command_cache(raw, alpha, HOLD_FRAMES)
            for key in ("command_root_pos", "command_root_quat_wxyz", "command_q_geo", "human_source_frame", "control_tick"):
                require(extended[key][:n].tobytes() == nominal[key].tobytes(), f"{name}: evaluation prefix mismatch")
            with np.load(e["motion_path"], allow_pickle=False) as teacher:
                np.savez_compressed(train_motion, **hold_teacher(teacher, n))
            np.savez_compressed(train_cache, **extended)
            row.update(training_frames=n+HOLD_FRAMES, training_cache_sha256=sha256(train_cache),
                       training_motion_sha256=sha256(train_motion))
        manifest.append(row)
    write_rows(root/"hold50_manifest.csv", manifest)
    report.extend(("", "[样本长度与内容校验值](hold50_manifest.csv)"))
    (root/"o1_command_report.md").write_text("\n".join(report)+"\n")


def sample(source: dict, out: Path, hand: FoldedHand, release, causal_filter="none", alpha=.45, release_root=FULL_ROOT):
    clip = source["clip"]
    ik, scene, mano = (canonical_file(source[key]) for key in ("kinematic_npz_path","source_scene","mano_path"))
    require(all(path.is_relative_to(release_root) for path in (ik, scene, mano)), "not_a_verified_SPIDER_release")
    source_row = release[str(ik.parent.relative_to(release_root))]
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
    raw_dynamics = wrist_dynamics(wrist[:, :3])
    metadata, checks = {}, {}
    if causal_filter == "cascaded_ema":
        raw_wrist, raw_q = wrist, q_geo
        wrist, q_geo = smooth_commands(raw_wrist, raw_q, alpha)
        checks = dict(
            future_perturbation_max_diff=future_perturbation_difference(raw_wrist, raw_q, indices, alpha),
            frame_0_max_diff=max(float(np.abs(wrist[0] - raw_wrist[0]).max()),
                                 float(np.abs(q_geo[0] - raw_q[0]).max())))
        metadata = dict(causal_filter=causal_filter, causal_filter_alpha=alpha)
    output = out / "commands" / f"{clip}.npz"
    np.savez_compressed(output, command_rate_hz=CONTROL_HZ, command_source_rate_hz=KINEMATIC_HZ,
                        source_frame_count=len(qpos), control_tick=np.arange(n, dtype=np.int64),
                        human_source_frame=indices, command_root_pos=wrist[:, :3],
                        command_root_quat_wxyz=wrist[:, 3:], command_q_geo=q_geo, **metadata)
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
        "raw_dynamics": raw_dynamics,
        "command_dynamics": wrist_dynamics(wrist[:, :3]),
    }
    row = dict(clip=clip, frames=n, source_frames=len(qpos), fk_tip_max_mm=fk*1000,
               q_geo0_object_penetration_mm=depth_obj*1000, q_geo0_support_penetration_mm=depth_table*1000,
               command_sha256=sha256(output), kinematic_sha256=sha256(ik), scene_sha256=sha256(scene),
               release_ref_dt=source_row["ref_dt"], npz_frequency_metadata=published_frequency,
               hold_last_frames=int(np.count_nonzero(np.arange(n)//4 >= len(qpos))), **checks)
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
    parser.add_argument("--causal_filter", choices=("none", "cascaded_ema"), default="none")
    parser.add_argument("--causal_filter_alpha", type=float, default=.45)
    parser.add_argument("--scan_hold50", action="store_true", help="select a filter on frozen ZOH commands and build train-only tails")
    args = parser.parse_args()
    if not 0 < args.causal_filter_alpha <= 1:
        parser.error("--causal_filter_alpha must be in (0, 1]")
    root = writable_output(args.output)
    if args.scan_hold50:
        scan_and_build_hold(args.frozen, root)
        return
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
    summary, all_rows, all_metrics = {}, [], []
    for split, rows in split_rows.items():
        folder = root/split
        for name in ("motions","commands"):
            (folder/name).mkdir(parents=True, exist_ok=True)
        write_rows(root/f"{split}_candidates.csv", rows)
        write_rows(folder/"context_manifest.csv", rows, ("clip","context_xml"))
        results, metrics = zip(*(sample(row, folder, hand, release, args.causal_filter, args.causal_filter_alpha)
                                 for row in rows))
        all_rows.extend(dict(row, split=split) for row in results)
        all_metrics.extend(metrics)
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
    if args.causal_filter == "cascaded_ema":
        raw = motion_summary([m["raw_dynamics"] for m in all_metrics])
        filtered = motion_summary([m["command_dynamics"] for m in all_metrics])
        wrist_p90 = float(np.percentile(np.concatenate([m["total"]["wrist_mm"] for m in all_metrics]), 90))
        future_difference = max(row["future_perturbation_max_diff"] for row in all_rows)
        first_difference = max(row["frame_0_max_diff"] for row in all_rows)
        object_depth = max(row["q_geo0_object_penetration_mm"] for row in all_rows)
        support_depth = max(row["q_geo0_support_penetration_mm"] for row in all_rows)
        smoothness_ratio = filtered["mod4_ratio"]
        gates = dict(causal=future_difference == 0., wrist_d2=filtered["wrist_d2_mm"] < 2.,
                     mod4_ratio=smoothness_ratio is not None and smoothness_ratio < 1.5,
                     teacher_p90=wrist_p90 <= 80.,
                     initial_pose=first_difference == 0. and object_depth <= 1.32 and support_depth == 0.)
        summary["smoothing"] = dict(
            alpha=args.causal_filter_alpha, raw=raw, filtered=filtered, wrist_teacher_p90_mm=wrist_p90,
            future_perturbation_max_diff=future_difference, frame_0_max_diff=first_difference,
            initial_object_penetration_mm=object_depth, initial_support_penetration_mm=support_depth,
            gates=gates, released=all(gates.values()))
        report.extend(("", "## 平滑命令放行检查", "",
                       f"两级因果指数移动平均系数为 {args.causal_filter_alpha:g}。"
                       "35 条轨迹按有效帧汇总。每步位移以到达的 50 Hz 控制帧计入模 4 分组。",
                       "", "| 检查 | 实测 | 门槛 | 结果 |", "|---|---:|---:|:---|"))
        checks = (
            ("causal", "扰动未来源样本后过去指令的最大差", f"{future_difference:.1f}", "等于 0.0"),
            ("wrist_d2", "腕位置二阶差分均值", f"{filtered['wrist_d2_mm']:.3f} mm", "< 2.0 mm"),
            ("mod4_ratio", "四组步长均值的最大 / 最小值",
             f"{smoothness_ratio:.3f}×" if smoothness_ratio is not None else "未定义", "< 1.5×"),
            ("teacher_p90", "相对离线物理参考的腕位置差 p90", f"{wrist_p90:.2f} mm", "≤ 80 mm"),
            ("initial_pose", "第 0 帧命令变化、手物穿透、穿桌深度",
             f"{first_difference:.1f} / {object_depth:.3f} mm / {support_depth:.3f} mm",
             "0.0 / ≤ 1.32 mm / 0.00 mm"),
        )
        for key, name, value, threshold in checks:
            report.append(f"| {name} | {value} | {threshold} | {'通过' if gates[key] else '未通过'} |")
        phases = " / ".join(f"{v:.3f}" for v in filtered["mod4_step_mean_mm"])
        report.extend(("", f"平滑后的模 4 步长均值依次为 {phases} mm。"
                       f"原始零阶保持指令在同一全帧集合的腕部二阶差分均值为 {raw['wrist_d2_mm']:.3f} mm。",
                       f"综合结论为{'放行' if all(gates.values()) else '未放行'}。"))
    report.extend(("", "[逐条碰撞与哈希](o1_command_metrics.csv)"))
    write_rows(root/"o1_command_metrics.csv", all_rows)
    (root/"o1_command_summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    (root/"o1_command_report.md").write_text("\n".join(report)+"\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
