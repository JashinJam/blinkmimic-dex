"""Convert FlashDex MuJoCo physical-retarget (q_phys) Sharpa clips to BlinkMimic motion NPZ.

Why this exists
---------------
``convert_oakink2_sharpa.py`` runs an object-free, frame-causal geometry solver
(``CausalHandMapper``, q_geo) and writes its output as the BlinkMimic training
reference.  FlashDex's own role split is different: the clean robot ``joint_pos``
of the physical retarget (q_phys) is the privileged reset / critic / reward
reference, while q_geo only feeds the deployed actor command.  Using q_geo as
the training reference is one root cause of a hand that pierces or misses the
object (review/AUDIT_LOG.md HR-015).

This script takes the q_phys output of ``kinematic_retargeting.py robot=sharpa``
(``retargeted/*.npz`` with a 28-dim ``qpos``) and writes the BlinkMimic clip
format without doing any IK:

* ``root_pos`` (T, 3) / ``root_quat_wxyz`` (T, 4): world pose of the folded wrist
  body ``R_forearm_rot_y_link``, obtained by forward kinematics of the source
  MJCF at the recorded q_phys ``qpos``.  The six serial wrist joints are folded
  into that free root, exactly like ``tools/build_sharpa_mjcf.py``.
* ``joint_pos`` (T, 22): the 22 finger joints in ``sharpa_constants.JOINT_NAMES``
  order, copied from q_phys.
* ``object_pos`` / ``object_quat_wxyz``: copied from ``obj_right_pose``.
* ``desk_context_*`` / ``support_disks``: copied verbatim for the later
  second-object task.  Their frame range is the whole source sequence, not the
  clip, so they are provenance for now and are not consumed by ``MotionLib``.
* ``human_*``: copied from the source MANO record so a separate q_geo cache can
  be generated from the same file.

Every converted clip carries an FK consistency check: the folded BlinkMimic
model is driven with ``root`` + ``joint_pos`` and its fingertip sites are
compared against the source model driven with the full q_phys ``qpos``.  A clip
whose residual is above ``--max-tip-residual-m`` fails instead of being written.

Usage
-----
    python tools/convert_qphys_sharpa.py \
        --retargeted-dir <experiment>/input/retargeted \
        --output-dir <experiment>/results/qphys_npz
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parents[1]
SOURCE_XML = REPO / "assets" / "sharpa" / "source" / "right.xml"
FOLDED_XML = REPO / "assets" / "sharpa" / "sharpa_right.xml"

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
SHARPA_JOINT_NAMES = (
    "right_thumb_CMC_FE", "right_thumb_CMC_AA", "right_thumb_MCP_FE", "right_thumb_MCP_AA", "right_thumb_IP",
    "right_index_MCP_FE", "right_index_MCP_AA", "right_index_PIP", "right_index_DIP",
    "right_middle_MCP_FE", "right_middle_MCP_AA", "right_middle_PIP", "right_middle_DIP",
    "right_ring_MCP_FE", "right_ring_MCP_AA", "right_ring_PIP", "right_ring_DIP",
    "right_pinky_CMC", "right_pinky_MCP_FE", "right_pinky_MCP_AA", "right_pinky_PIP", "right_pinky_DIP",
)
TIP_SITES = tuple(f"track_hand_right_{finger}_tip" for finger in FINGERS)
WRIST_BODY = "R_forearm_rot_y_link"


def mat_to_wxyz(matrix: np.ndarray) -> np.ndarray:
    """Rotation matrices -> scalar-first quaternions (MuJoCo order)."""
    xyzw = Rotation.from_matrix(matrix).as_quat()
    return np.concatenate((xyzw[..., 3:4], xyzw[..., :3]), axis=-1).astype(np.float64)


def unwrap_quat(quat: np.ndarray) -> np.ndarray:
    """Flip quaternion signs so consecutive frames stay in the same hemisphere."""
    out = quat.copy()
    for i in range(1, len(out)):
        if float(np.dot(out[i], out[i - 1])) < 0.0:
            out[i] *= -1.0
    return out


class SourceModel:
    """Source MJCF (6 serial wrist joints + 22 finger joints) used for q_phys FK."""

    def __init__(self, xml: Path) -> None:
        self.model = mujoco.MjModel.from_xml_path(str(xml))
        self.data = mujoco.MjData(self.model)
        names = [self.model.joint(i).name for i in range(self.model.njnt)]
        if self.model.nq != 28 or len(names) != 28:
            raise ValueError(f"{xml}: expected 28 joints, got {len(names)}")
        wrist = [i for i, n in enumerate(names) if n.startswith("R_forearm_")]
        finger = [i for i, n in enumerate(names) if n.startswith("right_")]
        if len(wrist) != 6 or tuple(names[i] for i in finger) != SHARPA_JOINT_NAMES:
            raise ValueError(f"{xml}: unexpected Sharpa joint layout")
        self.wrist_ids = np.asarray(wrist, dtype=np.int64)
        self.finger_ids = np.asarray(finger, dtype=np.int64)
        self.finger_qpos = self.model.jnt_qposadr[self.finger_ids]
        self.finger_lower = self.model.jnt_range[self.finger_ids, 0].copy()
        self.finger_upper = self.model.jnt_range[self.finger_ids, 1].copy()
        self.target_body = self.model.body(WRIST_BODY).id
        self.tip_sites = [self.model.site(name).id for name in TIP_SITES]
        self.finger_qpos_dense = np.sort(self.model.jnt_qposadr[self.finger_ids])
        if not np.array_equal(self.finger_qpos_dense, np.arange(6, 28)):
            raise ValueError(f"{xml}: finger joints are not the trailing 22 qpos entries")

    def wrist_pose(self, qpos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """World pose of the folded wrist body for one 28-dim q_phys configuration."""
        self.data.qpos[:] = qpos
        mujoco.mj_kinematics(self.model, self.data)
        rot = self.data.xmat[self.target_body].reshape(3, 3).copy()
        return self.data.xpos[self.target_body].copy(), rot

    def tips(self, qpos: np.ndarray) -> np.ndarray:
        self.data.qpos[:] = qpos
        mujoco.mj_kinematics(self.model, self.data)
        return np.stack([self.data.site_xpos[s].copy() for s in self.tip_sites])


class FoldedModel:
    """BlinkMimic MJCF (free root + 22 finger joints) used to verify the conversion."""

    def __init__(self, xml: Path) -> None:
        self.model = mujoco.MjModel.from_xml_path(str(xml))
        self.data = mujoco.MjData(self.model)
        names = [self.model.joint(i).name for i in range(self.model.njnt)]
        free = [i for i, n in enumerate(names) if n == "floating_base_joint"]
        finger = [i for i, n in enumerate(names) if n.startswith("right_")]
        if len(free) != 1 or tuple(names[i] for i in finger) != SHARPA_JOINT_NAMES:
            raise ValueError(f"{xml}: unexpected folded joint layout")
        self.free_id = free[0]
        self.finger_qpos = self.model.jnt_qposadr[np.asarray(finger, dtype=np.int64)]
        self.tip_sites = [self.model.site(name).id for name in TIP_SITES]

    def tips(self, root_pos: np.ndarray, root_quat_wxyz: np.ndarray, joint_pos: np.ndarray) -> np.ndarray:
        self.data.qpos[self.model.jnt_qposadr[self.free_id]: self.model.jnt_qposadr[self.free_id] + 7] = np.concatenate(
            (root_pos, root_quat_wxyz)
        )
        self.data.qpos[self.finger_qpos] = joint_pos
        mujoco.mj_kinematics(self.model, self.data)
        return np.stack([self.data.site_xpos[s].copy() for s in self.tip_sites])


def _required(data: np.lib.npyio.NpzFile, keys: tuple[str, ...], path: Path) -> None:
    missing = [key for key in keys if key not in data.files]
    if missing:
        raise ValueError(f"{path}: missing fields {missing}")


def convert_one(path: Path, output: Path, source: SourceModel, folded: FoldedModel,
                max_tip_residual_m: float) -> dict[str, object]:
    with np.load(path, allow_pickle=False) as data:
        _required(data, ("fps", "qpos", "obj_right_pose", "obj_right_id",
                         "mano_right_wrist_pos", "mano_right_wrist_rot", "mano_right_joints"), path)
        fps = float(np.asarray(data["fps"]).item())
        qpos = np.asarray(data["qpos"], dtype=np.float64)
        obj_pose = np.asarray(data["obj_right_pose"], dtype=np.float64)
        obj_id = str(np.asarray(data["obj_right_id"]).item())
        wrist_pos = np.asarray(data["mano_right_wrist_pos"], dtype=np.float32)
        wrist_rot = np.asarray(data["mano_right_wrist_rot"], dtype=np.float32)
        mano_joints = np.asarray(data["mano_right_joints"], dtype=np.float32)
        extras = {
            key: np.asarray(data[key])
            for key in ("desk_context_ids", "desk_context_scales", "desk_context_poses", "support_disks")
            if key in data.files
        }
        ik = {key: np.asarray(data[key]) for key in ("ik_tip_err_mean_m", "ik_restarts") if key in data.files}
    T = len(qpos)
    if fps <= 0:
        raise ValueError(f"{path}: invalid fps {fps}")
    if qpos.shape != (T, 28) or obj_pose.shape != (T, 4, 4):
        raise ValueError(f"{path}: unexpected qpos/object shapes {qpos.shape}, {obj_pose.shape}")
    if not np.isfinite(qpos).all() or not np.isfinite(obj_pose).all():
        raise ValueError(f"{path}: non-finite q_phys values")
    if wrist_pos.shape != (T, 3) or wrist_rot.shape != (T, 3, 3) or mano_joints.shape != (T, 20, 3):
        raise ValueError(f"{path}: human fields do not match q_phys frames {T}")

    joint_pos = qpos[:, 6:28].astype(np.float32)
    over = np.maximum(0.0, joint_pos - source.finger_upper[None]) - np.maximum(0.0, source.finger_lower[None] - joint_pos)
    out_of_range = int(np.sum(np.abs(over) > 1e-3))
    max_exceedance = float(np.abs(over).max()) if over.size else 0.0
    roots_p, roots_R, tips_src = [], [], []
    for frame in range(T):
        p, R = source.wrist_pose(qpos[frame])
        roots_p.append(p)
        roots_R.append(R)
        tips_src.append(source.tips(qpos[frame]))
    root_pos = np.asarray(roots_p, dtype=np.float32)
    root_quat = unwrap_quat(mat_to_wxyz(np.asarray(roots_R)))

    tips_folded = np.asarray([
        folded.tips(root_pos[i], root_quat[i], joint_pos[i]) for i in range(T)
    ])
    tip_residual = float(np.max(np.linalg.norm(tips_folded - np.asarray(tips_src), axis=-1)))
    if not np.isfinite(tip_residual) or tip_residual > max_tip_residual_m:
        raise ValueError(f"{path}: folded FK residual {tip_residual:.3e} m exceeds {max_tip_residual_m:.3e} m")

    obj_rot = obj_pose[:, :3, :3]
    out = {
        "root_pos": root_pos,
        "root_quat_wxyz": root_quat.astype(np.float32),
        "joint_pos": joint_pos,
        "object_pos": obj_pose[:, :3, 3].astype(np.float32),
        "object_quat_wxyz": mat_to_wxyz(obj_rot).astype(np.float32),
        "fps": np.asarray(fps, dtype=np.float32),
        "object_id": np.asarray(obj_id),
        "source_clip": np.asarray(path.stem),
        "joint_names": np.asarray(SHARPA_JOINT_NAMES),
        "human_wrist_pos": wrist_pos,
        "human_wrist_rot": wrist_rot,
        "human_mano_joints": mano_joints,
        "qphys_qpos": qpos.astype(np.float32),
        "reference_source": np.asarray("flashdex_mujoco_physical_retarget_qphys"),
    }
    out.update({key: value for key, value in extras.items()})
    out.update({key: value for key, value in ik.items()})
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_name(output.name + ".tmp")
    with open(temp, "wb") as handle:
        np.savez_compressed(handle, **out)
    os.replace(temp, output)
    return {
        "clip": path.stem,
        "source": str(path),
        "output": str(output),
        "frames": T,
        "fps": fps,
        "object_id": obj_id,
        "object_ids_context": [str(x) for x in extras.get("desk_context_ids", np.asarray([], dtype=str))],
        "joint_out_of_range": out_of_range,
        "joint_max_exceedance_rad": max_exceedance,
        "folded_fk_tip_residual_m": tip_residual,
        "ik_tip_err_mean_m": float(ik["ik_tip_err_mean_m"]) if "ik_tip_err_mean_m" in ik else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--retargeted-dir", type=Path, required=True,
                        help="directory of q_phys retargeted/*.npz (28-dim qpos)")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source-xml", type=Path, default=SOURCE_XML)
    parser.add_argument("--folded-xml", type=Path, default=FOLDED_XML)
    parser.add_argument("--clips", nargs="*", default=None)
    parser.add_argument("--max-tip-residual-m", type=float, default=1e-4)
    parser.add_argument("--candidates-csv", type=Path, default=None,
                        help="optional physics_quality_manifest.csv; records training_status per clip")
    args = parser.parse_args()

    source, folded = SourceModel(args.source_xml), FoldedModel(args.folded_xml)
    paths = sorted(p for p in args.retargeted_dir.glob("*.npz") if not p.name.endswith(".tmp.npz"))
    if args.clips:
        wanted = set(args.clips)
        paths = [p for p in paths if p.stem in wanted]
    if not paths:
        raise SystemExit(f"no clips in {args.retargeted_dir}")

    status: dict[str, str] = {}
    if args.candidates_csv is not None:
        import csv

        with open(args.candidates_csv, newline="") as handle:
            status = {row["clip"]: row.get("training_status", "") for row in csv.DictReader(handle)}

    rows = [convert_one(path, args.output_dir / f"{path.stem}.npz", source, folded, args.max_tip_residual_m)
            for path in paths]
    for row in rows:
        row["training_status"] = status.get(str(row["clip"]), "unknown")
    object_ids = sorted({str(row["object_id"]) for row in rows})
    manifest = {
        "format_version": 1,
        "robot": "sharpa_right",
        "reference_source": "flashdex_mujoco_physical_retarget_qphys",
        "source_xml": str(args.source_xml),
        "folded_xml": str(args.folded_xml),
        "wrist_body": WRIST_BODY,
        "clips": rows,
        "object_ids": object_ids,
        "max_folded_fk_tip_residual_m": max(float(row["folded_fk_tip_residual_m"]) for row in rows),
        "total_frames": int(sum(int(row["frames"]) for row in rows)),
        "training_candidates": sorted(str(r["clip"]) for r in rows
                                          if r["training_status"] in ("candidate", "training_candidate")),
        "manual_excluded": sorted(str(r["clip"]) for r in rows if str(r["training_status"]).startswith("manual_exclude")),
        "context_fields": ["desk_context_ids", "desk_context_scales", "desk_context_poses", "support_disks"],
        "context_frame_alignment": "unresolved: context poses cover the whole source sequence, not the clip",
        "actor_command_note": "human_* fields are provenance; generate q_geo separately, never as joint_pos",
    }
    (args.output_dir / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    summary = {
        "clips": len(rows),
        "total_frames": manifest["total_frames"],
        "max_folded_fk_tip_residual_m": manifest["max_folded_fk_tip_residual_m"],
        "joint_out_of_range": int(sum(int(r["joint_out_of_range"]) for r in rows)),
        "joint_max_exceedance_rad": max(float(r["joint_max_exceedance_rad"]) for r in rows),
        "output_dir": str(args.output_dir),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
