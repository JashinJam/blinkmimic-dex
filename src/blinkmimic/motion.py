"""Reference motion library: retargeted clips resampled to 50 Hz, with FK of tracked bodies."""

from __future__ import annotations

import glob
import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable

import numpy as np
import torch

from .kinematics import Kinematics
from .rotations import mat_to_6d, mm3, mv3, quat_slerp, quat_to_mat, so3_log, yaw_mat

if TYPE_CHECKING:
    from .robot import MotionArrays, RobotSpec

CONTROL_DT = 0.02
BIN_FRAMES = 50  # 1 s bins for return-based reset sampling
OBJECT_POSE_GOAL_OFFSETS = (0, 5, 10)
OBJECT_POSE_GOAL_DIM = 6 * len(OBJECT_POSE_GOAL_OFFSETS)


GOAL_Q_OFFSET = 15  # index of the joint positions q(f+1) in the goal vector (first future frame: dp 3, rot 6, v 3, w 3, then q)


@dataclass
class HumanCommands:
    """Human-only command samples at the simulator control rate."""

    p: torch.Tensor
    R: torch.Tensor
    q: torch.Tensor
    v_local: torch.Tensor
    w_local: torch.Tensor
    qd: torch.Tensor
    sha256: dict[str, str]


@dataclass
class HumanCommandAnchor:
    """Per-world offsets fixed when human control is engaged."""

    frame: torch.Tensor
    wrist_shift: torch.Tensor
    wrist_rotation: torch.Tensor
    joint_shift: torch.Tensor


class MotionLib:
    def __init__(self, files: list[str], kin: Kinematics, device: str, load_motion: Callable[[str], MotionArrays],
                 causal_goal: bool = False):
        self.device = device
        self.kinematic_root = kin.kinematic_root
        self.legacy_goal = False
        self.q_lo, self.q_hi = kin.q_lo, kin.q_hi
        self.names = [os.path.splitext(os.path.basename(f))[0] for f in files]
        ps, qs, js = [], [], []
        object_ps, object_qs = [], []
        clip_object_ids: list[str | None] = []
        object_mode: bool | None = None
        lens = []
        for f in files:
            p, quat, j, src_fps = load_motion(f)
            p, quat, j = (torch.tensor(x, dtype=torch.float32) for x in (p, quat, j))
            object_p, object_q = _load_object_fields(f)
            if object_mode is None:
                object_mode = object_p is not None
            elif object_mode != (object_p is not None):
                raise ValueError(f"mixed object metadata in motion set: {f}")
            if object_p is not None:
                object_p = torch.tensor(object_p, dtype=torch.float32)
                object_q = torch.tensor(object_q, dtype=torch.float32)
                if object_p.shape != (p.shape[0], 3) or object_q.shape != (p.shape[0], 4):
                    raise ValueError(f"{f}: object_pos/object_quat_wxyz must match motion length")
            clip_object_ids.append(_load_object_id(f) if object_p is not None else None)
            # resample to 50 Hz
            T_src = p.shape[0]
            dur = (T_src - 1) / src_fps
            n = int(np.floor(dur / CONTROL_DT)) + 1
            t = torch.arange(n, dtype=torch.float32) * CONTROL_DT * src_fps
            i0 = torch.clamp(t.floor().long(), max=T_src - 2)
            a = (t - i0.float()).clamp(0, 1)
            p = p[i0] * (1 - a[:, None]) + p[i0 + 1] * a[:, None]
            j = j[i0] * (1 - a[:, None]) + j[i0 + 1] * a[:, None]
            quat = quat_slerp(quat[i0], quat[i0 + 1], a)
            if object_p is not None:
                object_p = object_p[i0] * (1 - a[:, None]) + object_p[i0 + 1] * a[:, None]
                object_q = quat_slerp(object_q[i0], object_q[i0 + 1], a)
            ps.append(p), qs.append(quat), js.append(j)
            if object_p is not None:
                object_ps.append(object_p), object_qs.append(object_q)
            lens.append(n)
        self.clip_len = torch.tensor(lens, device=device)
        self.clip_start = torch.cumsum(torch.cat((torch.zeros(1, dtype=torch.long), torch.tensor(lens[:-1], dtype=torch.long))), 0).to(device)  # dtype: one clip gives an empty (float) tensor
        self.clip_end = self.clip_start + self.clip_len - 1  # last valid frame (inclusive)
        self.num_frames = int(sum(lens))
        self.clip_id = torch.cat([torch.full((n,), i, dtype=torch.long) for i, n in enumerate(lens)]).to(device)
        self.clip_object_ids = clip_object_ids

        root_p, root_R, root_v, root_w, jq, jqd = [], [], [], [], [], []
        goal_v, goal_w, goal_qd = [], [], []
        for p, quat, j in zip(ps, qs, js):
            R = quat_to_mat(quat)
            v = _gradient(p, CONTROL_DT)
            qd = _gradient(j, CONTROL_DT)
            # angular velocity (world) by central differences of rotations
            w = torch.zeros_like(p)
            w[1:-1] = so3_log(R[2:] @ R[:-2].transpose(-1, -2)) / (2 * CONTROL_DT)
            w[0] = so3_log(R[1] @ R[0].T) / CONTROL_DT
            w[-1] = so3_log(R[-1] @ R[-2].T) / CONTROL_DT
            v_causal = _backward_gradient(p, CONTROL_DT)
            qd_causal = _backward_gradient(j, CONTROL_DT)
            w_causal = torch.zeros_like(p)
            w_causal[1:] = so3_log(R[1:] @ R[:-1].transpose(-1, -2)) / CONTROL_DT
            root_p.append(p), root_R.append(R), root_v.append(v), root_w.append(w), jq.append(j), jqd.append(qd)
            goal_v.append(v_causal), goal_w.append(w_causal), goal_qd.append(qd_causal)
        cat = lambda xs: torch.cat(xs).to(device)  # noqa: E731
        self.root_p, self.root_R, self.root_v, self.root_w = cat(root_p), cat(root_R), cat(root_v), cat(root_w)
        self.q, self.qd = cat(jq), cat(jqd)
        self.goal_root_v, self.goal_root_w, self.goal_qd = cat(goal_v), cat(goal_w), cat(goal_qd)
        self.causal_goal = bool(causal_goal)
        self.object_rotation_goal = False
        self.object_pose_goal_offsets: torch.Tensor | None = None
        self.human_commands: HumanCommands | None = None
        if object_mode:
            self.object_p = cat(object_ps)
            self.object_R = quat_to_mat(cat(object_qs))
            # Dynamic-object resets need the velocity implied by the recorded
            # object trajectory.  Keeping this beside the resampled pose makes
            # the reset convention explicit; callers may still choose the
            # historical zero-velocity reset for an A/B comparison.
            object_v, object_w = [], []
            for p, R in zip(object_ps, object_qs):
                RR = quat_to_mat(R)
                object_v.append(_gradient(p, CONTROL_DT))
                w = torch.zeros_like(p)
                w[1:-1] = so3_log(RR[2:] @ RR[:-2].transpose(-1, -2)) / (2 * CONTROL_DT)
                w[0] = so3_log(RR[1] @ RR[0].T) / CONTROL_DT
                w[-1] = so3_log(RR[-1] @ RR[-2].T) / CONTROL_DT
                object_w.append(w)
            self.object_v = cat(object_v)
            self.object_w = cat(object_w)
        else:
            self.object_p = self.object_R = None
            self.object_v = self.object_w = None
        with torch.no_grad():
            bp, bR, bv, bw, eval_site_p = [], [], [], [], []
            for s in range(0, self.num_frames, 65536):
                e = min(s + 65536, self.num_frames)
                out = kin.forward(self.root_p[s:e], self.root_R[s:e], self.root_v[s:e], self.root_w[s:e], self.q[s:e], self.qd[s:e])
                bp.append(out[0]), bR.append(out[1]), bv.append(out[2]), bw.append(out[3])
                if kin.evaluation_site_names:
                    eval_site_p.append(kin.evaluation_sites(
                        self.root_p[s:e], self.root_R[s:e], self.root_v[s:e], self.root_w[s:e], self.q[s:e], self.qd[s:e]
                    ))
            self.body_p, self.body_R, self.body_v, self.body_w = torch.cat(bp), torch.cat(bR), torch.cat(bv), torch.cat(bw)
            self.evaluation_site_p = torch.cat(eval_site_p) if eval_site_p else None
        self.evaluation_tip_indices = kin.evaluation_tip_indices
        self.evaluation_keypoint_indices = kin.evaluation_keypoint_indices
        # per-frame static goal parts: q, qd, root velocities in the root frame
        Rt = self.root_R.transpose(-1, -2)
        self.root_v_local = (Rt @ self.root_v.unsqueeze(-1)).squeeze(-1)
        self.root_w_local = (Rt @ self.root_w.unsqueeze(-1)).squeeze(-1)
        self.goal_root_v_local = (Rt @ self.goal_root_v.unsqueeze(-1)).squeeze(-1)
        self.goal_root_w_local = (Rt @ self.goal_root_w.unsqueeze(-1)).squeeze(-1)
        self.root_gz = self.root_R[:, 2, 2]  # -(projected gravity z) of the reference root: g_b = R^T (0,0,-1)
        # 1 s bins
        bin_clip, bin_start = [], []
        for c in range(len(lens)):
            nb = int(np.ceil(lens[c] / BIN_FRAMES))
            for b in range(nb):
                bin_clip.append(c)
                bin_start.append(int(self.clip_start[c]) + b * BIN_FRAMES)
        self.bin_clip = torch.tensor(bin_clip, device=device)
        self.bin_start = torch.tensor(bin_start, device=device)
        self.num_bins = len(bin_start)
        self.frame_bin = torch.zeros(self.num_frames, dtype=torch.long, device=device)
        for b in range(self.num_bins):
            c = bin_clip[b]
            s = bin_start[b]
            e = min(s + BIN_FRAMES, int(self.clip_end[c]) + 1)
            self.frame_bin[s:e] = b

    @staticmethod
    def from_dir(path: str, robot: RobotSpec, kin: Kinematics, device: str, causal_goal: bool = False) -> MotionLib:
        files = sorted(glob.glob(os.path.join(path, robot.motion_glob)))
        return MotionLib(files, kin, device, robot.load_motion, causal_goal=causal_goal)

    def set_causal_goal(self, enabled: bool) -> None:
        """Select whether policy goals use only the current frame and backward differences."""
        self.causal_goal = bool(enabled)

    def set_object_rotation_goal(self, enabled: bool) -> None:
        """Enable the current offline object-orientation command in reference wrist axes."""
        if enabled and (not self.causal_goal or self.human_commands is not None or self.object_R is None):
            raise ValueError("object rotation goals require a causal offline object reference")
        self.object_rotation_goal = bool(enabled)

    def set_object_pose_goal(self, enabled: bool) -> None:
        """Select wrist-frame object tracking errors for the privileged offline Actor."""
        if enabled and (not self.causal_goal or self.human_commands is not None
                        or self.object_p is None or self.object_rotation_goal):
            raise ValueError("object pose goals require the offline object reference and an unaugmented hand goal")
        self.object_pose_goal_offsets = self.clip_end.new_tensor(OBJECT_POSE_GOAL_OFFSETS) if enabled else None

    def object_pose_goal(self, f: torch.Tensor, wrist_R: torch.Tensor,
                         object_p: torch.Tensor, object_R: torch.Tensor) -> torch.Tensor:
        """Describe current and short-horizon object targets relative to the measured pose."""
        offsets = self.object_pose_goal_offsets
        if offsets is None:
            raise ValueError("object pose goals have not been enabled")
        frames = torch.minimum(f[:, None] + offsets, self.clip_end[self.clip_id[f], None])
        wrist_axes = wrist_R.transpose(-1, -2)[:, None]
        position = mv3(wrist_axes, self.object_p[frames] - object_p[:, None]) / .03
        world_rotation = mm3(self.object_R[frames], object_R.transpose(-1, -2)[:, None])
        rotation = mv3(wrist_axes, so3_log(world_rotation)) / (np.pi / 6.)
        position = position * (4. / position.norm(dim=-1, keepdim=True).clamp_min(4.))
        rotation = rotation * (4. / rotation.norm(dim=-1, keepdim=True).clamp_min(4.))
        return torch.cat((position, rotation), dim=-1).flatten(1)

    def load_human_commands(self, directory: str | Path) -> None:
        """Bind causal command-only caches to the existing 50 Hz clip clock."""
        clips, digests = [], {}
        for name, n in zip(self.names, self.clip_len.tolist()):
            path = Path(directory) / f"{name}.npz"
            with np.load(path, allow_pickle=False) as data:
                tick = np.arange(n, dtype=np.int64)
                if "command_source_rate_hz" in data:
                    rate = float(data["command_source_rate_hz"])
                    source_count = int(data["source_frame_count"])
                    if rate != 12.5 or source_count <= 0:
                        raise ValueError(f"{path}: unsupported source command clock")
                    source_frame = np.minimum(tick // 4, source_count - 1)
                else:
                    source_frame = tick * 6 // 5  # existing 60 Hz capture caches
                if (int(data["command_rate_hz"]) != round(1 / CONTROL_DT)
                        or not np.array_equal(data["control_tick"], tick)
                        or not np.array_equal(data["human_source_frame"], source_frame)):
                    raise ValueError(f"{path}: incompatible or noncausal command clock")
                keys = ("command_root_pos", "command_root_quat_wxyz", "command_q_geo")
                arrays = [np.asarray(data[key], dtype=np.float32) for key in keys]
            if [a.shape for a in arrays] != [(n, 3), (n, 4), (n, self.q.shape[-1])]:
                raise ValueError(f"{path}: incompatible command dimensions")
            if not all(np.isfinite(a).all() for a in arrays):
                raise ValueError(f"{path}: nonfinite human command")
            p, quat, q = (torch.from_numpy(a) for a in arrays)
            if not torch.allclose(quat.norm(dim=-1), torch.ones(n), atol=1e-5, rtol=0):
                raise ValueError(f"{path}: command wrist quaternion is not unit length")
            R = quat_to_mat(quat)
            v = _backward_gradient(p, CONTROL_DT)
            w = torch.zeros_like(p)
            w[1:] = so3_log(R[1:] @ R[:-1].transpose(-1, -2)) / CONTROL_DT
            Rt = R.transpose(-1, -2)
            clips.append((p, R, q, mv3(Rt, v), mv3(Rt, w), _backward_gradient(q, CONTROL_DT)))
            digests[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        values = [torch.cat(field).to(self.device) for field in zip(*clips)]
        self.human_commands = HumanCommands(*values, digests)

    def command_root(self, f: torch.Tensor, anchor: HumanCommandAnchor | None = None, *, bias=None) -> tuple[torch.Tensor, torch.Tensor]:
        commands = self.human_commands
        if commands is None:
            return self.root_p[f], self.root_R[f]
        if anchor is not None:
            return commands.p[f] + anchor.wrist_shift, mm3(commands.R[f], anchor.wrist_rotation)
        return (commands.p[f] if bias is None else commands.p[f] + bias[..., :3]), commands.R[f]

    def command_joints(self, f: torch.Tensor, anchor: HumanCommandAnchor | None = None, *, bias=None) -> torch.Tensor:
        if anchor is not None:
            return torch.clamp(self.human_commands.q[f] + anchor.joint_shift, self.q_lo, self.q_hi)
        q = (self.q if self.human_commands is None else self.human_commands.q)[f]
        return q if bias is None else (q + bias[..., 3:]).clamp(self.q_lo, self.q_hi)

    def set_ref_contact(self, feet: list[int], margin: float = 0.015, vmax: float = 0.5, q: float = 0.05) -> None:
        """Speed-branch reference foot contact (num_frames, len(feet)): height below the clip's own floor (the
        q-quantile of that foot's height in the clip) + margin, and horizontal speed below vmax. A fixed 4.5 cm
        threshold misses most stance frames of clips whose retargeted feet sit ~1 cm higher (LAFAN1 subject1:
        floor ~4.5 cm against ~3.5 cm for the others)."""
        z, vh = self.body_p[:, feet, 2], self.body_v[:, feet, :2].norm(dim=-1)
        floor = torch.zeros_like(z)
        for c in range(len(self.names)):
            s = self.clip_id == c
            floor[s] = z[s].quantile(q, dim=0)
        self.ref_contact = ((z < floor + margin) & (vh < vmax)).float()

    def goal_dim(self, K: int) -> int:
        return K * (3 + 6 + 3 + 3 + 2 * self.q.shape[-1]) + 6 * self.object_rotation_goal

    def next_frame(self, f: torch.Tensor) -> torch.Tensor:
        """Advance by one frame without crossing the clip boundary."""
        return torch.minimum(f + 1, self.clip_end[self.clip_id[f]])

    def future_frames(self, f: torch.Tensor, K: int) -> torch.Tensor:
        """Frames f+1..f+K clamped to the clip's last frame, shape (B, K)."""
        end = self.clip_end[self.clip_id[f]]
        fut = f.unsqueeze(-1) + torch.arange(1, K + 1, device=f.device)
        return torch.minimum(fut, end.unsqueeze(-1))

    def goal(self, f: torch.Tensor, K: int, anchor: HumanCommandAnchor | None = None, *,
             teacher: bool = False, bias=None, wrist_position=None) -> torch.Tensor:
        """Goal features from the reference.

        The released recipe uses K future frames and central differences. Causal mode uses the
        most recent K frames from this clip, with backward differences and start-frame padding.
        """
        commands = None if teacher else self.human_commands
        if anchor is not None and self.legacy_goal:
            position, orientation = self.command_root(f, anchor)
            joints = self.command_joints(f, anchor)
            previous = torch.maximum(f - 1, anchor.frame)
            qd = (joints - self.command_joints(previous, anchor)) / CONTROL_DT
            rotation = mat_to_6d(mm3(yaw_mat(orientation).transpose(-1, -2), orientation))
            Rt = anchor.wrist_rotation.transpose(-1, -2)
            elapsed = (f > anchor.frame).unsqueeze(-1)
            linear = mv3(Rt, commands.v_local[f]) * elapsed
            angular = mv3(Rt, commands.w_local[f]) * elapsed
            frame_features = torch.cat((torch.zeros_like(position), rotation, linear, angular, joints, qd * 0.1), -1)
            return frame_features.unsqueeze(1).expand(-1, K, -1).reshape(f.shape[0], -1)
        if commands is not None:
            position, orientation, joints = commands.p, commands.R, commands.q
            goal_v_local, goal_w_local, goal_qd = commands.v_local, commands.w_local, commands.qd
        elif self.causal_goal:
            position, orientation, joints = self.root_p, self.root_R, self.q
            goal_v_local, goal_w_local, goal_qd = self.goal_root_v_local, self.goal_root_w_local, self.goal_qd
        else:
            position, orientation, joints = self.root_p, self.root_R, self.q
            goal_v_local, goal_w_local, goal_qd = self.root_v_local, self.root_w_local, self.qd
        if self.causal_goal or commands is not None:
            start = self.clip_start[self.clip_id[f]]
            if anchor is not None:
                start = torch.maximum(start, anchor.frame)
            offsets = torch.arange(K - 1, -1, -1, device=f.device)
            frames = f.unsqueeze(-1).expand(-1, K) if self.legacy_goal else torch.maximum(
                f.unsqueeze(-1) - offsets, start.unsqueeze(-1))
        else:
            frames = self.future_frames(f, K)
        p, R = position[f], orientation[f]
        p_hist, R_hist, q_hist = position[frames], orientation[frames], joints[frames]
        v_hist, w_hist, qd_hist = goal_v_local[frames], goal_w_local[frames], goal_qd[frames]
        if anchor is not None:
            shift, rotation = anchor.wrist_shift.unsqueeze(1), anchor.wrist_rotation.unsqueeze(1)
            p, R = self.command_root(f, anchor)
            p_hist, R_hist = p_hist + shift, mm3(R_hist, rotation)
            q_shift = anchor.joint_shift.unsqueeze(1)
            q_hist = (q_hist + q_shift).clamp(self.q_lo, self.q_hi)
            previous = torch.maximum(frames - 1, start.unsqueeze(-1))
            q_prev = (joints[previous] + q_shift).clamp(self.q_lo, self.q_hi)
            qd_hist = (q_hist - q_prev) / CONTROL_DT
            elapsed = (frames > start.unsqueeze(-1)).unsqueeze(-1)
            v_hist = mv3(rotation.transpose(-1, -2), v_hist) * elapsed
            w_hist = mv3(rotation.transpose(-1, -2), w_hist) * elapsed
        if bias is not None and not teacher:
            if commands is None or anchor is not None or wrist_position is None:
                raise ValueError("episode command bias requires unanchored commands and the current measured wrist")
            # Relative to the actual wrist, so a constant translation is observable in the
            # commanded target without passing a clean command or the perturbation separately.
            p = wrist_position
            p_hist = p_hist + bias[:, None, :3]
            q_hist = self.command_joints(frames, bias=bias[:, None])
            previous = torch.maximum(frames - 1, self.clip_start[self.clip_id[f]][:, None])
            qd_hist = (q_hist - self.command_joints(previous, bias=bias[:, None])) / CONTROL_DT
        full_wrist = self.kinematic_root and not self.legacy_goal
        basis = R if full_wrist else yaw_mat(R)
        basis_t = basis.transpose(-1, -2).unsqueeze(1)
        dp = mv3(basis_t, p_hist - p.unsqueeze(1))
        rot = mat_to_6d(R_hist if full_wrist else mm3(basis_t, R_hist))
        feats = torch.cat((dp, rot, v_hist, w_hist, q_hist, qd_hist * 0.1), -1)
        hand_goal = feats.reshape(f.shape[0], -1)
        if not self.object_rotation_goal:
            return hand_goal
        object_in_wrist = mm3(self.root_R[f].transpose(-1, -2), self.object_R[f])
        return torch.cat((hand_goal, mat_to_6d(object_in_wrist)), -1)

    def ref_state(self, f: torch.Tensor):
        return self.root_p[f], self.root_R[f], self.root_v[f], self.root_w[f], self.q[f], self.qd[f]


def _gradient(x: torch.Tensor, dt: float) -> torch.Tensor:
    g = torch.zeros_like(x)
    g[1:-1] = (x[2:] - x[:-2]) / (2 * dt)
    g[0] = (x[1] - x[0]) / dt
    g[-1] = (x[-1] - x[-2]) / dt
    return g


def _backward_gradient(x: torch.Tensor, dt: float) -> torch.Tensor:
    """One-sided derivative using only the current and previous resampled frame."""
    g = torch.zeros_like(x)
    g[1:] = (x[1:] - x[:-1]) / dt
    return g


def _load_object_fields(path: str) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Read optional kinematic object metadata without changing the G1 CSV loader contract."""
    if not str(path).endswith(".npz"):
        return None, None
    with np.load(path, allow_pickle=False) as data:
        if "object_pos" not in data and "object_quat_wxyz" not in data:
            return None, None
        required = ("object_pos", "object_quat_wxyz")
        missing = [key for key in required if key not in data]
        if missing:
            raise ValueError(f"{path}: incomplete object metadata, missing {missing}")
        p = np.asarray(data["object_pos"], dtype=np.float32)
        q = np.asarray(data["object_quat_wxyz"], dtype=np.float32)
        if not np.isfinite(np.concatenate((p, q), axis=-1)).all():
            raise ValueError(f"{path}: non-finite object metadata")
        return p, q


def _load_object_id(path: str) -> str | None:
    """Read the scalar object identity used to select a multi-object MJCF."""
    if not str(path).endswith(".npz"):
        return None
    with np.load(path, allow_pickle=False) as data:
        if "object_id" not in data:
            return None
        value = np.asarray(data["object_id"])
        if value.ndim != 0:
            raise ValueError(f"{path}: object_id must be a scalar string")
        return str(value.item())
