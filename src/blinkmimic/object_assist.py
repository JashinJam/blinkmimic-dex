"""Optional training wrench for a free object in TrackingSim."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .motion import CONTROL_DT
from .rotations import mv3, quat_to_mat, so3_log

if TYPE_CHECKING:
    from .env import TrackingSim


def clip_norm(vector: torch.Tensor, limit: torch.Tensor) -> torch.Tensor:
    norm = torch.linalg.vector_norm(vector, dim=-1, keepdim=True)
    return vector * (limit / norm.clamp_min(1e-9)).clamp(max=1)


class ObjectAssist:
    """Apply a capped world-space PD wrench about the active object's COM."""

    def __init__(self, env: TrackingSim, position_frequency=28., rotation_frequency=14.,
                 max_force_in_weights=3., max_angular_acceleration=250.):
        if not env.dynamic_object or any(o.is_mocap or o.is_fixed_base for o in env.objects):
            raise ValueError("ObjectAssist requires freely simulated objects")
        self.env = env
        self.linear_frequency = position_frequency
        self.angular_frequency = rotation_frequency
        self.worlds = torch.arange(env.N, device=env.device)
        self.strength = torch.zeros(env.N, device=env.device)
        self.active = False

        model = env.sim.mj_model
        tensor = lambda value: torch.tensor(value, device=env.device, dtype=torch.float32)
        self.pose_address = torch.stack([o.indexing.free_joint_q_adr for o in env.objects])
        self.velocity_address = torch.stack([o.indexing.free_joint_v_adr for o in env.objects])
        body_ids = [int(model.jnt_bodyid[model.jnt_qposadr == addr].item())
                    for addr in self.pose_address[:, 0].tolist()]
        self.bodies = torch.tensor(body_ids, device=env.device)
        self.mass = tensor(model.body_mass[body_ids, None])
        self.gravity = tensor(model.opt.gravity)
        self.com = tensor(model.body_ipos[body_ids])
        self.inertia = tensor(model.body_inertia[body_ids])
        self.principal_to_body = quat_to_mat(tensor(model.body_iquat[body_ids]))
        self.force_limit = self.mass * self.gravity.norm() * max_force_in_weights
        self.torque_limit = self.inertia.amax(-1, keepdim=True) * max_angular_acceleration
        self.buffer = env.sim.data.xfrc_applied

    def clear(self):
        self.buffer[:, self.bodies, :] = 0.

    def set_strength(self, strength: torch.Tensor):
        if (strength.shape != self.strength.shape or not torch.isfinite(strength).all()
                or (strength < 0).any() or (strength > 1).any()):
            raise ValueError("expected one finite assistance strength in [0, 1] per world")
        self.strength.copy_(strength)
        self.active = bool(self.strength.any())
        self.clear()

    @torch.no_grad()
    def apply(self, frames: torch.Tensor, following: torch.Tensor, fraction: float):
        if not self.active:
            return
        env = self.env
        slot = env.active_object_index
        motion = env.motion
        q = env.sim.data.qpos.gather(1, self.pose_address[slot])
        v = env.sim.data.qvel.gather(1, self.velocity_address[slot])
        orientation = quat_to_mat(q[:, 3:])
        angular_velocity = mv3(orientation, v[:, 3:])
        offset = mv3(orientation, self.com[slot])
        com = q[:, :3] + offset
        com_velocity = v[:, :3] + torch.linalg.cross(angular_velocity, offset)

        ref_R, next_R = motion.object_R[frames], motion.object_R[following]
        ref_com = motion.object_p[frames] + mv3(ref_R, self.com[slot])
        next_com = motion.object_p[following] + mv3(next_R, self.com[slot])
        target_com = ref_com.lerp(next_com, fraction) + env.scene.env_origins
        target_velocity = (next_com - ref_com) / CONTROL_DT
        target_angular_velocity = motion.object_w[frames]
        rotation_error = so3_log(ref_R @ orientation.transpose(-1, -2))
        linear = self.linear_frequency
        angular = self.angular_frequency
        acceleration = linear**2 * (target_com - com) + 2 * linear * (target_velocity - com_velocity)
        angular_accel = angular**2 * rotation_error + 2 * angular * (target_angular_velocity - angular_velocity)

        principal_to_world = orientation @ self.principal_to_body[slot]
        torque = mv3(principal_to_world, self.inertia[slot] * mv3(principal_to_world.transpose(-1, -2), angular_accel))
        force = self.mass[slot] * (acceleration - self.gravity)
        force = clip_norm(force, self.force_limit[slot])
        torque = clip_norm(torque, self.torque_limit[slot])
        gain = (self.strength * ~env.done_eval).unsqueeze(-1)
        self.buffer[self.worlds, self.bodies[slot]] = torch.cat((force, torque), -1) * gain
