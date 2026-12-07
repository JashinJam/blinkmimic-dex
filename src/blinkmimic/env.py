"""Motion-tracking simulator on mjlab (MuJoCo-Warp).

The environment is a thin batched wrapper: it applies the joint setpoint, steps MuJoCo-Warp, labels
the transition with the analytic reward/termination of :mod:`blinkmimic.mdp`, and resets episodes to
reference-motion states drawn by return-based bin sampling (SuperMimic paper Appendix D.1). Domain randomization
(:mod:`blinkmimic.dr`) and the policy's sensing (:mod:`blinkmimic.sensing`) follow ``RobotSpec``.
"""

from __future__ import annotations

import csv
import os

import torch
import mujoco
import mujoco_warp as mjwarp
import warp as wp
from pathlib import Path
from mjlab.entity.data import EntityData
from mjlab.entity import EntityCfg
from mjlab.utils.lab_api.math import quat_apply_inverse
from mjlab.scene import Scene, SceneCfg
from mjlab.sim import MujocoCfg, Simulation, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.spec_config import CollisionCfg

from .actions import WRIST_DIM, dex_raw_residual, filtered_dex_action, wrist_step_target
from .dr import DomainRandomizer, ObjectCommandDR, ObjectCommandPerturbation, XiLayout
from .mdp import MAX_STEP_REWARD, MDP, flatten_state
from .motion import CONTROL_DT, OBJECT_POSE_GOAL_DIM, HumanCommandAnchor, MotionLib
from .robot import RobotSpec
from .rotations import mat_to_quat, mm3, mv3, quat_slerp, quat_to_mat, so3_exp, so3_log
from .sensing import ObsPipeline
from .tactile import SharpaPadSensor


# A python scalar written through a tensor index (x[ids] = 0.0) is copied host-to-device from pageable memory, which
# synchronizes the stream: 13 of the 14 host syncs per training step came from the reset path.
# The same writes with a device-side 0-dim value do not synchronize and give identical values.
def _dev_scalar(t: torch.Tensor, v):
    return torch.full((), v, dtype=t.dtype, device=t.device)


def _clear_state(self, env_ids=None) -> None:  # mjlab EntityData.clear_state without host syncs
    if self.is_actuated:
        env_ids = self._resolve_env_ids(env_ids)
        for t in (self.joint_pos_target, self.joint_vel_target, self.joint_effort_target, self.tendon_len_target,
                  self.tendon_vel_target, self.tendon_effort_target, self.site_effort_target):  # fmt: skip
            t[env_ids] = _dev_scalar(t, 0.0)


def _sim_reset(self, env_ids=None) -> None:  # mjlab Simulation.reset without host syncs
    with wp.ScopedDevice(self.wp_device):
        if env_ids is None:
            self._reset_mask.fill_(True)
        else:
            self._reset_mask.fill_(False)
            self._reset_mask[env_ids] = _dev_scalar(self._reset_mask._tensor, True)
        if self.use_cuda_graph and self.reset_graph is not None:
            wp.capture_launch(self.reset_graph)
        else:
            mjwarp.reset_data(self.wp_model, self.wp_data, reset=self._reset_mask_wp)


EntityData.clear_state, Simulation.reset = _clear_state, _sim_reset

DECIMATION = 4  # 4 physics substeps of 5 ms per 50 Hz control step
PHYSICS_DT = CONTROL_DT / DECIMATION
TACTILE_DIM = 6  # palm, thumb, index, middle, ring, pinky contact channels


def _object_cfg(path: str, dynamic: bool, friction_priority: bool) -> EntityCfg:
    def load_spec():
        spec = mujoco.MjSpec.from_file(path)
        if dynamic:
            for geom in spec.geoms:
                if geom.contype or geom.conaffinity:
                    geom.condim = 4
                    if friction_priority:
                        # MuJoCo otherwise takes the maximum of the two collision frictions.
                        geom.priority = max(1, geom.priority)
        return spec

    return EntityCfg(
        init_state=EntityCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0), rot=(1.0, 0.0, 0.0, 0.0), joint_pos={}),
        spec_fn=load_spec,
    )


def resolve_object_mjcfs(object_mjcf_dir: str | None, clip_object_ids: list[str | None],
                         dynamic_object: bool) -> dict[str, str] | None:
    """Resolve one object MJCF per object identity found in the motion clips."""
    if object_mjcf_dir is None:
        return None
    ids = sorted({x for x in clip_object_ids if x is not None})
    if not ids:
        raise ValueError("--object_mjcf_dir requires scalar object_id metadata in every motion clip")
    filename = "blinkmimic_dynamic.xml" if dynamic_object else "blinkmimic_reference.xml"
    root = Path(object_mjcf_dir)
    out = {object_id: str(root / object_id / ".isaac_usd" / filename) for object_id in ids}
    missing = [path for path in out.values() if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError(f"missing object MJCF files: {missing}")
    return out


def resolve_context_mjcfs(manifest: str | None, clip_names: list[str]) -> dict[str, str]:
    """Resolve each loaded clip's optional fixed MJCF fixture from a CSV manifest."""
    if manifest is None:
        return {}
    with Path(manifest).open(newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"clip", "context_xml"}.issubset(reader.fieldnames or ()):
            raise ValueError("--context_manifest requires clip and context_xml columns")
        rows = {}
        for row in reader:
            name, path = row["clip"], row["context_xml"]
            if name in rows:
                raise ValueError(f"--context_manifest repeats clip {name}")
            rows[name] = path
    out = {}
    for name in clip_names:
        if name not in rows:
            raise ValueError(f"--context_manifest has no entry for clip {name}")
        if rows[name]:
            path = Path(rows[name]).resolve()
            if not path.is_file():
                raise FileNotFoundError(f"missing fixed context for {name}: {path}")
            out[name] = str(path)
    return out


def make_scene_cfg(robot: RobotSpec, num_envs: int, object_mjcf: str | None = None,
                   dynamic_object: bool = False, object_mjcfs: dict[str, str] | None = None,
                   friction_priority: bool = False) -> SceneCfg:
    if object_mjcf is not None and object_mjcfs is not None:
        raise ValueError("pass either object_mjcf or object_mjcfs, not both")
    if dynamic_object and object_mjcf is None and object_mjcfs is None:
        raise ValueError("dynamic_object requires an object MJCF")
    robot_cfg = robot.robot_cfg()
    if dynamic_object:
        # The Sharpa source keeps all collision geoms disabled for the tracking baseline.  For
        # the dynamic-object branch, enable only named collision geoms and reserve a separate bit
        # for object contacts.  Visual geoms and hand self-collisions remain disabled.
        robot_cfg.collisions = (CollisionCfg(
            geom_names_expr=(r"collision_.*",),
            contype=1,
            conaffinity=2,
            condim=4,
            priority=0,
            friction=(1.0, 0.5, 0.005),
            disable_other_geoms=False,
        ),)
    entities = {"robot": robot_cfg}
    if object_mjcf is not None:
        entities["object"] = _object_cfg(object_mjcf, dynamic_object, friction_priority)
    if object_mjcfs is not None:
        for i, path in enumerate(object_mjcfs.values()):
            entities[f"object_{i}"] = _object_cfg(path, dynamic_object, friction_priority)
    return SceneCfg(
        num_envs=num_envs,
        env_spacing=0.0,
        terrain=TerrainEntityCfg(terrain_type="plane"),
        entities=entities,
    )


def make_sim(robot: RobotSpec, object_count: int = 0) -> SimulationCfg:
    # A multi-object scene keeps all candidate assets in each replicated world and moves inactive
    # assets away from the hand.  MuJoCo-Warp still reserves constraint slots for those entities,
    # so scale the fixed G1/Sharpa capacity only when the scene actually contains extra objects.
    # Each replicated object contributes collision geoms and contacts to every
    # world.  The original increment was sufficient for the small benchmark
    # split, but larger multi-object sets can exceed MuJoCo-Warp's constraint
    # allocation before the first reset.  Reserve a bounded margin per object
    # so adding clips or object IDs does not make environment construction fail.
    njmax = max(robot.njmax, robot.njmax + 128 * int(object_count))
    nconmax = max(robot.nconmax, robot.nconmax + 32 * int(object_count))
    return SimulationCfg(
        njmax=njmax,
        nconmax=nconmax,
        mujoco=MujocoCfg(
            timestep=PHYSICS_DT,
            integrator="implicitfast",
            cone="pyramidal",
            solver="newton",
            iterations=100,
            ls_iterations=50,
            tolerance=1e-6,
            ccd_iterations=35,
        ),
    )


def _bin_ema_w(stat: torch.Tensor, bins: torch.Tensor, x: torch.Tensor, wt: torch.Tensor, old: float) -> torch.Tensor:
    """_bin_ema over the samples with weight wt = 1 (the others weight 0): fixed size, no host-side selection."""
    sums = torch.zeros_like(stat).index_add_(0, bins, x * wt)
    cnt = torch.zeros_like(stat).index_add_(0, bins, wt)
    return torch.where(cnt > 0, old * stat + (1 - old) * sums / cnt.clamp(min=1), stat)


def _bin_ema(stat: torch.Tensor, bins: torch.Tensor, x: torch.Tensor, old: float) -> torch.Tensor:
    """EMA update of per-bin statistics with possibly repeated bin indices: the samples of a bin are averaged, then
    one EMA step is taken for every bin that received at least one sample (no host sync)."""
    sums = torch.zeros_like(stat).index_add_(0, bins, x)
    cnt = torch.zeros_like(stat).index_add_(0, bins, torch.ones_like(x))
    return torch.where(cnt > 0, old * stat + (1 - old) * sums / cnt.clamp(min=1), stat)


class TrackingSim:
    """Batched motion-tracking simulator for the robot of ``robot``."""

    def __init__(self, sim_cfg: SimulationCfg, num_envs: int, robot: RobotSpec, motion: MotionLib, mdp: MDP,
                 device: str, gamma: float = 0.99, eval_mode: bool = False, max_episode_steps: int = 500,
                 reset_noise: bool = True, randomize: bool | None = None, fail_reset: float = 0.0, bin_fix: bool = False,
                 object_mjcf: str | None = None, dynamic_object: bool = False,
                 object_mjcfs: dict[str, str] | None = None, allow_nonfinite_reset: bool = False,
                 task_object_fail_m: float | None = None, task_object_fail_grace_steps: int = 15,
                 object_ref_velocity: bool = False, action_mode: str = "legacy",
                 residual_scale: float = 0.5, residual_clip: float = 0.6, residual_ema: float = 0.5,
                 context_mjcfs: dict[str, str] | None = None, human_command_anchor: bool = False,
                 eval_init_human_command: bool = False, physical_tactile: bool = False,
                 tactile_v2: bool = False, dual_dr: bool = False, dr_seed: int = 0,
                 tactile_mass_targets: bool = True,
                 fixed_world_assets: bool = False,
                 perturbation: ObjectCommandPerturbation = ObjectCommandPerturbation()):  # fmt: skip
        """``randomize`` (default: not eval_mode) switches domain randomization, observation noise and
        delay, and pushes; ``eval_mode`` switches evaluation bookkeeping (no auto-reset, episode starts
        exactly on the reference)."""
        self.device = device
        if motion.human_commands is not None and not (robot.kinematic_root and action_mode == "dex_residual" and dynamic_object):
            raise ValueError("human commands require a kinematic wrist, dex_residual, and a free dynamic object")
        if human_command_anchor and motion.human_commands is None:
            raise ValueError("human-command anchoring requires a human command cache")
        if eval_init_human_command and (
            not eval_mode or motion.human_commands is None or human_command_anchor or randomize
        ):
            raise ValueError("human-command initialization requires unanchored deterministic command evaluation")
        self.eval_init_human_command = eval_init_human_command
        self.tactile_mass_targets = tactile_mass_targets and physical_tactile and not eval_mode
        if fixed_world_assets and (eval_mode or object_mjcfs is None or num_envs < len(object_mjcfs)):
            raise ValueError("a training shard needs at least one world for each of its assets")
        if dual_dr and (not mdp.proprio_only or not dynamic_object or human_command_anchor or motion.human_commands is None):
            raise ValueError("object and command DR requires the unanchored object-blind causal Actor")
        if perturbation != ObjectCommandPerturbation() and (not eval_mode or not dual_dr):
            raise ValueError("fixed perturbations require a Phase 3.5 evaluation")
        friction_priority = dual_dr and (not eval_mode or perturbation.friction != 1.)
        scene_cfg = make_scene_cfg(robot, num_envs, object_mjcf, dynamic_object, object_mjcfs, friction_priority)
        context_mjcfs = context_mjcfs or {}
        fixture_paths = tuple(dict.fromkeys(context_mjcfs.values()))
        self._context_body_ids = None
        if fixture_paths:
            if not dynamic_object:
                raise ValueError("fixed clip contexts require --dynamic_object")
            if not context_mjcfs.keys() <= set(motion.names):
                raise ValueError("fixed contexts include clips absent from the loaded motion library")

            def attach_fixtures(scene_spec):
                for i, path in enumerate(fixture_paths):
                    fixture = mujoco.MjSpec.from_file(path)
                    scene_spec.attach(fixture, prefix=f"fixed_context_{i}/", frame=scene_spec.worldbody.add_frame())

            scene_cfg.spec_fn = attach_fixtures
        self.scene = Scene(scene_cfg, device=device)
        self.sim = Simulation(num_envs=num_envs, cfg=sim_cfg, model=self.scene.compile(), device=device)
        self.scene.initialize(mj_model=self.sim.mj_model, model=self.sim.model, data=self.sim.data)
        if fixture_paths:
            model = self.sim.mj_model
            bodies = [model.body(f"fixed_context_{i}/context").id for i in range(len(fixture_paths))]
            if any(model.body_parentid[b] != 0 for b in bodies):
                raise ValueError("a fixed context MJCF must contain a world-root static body named context")
            attached = [b for b in range(model.nbody) if model.body(b).name.startswith("fixed_context_")]
            if any(model.body_jntnum[b] or model.body_mocapid[b] >= 0 for b in attached):
                raise ValueError("fixed context MJCFs may not contain joints or mocap bodies")
            self._context_body_ids = torch.tensor(bodies, dtype=torch.long, device=device)
            slots = {path: i for i, path in enumerate(fixture_paths)}
            self._context_slots_by_clip = torch.tensor(
                [slots.get(context_mjcfs.get(name), -1) for name in motion.names], dtype=torch.long, device=device)
            self._context_slots = torch.arange(len(bodies), device=device)
            self._context_live_pos = torch.as_tensor(model.body_pos[bodies], dtype=torch.float32, device=device)
            self._context_parked_pos = torch.zeros_like(self._context_live_pos)
            self._context_parked_pos[:, 0] = 100.0 + 5.0 * self._context_slots
            self._context_parked_pos[:, 2] = 100.0
            root_slots = {body: i for i, body in enumerate(bodies)}
            geom_ids, geom_slots = [], []
            for geom, owner in enumerate(model.geom_bodyid):
                body = int(owner)
                while body and body not in root_slots:
                    body = int(model.body_parentid[body])
                if body in root_slots:
                    geom_ids.append(geom)
                    geom_slots.append(root_slots[body])
            self._context_geom_ids = torch.tensor(geom_ids, dtype=torch.long, device=device)
            self._context_geom_slots = torch.tensor(geom_slots, dtype=torch.long, device=device)
            self._context_geom_live_pos = self.sim.data.geom_xpos[0, self._context_geom_ids].clone()
            self.sim.expand_model_fields(("body_pos",))
        self.robot = self.scene["robot"]
        if object_mjcfs is not None:
            self.object_ids = tuple(object_mjcfs.keys())
            self.objects = [self.scene[f"object_{i}"] for i in range(len(self.object_ids))]
        elif object_mjcf is not None:
            self.object_ids = ("__single__",)
            self.objects = [self.scene["object"]]
        else:
            self.object_ids = ()
            self.objects = []
        self.object = self.objects[0] if len(self.objects) == 1 else None
        self.dynamic_object = bool(dynamic_object)
        self.object_assist = None
        self.allow_nonfinite_reset = bool(allow_nonfinite_reset)
        self.task_object_fail_m = task_object_fail_m
        self.task_object_fail_grace_steps = int(task_object_fail_grace_steps)
        self.object_ref_velocity = bool(object_ref_velocity)
        if self.task_object_fail_m is not None and (not self.dynamic_object or not self.objects):
            raise ValueError("task_object_fail_m requires a dynamic object")
        # Contact channels are fixed from the compiled model.  The deployed tactile branch only
        # observes whether each hand region touches an active object during the control step.
        self._tactile_geom_channel = torch.full((self.sim.mj_model.ngeom,), -1, dtype=torch.long, device=device)
        self._tactile_object_geom = torch.zeros(self.sim.mj_model.ngeom, dtype=torch.bool, device=device)
        if self.dynamic_object:
            finger_channels = (("palm", 0), ("thumb", 1), ("index", 2), ("middle", 3), ("ring", 4), ("pinky", 5))
            for geom_id in range(self.sim.mj_model.ngeom):
                name = (self.sim.mj_model.geom(geom_id).name or "").lower()
                if name.startswith("object") and "collision_" in name:
                    self._tactile_object_geom[geom_id] = True
                if not name.startswith("robot/") or "collision_" not in name:
                    continue
                for token, channel in finger_channels:
                    if token in name:
                        self._tactile_geom_channel[geom_id] = channel
                        break
        if self.objects:
            if self.dynamic_object and any(obj.is_fixed_base for obj in self.objects):
                raise ValueError("dynamic_object requires an object MJCF with a freejoint")
            if not self.dynamic_object and any(not obj.is_mocap for obj in self.objects):
                raise ValueError("the reference object MJCF must be fixed-base mocap unless dynamic_object is set")
        if self.objects and motion.object_p is None:
            raise ValueError("object_mjcf requires motion files with object_pos/object_quat_wxyz")
        if object_mjcfs is not None:
            if len(motion.clip_object_ids) != len(motion.names) or any(x is None for x in motion.clip_object_ids):
                raise ValueError("multi-object MJCF selection requires object_id metadata for every motion clip")
            missing_ids = sorted(set(motion.clip_object_ids) - set(self.object_ids))
            if missing_ids and not fixed_world_assets:
                raise ValueError(f"motion clips refer to unresolved object ids: {missing_ids}")
        assert list(self.robot.joint_names) == list(robot.joint_names), self.robot.joint_names
        self.N = num_envs
        self.pad_sensor = None
        if physical_tactile:
            if robot.name != "sharpa" or not self.dynamic_object or not self.objects:
                raise ValueError("physical tactile observations require Sharpa and a dynamic object")
            self.pad_sensor = SharpaPadSensor(self.sim, num_envs, len(self.objects), object_mjcfs is not None, device,
                                              saturate=tactile_v2)
        if physical_tactile or dual_dr:
            model = self.sim.mj_model
            joints_by_qadr = {adr: j for j, adr in enumerate(model.jnt_qposadr)}
            ids = [model.jnt_bodyid[joints_by_qadr[int(obj.indexing.free_joint_q_adr[0])]] for obj in self.objects]
            self._property_body_ids = torch.tensor(ids, dtype=torch.long, device=device)
            self._tactile_worlds = torch.arange(num_envs, device=device)
        self.J = robot.num_joints
        self.spec = robot
        self.motion, self.mdp, self.gamma = motion, mdp, gamma
        if self.dynamic_object and len(self.objects) > 1:
            # All object free joints are contiguous 7/6-tuples in qpos/qvel.  Keep
            # their addresses and staging poses batched so the inactive-object
            # guard below is one device assignment instead of one entity write per
            # object and environment.
            self._object_qadr = torch.stack([obj.indexing.free_joint_q_adr for obj in self.objects]).to(device)
            self._object_vadr = torch.stack([obj.indexing.free_joint_v_adr for obj in self.objects]).to(device)
            self._hidden_object_pose = torch.zeros((self.N, len(self.objects), 7), device=device)
            self._hidden_object_pose[..., 0] = 100.0 + 10.0 * torch.arange(len(self.objects), device=device)
            self._hidden_object_pose[..., 2] = 100.0
            self._hidden_object_pose[..., :3] += self.scene.env_origins[:, None, :]
            self._hidden_object_pose[..., 3] = 1.0
        else:
            self._object_qadr = self._object_vadr = self._hidden_object_pose = None
        self._object_index_by_id = {object_id: i for i, object_id in enumerate(self.object_ids)}
        self._object_index_by_clip = torch.tensor(
            [self._object_index_by_id.get(x, -1) for x in motion.clip_object_ids], dtype=torch.long, device=device
        ) if object_mjcfs is not None else None
        self._world_asset = self._asset_bins = None
        if fixed_world_assets:
            self._world_asset = torch.arange(num_envs, device=device) % len(self.object_ids)
            bin_assets = self._object_index_by_clip[motion.bin_clip]
            self._asset_bins = torch.arange(len(self.object_ids), device=device)[:, None] == bin_assets
            if not bool(self._asset_bins.any(-1).all()):
                raise ValueError("a training shard asset has no motion bins")
        self.active_object_index = torch.zeros(self.N, dtype=torch.long, device=device)
        self.eval_mode = eval_mode
        self.randomize = (not eval_mode) if randomize is None else randomize
        self.max_episode_steps = max_episode_steps if not eval_mode else 10**9
        self.reset_noise = reset_noise and not eval_mode
        dev = self.device
        self.default_q = self.robot.data.default_joint_pos[0].clone()
        self.alpha = torch.tensor(robot.action_scale_list(), device=dev)

        # Action parameterization. legacy: target = default_q + joint_offset + alpha * a (policy output
        # includes the reference skip). dex_residual: target = q_ref + ema-filtered, clipped radian residual.
        if action_mode not in ("legacy", "dex_residual"):
            raise ValueError(f"unknown action_mode {action_mode!r}")
        self.action_mode = action_mode
        self.residual_scale = float(residual_scale)
        self.residual_clip = float(residual_clip)
        self.residual_ema = float(residual_ema)
        if not 0.0 <= self.residual_ema <= 1.0:
            raise ValueError("residual_ema must be in [0, 1]")
        self.wrist_residual = mdp.wrist_residual
        if self.wrist_residual and (not robot.kinematic_root or action_mode != "dex_residual"):
            raise ValueError("wrist residual requires a kinematic root and dex_residual")
        self.residual_prev = torch.zeros(self.N, self.J, device=dev)
        self._dbg_action = False

        # ---- sim context xi (layout in blinkmimic.dr; paper setup: friction, joint offsets, com offset) ----
        self.layout = XiLayout(robot, dev, object_dr=dual_dr)
        assert self.layout.dim == mdp.xi_dim, (self.layout.dim, mdp.xi_dim)
        self.xi = torch.zeros(self.N, self.layout.dim, device=dev)
        self.randomizer = DomainRandomizer(robot, self.layout, self, eval_mode=not self.randomize)
        self.randomizer.startup(self.xi)
        self.object_command_dr = ObjectCommandDR(self, perturbation, dr_seed) if dual_dr else None

        # ---- sensing (stateful signal chain only if the robot defines one) ----
        self.pipe = ObsPipeline(robot, mdp, self.layout, dev, PHYSICS_DT)
        self.obs_fresh = torch.ones(self.N, dtype=torch.bool, device=dev)
        self._obs = self._obs_state = None
        if robot.sensing.imu is not None:
            m = self.sim.mj_model
            adr = lambda name: int(m.sensor_adr[m.sensor(f"robot/{name}").id])  # noqa: E731
            self._gyro_adr, self._accel_adr = adr(robot.sensing.imu.gyro_sensor), adr(robot.sensing.imu.accel_sensor)
        self.push_timer = torch.zeros(self.N, device=dev)
        self.push_enabled = robot.dr.push_interval_s is not None and self.randomize
        if self.push_enabled:
            self.push_timer.uniform_(*robot.dr.push_interval_s)

        # ---- episode bookkeeping ----
        self.f = torch.zeros(self.N, dtype=torch.long, device=dev)
        self.ep_step = torch.zeros(self.N, dtype=torch.long, device=dev)
        self.a_prev = torch.zeros(self.N, mdp.action_dim, device=dev)
        self.start_bin = torch.zeros(self.N, dtype=torch.long, device=dev)
        self.ep_disc_ret = torch.zeros(self.N, device=dev)
        self.ep_ret = torch.zeros(self.N, device=dev)
        self.G_max = MAX_STEP_REWARD / (1 - gamma)
        self.bin_G = torch.full((motion.num_bins,), 0.0, device=dev)
        self.bin_w_avg = torch.full((motion.num_bins,), 1.0 / motion.num_bins, device=dev)
        # InstantTrack: share of resets sent one bin before recent failure points (per-bin termination rate)
        self.fail_reset = fail_reset
        # index_put_ with duplicate bin indices keeps one arbitrary episode per bin and step (undefined
        # behaviour); bin_fix averages the episodes of a bin first (as supermimic_vibed's update_bin_returns)
        self.bin_fix = bin_fix
        # --eprobe_share: externally set reset distribution (train.py: the windows before the deployed
        # policy's evaluation-condition failures), mixed in with share focus_share
        self.focus_q, self.focus_share = None, 0.0
        self.focus_static, self.focus_share_t = False, None  # use_static_focus()
        self.bin_fail = torch.zeros(motion.num_bins, device=dev)
        prev = torch.arange(motion.num_bins, device=dev) - 1
        self.bin_prev = torch.where((prev >= 0) & (motion.bin_clip[prev.clamp(min=0)] == motion.bin_clip), prev, prev + 1)
        self.done_eval = torch.zeros(self.N, dtype=torch.bool, device=dev)
        self.failed_eval = torch.zeros(self.N, dtype=torch.bool, device=dev)
        self.human_anchor = None
        if human_command_anchor:
            self.human_anchor = HumanCommandAnchor(
                self.f.clone(), torch.zeros(self.N, 3, device=dev), torch.zeros(self.N, 3, 3, device=dev),
                torch.zeros_like(self.residual_prev),
            )
        self.reset(torch.arange(self.N, device=dev))

    def _write_object_pose(self, frames: torch.Tensor, env_ids: torch.Tensor) -> None:
        if not self.objects:
            return
        if self._object_index_by_clip is not None:
            active = self._object_index_by_clip[self.motion.clip_id[frames]]
            self.active_object_index[env_ids] = active
        else:
            active = torch.zeros(len(env_ids), dtype=torch.long, device=self.device)
            self.active_object_index[env_ids] = active
        pose_active = torch.cat((self.motion.object_p[frames] + self.scene.env_origins[env_ids],
                                 mat_to_quat(self.motion.object_R[frames])), -1)
        for i, obj in enumerate(self.objects):
            # Keep inactive assets far from the hand while retaining a valid state in every replicated world.
            # Their mesh origins are object-specific; putting every free body at z=0.1 can therefore
            # leave some inactive meshes below the ground plane and add spurious terrain constraints.
            # A high, separated staging position keeps inactive dynamic assets out of the physics scene.
            hidden = torch.zeros_like(pose_active)
            hidden[:, 0] = 100.0 + 10.0 * i
            hidden[:, 2] = 100.0
            hidden[:, :3] += self.scene.env_origins[env_ids]
            pose = torch.where((active == i).unsqueeze(-1), pose_active, hidden)
            if obj.is_mocap:
                obj.write_mocap_pose_to_sim(pose, env_ids=env_ids)
            elif self.dynamic_object:
                # The active object is initialized at the recorded pose and then left to physics.
                if self.object_ref_velocity:
                    if self.motion.object_v is None or self.motion.object_w is None:
                        raise ValueError("object_ref_velocity requires object motion metadata")
                    velocity = torch.cat((self.motion.object_v[frames], self.motion.object_w[frames]), -1)
                else:
                    velocity = torch.zeros(len(env_ids), 6, device=self.device)
                obj.write_root_state_to_sim(torch.cat((pose, velocity), -1), env_ids=env_ids)

    def _hold_inactive_objects(self) -> None:
        """Keep staged dynamic assets out of gravity and the ground/contact solver.

        A scene contains one free-root entity for every object identity so clips can
        share a compiled simulator.  Only ``active_object_index`` participates in a
        transition; the other entities are teleported back to their separated staging
        poses after each control step.  Without this, a staged body eventually falls
        onto the plane and consumes the shared constraint budget.
        """
        if not self.dynamic_object or len(self.objects) <= 1:
            return
        mask = self.active_object_index[:, None] != torch.arange(len(self.objects), device=self.device)[None, :]
        qpos = self.sim.data.qpos[:, self._object_qadr]
        qvel = self.sim.data.qvel[:, self._object_vadr]
        self.sim.data.qpos[:, self._object_qadr] = torch.where(mask[..., None], self._hidden_object_pose, qpos)
        self.sim.data.qvel[:, self._object_vadr] = torch.where(mask[..., None], torch.zeros_like(qvel), qvel)

    def _write_context_pose(self, frames: torch.Tensor, env_ids: torch.Tensor) -> None:
        if self._context_body_ids is None:
            return
        selected = self._context_slots_by_clip[self.motion.clip_id[frames]]
        active = selected[:, None] == self._context_slots[None, :]
        p = torch.where(active[..., None], self._context_live_pos[None], self._context_parked_pos[None])
        p = p + self.scene.env_origins[env_ids, None, :]
        self.sim.model.body_pos[env_ids[:, None], self._context_body_ids[None, :]] = p
        # MuJoCo-Warp caches the world transforms of fixed geoms in make_data.
        # Each fixture undergoes only translation, so keep its cached geom positions
        # synchronized with its body position without changing its geom orientation.
        offsets = (p - self._context_live_pos)[..., self._context_geom_slots, :]
        self.sim.data.geom_xpos[env_ids[:, None], self._context_geom_ids[None, :]] = (
            self._context_geom_live_pos + offsets
        )

    def _write_reference_root(self, frames: torch.Tensor, env_ids: torch.Tensor | None = None,
                              next_frames: torch.Tensor | None = None, fraction: torch.Tensor | None = None) -> None:
        """Apply the externally commanded wrist pose for the selected worlds.

        Sharpa is a standalone hand in this stage, so its free root represents
        the wrist supplied by the human/reference stream.  Writing the pose and
        velocity at each physics substep prevents finger actuator forces from
        moving that externally controlled wrist.  ``next_frames`` and
        ``fraction`` linearly advance position and velocity and slerp the root
        orientation between two 50 Hz reference frames.
        """
        if not self.spec.kinematic_root:
            return
        self._write_wrist(*self._reference_wrist(frames, next_frames, fraction), env_ids=env_ids)

    def _reference_wrist(self, frames, next_frames=None, fraction=None):
        p, R, v, w = self.motion.ref_state(frames)[:4]
        if next_frames is not None:
            if fraction is None:
                raise ValueError("fraction is required when next_frames is provided")
            p_next, R_next, v_next, w_next = self.motion.ref_state(next_frames)[:4]
            p = torch.lerp(p, p_next, fraction.unsqueeze(-1))
            v = torch.lerp(v, v_next, fraction.unsqueeze(-1))
            w = torch.lerp(w, w_next, fraction.unsqueeze(-1))
            q0, q1 = mat_to_quat(R), mat_to_quat(R_next)
            R = quat_to_mat(quat_slerp(q0, q1, fraction))
        return p, mat_to_quat(R), v, w

    def _write_wrist(self, p, q, v, w, env_ids=None):
        origins = self.scene.env_origins if env_ids is None else self.scene.env_origins[env_ids]
        pose = torch.cat((p + origins, q), -1)
        self.robot.write_root_link_pose_to_sim(pose, env_ids=env_ids)
        self.robot.write_root_link_velocity_to_sim(torch.cat((v, w), -1), env_ids=env_ids)

    @property
    def num_envs(self) -> int:
        return self.N

    # ------------------------------------------------------------------ state
    def state(self):
        # root state from the free joint (qpos/qvel are current after a step; derived xpos lag a substep)
        idx = self.robot.indexing
        root_q = self.sim.data.qpos[:, idx.free_joint_q_adr]
        root_v = self.sim.data.qvel[:, idx.free_joint_v_adr]
        p = root_q[:, :3] - self.scene.env_origins
        R = quat_to_mat(root_q[:, 3:7])  # MuJoCo uses wxyz
        # free joint velocity: world-frame linear velocity of the root origin, angular velocity in the root frame
        w = (R @ root_v[:, 3:6].unsqueeze(-1)).squeeze(-1)
        d = self.robot.data
        return (p, R, root_v[:, :3].clone(), w, d.joint_pos.clone(), d.joint_vel.clone())

    def object_state(self) -> torch.Tensor:
        """Return the dynamic object's privileged state relative to the current robot root.

        The layout is relative position, relative rotation vector, relative linear velocity,
        relative angular velocity, and an active mask.  It is used by the training-side world
        model and critic only.  The deployed policy never receives this tensor.
        """
        if not self.objects or not self.dynamic_object:
            raise ValueError("object_state requires a dynamic object")
        object_q_all = torch.stack([self.sim.data.qpos[:, obj.indexing.free_joint_q_adr] for obj in self.objects], 1)
        object_v_all = torch.stack([self.sim.data.qvel[:, obj.indexing.free_joint_v_adr] for obj in self.objects], 1)
        gather_q = self.active_object_index.view(self.N, 1, 1).expand(-1, 1, 7)
        gather_v = self.active_object_index.view(self.N, 1, 1).expand(-1, 1, 6)
        object_q = object_q_all.gather(1, gather_q).squeeze(1)
        object_v = object_v_all.gather(1, gather_v).squeeze(1)
        object_p = object_q[:, :3] - self.scene.env_origins
        object_R = quat_to_mat(object_q[:, 3:7])
        object_w = (object_R @ object_v[:, 3:6].unsqueeze(-1)).squeeze(-1)
        robot_p, robot_R, robot_v, robot_w, _, _ = self.state()
        Rt = robot_R.transpose(-1, -2)
        rel_p = mv3(Rt, object_p - robot_p)
        rel_R = mm3(Rt, object_R)
        rel_rot = so3_log(rel_R)
        rel_v = mv3(Rt, object_v[:, :3] - robot_v)
        rel_w = mv3(Rt, object_w - robot_w)
        active = torch.ones((self.N, 1), device=self.device, dtype=rel_p.dtype)
        return torch.cat((rel_p, rel_rot, rel_v, rel_w, active), -1)

    def object_pose_error(self, frames: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """World-frame dynamic-object position and rotation error against reference frames."""
        if not self.objects or not self.dynamic_object or self.motion.object_p is None:
            raise ValueError("object_pose_error requires a dynamic object and object motion metadata")
        object_q_all = torch.stack([self.sim.data.qpos[:, obj.indexing.free_joint_q_adr] for obj in self.objects], 1)
        gather = self.active_object_index.view(self.N, 1, 1).expand(-1, 1, 7)
        object_q = object_q_all.gather(1, gather).squeeze(1)
        frames = frames.clamp(max=self.motion.num_frames - 1)
        ref_p = self.motion.object_p[frames] + self.scene.env_origins
        ref_q = mat_to_quat(self.motion.object_R[frames])
        pos_error = torch.linalg.vector_norm(object_q[:, :3] - ref_p, dim=-1)
        quat_dot = torch.abs((object_q[:, 3:7] * ref_q).sum(-1)).clamp(0.0, 1.0)
        rot_error = 2.0 * torch.acos(quat_dot)
        return pos_error, rot_error

    def tactile_obs(self) -> torch.Tensor:
        if self.pad_sensor is not None:
            return self.pad_sensor.sample(self.active_object_index)[0]
        return self._binary_tactile_obs()

    def tactile_object_properties(self) -> torch.Tensor:
        """Physical supervision only: log mass and principal inertia in SI units."""
        bodies = self._property_body_ids[self.active_object_index]
        mass, inertia = self.sim.model.body_mass, self.sim.model.body_inertia
        mass = mass.reshape(-1, self.sim.mj_model.nbody)
        inertia = inertia.reshape(-1, self.sim.mj_model.nbody, 3)
        m = mass[self._tactile_worlds % mass.shape[0], bodies]
        I = inertia[self._tactile_worlds % inertia.shape[0], bodies]
        return torch.cat((m[:, None], I), -1).log()

    def _binary_tactile_obs(self) -> torch.Tensor:
        """Return binary object-contact channels for the current simulator state.

        Contact geometry is read only for the simulation-side tactile experiment.  Object pose,
        contact force and signed distance are not exposed to the policy.
        """
        touch = torch.zeros((self.N, TACTILE_DIM), dtype=torch.float32, device=self.device)
        if not self.dynamic_object or not self.objects:
            return touch
        geom = self.sim.data.contact.geom
        world = self.sim.data.contact.worldid
        valid = torch.arange(geom.shape[0], device=self.device) < self.sim.data.nacon
        g0, g1 = geom[:, 0].long(), geom[:, 1].long()
        obj0 = self._tactile_object_geom[g0.clamp(0, self._tactile_object_geom.numel() - 1)]
        obj1 = self._tactile_object_geom[g1.clamp(0, self._tactile_object_geom.numel() - 1)]
        c0 = self._tactile_geom_channel[g0.clamp(0, self._tactile_geom_channel.numel() - 1)]
        c1 = self._tactile_geom_channel[g1.clamp(0, self._tactile_geom_channel.numel() - 1)]
        hand_geom = torch.where(obj0, g1, g0)
        channel = self._tactile_geom_channel[hand_geom.clamp(0, self._tactile_geom_channel.numel() - 1)]
        pair = (obj0 & (c1 >= 0)) | (obj1 & (c0 >= 0))
        valid = valid & pair & (channel >= 0) & (world >= 0) & (world < self.N)
        # Reduce a fixed-size list of candidate pairs. Repeated CUDA boolean
        # indexing allocates variable-length vectors and can disagree on the
        # number of entries when reading the simulator contact buffer.
        env_index = world.long().clamp(0, self.N - 1)
        region = channel.clamp(0, TACTILE_DIM - 1)
        flat_index = env_index * TACTILE_DIM + region
        touch.flatten().scatter_reduce_(0, flat_index, valid.to(touch.dtype), reduce="amax")
        return touch

    # ------------------------------------------------------------------ reset
    def sample_frames(self, n: int, gate: torch.Tensor | None = None,
                      env_ids: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """``gate`` (reset_masked): a 0-dim bool; the running average bin_w_avg only advances where it is true (the
        eager reset samples only when an episode ended)."""
        m = self.motion
        soft = torch.softmax(-5.0 * self.bin_G / self.G_max, 0)
        if gate is None:
            self.bin_w_avg.mul_(0.999).add_(0.001 * soft)
        else:
            self.bin_w_avg.copy_(torch.where(gate, self.bin_w_avg * 0.999 + 0.001 * soft, self.bin_w_avg))
        probs = 0.7 / m.num_bins + 0.25 * soft + 0.05 * self.bin_w_avg / self.bin_w_avg.sum()
        if self.fail_reset > 0:
            fail = torch.zeros_like(self.bin_fail).index_add_(0, self.bin_prev, self.bin_fail)
            fail = fail / fail.sum().clamp(min=1e-6)
            probs = (1 - self.fail_reset) * probs + self.fail_reset * torch.where(fail.sum() > 0, fail, probs)
        if self.focus_static:  # reset_masked: device-side focus (share 0 leaves probs bitwise unchanged)
            probs = (1 - self.focus_share_t) * probs + self.focus_share_t * self.focus_q
        elif self.focus_q is not None and self.focus_share > 0:
            probs = (1 - self.focus_share) * probs + self.focus_share * self.focus_q
        # The reset sampler is the first consumer of return statistics after an episode.  Report the
        # source tensors before multinomial turns an invalid distribution into an asynchronous CUDA
        # assertion, which otherwise masks the actual training failure.
        if not bool(torch.isfinite(probs).all()) or bool((probs < 0).any()) or not bool(torch.isfinite(probs.sum())) or float(probs.sum()) <= 0:
            finite = torch.isfinite(probs)
            raise FloatingPointError(
                "invalid reset distribution: "
                f"finite={bool(finite.all())} negative={bool((probs < 0).any())} "
                f"sum={float(probs.sum())} "
                f"bin_G_finite={bool(torch.isfinite(self.bin_G).all())} "
                f"bin_w_avg_finite={bool(torch.isfinite(self.bin_w_avg).all())}"
            )
        if self._world_asset is None:
            bins = torch.multinomial(probs, n, replacement=True)
        else:
            allowed = self._asset_bins[self._world_asset[env_ids]]
            bins = torch.multinomial(probs * allowed, 1).squeeze(-1)
        start = m.bin_start[bins]
        end = torch.minimum(start + 50, m.clip_end[m.bin_clip[bins]])  # keep >= 1 step before the clip end
        f = start + (torch.rand(n, device=self.device) * (end - start).float()).long()
        return f, bins

    def reset(self, env_ids: torch.Tensor, frames: torch.Tensor | None = None):
        if len(env_ids) == 0:
            return
        n = len(env_ids)
        dev = self.device
        m, c = self.motion, self.spec.dr
        if self.eval_init_human_command:
            if frames is None:
                frames = m.clip_start[env_ids % len(m.names)]
            if not torch.equal(frames, m.clip_start[m.clip_id[frames]]):
                raise ValueError("human-command evaluation must start at the first frame of each clip")
            bins = m.frame_bin[frames]
            p, R = m.command_root(frames)
            q = m.command_joints(frames)
            v, w, qd = torch.zeros_like(p), torch.zeros_like(p), torch.zeros_like(q)
        else:
            if frames is None:
                frames, bins = self.sample_frames(n, env_ids=env_ids)
            else:
                bins = m.frame_bin[frames]
                if self._world_asset is not None:
                    assets = self._object_index_by_clip[m.clip_id[frames]]
                    if not torch.equal(assets, self._world_asset[env_ids]):
                        raise ValueError("an explicit reset must use the world's assigned shard asset")
            p, R, v, w, q, qd = (x.clone() for x in m.ref_state(frames))
        if self.reset_noise:
            u = lambda half: torch.stack([torch.empty(n, device=dev).uniform_(-h, h) for h in half], -1)  # noqa: E731
            p = p + u(c.reset_pos)
            R = so3_exp(u(c.reset_rot)) @ R
            v = v + u(c.reset_lin_vel)
            w = w + u(c.reset_ang_vel)
            q = q + torch.empty_like(q).uniform_(-c.reset_joint_pos, c.reset_joint_pos)
            if c.reset_joint_vel > 0:
                qd = qd + torch.empty_like(qd).uniform_(-c.reset_joint_vel, c.reset_joint_vel)
        if not self.eval_init_human_command:
            q = torch.clamp(q, self.mdp.kin.q_lo, self.mdp.kin.q_hi)
        # mjlab's reset clears solver warm-start data and actuator targets, so it runs before the writes
        self.sim.reset(env_ids)
        self.scene.reset(env_ids)
        if self.pad_sensor is not None:
            self.pad_sensor.reset(env_ids)
        pose = torch.cat((p + self.scene.env_origins[env_ids], mat_to_quat(R)), -1)
        self.robot.write_root_link_pose_to_sim(pose, env_ids=env_ids)
        self.robot.write_root_link_velocity_to_sim(torch.cat((v, w), -1), env_ids=env_ids)
        self.robot.write_joint_position_to_sim(q, env_ids=env_ids)
        self.robot.write_joint_velocity_to_sim(qd, env_ids=env_ids)
        self.robot.set_joint_position_target(q, env_ids=env_ids)
        self._write_object_pose(frames, env_ids)
        if self.object_command_dr is not None:
            self.object_command_dr.reset(env_ids, m.clip_id[frames])
        self._write_context_pose(frames, env_ids)
        self.f[env_ids] = frames
        self.ep_step.index_fill_(0, env_ids, 0)  # index_fill_: no host sync (see _dev_scalar)
        self.a_prev.index_fill_(0, env_ids, 0.0)
        if self.action_mode == "dex_residual":
            self.residual_prev.index_fill_(0, env_ids, 0.0)
        self.start_bin[env_ids] = bins
        self.ep_disc_ret.index_fill_(0, env_ids, 0.0)
        self.ep_ret.index_fill_(0, env_ids, 0.0)
        self.randomizer.reset(self.xi, env_ids)  # after scene.reset, which would restore actuator defaults
        self.obs_fresh.index_fill_(0, env_ids, True)
        if self.human_anchor is not None:
            anchor, commands = self.human_anchor, m.human_commands
            actual_p, actual_R, _, _, actual_q, _ = self.state()
            anchor.frame[env_ids] = frames
            anchor.wrist_shift[env_ids] = actual_p[env_ids] - commands.p[frames]
            anchor.wrist_rotation[env_ids] = mm3(commands.R[frames].transpose(-1, -2), actual_R[env_ids])
            anchor.joint_shift[env_ids] = actual_q[env_ids] - commands.q[frames]

    def use_static_focus(self):
        """Keep the focus distribution and share in fixed device tensors (updated in place by set_focus), so a captured
        reset_masked follows them."""
        self.focus_static = True
        self.focus_q = torch.full((self.motion.num_bins,), 1.0 / self.motion.num_bins, device=self.device)
        self.focus_share_t = torch.zeros((), device=self.device)

    def set_focus(self, q: torch.Tensor, share: float):
        if self.focus_static:
            self.focus_q.copy_(q), self.focus_share_t.fill_(share)
        else:
            self.focus_q, self.focus_share = q, share

    def reset_masked(self, mask: torch.Tensor, frames: torch.Tensor | None = None):
        """reset() of the worlds where ``mask`` is true, as fixed-size masked updates of all worlds (no host-side ids, so
        it can be captured in a CUDA graph). Worlds outside the mask are left bitwise unchanged; the reset worlds get the
        same values as reset() would give them for the same frames and random draws (random draws are made for all
        worlds, so the random stream differs from reset()). Only the configuration used here is supported: no pushes,
        no sensing state, no per-episode mjlab randomization terms, no actuator delays."""
        assert not self.eval_mode and not self.pipe.stateful and not self.push_enabled
        assert not self.randomizer._terms and self.spec.dr.solref_geoms is None and self.spec.dr.com_mass_range is None
        N, dev, m, c = self.N, self.device, self.motion, self.spec.dr
        d = mask
        d1 = d.unsqueeze(-1)
        if self.human_anchor is not None:
            raise ValueError("human-command anchoring requires the per-world reset path")
        if frames is None:
            frames, bins = self.sample_frames(N, gate=d.any())
        else:
            bins = m.frame_bin[frames]
        p, R, v, w, q, qd = (x.clone() for x in m.ref_state(frames))
        if self.reset_noise:
            u = lambda half: torch.stack([torch.empty(N, device=dev).uniform_(-h, h) for h in half], -1)  # noqa: E731
            p = p + u(c.reset_pos)
            R = so3_exp(u(c.reset_rot)) @ R
            v = v + u(c.reset_lin_vel)
            w = w + u(c.reset_ang_vel)
            q = q + torch.empty_like(q).uniform_(-c.reset_joint_pos, c.reset_joint_pos)
            if c.reset_joint_vel > 0:
                qd = qd + torch.empty_like(qd).uniform_(-c.reset_joint_vel, c.reset_joint_vel)
        q = torch.clamp(q, self.mdp.kin.q_lo, self.mdp.kin.q_hi)
        # Simulation.reset (solver warm start, controls, ...) of the masked worlds, before the writes
        sim = self.sim
        sim._reset_mask.copy_(d)
        with wp.ScopedDevice(sim.wp_device):
            if sim.use_cuda_graph and sim.reset_graph is not None:
                wp.capture_launch(sim.reset_graph)
            else:
                mjwarp.reset_data(sim.wp_model, sim.wp_data, reset=sim._reset_mask_wp)
        # Scene.reset: the robot's actuator targets (no actuator delays, no sensors; the terrain has no state)
        ed = self.robot.data
        for t in (ed.joint_pos_target, ed.joint_vel_target, ed.joint_effort_target, ed.tendon_len_target,
                  ed.tendon_vel_target, ed.tendon_effort_target, ed.site_effort_target):  # fmt: skip
            t.masked_fill_(d.view(-1, *([1] * (t.dim() - 1))), 0.0)
        # the writes of reset(): root pose, root velocity (angular in the new root frame), joints, position targets
        idx = self.robot.indexing
        qa, va = idx.free_joint_q_adr, idx.free_joint_v_adr
        qpos, qvel = sim.data.qpos, sim.data.qvel
        pose = torch.cat((p + self.scene.env_origins, mat_to_quat(R)), -1)
        qpos[:, qa] = torch.where(d1, pose, qpos[:, qa])
        qvel[:, va] = torch.where(d1, torch.cat((v, quat_apply_inverse(pose[:, 3:7], w)), -1), qvel[:, va])
        qpos[:, idx.joint_q_adr] = torch.where(d1, q, qpos[:, idx.joint_q_adr])
        qvel[:, idx.joint_v_adr] = torch.where(d1, qd, qvel[:, idx.joint_v_adr])
        ed.joint_pos_target.copy_(torch.where(d1, q, ed.joint_pos_target))
        self.f.copy_(torch.where(d, frames, self.f))
        self.ep_step.masked_fill_(d, 0)
        self.a_prev.masked_fill_(d1, 0.0)
        if self.action_mode == "dex_residual":
            self.residual_prev.masked_fill_(d1, 0.0)
        self.start_bin.copy_(torch.where(d, bins, self.start_bin))
        self.ep_disc_ret.masked_fill_(d, 0.0)
        self.ep_ret.masked_fill_(d, 0.0)
        self.randomizer.reset_masked(self.xi, d)
        ids = d.nonzero(as_tuple=False).squeeze(-1)
        self._write_object_pose(frames[ids], ids)
        self._write_context_pose(frames[ids], ids)
        self.obs_fresh |= d

    def step_tail_masked(self, out: dict) -> dict:
        """step_tail() without host-side ids (capturable): bin statistics of the ended episodes and reset_masked. Instead
        of per-episode tensors, out gets n_done and the sums ep_len_sum / ep_ret_norm_sum over the ended episodes."""
        assert self.bin_fix, "reset_masked needs --bin_fix (the index_put_ update keeps an arbitrary episode per bin)"
        done, term, f = out["done"], out["term"], out["f"]
        dw = done.float()
        T = self.ep_step.float()
        boot = torch.where(term, 0.0, (self.gamma**T) * (self.ep_ret / T) / (1 - self.gamma))
        G = self.ep_disc_ret + boot
        self.bin_G.copy_(_bin_ema_w(self.bin_G, self.start_bin, G, dw, 0.8))
        if self.fail_reset > 0:
            fb = self.motion.frame_bin[f.clamp(max=self.motion.num_frames - 1)]
            bf = torch.where(done.any(), self.bin_fail * 0.999, self.bin_fail)
            self.bin_fail.copy_(_bin_ema_w(bf, fb, term.float(), dw, 0.9))
        out["n_done"] = dw.sum()
        out["ep_len_sum"] = (T * dw).sum()
        out["ep_ret_norm_sum"] = (self.ep_ret / (T * MAX_STEP_REWARD) * dw).sum()
        self.reset_masked(done)
        return out

    def refresh(self):
        """Recompute derived quantities (body poses) so the robot's mjlab data match ``state()`` after a reset."""
        self.sim.forward()

    # ------------------------------------------------------------------ observation
    def goal_dim(self, K: int) -> int:
        object_dim = OBJECT_POSE_GOAL_DIM if self.motion.object_pose_goal_offsets is not None else 0
        return self.motion.goal_dim(K) + object_dim

    def command_goal(self, K: int) -> torch.Tensor:
        bias = self.command_bias
        hand_goal = self.motion.goal(self.f, K, self.human_anchor, bias=bias,
                                     wrist_position=self.state()[0] if bias is not None else None)
        if self.motion.object_pose_goal_offsets is None:
            return hand_goal
        if not self.dynamic_object or not self.objects:
            raise ValueError("object pose goals require a dynamically simulated object")
        qpos = self.sim.data.qpos
        wrist_q = qpos[:, self.robot.indexing.free_joint_q_adr]
        object_address = (self._object_qadr[self.active_object_index] if self._object_qadr is not None
                          else self.objects[0].indexing.free_joint_q_adr)
        object_q = qpos.gather(1, object_address.expand(self.N, -1))
        object_goal = self.motion.object_pose_goal(
            self.f, quat_to_mat(wrist_q[:, 3:7]), object_q[:, :3] - self.scene.env_origins,
            quat_to_mat(object_q[:, 3:7]),
        )
        return torch.cat((hand_goal, object_goal), dim=-1)

    @property
    def command_bias(self):
        return self.object_command_dr.bias if self.object_command_dr is not None else None

    def _imu_site(self) -> tuple[torch.Tensor, torch.Tensor]:
        d = self.sim.data.sensordata
        return d[:, self._gyro_adr : self._gyro_adr + 3], d[:, self._accel_adr : self._accel_adr + 3]

    def observe(self) -> torch.Tensor:
        """Policy observation of the current state (training: noisy; eval: noise- and delay-free)."""
        S = self.state()
        command_root = self.motion.command_root(self.f, self.human_anchor) if self.human_anchor is not None else None
        if not self.pipe.stateful:
            o = self.mdp.obs(S, self.a_prev, self.xi, self.f, command_root)
            self._obs = self.mdp.add_noise(o) if self.randomize else o
            return self._obs
        if self._obs_state is None or self.obs_fresh.any():
            # just reset: filters start converged on the true values (accelerometer: gravity only)
            fresh = self.obs_fresh.unsqueeze(-1)
            Rs = S[1] @ self.pipe.site_rot if self.spec.sensing.imu is not None else S[1]
            gyro = (Rs.transpose(-1, -2) @ S[3].unsqueeze(-1)).squeeze(-1)
            accel = Rs[..., 2, :] * 9.81
            init = self.pipe.init_state(S, self.xi, gyro, accel)
            init["prev_raw"] = self.pipe.raw_obs(init, S, self.a_prev, self.xi, self.f, command_root)
            st = init if self._obs_state is None else {k: torch.where(fresh, init[k], x) for k, x in self._obs_state.items()}
        else:
            st = self._obs_state
        raw = self.pipe.raw_obs(st, S, self.a_prev, self.xi, self.f, command_root)
        self._obs, self._obs_state = self.pipe.observe(st, raw, noise=self.randomize, delay=self.randomize)
        self.obs_fresh[:] = False
        return self._obs

    def _push(self, done: torch.Tensor) -> torch.Tensor:
        """Root velocity kicks at random intervals (between steps, after s1 is recorded)."""
        self.push_timer -= CONTROL_DT
        due = (self.push_timer <= 0) & ~done
        ids = due.nonzero(as_tuple=False).squeeze(-1)
        if len(ids) > 0:
            c = self.spec.dr
            _, _, v, w, _, _ = self.state()
            kick = torch.stack([torch.empty(len(ids), device=self.device).uniform_(-h, h) for h in c.push_velocity], -1)
            vel = torch.cat((v[ids], w[ids]), -1) + kick
            self.robot.write_root_link_velocity_to_sim(vel, env_ids=ids)
            self.push_timer[ids] = torch.empty(len(ids), device=self.device).uniform_(*c.push_interval_s)
        return due

    # ------------------------------------------------------------------ step
    def step(self, a: torch.Tensor) -> dict:
        out = self.step_core(a)
        if self.eval_mode:
            self.failed_eval |= out["term"] & ~self.done_eval
            self.done_eval |= out["done"]
            return out
        return self.step_tail(out)

    def step_core(self, a: torch.Tensor) -> dict:
        """The step up to the episode ends: no host synchronization (pushes aside), so it can be captured in a CUDA
        graph (train.py --collect_graph). The simulator wrapper rebinds f, ep_step and a_prev."""
        if self.pipe.stateful and self._obs is None:
            self.observe()
        o, o_state = self._obs, self._obs_state
        self._obs = None
        f = self.f.clone()
        clip_end = self.motion.clip_end[self.motion.clip_id[f]]
        f1 = torch.minimum(f + 1, clip_end)
        human_wrist = self.motion.human_commands is not None
        if self.spec.kinematic_root and not (human_wrist or self.wrist_residual):
            self._write_reference_root(f)
        S = self.state()
        object_s = self.object_state() if self.dynamic_object else None
        tactile = self.tactile_obs() if self.dynamic_object else None
        properties = self.tactile_object_properties() if self.tactile_mass_targets else None
        xi = self.xi.clone()
        bias = self.command_bias
        a_prev = self.a_prev.clone()
        ep_step = self.ep_step.clone()
        legacy_wrist = None
        if self.wrist_residual:
            act = filtered_dex_action(a, a_prev, self.residual_scale, self.residual_clip, self.residual_ema,
                                      self.mdp.wrist_translation_limit, self.mdp.wrist_rotation_limit)
            (target_p, target_R, wrist_v, wrist_w), legacy_wrist = wrist_step_target(
                self.motion, S, f, f1, act, a_prev, CONTROL_DT, self.human_anchor, bias=bias)
            start_p, start_quat = S[0], mat_to_quat(S[1])
            target_quat = mat_to_quat(target_R)
            start_wrist = (start_p, start_quat, wrist_v, wrist_w)
            if legacy_wrist is not None:
                start_wrist = tuple(torch.where(legacy_wrist, ref, active)
                                    for ref, active in zip(self._reference_wrist(f), start_wrist))
            self._write_wrist(*start_wrist)
        elif human_wrist:
            start_p, start_R = S[:2]
            target_p, target_R = self.motion.command_root(f, self.human_anchor)
            start_quat, target_quat = mat_to_quat(start_R), mat_to_quat(target_R)
            wrist_v = (target_p - start_p) / CONTROL_DT
            wrist_w = so3_log(mm3(target_R, start_R.transpose(-1, -2))) / CONTROL_DT
            # Anchor the interval at the actual wrist state, then use only the
            # command already available when the Actor chose this action.
            self._write_wrist(start_p, start_quat, wrist_v, wrist_w)
        if self.action_mode == "dex_residual":
            fingers = a[..., WRIST_DIM:] if self.wrist_residual else a
            if self.wrist_residual:
                residual = act[..., WRIST_DIM:]
            else:
                act = dex_raw_residual(fingers, self.residual_scale, self.residual_clip)
                residual = self.residual_ema * act + (1.0 - self.residual_ema) * self.residual_prev
            q_ref = self.motion.command_joints(f, self.human_anchor, bias=bias)
            target = q_ref + residual
            if os.environ.get("BLINKMIMIC_DEBUG_ACTION") == "1" and not self._dbg_action:
                self._dbg_action = True
                raw = dex_raw_residual(fingers, self.residual_scale, self.residual_clip)
                rate = float(((act - a_prev) ** 2).sum(-1).mean())
                print(f"[action] q_ref[0,:4]={q_ref[0, :4].tolist()} raw={raw[0, :4].tolist()} "
                      f"residual={residual[0, :4].tolist()} target={target[0, :4].tolist()} "
                      f"|target-q_ref-residual|={float((target - q_ref - residual).abs().max()):.2e} "
                      f"action_rate(raw)={rate:.3e}", flush=True)
        else:
            target = self.default_q + xi[:, 1 : 1 + self.J] + self.alpha * a
            act = a
        self.robot.set_joint_position_target(target)
        for _ in range(DECIMATION):
            self.scene.write_data_to_sim()
            if self.object_assist is not None:
                self.object_assist.apply(f, f1, _ / DECIMATION)
            self.sim.step()
            self.scene.update(PHYSICS_DT)
            if self.spec.kinematic_root:
                substep = _ + 1
                fraction = torch.full((self.N,), substep / DECIMATION, dtype=torch.float32, device=self.device)
                if human_wrist or self.wrist_residual:
                    p = torch.lerp(start_p, target_p, fraction.unsqueeze(-1))
                    q = quat_slerp(start_quat, target_quat, fraction)
                    command = (p, q, wrist_v, wrist_w)
                    if legacy_wrist is not None:
                        ref = self._reference_wrist(f, f1, fraction)
                        command = tuple(torch.where(legacy_wrist, x, y) for x, y in zip(ref, command))
                    self._write_wrist(*command)
                else:
                    self._write_reference_root(f, next_frames=f1, fraction=fraction)
            if self.pipe.stateful:
                gyro, accel = self._imu_site() if self.spec.sensing.imu is not None else (None, None)
                self._obs_state = self.pipe.filter_update(self._obs_state, self.robot.data.joint_vel, gyro, accel, self.xi,
                                                          PHYSICS_DT, noise=self.randomize)  # fmt: skip
        self._hold_inactive_objects()
        if self.spec.kinematic_root:
            self.sim.forward()
        S1 = self.state()
        object_s1 = self.object_state() if self.dynamic_object else None
        if self.pad_sensor is not None:
            self.pad_sensor.advanced()
        tactile1 = self.tactile_obs() if self.dynamic_object else None
        if self.objects and self.objects[0].is_mocap:
            self._write_object_pose(f1, torch.arange(self.N, device=self.device))
        r, terms = self.mdp.reward(S1, f1, act, a_prev, terms=True, object_state=object_s1)
        term = self.mdp.termination(S1, f1)
        task_object_fail = torch.zeros_like(term)
        if self.task_object_fail_m is not None:
            pos_error, _ = self.object_pose_error(f1)
            task_object_fail = (ep_step + 1 >= self.task_object_fail_grace_steps) & (pos_error > self.task_object_fail_m)
            term = term | task_object_fail
        clip_end = self.motion.clip_end[self.motion.clip_id[f]]
        timeout = (f1 >= clip_end) | (ep_step + 1 >= self.max_episode_steps)
        done = term | timeout
        out = {
            "s": flatten_state(S), "a": act.clone(), "a_prev": a_prev, "f": f, "s1": flatten_state(S1), "r": r,
            "term": term, "done": done, "ep_step": ep_step, "xi": xi, "terms": terms, "cut": done,
            "task_object_fail": task_object_fail,
        }  # fmt: skip
        if self.dynamic_object:
            out["object_s"] = object_s
            out["object_s1"] = object_s1
            out["tactile"] = tactile
            out["tactile1"] = tactile1
        if properties is not None:
            out["tactile_properties"] = properties
        if bias is not None:
            out["command_bias"] = bias.clone()
        if self.pad_sensor is not None and self.eval_mode:
            # Preserve the evaluation metric on all collisions, including unpadded proximal bodies.
            out["contact_any"] = self._binary_tactile_obs().bool().any(-1)
        if self.pipe.stateful:
            out["o"], out["obs_state"] = o, self.pipe.pack(o_state)
        if self.push_enabled:
            out["cut"] = done | self._push(done)
        if self.allow_nonfinite_reset:
            finite = torch.isfinite(out["r"]) & torch.isfinite(out["s"]).all(-1) & torch.isfinite(out["s1"]).all(-1)
            for key in ("object_s", "object_s1", "tactile", "tactile1", "tactile_properties"):
                if key in out:
                    finite &= torch.isfinite(out[key]).all(-1)
            bad = ~finite
            if bool(bad.any()):
                bad_ids = bad.nonzero(as_tuple=False).flatten()
                bad_frames = f[bad_ids].clamp(max=self.motion.num_frames - 1).tolist()
                bad_clip_indices = self.motion.clip_id[f[bad_ids].clamp(max=self.motion.num_frames - 1)].tolist()
                bad_details = "; ".join(
                    f"env={int(env_id)} frame={int(frame)} clip={self.motion.names[int(clip_index)]} "
                    f"object={self.motion.clip_object_ids[int(clip_index)]}"
                    for env_id, frame, clip_index in zip(bad_ids.tolist(), bad_frames, bad_clip_indices)
                )
                print(f"[nonfinite_reset] invalid transition before episode end: details=[{bad_details}]", flush=True)
                safe_s = torch.nan_to_num(out["s"][bad_ids], nan=0.0, posinf=0.0, neginf=0.0)
                out["s"][bad_ids] = safe_s
                out["s1"][bad_ids] = safe_s
                out["r"][bad_ids] = 0.0
                for key in ("a", "a_prev", "xi", "object_s", "object_s1", "tactile", "tactile1"):
                    if key in out:
                        out[key][bad_ids] = torch.nan_to_num(out[key][bad_ids], nan=0.0, posinf=0.0, neginf=0.0)
                out["term"][bad_ids] = True
                out["done"][bad_ids] = True
                out["cut"][bad_ids] = True
        # bookkeeping
        self.ep_disc_ret += (self.gamma ** ep_step.float()) * r
        self.ep_ret += r
        self.f = f1
        self.ep_step = ep_step + 1
        self.a_prev = act.clone()
        if self.action_mode == "dex_residual" and not self.wrist_residual:
            self.residual_prev = residual
        return out

    def step_tail(self, out: dict) -> dict:
        """Episode ends of a training step: bin statistics and resets of the ended episodes (host-side ids)."""
        done, term, f = out["done"], out["term"], out["f"]
        ids = done.nonzero(as_tuple=False).squeeze(-1)
        if len(ids) > 0:
            # bin return estimate; truncated episodes bootstrap with their mean reward
            T = self.ep_step[ids].float()
            boot = torch.where(term[ids], 0.0, (self.gamma**T) * (self.ep_ret[ids] / T) / (1 - self.gamma))
            G = self.ep_disc_ret[ids] + boot
            if not bool(torch.isfinite(G).all()):
                bad = ~torch.isfinite(G)
                bad_ids = ids[bad]
                bad_frames = f[bad_ids].clamp(max=self.motion.num_frames - 1).tolist()
                bad_clip_indices = self.motion.clip_id[f[bad_ids].clamp(max=self.motion.num_frames - 1)].tolist()
                bad_details = "; ".join(
                    f"env={int(env_id)} frame={int(frame)} clip={self.motion.names[int(clip_index)]} "
                    f"object={self.motion.clip_object_ids[int(clip_index)]}"
                    for env_id, frame, clip_index in zip(bad_ids.tolist(), bad_frames, bad_clip_indices)
                )
                message = (
                    "invalid episode return before reset statistics: "
                    f"bad={int(bad.sum())}/{len(G)} "
                    f"term_finite={bool(torch.isfinite(term[ids].float()).all())} "
                    f"ep_ret_finite={bool(torch.isfinite(self.ep_ret[ids]).all())} "
                    f"ep_disc_ret_finite={bool(torch.isfinite(self.ep_disc_ret[ids]).all())} "
                    f"reward_finite={bool(torch.isfinite(out['r'][ids]).all())} "
                    f"details=[{bad_details}]"
                )
                if not self.allow_nonfinite_reset:
                    raise FloatingPointError(message)
                print(f"[nonfinite_reset] {message}", flush=True)
                self.ep_ret[bad_ids] = 0.0
                self.ep_disc_ret[bad_ids] = 0.0
                term[bad_ids] = True
                out["r"][bad_ids] = 0.0
                out["s1"][bad_ids] = out["s"][bad_ids]
                for key in ("s", "s1", "a", "a_prev", "xi", "object_s", "object_s1", "tactile", "tactile1", "tactile_properties"):
                    if key in out:
                        values = out[key][bad_ids]
                        out[key][bad_ids] = torch.where(torch.isfinite(values), values, torch.zeros_like(values))
                G = self.ep_disc_ret[ids] + torch.where(term[ids], 0.0, (self.gamma**T) * (self.ep_ret[ids] / T) / (1 - self.gamma))
            b = self.start_bin[ids]
            if self.bin_fix:
                self.bin_G.copy_(_bin_ema(self.bin_G, b, G, 0.8))
            else:
                self.bin_G.index_put_((b,), 0.8 * self.bin_G[b] + 0.2 * G)
            if self.fail_reset > 0:
                # termination rate of the bin where each episode ended (decays toward 0 as bins are mastered)
                fb = self.motion.frame_bin[f[ids].clamp(max=self.motion.num_frames - 1)]
                self.bin_fail.mul_(0.999)  # bins no episode ends in any more fade out
                if self.bin_fix:
                    self.bin_fail.copy_(_bin_ema(self.bin_fail, fb, term[ids].float(), 0.9))
                else:
                    self.bin_fail.index_put_((fb,), 0.9 * self.bin_fail[fb] + 0.1 * term[ids].float())
            out["ep_len"] = T
            out["ep_ret_norm"] = self.ep_ret[ids] / (T * MAX_STEP_REWARD)
            self.reset(ids)
        return out
