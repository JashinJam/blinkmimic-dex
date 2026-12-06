"""Compare mass, inertia and friction inside two worlds of one native Warp simulation."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco_warp as mjwarp
import torch
import warp as wp

from blinkmimic.dr import ObjectCommandPerturbation, RecomputeLevel, XiLayout
from blinkmimic.env import TrackingSim, make_sim, resolve_object_mjcfs
from blinkmimic.kinematics import Kinematics
from blinkmimic.mdp import MDP
from blinkmimic.motion import MotionLib
from blinkmimic.robot import get_robot

CLIP = "hrdexdb_24f__yellow_plastic_glass-1"


def check(source):
    dev = "cuda:0"
    robot = get_robot("sharpa")
    kin = Kinematics(robot, dev)
    with TemporaryDirectory() as folder:
        path = Path(folder)
        (path/f"{CLIP}.npz").symlink_to(source/"train/motions_eval"/f"{CLIP}.npz")
        motion = MotionLib.from_dir(str(path), robot, kin, dev, causal_goal=True)
    motion.load_human_commands(source/"train/commands_eval")
    object_mjcfs = resolve_object_mjcfs(str(source/"objects"), motion.clip_object_ids, True)
    mdp = MDP(kin, motion, torch.tensor(robot.default_joint_pos_list(), device=dev), XiLayout(robot, dev, True).dim,
              robot.sensing, include_root_position_error=True, wrist_residual=True, proprio_only=True)
    sim = TrackingSim(make_sim(robot, object_count=1), 2, robot, motion, mdp, dev, eval_mode=True, randomize=False,
                      dynamic_object=True, object_mjcfs=object_mjcfs,
                      action_mode="dex_residual", eval_init_human_command=True, physical_tactile=True, tactile_v2=True,
                      dual_dr=True, perturbation=ObjectCommandPerturbation(.5, .5))
    worlds = torch.arange(2, device=dev)
    obj = sim.objects[0]
    body = int(sim._property_body_ids[0])
    qadr, vadr = obj.indexing.free_joint_q_adr, obj.indexing.free_joint_v_adr
    same = torch.ones(2, device=dev)
    mass = torch.tensor([.5, 2.5], device=dev)
    dr = sim.object_command_dr
    dr.apply_physics(worlds, mass, same)
    p = sim.tactile_object_properties()
    torch.testing.assert_close(p[1]-p[0], torch.full_like(p[0], 5.0).log(), atol=2e-6, rtol=0.)
    m = sim.sim.model
    shape = {name: tuple(getattr(m, name).shape) for name in dr.fields}

    # Independent free bodies must give the same inverse weights as Warp's reference recomputation.
    # Compare to the fresh GPU recomputation, which can differ slightly from CPU model defaults.
    weights = {name: getattr(m, name).clone() for name in ("body_invweight0", "dof_invweight0", "body_subtreemass")}
    meaninertia = dr.meaninertia.clone()
    sim.sim.recompute_constants(RecomputeLevel.set_const)
    torch.testing.assert_close(dr.meaninertia, meaninertia, atol=1e-4, rtol=1e-3)
    weight_delta = {}
    for name, before in weights.items():
        actual = getattr(m, name).clone()
        weight_delta[name] = float(((actual-before).abs() / before.abs().clamp_min(1.)).max())
        torch.testing.assert_close(actual, before, atol=1e-4, rtol=1e-3)
    stat = torch.zeros(2, 13, device=dev)
    stat[:, 0] = 1.2
    stat[:, 2] = 2.
    stat[:, 3] = 1.
    obj.write_root_state_to_sim(stat, env_ids=worlds)
    sim.refresh()
    sim.sim.data.xfrc_applied[:, body, 0] = .5
    sim.sim.data.xfrc_applied[:, body, 5] = .005
    sim.sim.step()
    velocity = sim.sim.data.qvel[:, vadr].clone()
    sim.sim.data.xfrc_applied[:, body] = 0.
    torch.testing.assert_close(velocity[0, 0] / velocity[1, 0], mass[1]/mass[0], atol=.002, rtol=0.)
    torch.testing.assert_close(velocity[0, 3:].norm() / velocity[1, 3:].norm(), mass[1]/mass[0], atol=.002, rtol=0.)
    assert torch.equal(sim.tactile_obs(), torch.zeros_like(sim.tactile_obs()))

    sim.reset(worlds)
    dr.apply_physics(worlds, same, same)
    # Rest the same object on the ground, away from the hand, then compare slip under
    # identical lateral velocity. Settle from the same clearance before the pulse.
    stat[:, 2] = .20
    obj.write_root_state_to_sim(stat, env_ids=worlds)
    for _ in range(100):
        sim.sim.step()
    shared_pose = sim.sim.data.qpos[0, qadr].clone()
    sim.sim.data.qpos[:, qadr] = shared_pose
    sim.sim.data.qvel[:, vadr] = 0.
    dr.apply_physics(worlds, same, torch.tensor([.5, 1.5], device=dev))
    sim.refresh()
    sim.sim.data.qvel[:, vadr[0]] = .8
    start = sim.sim.data.qpos[:, qadr[0]].clone()
    mus = [set(), set()]
    data = sim.sim.wp_data
    for step in range(32):
        sim.sim.step()
        if step == 0:
            first_speed = sim.sim.data.qvel[:, vadr[0]].clone()
        n = int(wp.to_torch(data.nacon)[0])
        contact = data.contact
        geoms = wp.to_torch(contact.geom)[:n]
        is_object = torch.isin(geoms, dr.geoms).any(-1)
        wid = wp.to_torch(contact.worldid)[:n]
        mu = wp.to_torch(contact.friction)[:n, 0]
        for i in range(2):
            mus[i].update(round(float(x), 5) for x in mu[is_object & (wid == i)])
    slip = (sim.sim.data.qpos[:, qadr[0]] - start).cpu().tolist()
    assert any(abs(x-.5) < 1e-5 for x in mus[0]) and any(abs(x-1.5) < 1e-5 for x in mus[1]), mus
    print("paired friction impulse / slip", first_speed.tolist(), slip, mus, flush=True)
    assert float((first_speed[0]-first_speed[1]).abs()) > .001 or abs(slip[0]-slip[1]) > .005
    return dict(warp_version=mjwarp.__version__, shapes=shape, log_property_delta=(p[1]-p[0]).tolist(),
                linear_velocity_mps=velocity[:, 0].tolist(), angular_velocity_radps=velocity[:, 3:].norm(dim=-1).tolist(),
                friction_in_solver=[sorted(x) for x in mus], slip_m=slip, matches_native_inverse_weights=True,
                max_relative_derived_weight_delta=weight_delta, meaninertia=meaninertia.tolist(),
                velocity_after_first_friction_step_mps=first_speed.tolist())


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--frozen", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a=p.parse_args()
    result=check(a.frozen)
    a.output.write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))
