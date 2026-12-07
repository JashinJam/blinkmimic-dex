"""Exercise global frame/SDF identity and Warp dynamics in every constructed shard."""

import argparse
import json
from pathlib import Path

import torch
import warp as wp

from blinkmimic.dr import XiLayout
from blinkmimic.env import TrackingSim, make_sim, resolve_context_mjcfs, resolve_object_mjcfs
from blinkmimic.kinematics import Kinematics
from blinkmimic.mdp import MDP
from blinkmimic.motion import MotionLib, _load_object_id
from blinkmimic.object_sdf import ObjectSDF
from blinkmimic.robot import get_robot
from blinkmimic.sharding import ShardedTrackingSim, training_shard_layout
from blinkmimic.training_context import scene_context_table


def physical_pair(shard, worlds):
    dev = shard.device
    paired_slot = int(shard.active_object_index[worlds[0]])
    assert bool((shard.active_object_index[worlds] == paired_slot).all())
    obj = shard.objects[paired_slot]
    driver = shard.object_command_dr
    body = int(shard._property_body_ids[paired_slot])
    qa, va = obj.indexing.free_joint_q_adr, obj.indexing.free_joint_v_adr
    model, data = shard.sim.model, shard.sim.data
    shapes = {name: list(getattr(model, name).shape) for name in driver.fields}
    assert all(shape[0] == shard.N for shape in shapes.values()), shapes
    same = torch.ones(2, device=dev)
    mass = torch.tensor([.5, 2.5], device=dev)
    before = model.body_mass.clone()
    driver.apply_physics(worlds, mass, same)
    others = torch.ones(shard.N, dtype=torch.bool, device=dev)
    others[worlds] = False
    assert torch.equal(before[others], model.body_mass[others])
    props = shard.tactile_object_properties()[worlds]
    torch.testing.assert_close(props[1] - props[0], torch.full_like(props[0], 5.).log(), rtol=0, atol=2e-6)

    pose = torch.zeros((2, 13), device=dev)
    pose[:, :3] = shard.scene.env_origins[worlds]
    pose[:, 0] += 4.
    pose[:, 2] += 2.
    pose[:, 3] = 1.
    obj.write_root_state_to_sim(pose, env_ids=worlds)
    shard.refresh()
    data.xfrc_applied[worlds, body, 0] = .5
    data.xfrc_applied[worlds, body, 5] = .005
    shard.sim.step()
    velocity = data.qvel[worlds[:, None], va].clone()
    data.xfrc_applied[worlds, body] = 0.
    ratio = velocity[0, 0] / velocity[1, 0]
    angular_ratio = velocity[0, 3:].norm() / velocity[1, 3:].norm()
    torch.testing.assert_close(ratio, torch.full_like(ratio, 5.), atol=.002, rtol=0)
    torch.testing.assert_close(angular_ratio, torch.full_like(angular_ratio, 5.), atol=.002, rtol=0)

    pose[:, 2] -= 1.8
    obj.write_root_state_to_sim(pose, env_ids=worlds)
    driver.apply_physics(worlds, same, same)
    # A common downward load keeps even light or rounded objects in ground
    # contact. The probe is outside the work area and exists only in this test.
    weight = 9.81 * model.body_mass[worlds, body]
    data.xfrc_applied[worlds, body, 2] = -2. * weight
    for _ in range(240):
        shard.sim.step()
    settled = data.qpos[worlds[:, None], qa].clone()
    origins = shard.scene.env_origins[worlds]
    settled[:, :3] -= origins
    settled[1] = settled[0]
    settled[:, :3] += origins
    data.qpos[worlds[:, None], qa] = settled
    data.qvel[worlds[:, None], va] = 0.
    mu = torch.tensor([.5, 1.5], device=dev)
    driver.apply_physics(worlds, same, mu)
    shard.refresh()
    data.qvel[worlds, va[0]] = .8
    data.xfrc_applied[worlds, body, 0] = 2.5 * weight
    active_geoms = driver.geoms[driver.geom_slots == paired_slot]
    solver = [set(), set()]
    for _ in range(32):
        shard.sim.step()
        contact = shard.sim.wp_data.contact
        n = int(wp.to_torch(shard.sim.wp_data.nacon)[0])
        geoms = wp.to_torch(contact.geom)[:n]
        relevant = torch.isin(geoms, active_geoms).any(-1)
        world = wp.to_torch(contact.worldid)[:n]
        friction = wp.to_torch(contact.friction)[:n, 0]
        for i, w in enumerate(worlds):
            solver[i].update(round(float(v), 5) for v in friction[relevant & (world == w)])
    slip = data.qpos[worlds, qa[0]] - settled[:, 0]
    speed = data.qvel[worlds, va[0]].clone()
    data.xfrc_applied[worlds, body] = 0.
    assert solver[0] and solver[1] and abs(float(slip[0] - slip[1])) > 1e-4, (solver, slip.tolist(), speed.tolist())
    assert any(abs(b / a - 3.) < 1e-4 for a in solver[0] for b in solver[1] if a > 0), solver
    return dict(shapes=shapes, mass_response_ratio=float(ratio), angular_response_ratio=float(angular_ratio),
                solver_friction=list(map(sorted, solver)), slip_m=slip.tolist(), final_speed_mps=speed.tolist())


def check(args):
    dev = "cuda:0"
    robot = get_robot("sharpa")
    kin = Kinematics(robot, dev)
    files = sorted(str(p) for p in args.motion_dir.glob(robot.motion_glob))
    if args.fixture_assets:
        asset_ids = sorted({_load_object_id(file) for file in files})
        pick = set(asset_ids[::max(1, len(asset_ids) // args.fixture_assets)][:args.fixture_assets])
        files = [file for file in files if _load_object_id(file) in pick]
    motion = MotionLib(files, kin, dev, robot.load_motion, causal_goal=True)
    motion.load_human_commands(args.command_dir)
    objects = resolve_object_mjcfs(str(args.object_dir), motion.clip_object_ids, True)
    contexts = resolve_context_mjcfs(str(args.context_manifest), motion.names)
    table, mapping = scene_context_table(motion.names, motion.clip_object_ids, dev)
    slots = torch.tensor(mapping["clip_object_slots"], device=dev)[motion.clip_id]
    sdf_paths = [objects[name] for name in mapping["objects"]]
    sdf = ObjectSDF(sdf_paths, args.cache_dir, dev)
    mdp = MDP(kin, motion, torch.tensor(robot.default_joint_pos_list(), device=dev),
              XiLayout(robot, dev, True).dim, robot.sensing, include_root_position_error=True,
              wrist_residual=True, proprio_only=True)
    layout = training_shard_layout(objects, args.assets_per_shard, 2*len(objects))
    common = dict(dynamic_object=True, action_mode="dex_residual", object_ref_velocity=True, reset_noise=False,
                  randomize=False, dual_dr=True, physical_tactile=True, tactile_v2=True)
    pool = ShardedTrackingSim(layout, robot, motion, mdp, dev, object_mjcfs=objects, context_mjcfs=contexts, **common)
    assert all(s.motion is motion and s.mdp is mdp for s in pool.shards)
    initial = pool.f
    assert set(slots[initial].tolist()) == set(range(len(objects)))
    action = torch.zeros((pool.N, mdp.action_dim), device=dev)
    observed = pool.observe()
    assert observed.shape[0] == pool.N and torch.isfinite(observed).all()
    transition = pool.step(action)
    assert torch.equal(initial, transition["f"]) and torch.isfinite(transition["r"]).all()
    assert set(slots[transition["f"]].tolist()) == set(range(len(objects)))
    results = []
    for shard in pool.shards:
        paired_asset = shard.object_ids[0]
        clip = motion.clip_object_ids.index(paired_asset)
        frames = motion.clip_start[clip].repeat(2)
        worlds = torch.nonzero(shard._world_asset == 0).flatten()[:2]
        assert len(worlds) == 2, "every verified shard needs two copies of its test object"
        shard.reset(worlds, frames)
        reference = TrackingSim(make_sim(robot, object_count=1), 2, robot, motion, mdp, dev,
                                object_mjcfs={paired_asset: objects[paired_asset]}, fixed_world_assets=True,
                                context_mjcfs={motion.names[clip]: contexts[motion.names[clip]]} if motion.names[clip] in contexts else {},
                                **common)
        reference.reset(torch.arange(2, device=dev), frames)
        assert torch.equal(shard.f[worlds], reference.f)
        assert all(torch.allclose(a[worlds], b, atol=2e-6, rtol=0) for a, b in zip(shard.state(), reference.state()))
        assert mapping["objects"][int(slots[frames[0]])] == paired_asset
        assert int(table[motion.clip_id[frames[0]], :sdf.num_objects].argmax()) == int(slots[frames[0]])
        point = torch.zeros(2, 1, 3, device=dev)
        actual = sdf.query(slots[shard.f[worlds]], point)
        expected = sdf.query(slots[reference.f], point)
        assert all(torch.equal(a, b) and torch.isfinite(a).all() for a, b in zip(actual, expected))
        del reference
        metrics = physical_pair(shard, worlds)
        results.append(dict(assets=list(shard.object_ids), worlds=shard.N, test_clip=motion.names[clip], **metrics))
    return dict(global_clips=len(files), global_assets=len(objects), global_worlds=pool.N, shards=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("motion_dir", "command_dir", "object_dir", "context_manifest", "cache_dir", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--assets_per_shard", type=int, default=28)
    parser.add_argument("--fixture_assets", type=int)
    args = parser.parse_args()
    report = check(args)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
