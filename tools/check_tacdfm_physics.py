"""Verify the eleven physical pad signals in a native Warp grasp replay."""

import argparse
import json
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from blinkmimic.env import TrackingSim
from blinkmimic.tacdfm import MAX_PAD_FORCE_N
from blinkmimic.tactile import PAD_NAMES
from eval_hold_stability import checkpoint_for_nominal_commands


def check(frozen, output, saturation=False):

    source = frozen/"train"
    # Exercise the same scene and all 29 recorded grasps, including failed MT trajectories.
    with TemporaryDirectory() as temp:
        subset = source/"motions_eval"
        context = source/"context_manifest.csv"
        native = ["blinkmimic.evaluate", "--run_dir", temp, "--robot", "sharpa", "--motion_dir", str(subset),
                  "--human_command_dir", str(source/"commands_eval"), "--eval_init_human_command",
                  "--dynamic_object", "--object_ref_velocity", "--object_mjcf_dir", str(frozen/"objects"),
                  "--context_manifest", str(context), "--action_mode", "dex_residual", "--wrist_residual",
                  "--action_residual_ema", ".4", "--success_criterion", "mt", "--reward_profile", "wuji_v1"]
        init = TrackingSim.__init__

        def instrumented_init(self, *args, **kwargs):
            kwargs["physical_tactile"] = True
            kwargs["tactile_v2"] = saturation
            init(self, *args, **kwargs)

        with patch.object(TrackingSim, "__init__", instrumented_init), patch.object(sys, "argv", native):
            module = runpy.run_module("blinkmimic.evaluate", run_name="__main__")
    env = module["env"]
    print("Sharpa collision geom to pad (proximal excluded):")
    for name, pad in env.pad_sensor.mapping.items():
        print(f"{name}\t{pad if pad is not None else 'excluded'}\t{PAD_NAMES[pad] if pad is not None else 'proximal'}")
    checkpoint = torch.load(frozen/"train/ckpt_002500.pt", map_location="cpu", weights_only=True)
    checkpoint = checkpoint_for_nominal_commands(checkpoint, source/"commands_eval")
    original_step = TrackingSim.step
    signals, normals, actual, valid, object_z, wrist_z = [], [], [], [], [], []

    def observed(sim, action):
        valid.append(~sim.done_eval.clone())
        out = original_step(sim, action)
        signals.append(out["tactile1"])
        _, normal, force = sim.pad_sensor.sample(sim.active_object_index)
        normals.append(normal)
        actual.append(force)
        q = sim.sim.data.qpos
        addresses = torch.stack([obj.indexing.free_joint_q_adr[2] for obj in sim.objects])
        object_z.append(q.gather(1, addresses[sim.active_object_index, None]).squeeze(1) - sim.scene.env_origins[:, 2])
        wrist_z.append(sim.state()[0][:, 2])
        return out

    with patch.object(TrackingSim, "step", observed):
        strict = module["evaluate"](env, checkpoint)
    tactile, normal, force, alive, z_obj, z_wrist = (torch.stack(x).cpu().numpy()
                                                    for x in (signals, normals, actual, valid, object_z, wrist_z))
    mass = env.tactile_object_properties()[:, 0].exp().cpu().numpy()
    n, c = tactile.shape[:2]
    pads = tactile.reshape(n, c, 11, 7)
    present = pads[..., 0] != 0
    assert np.isfinite(tactile[alive]).all() and np.isfinite(normal[alive]).all() and np.isfinite(force[alive]).all()
    assert np.array_equal(present[alive], normal[alive] > 0)
    maximum = float(normal.sum(-1)[alive].max())
    radii = np.where(present & alive[..., None], np.linalg.norm(pads[..., 4:7], axis=-1), 0.)
    radius = float(radii.max())
    peak_t, peak_c, peak_pad = np.unravel_index(radii.argmax(), radii.shape)
    print(f"peak total normal {maximum:.5g} N; centroid {radius:.5g} cm on {env.motion.names[peak_c]}, "
          f"step {peak_t + 1}, pad {PAD_NAMES[peak_pad]}, local {pads[peak_t, peak_c, peak_pad, 4:7]}")
    no_contact = alive & ~present.any(-1)
    assert np.array_equal(tactile[no_contact], np.zeros_like(tactile[no_contact]))
    names = env.motion.names
    per_clip = []
    for i,name in enumerate(names):
        in_air = alive[:, i] & (z_obj[:, i] > z_obj[0, i] + .08) & present[:, i].any(-1)
        free_hand = no_contact[:, i] & (z_wrist[:, i] > z_obj[:, i] + .035)
        supported = normal[in_air, i].sum(-1)
        per_clip.append(dict(clip=name, strict_pass=strict["per_clip_metrics"][name]["mt_rate"],
                             free_hand_frames=int(free_hand.sum()), airborne_contact_frames=int(in_air.sum()),
                             peak_normal_N=float(normal[:, i].sum(-1)[alive[:, i]].max()),
                             max_centroid_radius_cm=float(radii[:, i].max()),
                             thumb_airborne_contact_frames=int((present[:, i, 0] & in_air).sum()),
                             other_finger_airborne_contact_frames=int((present[:, i, 1:5].any(-1) & in_air).sum()),
                             mass_kg=float(mass[i]), weight_N=float(mass[i]*9.81),
                             median_airborne_normal_N=float(np.median(supported)) if len(supported) else None,
                             median_force_over_weight=float(np.median(supported)/(mass[i]*9.81)) if len(supported) else None))
    # The locked test asks for one grasp replay with both a free approach and a physically
    # plausible loaded grasp. Also keep the maxima and per-clip details for all trajectories.
    reference_clips = [row["clip"] for row in per_clip
                       if row["strict_pass"] == 1.0 and row["free_hand_frames"]
                       and row["thumb_airborne_contact_frames"] and row["other_finger_airborne_contact_frames"]
                       and row["max_centroid_radius_cm"] < 5.0
                       and .1 <= row["median_force_over_weight"] <= 10.]
    passed = maximum < 1e5 and bool(reference_clips)
    max_pad_force = float(np.linalg.norm(force[alive].astype(np.float64), axis=-1).max())
    if saturation:
        passed = bool(no_contact.any() and MAX_PAD_FORCE_N-.01 <= max_pad_force <= MAX_PAD_FORCE_N)
    result = dict(passed=passed, compiled_mjwarp="3.11.0", observed_pads=PAD_NAMES, mapping=env.pad_sensor.mapping,
                  inactive_pad_max_error=0., peak_total_normal_N=maximum, max_centroid_radius_cm=radius,
                  reference_clips=reference_clips, clips=per_clip, saturation=saturation,
                  max_pad_force_N=max_pad_force, zero_contact_frames=int(no_contact.sum()))
    output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(json.dumps(result, indent=2, allow_nan=False))
    assert passed, ("failed force saturation or zero-contact replay" if saturation else
                    "no replay contains both empty-air frames and physically plausible lifted thumb/finger contact")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--saturation", action="store_true")
    args = parser.parse_args()
    check(args.frozen, args.output, args.saturation)
