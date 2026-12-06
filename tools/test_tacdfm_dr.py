"""Release tests for finite-window tactile encoding and isolated DR paths."""
import argparse
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from blinkmimic.actions import wrist_step_target
from blinkmimic.buffer import ReplayBuffer
from blinkmimic.dr import ObjectCommandPerturbation, XiLayout
from blinkmimic.env import TrackingSim, make_sim, resolve_object_mjcfs
from blinkmimic.kinematics import Kinematics
from blinkmimic.mdp import MDP
from blinkmimic.motion import CONTROL_DT, MotionLib
from blinkmimic.networks import Policy, TacReconstruction, WorldModel
from blinkmimic.robot import get_robot
from blinkmimic.tacdfm import PAD_DIM, TOUCH_WINDOW, PadContext, contacted_history, reconstruction_target, tactile_loss
from blinkmimic.training_context import finger_pd_target, imagined_action
from test_phase2_o1 import trainer_functions


class Phase35Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        robot = get_robot("sharpa")
        kin = Kinematics(robot, "cpu")
        path = opts.run/"train/motions_eval/hrdexdb_24f__yellow_plastic_glass-1.npz"
        motion = MotionLib([str(path)], kin, "cpu", robot.load_motion, causal_goal=True)
        motion.load_human_commands(opts.run/"train/commands_eval")
        cls.robot, cls.motion, cls.kin = robot, motion, kin
        cls.layout = XiLayout(robot, "cpu", object_dr=True)

    def mdp(self):
        return MDP(self.kin, self.motion, torch.zeros(22), self.layout.dim, self.robot.sensing,
                   wrist_residual=True, include_root_position_error=True, proprio_only=True)

    def test_actor_isolation_and_biased_goals_with_clean_teacher(self):
        m = self.motion
        mdp = self.mdp()
        f = m.clip_start + 5
        state, raw = m.ref_state(f), torch.zeros(1,28)
        xi = self.layout.center[None].clone()
        private = xi.clone()
        private[..., -2:] += .7
        o = mdp.obs(state, raw, xi, f).unsqueeze(1)
        torch.testing.assert_close(o, mdp.obs(state, raw, private, f).unsqueeze(1), atol=0, rtol=0)
        bias = ObjectCommandPerturbation(command_seed=17).clip_bias(m.names,22,"cpu")
        goal = m.goal(f,5,bias=bias,wrist_position=state[0])
        clean = m.goal(f,5,bias=torch.zeros_like(bias),wrist_position=state[0])
        self.assertGreater(float((goal-clean).abs().max()), .001)
        self.assertTrue(torch.equal(m.goal(f,5,teacher=True), m.goal(f,5,teacher=True,bias=bias,wrist_position=state[0])))
        teacher = (m.root_p,m.root_R,m.q)
        original = m.human_commands
        fields = {}
        for name in ("p","R","q","v_local","w_local","qd"):
            t = getattr(original,name).clone()
            t[f.item()+1:] += .75
            fields[name] = t
        try:
            for touch_enabled in (False,True):
                pi = Policy(78,m.goal_dim(5),28,hist=1,enc_hidden=(16,),dec_hidden=(16,),
                            context_dim=5 if touch_enabled else 0, context_z_dim=5, context_hidden=8,
                            physical_tactile=touch_enabled,tactile_v2=touch_enabled)
                self.assertEqual(pi.object_state_dim,0)
                self.assertFalse(any("rec" in k for k in pi.state_dict()))
                context = pi.tactile_encoder(torch.zeros(1,10,PAD_DIM)) if touch_enabled else None
                a = pi(o,goal,context=context)
                m.human_commands = replace(original,**fields)
                m.root_p,m.root_R,m.q = (x+.25 for x in teacher)
                actual_ob = mdp.obs(state,raw,private,f).unsqueeze(1)
                actual_goal = m.goal(f,5,bias=bias,wrist_position=state[0])
                corrupted_object = torch.randn(1,1,13)*100
                self.assertTrue(torch.equal(a,pi(actual_ob,actual_goal,context=context,object_hist=corrupted_object)))
        finally:
            m.human_commands, (m.root_p,m.root_R,m.q) = original,teacher
        print("Teacher / future command / object / private DR perturbation: Actor max abs diff 0.0")

    def test_real_and_imagined_action_targets_with_episode_bias(self):
        mdp = self.mdp()
        m = self.motion
        assets = resolve_object_mjcfs(str(opts.run/"objects"),m.clip_object_ids,True)
        sim = TrackingSim(make_sim(self.robot,1),1,self.robot,m,mdp,"cpu",eval_mode=True, randomize=False,
                          dynamic_object=True,object_mjcfs=assets,action_mode="dex_residual",residual_ema=.4,
                          eval_init_human_command=True,dual_dr=True,perturbation=ObjectCommandPerturbation(command_seed=2))
        sim.refresh()
        raw = torch.linspace(-.6,.6,28).unsqueeze(0)
        args = SimpleNamespace(wrist_residual=True,action_mode="dex_residual", action_residual_scale=.5,
                               action_residual_clip=.6,action_residual_ema=.4,
                               wrist_translation_limit=mdp.wrist_translation_limit, wrist_rotation_limit=mdp.wrist_rotation_limit,
                               pi_object_error=False, contact_reward=0.)
        wm = WorldModel(22,self.layout.dim,use_prev_action=True,hidden=(16,),object_state_dim=13,action_dim=28,
                        kinematic_wrist=True,dex_pd_target=True)
        f,S,O,prev,xi = sim.f.clone(),sim.state(),sim.object_state(),sim.a_prev.clone(),sim.xi.clone()
        bias = sim.command_bias.clone()
        ns = trainer_functions(dict(torch=torch, motion=m, mdp=mdp, K=5, robot=self.robot,args=args,
                                    OBJECT_STATE_DIM=13, CONTROL_DT=CONTROL_DT, imagined_action=imagined_action,
                                    finger_pd_target=finger_pd_target,wrist_step_target=wrist_step_target,
                                    _scene_context=lambda f:None,_hand_object=lambda S,O,f:None,normalize_xi=self.layout.normalize,
                                    pi=lambda *args,**kw:raw,wm=wm))
        g = sim.command_goal(5)
        self.assertTrue(torch.equal(g, ns["_actor_goal"](S,f,bias)))
        o = sim.observe().unsqueeze(1)
        with patch.object(wm,"step",wraps=wm.step) as step:
            img = ns["_imag_step"](S,O,o,prev,f,xi,self.layout.normalize(xi),g,bias=bias)
            sent=step.call_args.kwargs
        with patch("blinkmimic.env.wrist_step_target",wraps=wrist_step_target) as wrist, patch.object(
                sim.robot,"set_joint_position_target",wraps=sim.robot.set_joint_position_target) as finger:
            real = sim.step_core(raw)
            native_wrist,_ = wrist_step_target(*wrist.call_args.args,**wrist.call_args.kwargs)
        self.assertTrue(torch.equal(img[2],real["a"]))
        self.assertTrue(torch.equal(bias,real["command_bias"]))
        self.assertTrue(torch.equal(sent["pd_target"],finger.call_args.args[0]))
        self.assertTrue(all(torch.equal(x,y) for x,y in zip(sent["reference_root"],native_wrist)))
        self.assertFalse(torch.equal(m.command_joints(f,bias=bias),m.command_joints(f)))
        post, object_state = sim.state(), sim.object_state()
        clean = ns["_reward_term"](post, object_state, sim.f, real["a"], prev)
        command = m.human_commands
        try:
            m.human_commands = replace(command, p=command.p+.4, q=command.q-.3)
            changed = ns["_reward_term"](post, object_state, sim.f, real["a"], prev)
            self.assertTrue(all(torch.equal(x,y) for x,y in zip(clean,changed)))
        finally:
            m.human_commands = command
        print("Real / imagined action, target and encoded goal max abs diff 0.0")

    def test_window_age_and_embedding_gradient(self):
        torch.manual_seed(4)
        enc = PadContext(16,8,finite_window=True)
        window = torch.randn(2,TOUCH_WINDOW,PAD_DIM)
        sequence = torch.cat((window,torch.randn(2,116,PAD_DIM),window),dim=1)
        cache=None
        with torch.no_grad():
            observations={}
            for step, frame in enumerate(sequence.unbind(1),1):
                cache,z=enc.step(frame,cache)
                if step in (10,136):
                    observations[step]=z
        torch.testing.assert_close(observations[10],observations[136],rtol=0,atol=1e-6)
        reference=deepcopy(enc)
        actual=window.clone().requires_grad_()
        full=window.clone().requires_grad_()
        cache=None
        for frame in actual.unbind(1):
            cache,z=enc.step(frame,cache)
        z_full=reference(full)
        torch.testing.assert_close(z,z_full,rtol=0,atol=1e-5)
        z.square().sum().backward()
        z_full.square().sum().backward()
        torch.testing.assert_close(actual.grad,full.grad,rtol=0,atol=1e-5)
        for cached, uncached in zip(enc.parameters(),reference.parameters()):
            torch.testing.assert_close(cached.grad,uncached.grad,rtol=0,atol=1e-5)

        rb=ReplayBuffer(16,1,"cpu",22,self.layout.dim,tactile_dim=PAD_DIM,tactile_properties=True, command_dr=True)
        row={k:v[0].clone() for k,v in rb.data.items()}
        row["tactile"].fill_(1.)
        rb.add(row)
        _,hist=rb.starts_at(torch.tensor([0]),torch.tensor([0]),TOUCH_WINDOW)
        self.assertEqual(hist["tactile_valid"].sum().item(),1)
        self.assertTrue(torch.equal(hist["tactile"][0,:-1],torch.zeros_like(hist["tactile"][0,:-1])))
        start,z=enc.warm_start(hist["tactile"],hist["tactile_valid"])
        _,z_one=enc.step(hist["tactile"][:,-1])
        torch.testing.assert_close(z,z_one,rtol=0,atol=1e-6)

    def test_force_head_features_real_reconstruction_and_detach(self):
        torch.manual_seed(5)
        B,J=3,22
        wm=WorldModel(J,2,hidden=(16,),object_state_dim=13,hand_object_dim=90,action_dim=28,
                      physical_tactile=True,tactile_v2=True).requires_grad_(False)
        pi=Policy(6,5,28,hist=10,enc_hidden=(16,),dec_hidden=(16,),context_dim=6,context_hidden=12,
                  context_z_dim=6,physical_tactile=True,tactile_v2=True)
        rec=TacReconstruction(60,6)
        S=(torch.randn(B,3),torch.eye(3).expand(B,-1,-1),torch.randn(B,3),torch.randn(B,3),torch.randn(B,J),torch.randn(B,J))
        O,geometry,scene,xi=torch.randn(B,13)*.1,torch.randn(B,90),torch.randn(B,7),torch.randn(B,2)
        pd=S[4]+torch.randn(B,J)
        inp=wm.tactile_inputs(S,O,geometry,pd_target=pd,scene_ctx=scene,xi_n=xi)
        torch.testing.assert_close(inp,torch.cat((S[4],.1*S[5],pd-S[4],S[2],S[3],O,geometry,scene,xi),-1),rtol=0,atol=0)
        self.assertEqual([layer.out_features for layer in wm.tactile_head if isinstance(layer,torch.nn.Linear)][:2],[512,256])
        touch=torch.randn(B,10,PAD_DIM)
        valid=torch.ones(B,10,dtype=torch.bool)
        cache,z=pi.tactile_encoder.warm_start(touch,valid)
        obs,goal=torch.randn(B,10,6),torch.randn(B,5)
        props=torch.rand(B,4).log()
        target=reconstruction_target(S,O,props)
        torch.testing.assert_close(target[...,15:],props)
        loss=rec.loss(z,obs.flatten(-2),target,contacted_history(touch,valid))
        wm.net[-1].weight.data.normal_(std=.02)
        heads=[]
        for _ in range(24):
            a=pi(obs,goal,context=z)*.02
            S,O=wm.step(S,a,a.detach(),xi,O,hand_object=geometry)
            head=wm.predict_tactile(S,O,geometry,pd_target=pd,scene_ctx=scene,xi_n=xi)
            head.retain_grad()
            heads.append(head)
            cache,z=pi.tactile_encoder.imagined_step(head,cache)
        (pi(obs,goal,context=z).mean()+O.square().mean()+loss).backward()
        for layer in (pi.tactile_encoder.pad_mlp,pi.tactile_encoder.gru,pi.tactile_encoder.to_z,pi.enc,pi.dec,rec):
            gradients=[p.grad for p in layer.parameters() if p.grad is not None]
            self.assertTrue(gradients and all(g.isfinite().all() for g in gradients) and any(g.abs().sum()>0 for g in gradients))
        self.assertTrue(all(p.grad is None for p in wm.parameters()))
        self.assertTrue(all(x.grad is None for x in heads))
        label=torch.zeros(1,1,PAD_DIM)
        label[...,0]=1.
        label[...,1:4]=torch.asinh(torch.tensor([.5,1.,2.]))
        _,stats,errors=tactile_loss(torch.zeros_like(label),label,torch.ones(1,1),force_distribution=True)
        self.assertAlmostEqual(float(stats[3]),7/3,places=5)
        self.assertAlmostEqual(float(torch.nanquantile(errors,.5)),2.,places=5)


if __name__=="__main__":
    p=argparse.ArgumentParser(add_help=False)
    p.add_argument("--run",type=Path,required=True)
    opts,argv=p.parse_known_args()
    unittest.main(argv=[sys.argv[0],*argv])
