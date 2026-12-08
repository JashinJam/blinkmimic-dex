"""Check rollout geometry reuse with Sharpa FK, sampled SDFs, and both update paths."""

import ast
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch

from blinkmimic.buffer import assert_frame_indices
from blinkmimic.kinematics import Kinematics
from blinkmimic.mdp import flatten_state, unflatten_state
from blinkmimic.networks import Critic, Policy, TacReconstruction
from blinkmimic.object_sdf import HAND_OBJECT_DIM, ObjectSDF
from blinkmimic.objective import actor_objective
from blinkmimic.robot import get_robot
from blinkmimic.tacdfm import (
    PAD_DIM, contacted_history, modality_dropout_mask, reconstruction_proprio, reconstruction_target, tactile_loss,
)


SOURCE = Path(__file__).resolve().parents[1] / "src/blinkmimic/train.py"
FUNCTIONS = {"_hand_object", "_predict_tactile", "_tactile_context", "_model_step", "_wm_rollout", "_imag_step",
             "_gae_targets", "_critic_loss", "policy_update", "set_requires_grad", "wm_update", "_update_actor"}


class SmallWorldModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.step_head = torch.nn.Linear(HAND_OBJECT_DIM, 35)
        self.tactile = torch.nn.Linear(HAND_OBJECT_DIM, PAD_DIM)

    def step(self, S, a, a_prev, xi, O, *, hand_object, **kwargs):
        q, obj = (.01 * self.step_head(hand_object)).split((22, 13), dim=-1)
        return (*S[:4], S[4] + q + .1 * a[:, -22:], S[5]), O + obj

    def predict_tactile(self, S, O, geometry, **kwargs):
        return self.tactile(geometry)


class RolloutFixture:
    device = "cpu"

    def setUp(self):
        device = torch.device(self.device)
        device.__enter__()
        self.addCleanup(device.__exit__, None, None, None)
        torch.manual_seed(95)
        self.B, self.H = 3, 4
        self.folder = TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        obj = Path(self.folder.name) / "obj.xml"
        obj.write_text('<mujoco><worldbody><body><freejoint/><geom name="collision_test" type="box" size=".08 .1 .07"/></body></worldbody></mujoco>')
        robot = get_robot("sharpa")
        kin = Kinematics(robot, self.device)
        sdf = ObjectSDF([obj], self.folder.name, self.device)
        wm = SmallWorldModel()
        pi = Policy(78, 5, 28, hist=10, enc_hidden=(16,), dec_hidden=(16,),
                    context_dim=64, context_hidden=24, context_z_dim=64, physical_tactile=True, tactile_v2=True)
        rec = TacReconstruction(870, 64, kinematics_only=True)
        critic = Critic(26, hidden=(8,))
        target = deepcopy(critic).requires_grad_(False)
        state = (torch.zeros(self.B, 3),torch.eye(3).repeat(self.B,1,1),torch.zeros(self.B,3),torch.zeros(self.B,3),
                 torch.randn(self.B,22)*.02,torch.zeros(self.B,22))
        self.s = flatten_state(state)
        self.o = torch.randn(self.B,13) * .02
        hstate = self.s[:,None].expand(self.B,10,-1)
        self.starts = dict(s=self.s, object_s=self.o, xi=torch.zeros(self.B,2), f=torch.zeros(self.B,dtype=torch.long),
                           a_prev=torch.zeros(self.B,28))
        self.hist = dict(o=torch.randn(self.B,10,78),s=hstate,tactile=torch.randn(self.B,10,PAD_DIM),
                         tactile_valid=torch.ones(self.B,10,dtype=torch.bool))
        self.ns = dict(torch=torch, nn=torch.nn, F=torch.nn.functional, dev=self.device, kin=kin, sdf=sdf, robot=robot,
                       args=SimpleNamespace(wm_window=self.H, objects_per_shard=25, no_reuse_rollout_geometry=False,
                                            tacdfm=True,tacdfm_v2=True,tacdfm_scale=True,wrist_residual=True,
                                            pi_batch=self.B,horizon=self.H,blind_actor=True,tactile_gru=False,
                                            no_value_bootstrap=False,compile_more=False,boot_grad_scale=.2,gamma=.98,
                                            tactile_aux_weight=.5,critic_minibatches=2,critic_epochs=1,fused_adam=False,lam=.9),
                       mdp=SimpleNamespace(obs=lambda S,*a:torch.nn.functional.pad(S[4],(0,56)),add_noise=lambda o:o),
                       motion=SimpleNamespace(next_frame=lambda f:f+1,num_frames=30),WRIST_DIM=6,CONTROL_DT=.02,
                       assert_frame_indices=assert_frame_indices,OBJECT_STATE_DIM=13,hand_object_dim=HAND_OBJECT_DIM,
                       frame_object_ids=torch.zeros(30,dtype=torch.long),normalize_xi=lambda x:x,
                       _pd_target=lambda *a:None, _scene_context=lambda f:None,
                       wrist_step_target=lambda *a,**kw:(None,None), wm=wm, pi=pi, reconstruction=rec,
                       unflatten_state=unflatten_state, sample_valid_starts=lambda *a:(self.starts,self.hist),
                       pipe=SimpleNamespace(stateful=False), contacted_history=contacted_history,
                       modality_dropout_mask=modality_dropout_mask,reconstruction_proprio=reconstruction_proprio,
                       reconstruction_target=reconstruction_target,PI_OBJECT=False,_actor_goal=lambda S,f,bias:S[4][:,:5],
                       reward_term=lambda S,O,f,a,previous:(-S[4].square().mean(-1)-O.square().mean(-1),f*0.),
                       critic=critic,critic_target=target, Critic=Critic,GRAPH=False,
                       actor_objective=actor_objective,
                       critic_input_c=lambda S,O,f,x:torch.cat((O,O),-1),
                       opt_v=torch.optim.Adam(critic.parameters()))
        nodes = [node for node in ast.parse(SOURCE.read_text()).body
                 if isinstance(node, ast.FunctionDef) and node.name in FUNCTIONS]
        nodes += [node for node in ast.parse(SOURCE.read_text()).body
                  if isinstance(node, ast.ClassDef) and node.name == "Graphed"]
        from time import time
        self.ns.update(time=SimpleNamespace(time=time))
        exec(compile(ast.Module(body=nodes,type_ignores=[]),str(SOURCE),"exec"),self.ns)
        self.ns.update(model_step_c=self.ns["_model_step"],predict_tactile_c=self.ns["_predict_tactile"],
                       imag_step=self.ns["_imag_step"],hand_object_c=self.ns["_hand_object"],
                       _imag_action=lambda o,g,prev,ctx,obj:(pi(o,g,context=ctx),pi(o,g,context=ctx)))
        self.trainable = (wm,pi,rec,critic,target)
        self.snapshot = [deepcopy(m.state_dict()) for m in self.trainable]
        self.calls = 0
        self.hand = self.ns["_hand_object"]
        self.ns.update(_hand_object=self.count_geometry, hand_object_c=self.count_geometry)

    def count_geometry(self, *args):
        self.calls += 1
        return self.hand(*args)

    def run_with_geometry(self, fn, reuse):
        for model, saved in zip(self.trainable,self.snapshot):
            model.load_state_dict(saved)
            model.zero_grad(set_to_none=True)
        self.ns["opt_v"] = torch.optim.Adam(self.ns["critic"].parameters())
        parameters = [p for model in self.trainable[:4] for p in model.parameters()]
        self.ns["args"].no_reuse_rollout_geometry = not reuse
        self.calls = 0
        torch.manual_seed(18)
        outputs = fn()
        return outputs,[p.grad.clone() if p.grad is not None else None for p in parameters],self.calls

    def compare(self, fn):
        base, before, old_calls = self.run_with_geometry(fn,False)
        changed, after, new_calls = self.run_with_geometry(fn,True)
        for a,b in zip(base,changed):
            torch.testing.assert_close(a,b,atol=1e-5,rtol=0)
        count = 0
        max_gradient_diff = 0.
        for a,b in zip(before,after):
            self.assertEqual(a is None,b is None)
            if a is not None:
                torch.testing.assert_close(a,b,atol=1e-5,rtol=0)
                count += int(bool(a.abs().any()))
                max_gradient_diff = max(max_gradient_diff, float((a-b).abs().max()))
        self.assertGreater(count, 0)
        self.assertEqual((old_calls,new_calls),(2*self.H,self.H+1))
        max_forward_diff = max(float((a-b).detach().abs().max()) for a,b in zip(base,changed))
        print(f"{self._testMethodName}: output {max_forward_diff:.3g}, gradient {max_gradient_diff:.3g}, "
              f"geometry calls {old_calls} -> {new_calls}")

class SpeedParity(RolloutFixture, unittest.TestCase):
    def test_wm_rollout_matches_forward_and_backward(self):
        # A reset can change the frame index while retaining the world's collision asset.
        frames = torch.tensor([[0,1,2,3],[0,1,13,14],[8,5,6,7]])
        action = torch.zeros(self.B,self.H,28)
        xi = torch.zeros(self.B,self.H,2)

        def run():
            s,o,t = self.ns["_wm_rollout"](self.s[:,None],action,action,xi,frames,self.o[:,None])
            (s[4].square().mean()+o.square().mean()+t.square().mean()).backward()
            return (*s,o,t)

        self.compare(run)

    def test_policy_update_matches_forward_and_backward(self):
        def actor_step(loss):
            loss.backward()
            return loss.detach()

        self.ns["_update_actor"] = actor_step
        self.compare(self.ns["policy_update"])


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA graph capture")
class GraphParity(RolloutFixture, unittest.TestCase):
    device = "cuda:0"

    def compare_graph(self, name, optimizers, prepare=None):
        updater = self.ns[name]
        graph = self.ns["Graphed"](updater, lambda: True, prepare=prepare)
        for _ in range(3):
            graph()
        torch.cuda.synchronize()
        start_models = [deepcopy(model.state_dict()) for model in self.trainable]
        start_opt = [deepcopy(opt.state_dict()) for opt in optimizers]

        def record(outputs):
            gradients = [None if p.grad is None else p.grad.clone()
                         for model in self.trainable for p in model.parameters()]
            parameters = [p.detach().clone() for model in self.trainable for p in model.parameters()]
            return (*outputs, *gradients, *parameters)

        torch.manual_seed(153)
        graphed = record(graph())
        self.assertIsNotNone(graph.graph)
        for opt, state in zip(optimizers, start_opt):
            opt.load_state_dict(state)
        for model, state in zip(self.trainable, start_models):
            model.load_state_dict(state)
            model.zero_grad(set_to_none=True)
        torch.manual_seed(153)
        eager = record(updater() if prepare is None else updater(prepare()))
        max_error = 0.
        for a,b in zip(graphed,eager):
            self.assertEqual(a is None, b is None)
            if a is not None:
                torch.testing.assert_close(a, b, atol=1e-4, rtol=0, equal_nan=True)
                max_error = max(max_error, float((a-b).detach().abs().nan_to_num().max()))
        print(f"{name}: graph/eager maximum absolute error {max_error:.3g}")

    def test_native_update_functions_capture_and_match_eager(self):
        from blinkmimic.networks import RunningNorm
        previous = RunningNorm.no_sync
        RunningNorm.no_sync = True
        self.addCleanup(setattr, RunningNorm, "no_sync", previous)
        wm, pi, rec, critic, _ = self.trainable
        optimizer = lambda params:torch.optim.Adam(params,fused=True,capturable=True,
                                                     lr=torch.tensor(.001,device=self.device))
        opt_wm, opt_pi, opt_v = optimizer(wm.parameters()), optimizer([*pi.parameters(),*rec.parameters()]), optimizer(critic.parameters())
        args = self.ns["args"]
        args.no_sync = True
        args.pi_clip_value = 0
        self.ns.update(GRAPH=True, mirror=None, opt_wm=opt_wm,opt_pi=opt_pi,opt_v=opt_v,
                       policy_params=[*pi.parameters(),*rec.parameters()],
                       NONFINITE=torch.zeros((),dtype=torch.long), tactile_loss=tactile_loss)
        frames = torch.arange(self.H).expand(self.B,-1)
        action = torch.zeros(self.B,self.H,28)
        sample = dict(s=self.s[:,None],a=action,a_prev=action,xi=torch.zeros(self.B,self.H,2),
                      f=frames,object_s=self.o[:,None],s1=self.s[:,None],object_s1=self.o[:,None],
                      tactile1=torch.zeros(self.B,self.H,PAD_DIM), mask=torch.ones(self.B,self.H))
        sample["tactile1"][...,0]=1
        self.ns.update(wm_rollout=self.ns["_wm_rollout"],sample_wm_windows=lambda:sample,
                       wm_err=lambda S,O,*a:(S[4].square().mean()+O.square().mean(),
                                              O[:,-1,0].abs(),O[:,-1,1].abs()))
        self.compare_graph("wm_update", (opt_wm,), prepare=lambda:sample)
        wm.zero_grad(set_to_none=True)
        self.compare_graph("policy_update", (opt_pi,opt_v))
        self.assertEqual(int(self.ns["NONFINITE"]),0)


if __name__ == "__main__":
    unittest.main()
