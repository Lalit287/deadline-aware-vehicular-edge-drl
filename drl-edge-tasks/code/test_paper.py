"""Checks for the paper experiments (paper.py and the hooks added to this copy of edge.py)."""
import copy, unittest
import numpy as np
import paper
from edge import Learner
from paper import ABLATIONS, DQNLearner, FixedHeadLearner, PPOLearner, ppo_loss, variant_cfg
from test_edge import CFG, data, scripted, server, task

class Hooks(unittest.TestCase):
    def test_delayed_status_uses_last_report(self):
        # task 0 occupies the only server from 0.5 s to 2.5 s; task 1 arrives at 3 s, when the server is already free
        exact=scripted(data([server(0)],[task(0,[4.],10.),task(1,[4.],10.,device=1)]),'Earliest finish',[(0.,0),(3.,1)])
        self.assertAlmostEqual(exact.subs[1]['eta_finish'],5.5)
        d=data([server(0)],[task(0,[4.],10.),task(1,[4.],10.,device=1)]);d.cfg['status']=dict(report_period_s=10.)
        stale=scripted(d,'Earliest finish',[(0.,0),(3.,1)])
        # the last report (t=0) predates task 0, so the scheduler only knows it sent task 0 (eta 0.5 s, 2 s of work)
        # and assumes that work starts no earlier than now: 3 + 2, then task 1 runs 2 s -> 7 s
        self.assertAlmostEqual(stale.subs[1]['eta_finish'],7.);self.assertAlmostEqual(stale.subs[1]['end'],5.5)

    def test_ablation_zeroes_columns(self):
        d=data([server(0),server(1,cpu=4.)],[task(0,[4.],10.)]);d.cfg['ablation']=dict(zero_features=ABLATIONS['no-estimates'])
        s=scripted(d,'Earliest finish',[(0.,0)]);rec=s.records[0];s.now=0.
        X,_,_,_=s.candidates(d.tasks[0],rec,0,4.)
        self.assertTrue(np.all(X[:,ABLATIONS['no-estimates']]==0));self.assertTrue(np.all(X[:,0]==1))

    def test_variant_cfg_leaves_base_untouched(self):
        base=copy.deepcopy(CFG);variant_cfg(base,ablation='no-load',period=.1);self.assertEqual(base,CFG)

class Agents(unittest.TestCase):
    def run_agent(self,cls):
        d=data([server(i,cpu=1.+i) for i in range(4)],[task(0,[1.,1.,1.],5.),task(1,[2.],.3,device=1)]);cfg=copy.deepcopy(d.cfg);cfg['ddqn']['warmup_steps']=1
        L=cls(cfg,d.n,0);L.decay=10.;s=scripted(d,'DDQN',[(0.,0),(.1,1)],learner=L);L.end_episode();return L,s

    def test_dqn_variants_keep_per_task_credit(self):
        for cls in (Learner,DQNLearner,FixedHeadLearner):
            L,_=self.run_agent(cls);order=np.argsort(L.tk[:L.count])
            self.assertEqual(L.count,4,cls.__name__);np.testing.assert_array_equal(L.td[:L.count][order],[0,0,1,1])

    def test_fixed_head_shapes_and_greedy_choice(self):
        L,s=self.run_agent(FixedHeadLearner);self.assertEqual(L.online.p[0].shape[0],4*paper.DIMS);self.assertEqual(L.online.p[-1].shape[0],4)
        X,mask,_,_=s.candidates(s.d.tasks[0],s.records[0],0,1.);mask[:]=False;mask[2]=True;L.epsilon=0.
        self.assertEqual(L.act(X,mask),2)

    def test_ppo_returns_are_discounted_task_outcomes(self):
        L,_=self.run_agent(PPOLearner);G=sorted(e['G'] for e in L.buf)
        self.assertEqual(len(L.buf),4);self.assertEqual(L.pending,{})
        g=L.gamma;outcome=max(G)  # the 3-subtask task's last decision carries its reward undiscounted
        self.assertTrue(all(np.isclose(x,0) or any(np.isclose(x,outcome*g**i) for i in range(3)) for x in G))

    def test_ppo_gradient_matches_finite_differences(self):
        rng=np.random.default_rng(0);logits=rng.normal(size=(5,4));mask=np.ones((5,4),bool);mask[0,1]=mask[3,0]=False
        a=np.array([0,2,3,1,2]);old=np.log(np.full(5,.3));adv=rng.normal(size=5)
        _,g=ppo_loss(logits,mask,a,old,adv);num=np.zeros_like(logits);h=1e-6
        for i,j in zip(*np.nonzero(mask)):
            up=logits.copy();up[i,j]+=h;dn=logits.copy();dn[i,j]-=h
            num[i,j]=(ppo_loss(up,mask,a,old,adv)[0]-ppo_loss(dn,mask,a,old,adv)[0])/(2*h)
        np.testing.assert_allclose(g,num,atol=1e-6)

    def test_ppo_update_runs(self):
        old=paper.PPO['rollout'];paper.PPO['rollout']=2
        try:L,_=self.run_agent(PPOLearner);self.assertGreater(L.updates,0);self.assertEqual(L.buf,[])
        finally:paper.PPO['rollout']=old

if __name__=='__main__':unittest.main()
