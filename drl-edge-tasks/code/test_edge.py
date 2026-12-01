"""Checks for the edge-server selection study (edge.py). Synthetic cases fix every number by hand;
the dataset checks use the copied CSV in data/."""
import copy, unittest
import numpy as np
import edge
from edge import ARRIVE, Data, EdgeSim, Learner, load_config, split

CFG=load_config()

def server(i,cpu=2.,ul=8.,xy=(0.,0.),memory=1e6):
    return dict(key=(xy,i),xy=xy,cpu=cpu,memory=memory,ul=ul)

def task(i,sizes,deadline,device=0,xy=(0.,0.),dataset_server=0):
    return dict(id=i,device=device,xy=xy,deadline=deadline,size=sum(sizes),sizes=list(sizes),mobility='static',dataset_server=dataset_server)

def data(servers,tasks,devices=None,unit=1.):
    cfg=copy.deepcopy(CFG);cfg['units'].update(deadline_unit_s=unit,megabits_per_size_unit=1.,million_instructions_per_size_unit=1.)
    return Data(servers,devices or {0:dict(ul=10.),1:dict(ul=10.)},tasks,cfg)

def scripted(d,policy,arrivals,**kw):
    """Simulation with hand-placed arrivals [(time, task index)]."""
    s=EdgeSim(d,d.cfg,[0],1.,1e-9,0,policy,**kw);s.heap=[]
    for t,i in arrivals:s.push(t,ARRIVE,i)
    return s.run()

class Synthetic(unittest.TestCase):
    def test_single_subtask_timing(self):
        # rate min(10, 8) = 8 Mbps: upload 4 Mb = 0.5 s; processing 4 / 2 MIPS = 2 s
        d=data([server(0)],[task(0,[4.],3.)]);s=scripted(d,'Earliest finish',[(0.,0)]);x=s.subs[0];r=s.records[0]
        self.assertAlmostEqual(x['up_end'],.5);self.assertAlmostEqual(x['start'],.5);self.assertAlmostEqual(x['end'],2.5)
        self.assertEqual(r['outcome'],'on time');self.assertAlmostEqual(s.summary()['mean_response_s'],2.5)

    def test_completion_exactly_at_deadline_is_on_time(self):
        d=data([server(0)],[task(0,[4.],2.5)]);self.assertEqual(scripted(d,'Earliest finish',[(0.,0)]).records[0]['outcome'],'on time')

    def test_missed_deadline_frees_the_server(self):
        # task 0's 40 Mb upload (5 s) is cut at its 1 s deadline; another device's task is unaffected
        d=data([server(0)],[task(0,[40.],1.),task(1,[4.],5.,device=1)]);s=scripted(d,'Earliest finish',[(0.,0),(0.,1)])
        a,b=s.records;self.assertEqual(a['outcome'],'missed');self.assertEqual(b['outcome'],'on time');self.assertAlmostEqual(a['end'],1.)
        # task 0's first subtask is running when its 0.9 s deadline passes; it is aborted and task 1 starts at 0.9 s
        d=data([server(0)],[task(0,[4.,4.],.9),task(1,[4.],10.,device=1)]);s=scripted(d,'Earliest finish',[(0.,0),(0.,1)])
        self.assertEqual(s.records[0]['outcome'],'missed');self.assertAlmostEqual(s.subs[2]['start'],.9)  # running subtask aborted at 0.9 s
        self.assertAlmostEqual(s.busy[0],.4+2.);self.assertAlmostEqual(s.wasted,.4)

    def test_device_uploads_one_subtask_at_a_time(self):
        d=data([server(0),server(1)],[task(0,[4.,4.],10.)]);s=scripted(d,'Earliest finish',[(0.,0)])
        a,b=s.subs;self.assertAlmostEqual(a['up_end'],.5);self.assertAlmostEqual(b['up_start'],.5);self.assertAlmostEqual(b['up_end'],1.)
        self.assertNotEqual(a['server'],b['server'])  # second server is idle, so it finishes earlier
        self.assertAlmostEqual(s.records[0]['end'],3.)

    def test_server_runs_fifo(self):
        d=data([server(0)],[task(0,[4.],10.),task(1,[4.],10.,device=1)]);s=scripted(d,'Earliest finish',[(0.,0),(0.,1)])
        self.assertAlmostEqual(s.subs[1]['start'],2.5);self.assertAlmostEqual(s.subs[1]['end'],4.5)

    def test_memory_mask_excludes_full_server(self):
        d=data([server(0,memory=1.),server(1)],[task(0,[4.],10.)])
        for p in edge.BASELINES:self.assertEqual(scripted(d,p,[(0.,0)]).subs[0]['server'],1,p)

    def test_task_rejected_when_no_server_has_memory(self):
        d=data([server(0,memory=7.)],[task(0,[4.],10.),task(1,[2.,2.],10.,device=1)]);s=scripted(d,'Earliest finish',[(0.,0),(0.,1)])  # 4 + 2 fits, the second 2 does not
        self.assertEqual([r['outcome'] for r in s.records],['on time','missed']);self.assertEqual(s.rejected,1)
        self.assertEqual(s.subs[1]['state'],'aborted');self.assertAlmostEqual(s.used[0],0.)  # the admitted sibling is released too

    def test_baseline_rules(self):
        S=[server(0,cpu=1.,xy=(0.,0.)),server(1,cpu=3.,xy=(0.,0.)),server(2,cpu=9.,xy=(500.,0.)),server(3,cpu=2.,ul=1.,xy=(900.,0.))]
        d=data(S,[task(0,[1.],10.,dataset_server=3)])
        pick=lambda p:scripted(d,p,[(0.,0)]).subs[0]['server']
        self.assertEqual(pick('Nearest server'),1);self.assertEqual(pick('Fastest CPU'),2);self.assertEqual(pick('Dataset assignment'),3)
        self.assertEqual(pick('Earliest finish'),2);self.assertEqual(pick('Least loaded'),2)
        self.assertEqual(pick('Deadline best-fit'),0)  # slowest server that still meets the deadline with the quickest upload

    def test_idle_best_is_achievable(self):
        d=data([server(0),server(1,cpu=8.)],[task(0,[4.,4.],10.)])
        self.assertAlmostEqual(d.tasks[0]['idle_best_s'],scripted(d,'Earliest finish',[(0.,0)]).records[0]['end'])

    def test_learner_credit_is_per_task(self):
        d=data([server(i,cpu=1.+i) for i in range(4)],[task(0,[1.,1.,1.],5.),task(1,[2.],.3,device=1)]);cfg=copy.deepcopy(d.cfg);cfg['ddqn']['warmup_steps']=10**9
        L=Learner(cfg,d.n,0);L.decay=10.;scripted(d,'DDQN',[(0.,0),(.1,1)],learner=L);L.end_episode()
        n=L.count;tk,tn,tr,td=L.tk[:n],L.tn[:n],L.tr[:n],L.td[:n];order=np.argsort(tk)
        self.assertEqual(n,4);np.testing.assert_array_equal(td[order],[0,0,1,1])
        np.testing.assert_array_equal(tn[order][:2],[1,2])  # each subtask's next state is its sibling's decision
        self.assertTrue(set(tr[order][:2])=={0.} and set(tr[order][2:])<={0.,1.})

class RealDataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.d=Data.from_csv(CFG);cls.parts=split(cls.d,CFG)

    def test_dataset_shape(self):
        d=self.d;self.assertEqual((len(d.tasks),d.n,len(d.dev_ul),len(d.locations)),(500,20,100,4))
        self.assertEqual(sum(len(t['sizes']) for t in d.tasks),1230)

    def test_digest_is_checked(self):
        cfg=copy.deepcopy(CFG);cfg['dataset']['sha256']='0'*64
        with self.assertRaises(ValueError):Data.from_csv(cfg)

    def test_split_is_disjoint_and_complete(self):
        p=self.parts;a,b,c=(set(p[k]) for k in ('train','validation','test'))
        self.assertFalse(a&b or a&c or b&c);self.assertEqual(len(a|b|c),500);self.assertEqual(split(self.d,CFG),p)

    def test_seconds_reading_makes_every_task_feasible(self):
        self.assertTrue(all(t['feasible'] for t in Data.from_csv(load_config(deadline_unit_s=1.)).tasks))

    def test_estimates_are_lower_bounds_without_drops(self):
        # with no drops only later, faster uploads that overtake in a FIFO queue can delay a subtask
        d=Data.from_csv(load_config(deadline_unit_s=1.));s=EdgeSim(d,d.cfg,self.parts['test'],10.,30.,4,'Earliest finish').run()
        self.assertEqual(s.summary()['success_pct'],100.)
        end=np.array([x['end'] for x in s.subs]);est=np.array([x['eta_finish'] for x in s.subs])
        self.assertTrue(np.all(end>=est-1e-9));self.assertGreater(np.mean(np.abs(end-est)<1e-9),.5)

    def test_everything_is_released_under_overload(self):
        s=EdgeSim(self.d,CFG,self.parts['test'],100.,20.,5,'Random').run();m=s.summary()
        self.assertTrue(all(r['outcome'] in ('on time','missed') for r in s.records))
        self.assertTrue(all(x['state'] in ('done','aborted') for x in s.subs))
        self.assertFalse(any(s.queue) or any(s.inbound) or any(s.running[j] is not None for j in range(s.d.n)))
        self.assertTrue(all(not q for q in s.dev_queue.values()));np.testing.assert_allclose(s.used,0,atol=1e-9)
        self.assertGreater(m['tasks'],1500);self.assertLessEqual(m['mean_server_utilisation'],1.)

    def test_policies_share_arrivals_and_runs_repeat(self):
        a=EdgeSim(self.d,CFG,self.parts['test'],50.,10.,6,'Random').run();b=EdgeSim(self.d,CFG,self.parts['test'],50.,10.,6,'Earliest finish').run()
        self.assertEqual([(r['task'],r['arrival']) for r in a.records],[(r['task'],r['arrival']) for r in b.records])
        self.assertEqual(a.summary(),EdgeSim(self.d,CFG,self.parts['test'],50.,10.,6,'Random').run().summary())

    def test_test_pool_never_used_for_training_or_validation(self):
        s=EdgeSim(self.d,CFG,self.parts['validation'],50.,10.,7,'Random').run()
        self.assertTrue({r['task'] for r in s.records}<=set(self.parts['validation']))

if __name__=='__main__':unittest.main()
