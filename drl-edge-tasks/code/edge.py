#!/usr/bin/env python3
"""DRL edge-server selection for the EdgeSim task-offloading dataset.

Mobile devices generate tasks (1-4 subtasks each); a Double DQN decides which of the 20 edge servers runs
each subtask. Objective (sir): tasks finish before their deadline. Discrete-event simulation: each device
uploads its subtasks one at a time, each server runs one subtask at a time in arrival order, and a task that
misses its deadline is removed from the system. Every parameter comes from config/edge-config.json; values
the dataset does not define are labelled ASSUMPTION in its provenance section."""
from __future__ import annotations
import argparse, ast, csv, hashlib, heapq, io, json, math, os, sys, time
from collections import deque
from multiprocessing import Pool
from pathlib import Path
import numpy as np

STUDY=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(STUDY.parent/'drl-vcmn'/'code'))
from vcmn import Net  # noqa: E402  drl.Network with configurable sizes; also puts drl-offloading/code on sys.path
from drl import bootstrap_mean, dump_csv  # noqa: E402

CONFIG=STUDY/'config'/'edge-config.json'
BASELINES=['Dataset assignment','Random','Nearest server','Least loaded','Fastest CPU','Earliest finish','Deadline best-fit','Earliest finish + triage']
DONE,UPLOADED,ARRIVE,DEADLINE,REPORT=0,1,2,3,4  # event order at equal times: a completion at the deadline instant counts as on time
DIMS=19  # candidate feature length, see EdgeSim.candidates

# ---------- dataset ----------
class Data:
    """Servers, devices and tasks as arrays. Build from the CSV with Data.from_csv, or directly in tests."""
    def __init__(self,servers,devices,tasks,cfg):
        u=cfg['units'];self.cfg=cfg
        self.keys=[s['key'] for s in servers];self.n=len(servers)
        self.cpu=np.array([s['cpu'] for s in servers])*1.  # MIPS
        self.mem=np.array([s['memory'] for s in servers])*1.
        self.ul=np.array([s['ul'] for s in servers])*1.
        self.xy=np.array([s['xy'] for s in servers])*1.
        locs=sorted({tuple(s['xy']) for s in servers});self.loc=np.array([locs.index(tuple(s['xy'])) for s in servers]);self.locations=locs
        self.dev_ul={d:v['ul'] for d,v in devices.items()}
        self.tasks=tasks;self.mb=u['megabits_per_size_unit'];self.mi=u['million_instructions_per_size_unit'];self.c=cfg['network']['propagation_speed_m_per_s']
        for t in tasks:
            t['deadline_s']=t['deadline']*u['deadline_unit_s']
            t['rate']=np.minimum(self.dev_ul[t['device']],self.ul)  # Mbps, per server
            t['prop']=np.hypot(*(self.xy-np.array(t['xy'])).T)/self.c
            t['idle_best_s']=self.idle_best(t);t['feasible']=t['idle_best_s']<=t['deadline_s']
        self.mean_subtasks=float(np.mean([len(t['sizes']) for t in tasks]))

    def upload_s(self,t,size):return size*self.mb/t['rate']+t['prop']
    def proc_s(self,size):return size*self.mi/self.cpu

    def idle_best(self,t):
        """Completion time of the task alone on an idle system, placing subtasks greedily by earliest finish
        (an achievable schedule, so tasks it calls feasible are feasible)."""
        dev=0.;free=np.zeros(self.n);end=0.
        for size in t['sizes']:
            up=dev+self.upload_s(t,size);fin=np.maximum(up,free)+self.proc_s(size);j=int(np.argmin(fin))
            dev=up[j];free[j]=fin[j];end=max(end,fin[j])
        return end

    @classmethod
    def from_csv(cls,cfg,root=STUDY):
        raw=(root/cfg['dataset']['file']).read_bytes();digest=hashlib.sha256(raw).hexdigest()
        if digest!=cfg['dataset']['sha256']:raise ValueError(f'dataset digest {digest} does not match the config')
        servers={};devices={};tasks=[]
        for r in csv.DictReader(io.StringIO(raw.decode())):
            xy=tuple(json.loads(r['edge_server_position']));key=(xy,int(r['edge_server_id']))
            prof=dict(key=key,xy=xy,cpu=float(r['edge_server_cpu_mips']),memory=float(r['edge_server_memory']),ul=float(r['es_uplink_bandwidth']))
            if servers.setdefault(key,prof)!=prof:raise ValueError(f'server {key} appears with two profiles')
            dev=int(r['edge_node_id']);dp=dict(ul=float(r['en_uplink_bandwidth']))
            if devices.setdefault(dev,dp)!=dp:raise ValueError(f'device {dev} appears with two uplink bandwidths')
            subs=ast.literal_eval(r['subtasks'])
            tasks.append(dict(id=int(r['task_id']),device=dev,xy=(float(r['edge_node_Latitude_position']),float(r['edge_node_Longitude_position'])),
                              deadline=float(r['deadlines']),size=float(r['task_size']),sizes=[float(s['subtask_size']) for s in subs],
                              mobility=r['mobility_status'],dataset_key=key))
        servers=[servers[k] for k in sorted(servers)];index={s['key']:i for i,s in enumerate(servers)}
        for t in tasks:t['dataset_server']=index[t.pop('dataset_key')]
        data=cls(servers,devices,tasks,cfg);data.digest=digest
        return data

def split(data,cfg):
    """Disjoint train/validation/test pools of task indices (fixed seed)."""
    f=cfg['dataset']['split_fractions'];order=np.random.default_rng(cfg['dataset']['split_seed']).permutation(len(data.tasks))
    a=int(round(f[0]*len(order)));b=a+int(round(f[1]*len(order)))
    return dict(train=sorted(order[:a].tolist()),validation=sorted(order[a:b].tolist()),test=sorted(order[b:].tolist()))

# ---------- simulation ----------
class EdgeSim:
    def __init__(self,data,cfg,pool,rate,duration,seed,policy,net=None,learner=None,order=None,log=False):
        self.d=data;self.cfg=cfg;self.policy=policy;self.net=net;self.learner=learner;self.log=log;n=data.n
        if order is None:  # Poisson arrivals, tasks drawn from the pool; both streams independent of the policy
            g=np.random.default_rng([seed,11]);times=[];t=0.
            while True:
                t+=g.exponential(1/rate)
                if t>=duration:break
                times.append(t)
            order=np.random.default_rng([seed,12]).choice(pool,size=len(times)).tolist()
        else:times=np.cumsum(np.random.default_rng([seed,11]).exponential(1/rate,len(order))).tolist()
        self.rng=np.random.default_rng([seed,13]);self.heap=[];self.seq=0;self.now=0.
        for t,i in zip(times,order):self.push(t,ARRIVE,i)
        self.running=[None]*n;self.run_end=np.zeros(n);self.queue=[deque() for _ in range(n)];self.qwork=np.zeros(n)
        self.inbound=[dict() for _ in range(n)];self.used=np.zeros(n);self.busy=np.zeros(n);self.count=np.zeros(n,int)
        self.dev_queue={};self.dev_current={};self.dev_end={};self.dev_backlog={}
        self.subs=[];self.records=[];self.decisions=[];self.wasted=0.;self.rejected=0
        # optional delayed status: servers report every `period` seconds; between reports the scheduler sees the last
        # report plus the subtasks it has itself assigned since (0 = exact state, the default)
        self.period=cfg.get('status',{}).get('report_period_s',0.);self.zero=cfg.get('ablation',{}).get('zero_features',[])
        if self.period>0:self.report();self.push(self.period,REPORT,None)

    def push(self,t,kind,x):heapq.heappush(self.heap,(t,kind,self.seq,x));self.seq+=1

    def run(self):
        while self.heap:
            self.now,kind,_,x=heapq.heappop(self.heap)
            if kind==ARRIVE:self.arrive(x)
            elif kind==UPLOADED:self.uploaded(x)
            elif kind==DONE:self.done(x)
            elif kind==DEADLINE:self.deadline(x)
            else:
                self.report()
                if self.heap:self.push(self.now+self.period,REPORT,None)
        return self

    # --- task arrival and decisions ---
    def arrive(self,i):
        t=self.d.tasks[i];rec=dict(task=i,arrival=self.now,deadline=self.now+t['deadline_s'],subs=[],left=len(t['sizes']),outcome=None,busy=0.,k=None)
        self.records.append(rec);self.push(rec['deadline'],DEADLINE,rec);previous=None
        for k,size in enumerate(t['sizes']):
            X,mask,fin,up=self.candidates(t,rec,k,size)
            if not mask.any():self.rejected+=1;self.deadline(rec);return  # no server can hold it: rejected at admission, counted as missed
            j=self.choose(t,X,mask,fin,up,rec)
            if self.learner is not None:
                q=self.learner.record(X,mask,j,previous)
                if k<len(t['sizes'])-1:self.learner.reward(q,0.,False)  # its next state is the sibling's decision
                previous=q;rec['k']=q
            self.assign(t,rec,size,j,fin[j])

    def device_free(self,dev):
        return (self.dev_end[dev] if self.dev_current.get(dev) is not None else self.now)+self.dev_backlog.get(dev,0.)

    def report(self):
        self.snap=[(self.running[j] is not None,self.run_end[j],self.qwork[j],sorted(self.inbound[j].values()),
                    len(self.queue[j])+len(self.inbound[j])+(self.running[j] is not None)) for j in range(self.d.n)]
        self.since=[[] for _ in range(self.d.n)]

    def view(self,j):
        """What the scheduler knows about server j: (busy, run end, queued work, inbound (eta, proc), queue length)."""
        if self.period<=0:
            return (self.running[j] is not None,self.run_end[j],self.qwork[j],sorted(self.inbound[j].values()),
                    len(self.queue[j])+len(self.inbound[j])+(self.running[j] is not None))
        busy,end,work,inb,q=self.snap[j];return busy,end,work,sorted(inb+self.since[j]),q+len(self.since[j])

    def candidates(self,t,rec,k,size):
        """Per-server features for this subtask. Finish estimates replay the work already committed to each FIFO
        server. They can be beaten only by later decisions: a subtask assigned afterwards that uploads faster
        reaches the server first (estimate too early), and a queued task dropped at its deadline frees time
        (estimate too late)."""
        d=self.d;now=self.now;up_end=self.device_free(t['device'])+d.upload_s(t,size);proc=d.proc_s(size);fin=np.empty(d.n);qlen=np.empty(d.n);backlog=np.empty(d.n)
        for j in range(d.n):
            busy,end,work,inb,qlen[j]=self.view(j);backlog[j]=(max(end-now,0) if busy else 0)+work
            s=(max(now,end) if busy else now)+work
            for eta,p in inb:
                if eta>up_end[j]:break
                s=max(s,eta)+p
            fin[j]=max(s,up_end[j])+proc[j]
        self._qlen=qlen
        mask=self.used+size<=d.mem
        if not mask.any():return None,mask,None,None
        rem=max(rec['deadline']-now,1e-6);sib=max((self.subs[s]['eta_finish'] for s in rec['subs']),default=now)
        ok=fin<=rec['deadline'];r=lambda v:np.clip(v/rem,0,3)
        X=np.column_stack([np.ones(d.n),np.full(d.n,size/5),r(proc),r(up_end-now),r(fin-proc-up_end),r(fin-now),ok,
            np.clip((rec['deadline']-fin)/rem,-3,1),np.log(d.cpu)/math.log(64),np.minimum(qlen/10,3),np.full(d.n,min(rem/.5,3)),
            np.full(d.n,(len(t['sizes'])-k-1)/3),np.full(d.n,float(r(sib-now))),np.full(d.n,float(sib<=rec['deadline'])),self.used/d.mem,
            np.full(d.n,min(backlog.mean(),3)),np.full(d.n,ok[mask].mean()),fin==fin[mask].min(),r(fin-fin[mask].min())]).astype(np.float32)
        if self.zero:X[:,self.zero]=0.  # feature ablation
        return X,mask,fin,up_end

    def choose(self,t,X,mask,fin,up,rec):
        p=self.policy;d=self.d;ids=np.flatnonzero(mask)
        if p=='DDQN':
            if self.learner is not None:return self.learner.act(X,mask)
            q=self.net.forward(X.reshape(1,-1))[0] if getattr(self.net,'flat',False) else self.net.forward(X)[:,0]  # flat: one output per server
            return int(np.argmax(np.where(mask,q,-np.inf)))
        if p=='Dataset assignment':j=t['dataset_server'];return j if mask[j] else int(ids[np.argmin(fin[ids])])
        if p=='Random':return int(self.rng.choice(ids))
        if p=='Nearest server':return int(ids[np.lexsort((-d.cpu[ids],t['prop'][ids]))[0]])  # 5 servers share each site: fastest of the nearest site
        if p=='Least loaded':
            q=self._qlen[ids];return int(ids[np.lexsort((-d.cpu[ids],q))[0]])
        if p=='Fastest CPU':return int(ids[np.argmax(d.cpu[ids])])
        if p=='Earliest finish':return int(ids[np.argmin(fin[ids])])
        if p=='Deadline best-fit':  # latest finish that still meets the deadline keeps fast servers free; else earliest finish.
            # Only servers with the quickest upload qualify, so the choice never delays this device's later uploads.
            ok=ids[(fin[ids]<=rec['deadline'])&(up[ids]<=up[ids].min()+1e-12)];return int(ok[np.argmax(fin[ok])]) if len(ok) else int(ids[np.argmin(fin[ids])])
        if p=='Earliest finish + triage':  # added after diagnosing the DDQN: a subtask whose task can no longer meet its
            # deadline is parked on the slowest server (fewest queued, then nearest) so fast servers stay free
            if (fin[ids]<=rec['deadline']).any() and max((self.subs[s]['eta_finish'] for s in rec['subs']),default=0.)<=rec['deadline']:return int(ids[np.argmin(fin[ids])])
            q=self._qlen[ids];return int(ids[np.lexsort((fin[ids],q,d.cpu[ids]))[0]])
        raise ValueError(f'unknown policy {p}')

    def assign(self,t,rec,size,j,est):
        d=self.d;dev=t['device'];up=float(d.upload_s(t,size)[j]);proc=float(d.proc_s(size)[j])
        eta=self.device_free(dev)+up;sid=len(self.subs)
        self.subs.append(dict(rec=rec,size=size,server=j,up=up,proc=proc,eta=eta,eta_finish=est,state='device',ready=self.now))
        rec['subs'].append(sid);self.inbound[j][sid]=(eta,proc);self.used[j]+=size;self.count[j]+=1
        if self.period>0:self.since[j].append((eta,proc))
        self.dev_queue.setdefault(dev,deque()).append(sid);self.dev_backlog[dev]=self.dev_backlog.get(dev,0.)+up
        if self.dev_current.get(dev) is None:self.next_upload(dev)
        if self.log:self.decisions.append(dict(time_s=self.now,task=t['id'],subtask=len(rec['subs'])-1,device=dev,server=j,
                                               site=int(d.loc[j]),estimated_finish_s=est-self.now,deadline_s=t['deadline_s'],_rec=rec))

    # --- device uplink ---
    def next_upload(self,dev):
        self.dev_current[dev]=None
        if self.dev_queue[dev]:
            sid=self.dev_queue[dev].popleft();s=self.subs[sid];self.dev_backlog[dev]-=s['up']
            s['state']='uploading';s['up_start']=self.now;self.dev_current[dev]=sid;self.dev_end[dev]=self.now+s['up'];self.push(self.now+s['up'],UPLOADED,sid)

    def uploaded(self,sid):
        s=self.subs[sid]
        if s['state']!='uploading':return  # aborted at its deadline
        dev=self.d.tasks[s['rec']['task']]['device'];self.next_upload(dev)
        j=s['server'];del self.inbound[j][sid];s['state']='queued';s['up_end']=self.now
        self.queue[j].append(sid);self.qwork[j]+=s['proc']
        if self.running[j] is None:self.start(j)

    # --- servers ---
    def start(self,j):
        if not self.queue[j]:self.running[j]=None;return
        sid=self.queue[j].popleft();s=self.subs[sid];self.qwork[j]-=s['proc']
        s['state']='running';s['start']=self.now;self.running[j]=sid;self.run_end[j]=self.now+s['proc'];self.push(self.run_end[j],DONE,sid)

    def done(self,sid):
        s=self.subs[sid]
        if s['state']!='running':return
        j=s['server'];s['state']='done';s['end']=self.now;self.busy[j]+=s['proc'];self.used[j]-=s['size'];rec=s['rec'];rec['busy']+=s['proc']
        rec['left']-=1
        if rec['left']==0:self.resolve(rec,True)
        self.start(j)

    def deadline(self,rec):
        if rec['outcome'] is not None:return
        for sid in rec['subs']:
            s=self.subs[sid];j=s['server'];state=s['state']
            if state=='done':continue
            s['state']='aborted';self.used[j]-=s['size']
            if state in ('device','uploading'):
                del self.inbound[j][sid];dev=self.d.tasks[rec['task']]['device']
                if state=='device':self.dev_queue[dev].remove(sid);self.dev_backlog[dev]-=s['up']
                else:self.next_upload(dev)
            elif state=='queued':self.queue[j].remove(sid);self.qwork[j]-=s['proc']
            else:
                spent=self.now-s['start'];self.busy[j]+=spent;rec['busy']+=spent;self.start(j)
        self.resolve(rec,False)

    def resolve(self,rec,ok):
        rec['outcome']='on time' if ok else 'missed';rec['end']=self.now
        if not ok:self.wasted+=rec['busy']
        if self.learner is not None and rec['k'] is not None:self.learner.reward(rec['k'],1. if ok else 0.,True)

    # --- results ---
    def summary(self):
        R=self.records;T=self.d.tasks;ok=np.array([r['outcome']=='on time' for r in R]);feas=np.array([T[r['task']]['feasible'] for r in R])
        if any(r['outcome'] is None for r in R):raise RuntimeError('unresolved task')
        good=[self.subs[s] for r in R if r['outcome']=='on time' for s in r['subs']]
        comp=lambda f:float(np.mean([f(s) for s in good])) if good else float('nan')
        resp=np.array([r['end']-r['arrival'] for r in R if r['outcome']=='on time'])
        span=max(self.now,1e-9)
        return dict(tasks=len(R),subtasks=sum(len(r['subs']) for r in R),success_pct=100*float(ok.mean()) if len(R) else float('nan'),
            rejected_pct=100*self.rejected/max(len(R),1),feasible_task_pct=100*float(feas.mean()),success_of_feasible_pct=100*float(ok[feas].mean()) if feas.any() else float('nan'),
            mean_response_s=float(resp.mean()) if len(resp) else float('nan'),p95_response_s=float(np.percentile(resp,95)) if len(resp) else float('nan'),
            mean_upload_s=comp(lambda s:s['up_end']-s['ready']),mean_queue_wait_s=comp(lambda s:s['start']-s['up_end']),mean_processing_s=comp(lambda s:s['end']-s['start']),
            mean_server_utilisation=float(self.busy.sum()/(self.d.n*span)),wasted_work_pct=100*float(self.wasted/max(self.busy.sum(),1e-12)),
            dataset_assignment_match_pct=100*float(np.mean([self.subs[s]['server']==T[r['task']]['dataset_server'] for r in R for s in r['subs']])))

    def decision_rows(self):
        return [dict({k:v for k,v in x.items() if k!='_rec'},outcome=x['_rec']['outcome']) for x in self.decisions]

# ---------- Double DQN ----------
class Learner:
    """Double DQN over candidate features: one drl.Network with a single output scores every server. Credit is per
    task: each subtask decision's next state is its sibling's decision, and the last one is terminal with reward
    1 if the task met its deadline, else 0 (the same per-task credit used in the city study)."""
    def __init__(self,cfg,actions,seed):
        d=cfg['ddqn'];self.rng=np.random.default_rng(seed)
        self.online=Net(self.rng,DIMS,1,d['hidden_units']);self.target=Net(self.rng,DIMS,1,d['hidden_units']);self.target.copy_from(self.online)
        self.lr,self.gamma,self.batch=d['learning_rate'],d['gamma'],d['batch_size']
        self.warmup,self.every,self.copy=d['warmup_steps'],d['train_every'],d['target_copy_every_updates']
        self.cap=d['replay_capacity'];self.R=self.cap+4096
        self.X=np.zeros((self.R,actions,DIMS),np.float16);self.M=np.zeros((self.R,actions),bool)
        self.tk=np.zeros(self.cap,np.int64);self.tn=np.zeros(self.cap,np.int64);self.tc=np.zeros(self.cap,np.int64)
        self.tr=np.zeros(self.cap,np.float32);self.td=np.zeros(self.cap,np.float32)
        self.k=0;self.count=0;self.pending={};self.updates=0;self.losses=[];self.epsilon=1.;self.decay=1.;self.final=d['epsilon_final']

    def act(self,X,mask):
        if self.rng.random()<self.epsilon:return int(self.rng.choice(np.flatnonzero(mask)))
        return int(np.argmax(np.where(mask,self.online.forward(X)[:,0],-np.inf)))

    def record(self,X,mask,chosen,previous=None):
        k=self.k;self.X[k%self.R]=X;self.M[k%self.R]=mask;self.k+=1
        self.pending[k]=[chosen,None,None,False]  # chosen, reward, next decision, terminal
        if previous is not None:self.pending[previous][2]=k;self._flush(previous)
        self.epsilon=max(self.final,1-self.k/self.decay)
        if self.count>=self.warmup and self.k%self.every==0:self.update()
        return k

    def reward(self,k,r,terminal):
        p=self.pending[k];p[1]=r;p[3]=terminal;self._flush(k)

    def end_episode(self):
        if self.pending:raise RuntimeError(f'{len(self.pending)} decisions never received a reward')

    def _flush(self,k):
        p=self.pending.get(k)
        if p is None or p[1] is None or (p[2] is None and not p[3]):return
        chosen,r,nxt,done=self.pending.pop(k)
        j=self.count%self.cap;self.tk[j],self.tn[j],self.tc[j],self.tr[j],self.td[j]=k,(k if done else nxt),chosen,r,float(done);self.count+=1

    def update(self):
        n=min(self.count,self.cap);idx=self.rng.integers(n,size=self.batch)
        idx=idx[self.k-self.tk[idx]<self.R-1]
        if not len(idx):return
        k=self.tk[idx];c=self.tc[idx];r=self.tr[idx];done=self.td[idx];B=len(idx);nk=self.tn[idx]
        x=self.X[k%self.R,c].astype(np.float32);nx=self.X[nk%self.R].astype(np.float32);nm=self.M[nk%self.R]
        qn=self.online.forward(nx.reshape(-1,DIMS))[:,0].reshape(B,-1)
        best=np.argmax(np.where(nm,qn,-np.inf),axis=1)  # online network selects, target network evaluates
        y=r+self.gamma*(1-done)*self.target.forward(nx[np.arange(B),best])[:,0]
        self.losses.append(self.online.update(x,np.zeros(B,int),y,lr=self.lr));self.updates+=1
        if self.updates%self.copy==0:self.target.copy_from(self.online)

# ---------- experiment ----------
def load_config(path=CONFIG,deadline_unit_s=None,megabits_per_size_unit=None):
    cfg=json.loads(Path(path).read_text())
    if deadline_unit_s is not None:cfg['units']['deadline_unit_s']=deadline_unit_s
    if megabits_per_size_unit is not None:cfg['units']['megabits_per_size_unit']=megabits_per_size_unit
    return cfg

def validation_score(net,data,cfg,parts):
    d=cfg['ddqn'];w=cfg['workload'];scores=[]
    for i,rate in enumerate(w['arrival_rate_sweep_per_s']):
        for e in range(d['validation_episodes_per_rate']):
            scores.append(EdgeSim(data,cfg,parts['validation'],rate,w['episode_s'],50_000+100*i+e,'DDQN',net=net).run().summary()['success_pct'])
    return float(np.mean(scores))

def train(seed,data,cfg,parts,out,log=lambda m:print(m,flush=True),make_learner=None,name='ddqn'):
    d=cfg['ddqn'];rng=np.random.default_rng([seed,7]);L=(make_learner or Learner)(cfg,data.n,seed);E=d['training_episodes'];T=d['training_episode_s']
    plan=[(float(rng.choice(cfg['workload']['arrival_rate_sweep_per_s'])),int(rng.integers(1,2**31))) for _ in range(E)]
    L.decay=sum(r*T for r,_ in plan)*data.mean_subtasks*d['epsilon_decay_fraction']
    checkpoints=set(np.linspace(0,E,d['checkpoints']).round().astype(int).tolist());best=-np.inf;rows=[];vals=[];start=time.time()
    for e in range(E+1):
        if e in checkpoints:
            score=validation_score(L.online,data,cfg,parts);vals.append(dict(agent=name,seed=seed,episode=e,validation_success_pct=score,updates=L.updates))
            if score>best:
                best=score;L.online.save(out/f'models/edge-{name}-seed-{seed}.npz',dict(agent=name,flat=bool(getattr(L.online,'flat',False)),seed=seed,checkpoint_episode=e,validation_success_pct=score,
                    optimizer_updates=L.updates,learning_rate=L.lr,gamma=L.gamma,servers=data.n,dims=DIMS,deadline_unit_s=cfg['units']['deadline_unit_s'],megabits_per_size_unit=cfg['units']['megabits_per_size_unit']))
            log(f'{name} seed {seed} episode {e}/{E}: validation on-time {score:.1f}% (best {best:.1f}%) after {time.time()-start:.0f}s')
        if e==E:break
        rate,s=plan[e];n0=len(L.losses)
        sim=EdgeSim(data,cfg,parts['train'],rate,T,s,'DDQN',learner=L).run();L.end_episode();m=sim.summary()
        rows.append(dict(agent=name,seed=seed,episode=e+1,arrival_rate_per_s=rate,success_pct=m['success_pct'],epsilon=L.epsilon,
                         mean_td_loss=float(np.mean(L.losses[n0:])) if len(L.losses)>n0 else float('nan'),updates=L.updates))
    return rows,vals

_DATA=None
def _init(cfg):
    global _DATA;os.environ.setdefault('OPENBLAS_NUM_THREADS','1');_DATA=(Data.from_csv(cfg),cfg)

def _train_job(args):
    seed,out=args;data,cfg=_DATA;return train(seed,data,cfg,split(data,cfg),Path(out))

def _eval_job(args):
    """One policy at one arrival rate over the test episodes. DDQN rows name their model seed."""
    policy,model,rate_index,pool_name,episodes,log_first=args;data,cfg=_DATA;parts=split(data,cfg);w=cfg['workload']
    rate=w['arrival_rate_sweep_per_s'][rate_index];net=Net.load(model) if model else None;rows=[];usage=np.zeros(data.n,int);dec=[]
    for e in range(episodes):
        if pool_name=='replay':sim=EdgeSim(data,cfg,None,rate,None,90_000+e,'DDQN' if net else policy,net=net,order=list(range(len(data.tasks))))
        else:sim=EdgeSim(data,cfg,parts[pool_name],rate,w['episode_s'],100_000+1000*rate_index+e,'DDQN' if net else policy,net=net,log=log_first and e==0)
        sim.run();rows.append(dict(arrival_rate_per_s=rate,episode=e,**sim.summary()));usage+=sim.count
        if sim.log:dec=sim.decision_rows()
    return policy,model,rate,rows,usage,dec

def summarize(episodes,reps,seed=0):
    """Mean and bootstrap 95% CI per policy, rate and metric. DDQN episodes are first averaged over model seeds,
    so the interval reflects test-episode variation for the pooled policy."""
    rng=np.random.default_rng(seed);out=[];groups={}
    for r in episodes:groups.setdefault((r['policy'],r['arrival_rate_per_s']),{}).setdefault(r['episode'],[]).append(r)
    for (p,rate),eps in sorted(groups.items(),key=lambda x:(x[0][1],x[0][0])):
        for m in [k for k in next(iter(eps.values()))[0] if k not in ('policy','model_seed','arrival_rate_per_s','episode')]:
            v=[float(np.nanmean([x[m] for x in rs])) for rs in eps.values()]
            if np.all(np.isnan(v)):continue
            mean,lo,hi=bootstrap_mean(np.array(v)[~np.isnan(v)],rng,reps);out.append(dict(policy=p,arrival_rate_per_s=rate,metric=m,mean=mean,ci_low=lo,ci_high=hi,episodes=len(v)))
    return out

def paired(episodes,a,b,rate,metric,reps,seed=1):
    """Bootstrap CI of the per-episode difference a - b on common random numbers."""
    def per(p):
        g={}
        for r in episodes:
            if r['policy']==p and r['arrival_rate_per_s']==rate:g.setdefault(r['episode'],[]).append(r[metric])
        return {e:float(np.mean(v)) for e,v in g.items()}
    A,B=per(a),per(b);diff=np.array([A[e]-B[e] for e in sorted(A)]);mean,lo,hi=bootstrap_mean(diff,np.random.default_rng(seed),reps)
    return dict(policy=a,versus=b,arrival_rate_per_s=rate,metric=metric,mean_difference=mean,ci_low=lo,ci_high=hi,episodes=len(diff))

def evaluate(pool,data,cfg,policies,models,pool_name,episodes,log_first=False):
    rates=range(len(cfg['workload']['arrival_rate_sweep_per_s']));jobs=[(p,None,i,pool_name,episodes,log_first) for p in policies for i in rates]
    jobs+=[('DDQN',m,i,pool_name,episodes,log_first) for m in models for i in rates]
    rows=[];usage=[];decisions=[]
    for policy,model,rate,rs,u,dec in pool.imap_unordered(_eval_job,jobs):
        seed=int(Path(model).stem.split('-')[-1]) if model else ''
        rows.extend(dict(policy=policy,model_seed=seed,**r) for r in rs)
        usage.extend(dict(policy=policy,model_seed=seed,arrival_rate_per_s=rate,server=j,site=int(data.loc[j]),subtasks=int(c)) for j,c in enumerate(u))
        decisions.extend(dict(policy=policy,model_seed=seed,arrival_rate_per_s=rate,**x) for x in dec)
    key=lambda r:(r['policy'],str(r['model_seed']),r['arrival_rate_per_s'],r.get('episode',r.get('server',0)))
    return sorted(rows,key=key),sorted(usage,key=key),decisions

def dataset_report(data,parts,cfg):
    split_of={i:k for k,v in parts.items() for i in v};T=data.tasks
    tasks=[dict(task=t['id'],split=split_of[i],device=t['device'],mobility=t['mobility'],subtasks=len(t['sizes']),task_size=t['size'],
                deadline_s=t['deadline_s'],idle_best_completion_s=t['idle_best_s'],feasible_on_idle_system=int(t['feasible']),dataset_server=t['dataset_server'])
           for i,t in enumerate(T)]
    servers=[dict(server=j,site=int(data.loc[j]),site_xy=list(data.locations[data.loc[j]]),dataset_id=data.keys[j][1],cpu_mips=float(data.cpu[j]),
                  memory=float(data.mem[j]),uplink=float(data.ul[j])) for j in range(data.n)]
    info=dict(sha256=data.digest,tasks=len(T),subtasks=sum(len(t['sizes']) for t in T),devices=len(data.dev_ul),servers=data.n,sites=len(data.locations),
              split_sizes={k:len(v) for k,v in parts.items()},units=cfg['units'],
              feasible_on_idle_system_pct=100*float(np.mean([t['feasible'] for t in T])),
              feasible_pct_by_split={k:100*float(np.mean([T[i]['feasible'] for i in v])) for k,v in parts.items()},
              balanced_capacity_tasks_per_s=float(data.cpu.sum()/(data.mi*np.mean([t['size'] for t in T]))),server_table=servers)
    return tasks,info

def run(args):
    os.environ.setdefault('OPENBLAS_NUM_THREADS','1');cfg=load_config(args.config,args.deadline_unit_s,args.megabits_per_size_unit)
    if args.quick:cfg['ddqn'].update(training_episodes=6,training_episode_s=10.,checkpoints=2,validation_episodes_per_rate=1,seeds=cfg['ddqn']['seeds'][:1],warmup_steps=200);cfg['workload']['episode_s']=10.
    out=Path(args.output);[(out/f).mkdir(parents=True,exist_ok=True) for f in ('data','models')]
    data=Data.from_csv(cfg);parts=split(data,cfg);tasks,info=dataset_report(data,parts,cfg)
    dump_csv(out/'data/tasks.csv',tasks);(out/'data/dataset-summary.json').write_text(json.dumps(info,indent=1))
    (out/'data/config-used.json').write_text(json.dumps(cfg,indent=1))
    print(f"{info['tasks']} tasks, {info['servers']} servers at {info['sites']} sites, {info['devices']} devices; "
          f"{info['feasible_on_idle_system_pct']:.1f}% feasible on an idle system (deadline unit {cfg['units']['deadline_unit_s']} s, {cfg['units']['megabits_per_size_unit']} Mb per size unit)",flush=True)
    E=cfg['evaluation'];eps=args.episodes or E['test_episodes_per_rate']
    with Pool(args.workers,initializer=_init,initargs=(cfg,)) as pool:
        if args.models:models=sorted(str(p) for p in Path(args.models).glob('edge-ddqn-seed-*.npz'))
        else:
            train_rows=[];val_rows=[]
            for rows,vals in pool.imap_unordered(_train_job,[(s,str(out)) for s in cfg['ddqn']['seeds']]):train_rows+=rows;val_rows+=vals
            dump_csv(out/'data/training.csv',sorted(train_rows,key=lambda r:(r['seed'],r['episode'])))
            dump_csv(out/'data/validation.csv',sorted(val_rows,key=lambda r:(r['seed'],r['episode'])))
            for v in sorted(val_rows,key=lambda r:(r['seed'],r['episode'])):print(f"seed {v['seed']} checkpoint {v['episode']}: validation {v['validation_success_pct']:.1f}%")
            models=sorted(str(p) for p in (out/'models').glob('edge-ddqn-seed-*.npz'))
        if not models:raise SystemExit('no trained models found')
        rows,usage,dec=evaluate(pool,data,cfg,BASELINES,models,'test',eps,log_first=True)
        dump_csv(out/'data/test-episodes.csv',rows);dump_csv(out/'data/server-usage.csv',usage);dump_csv(out/'data/decisions-first-test-episode.csv.gz',dec)
        S=summarize(rows,E['bootstrap_reps']);dump_csv(out/'data/summary.csv',S)
        head=cfg['workload']['headline_arrival_rate_per_s']
        diffs=[paired(rows,'DDQN',b,rate,'success_pct',E['bootstrap_reps']) for rate in cfg['workload']['arrival_rate_sweep_per_s'] for b in BASELINES]
        dump_csv(out/'data/paired-differences.csv',diffs)
        if not args.skip_replay:  # whole dataset in task_id order; includes training tasks, so it is reported separately
            r2,_,_=evaluate(pool,data,cfg,BASELINES,models,'replay',max(1,eps//2))
            dump_csv(out/'data/replay-episodes.csv',r2);dump_csv(out/'data/replay-summary.csv',summarize(r2,E['bootstrap_reps']))
    print(f'\nHeld-out test pool, on-time % (mean over {eps} episodes; DDQN pooled over {len(models)} seeds)')
    rates=cfg['workload']['arrival_rate_sweep_per_s'];M={(s['policy'],s['arrival_rate_per_s'],s['metric']):s for s in S}
    print(f"{'policy':<26}"+''.join(f'{str(r)+" tasks/s":>14}' for r in rates))
    for p in ['DDQN']+BASELINES:print(f'{p:<26}'+''.join(f"{M[(p,r,'success_pct')]['mean']:>13.1f}%" for r in rates))
    print(f"{'(feasible on idle)':<26}"+''.join(f"{M[('Random',r,'feasible_task_pct')]['mean']:>13.1f}%" for r in rates))
    print(f'\nDDQN minus baseline at {head} tasks/s (paired, 95% CI):')
    for x in diffs:
        if x['arrival_rate_per_s']==head:print(f"  vs {x['versus']:<26} {x['mean_difference']:+6.2f} pts [{x['ci_low']:+.2f}, {x['ci_high']:+.2f}]")

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config',default=str(CONFIG));p.add_argument('--output',default=str(STUDY/'results'/'main'))
    p.add_argument('--deadline-unit-s',type=float,default=None,help='override units.deadline_unit_s (e.g. 1.0 to read deadlines as seconds)')
    p.add_argument('--megabits-per-size-unit',type=float,default=None,help='override units.megabits_per_size_unit (e.g. 8 to read sizes as megabytes)')
    p.add_argument('--models',default=None,help='evaluate existing models from this folder instead of training')
    p.add_argument('--episodes',type=int,default=None,help='test episodes per arrival rate (default from config)')
    p.add_argument('--workers',type=int,default=4);p.add_argument('--skip-replay',action='store_true')
    p.add_argument('--quick',action='store_true',help='tiny smoke run')
    run(p.parse_args())
