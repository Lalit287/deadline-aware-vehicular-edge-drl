#!/usr/bin/env python3
"""V2X collaborative MEC network (Syu et al. 2025) with 16 RSUs and 48 RSU-to-RSU links,
replayed on MunichIoT SUMO traces and trained with the project's existing Double DQN.

Simulation only: no physical RSU, radio link or measured network latency is used.
Every parameter is read from config/vcmn-config.json; see its provenance section."""
from __future__ import annotations
import argparse, hashlib, json, math, re, sys, time
from collections import deque
from pathlib import Path
import numpy as np

STUDY=Path(__file__).resolve().parents[1]
DRL_CODE=STUDY.parent/'drl-offloading'/'code'
sys.path.insert(0,str(DRL_CODE))
# Imported, not copied: forward pass, backprop, Adam, Huber loss, replay sampling and the
# masked Double-DQN target are exactly the code behind the delivered drl-offloading study.
import drl  # noqa: E402
from drl import Network, bellman, bootstrap_mean, dump_csv, fit_cv  # noqa: E402

CONFIG=STUDY/'config'/'vcmn-config.json'
SECTIONS=['network','workload','mobility','ddqn','evaluation']
SUPPORTED=dict(rate_sharing='fixed_at_request',routing='shortest_hop',result_size='task_input_size',per_hop_propagation='dataset_CommDelaySC')
BASELINES=['Nearest RSU','Min estimated delay']

def check_config(cfg):
    """Reject configurations the simulator does not implement instead of silently reinterpreting them."""
    n=cfg['network'];w=cfg['workload'];d=cfg['ddqn'];ev=cfg['evaluation']
    rows,cols=n['grid_rows'],n['grid_cols']
    if rows*cols!=n['num_rsus']:raise ValueError(f'grid {rows}x{cols} has {rows*cols} RSUs, config says {n["num_rsus"]}')
    links=2*(rows*(cols-1)+cols*(rows-1))
    if links!=n['num_directed_links']:raise ValueError(f'a {rows}x{cols} bidirectional grid has {links} directed links, config says {n["num_directed_links"]}')
    if n['mec_servers_per_rsu']!=1:raise ValueError('Syu et al. eq.(5)-(7) model one MEC server per RSU')
    for k,v in SUPPORTED.items():
        if n[k]!=v:raise ValueError(f'network.{k}={n[k]!r} is not implemented; supported value: {v!r}')
    for k in ['rsu_to_rsu_max_rate_bps','rsu_max_computation_rate_bps']:
        if not n[k]>0:raise ValueError(f'network.{k} must be positive')
    for k in ['task_size_bits','deadline_s']:
        lo,hi=w[k]
        if not 0<lo<=hi:raise ValueError(f'workload.{k} must be a positive increasing range')
    for k in ['task_size_distribution','deadline_distribution']:
        if w[k]!='uniform':raise ValueError(f'workload.{k} must be uniform')
    if w['tasks_per_vehicle']!=1:raise ValueError('only one task per vehicle is implemented (Paknejad et al. Table III)')
    if not w['arrival_window_s']>=0:raise ValueError('workload.arrival_window_s must be non-negative')
    if not all(isinstance(v,int) and v>0 for v in w['vehicles_per_episode']):raise ValueError('vehicles_per_episode must be positive integers')
    if not (0<d['learning_rate']<1 and 0<d['gamma']<1):raise ValueError('ddqn.learning_rate and ddqn.gamma must lie in (0, 1)')
    if not 0<=ev['paknejad_lambda']<=1:raise ValueError('evaluation.paknejad_lambda must lie in [0, 1]')
    missing=[f'{s}.{k}' for s in SECTIONS for k in cfg[s] if f'{s}.{k}' not in cfg['provenance']]
    if missing:raise ValueError('every setting needs a provenance entry: '+', '.join(missing))
    return cfg

def load_config(path=CONFIG):
    return check_config(json.loads(Path(path).read_text()))

class Topology:
    """RSUs are real Munich LTE sites, one per grid cell of the dataset test area; links join
    grid neighbours in both directions, giving Syu et al.'s strongly connected directed graph G(U,E)."""
    def __init__(self,cfg,aps,bounds,delay):
        n=cfg['network'];rows,cols=n['grid_rows'],n['grid_cols'];x0,x1,y0,y1=bounds
        col=np.minimum(((aps[:,0]-x0)/(x1-x0)*cols).astype(int),cols-1);row=np.minimum(((aps[:,1]-y0)/(y1-y0)*rows).astype(int),rows-1)
        sites=[]
        for r in range(rows):
            for c in range(cols):
                inside=np.flatnonzero((row==r)&(col==c))
                if not len(inside):raise ValueError(f'no dataset AP site lies in grid cell ({r},{c})')
                centre=np.array([x0+(c+.5)*(x1-x0)/cols,y0+(r+.5)*(y1-y0)/rows])
                sites.append(int(inside[np.argmin(np.linalg.norm(aps[inside]-centre,axis=1))]))
        self.n=rows*cols;self.sites=np.array(sites);self.pos=aps[self.sites];self.cell=[(r,c) for r in range(rows) for c in range(cols)]
        self.links=[(r*cols+c,(r+dr)*cols+c+dc) for r in range(rows) for c in range(cols)
                    for dr,dc in [(-1,0),(1,0),(0,-1),(0,1)] if 0<=r+dr<rows and 0<=c+dc<cols]
        if len(self.links)!=n['num_directed_links']:raise ValueError('topology does not match num_directed_links')
        self.delay=np.array([delay[self.sites[u],self.sites[v]] for u,v in self.links])
        index={l:k for k,l in enumerate(self.links)};out=[[v for u,v in self.links if u==s] for s in range(self.n)]
        self.path=[[None]*self.n for _ in range(self.n)]
        for s in range(self.n):
            prev={s:None};queue=deque([s])
            while queue:
                u=queue.popleft()
                for v in out[u]:
                    if v not in prev:prev[v]=u;queue.append(v)
            if len(prev)!=self.n:raise ValueError('RSU graph is not strongly connected')
            for t in range(self.n):
                hops=[];v=t
                while prev[v] is not None:hops.append(index[(prev[v],v)]);v=prev[v]
                self.path[s][t]=hops[::-1]
        self.diameter=max(len(p) for row_ in self.path for p in row_)

    def nearest(self,xy):
        return int(np.argmin(np.linalg.norm(self.pos-xy,axis=1)))

def load_topology(cfg,root):
    aps=np.loadtxt(root/'Coordination/MunichCartSelectedAPeNB.csv',delimiter=',',skiprows=1)[:,:2]
    area=json.loads(re.sub(r',\s*([\]}])',r'\1',(root/'TestArea.json').read_text()))[0]  # dataset JSON has trailing commas
    raw=np.genfromtxt(root/'EdgeCloudInfrastructure/CommDelaySC.csv',delimiter=',',skip_header=1);delay=raw[:,1:1+len(raw)]
    if not (np.isfinite(delay).all() and np.allclose(delay,delay.T) and len(delay)>=len(aps)):raise ValueError('CommDelaySC.csv is not a finite symmetric delay matrix covering every AP')
    return Topology(cfg,aps,(area['MIN_X'],area['MAX_X'],area['MIN_Y'],area['MAX_Y']),delay)

def load_vehicles(cfg,root):
    """Every valid default-route trace as (first second, last second, x/y points at 1 s steps)."""
    vehicles=[];digest=hashlib.sha256()
    for p in sorted((root/cfg['mobility']['trace_set']).glob('*.csv')):
        raw=p.read_bytes();digest.update(p.name.encode()+raw)
        a=np.loadtxt(raw.decode().splitlines(),delimiter=',',usecols=(0,2,3),ndmin=2)
        if len(a)<2 or not np.isfinite(a).all() or not np.allclose(np.diff(a[:,0]),1.):continue
        vehicles.append(dict(id=p.stem,first=float(a[0,0]),last=float(a[-1,0]),points=a[:,1:3]))
    if not vehicles:raise FileNotFoundError('no vehicle traces under '+str(root/cfg['mobility']['trace_set']))
    return vehicles,digest.hexdigest()

def position_at(v,t):
    """Simulator ground truth; the vehicle is held at its last point after leaving the trace."""
    p=v['points'];x=min(max(t-v['first'],0.),len(p)-1.);j=min(int(x),len(p)-2);a=x-j
    return p[j]*(1-a)+p[j+1]*a

class Episode:
    """Vehicles, arrival order, task sizes, deadlines and GPS noise are fixed by the seed, so every
    policy sees identical exogenous conditions. Positions after a task's arrival never enter its observation."""
    def __init__(self,vehicles,topo,cfg,seed,n,start,window,horizon):
        rng=np.random.default_rng(seed);w=cfg['workload'];m=cfg['mobility'];h=m['history_fixes']
        pool=[v for v in vehicles if v['first']<=start-(h-1) and v['last']>=start+horizon]
        if len(pool)<n:raise ValueError(f'only {len(pool)} eligible vehicles at t={start}, need {n}')
        self.seed=seed;self.start=start
        self.vehicles=[pool[int(k)] for k in rng.choice(len(pool),size=n,replace=False)]
        self.arrival=start+np.sort(rng.uniform(0,window,n))
        self.bits=rng.uniform(*w['task_size_bits'],n);self.deadline=rng.uniform(*w['deadline_s'],n)
        self.source=[];self.position=[];self.velocity=[]
        for v,t in zip(self.vehicles,self.arrival):
            x=t-v['first'];j=int(math.floor(x))
            pos,vel=fit_cv(v['points'][j-h+1:j+1]+rng.normal(0,m['gps_noise_std_m'],(h,2)))
            self.position.append(pos+vel*(x-j));self.velocity.append(vel)
            self.source.append(topo.nearest(position_at(v,t)))  # u_s: the radio reaches the physically nearest RSU

def eligible_starts(vehicles,bounds,n,history,horizon):
    """Whole seconds in which at least n partition vehicles cover the predictor history and the deadline horizon."""
    lo,hi=bounds;starts=np.arange(math.ceil(lo),math.floor(hi)-horizon)
    if not len(starts):return starts
    count=np.zeros(len(starts)+1,int)
    for v in vehicles:
        a=max(math.ceil(v['first']+history-1),starts[0]);b=min(math.floor(v['last']-horizon),starts[-1])
        if b>=a:count[a-starts[0]]+=1;count[b+1-starts[0]]-=1
    return starts[np.cumsum(count)[:-1]>=n]

class Study:
    """Topology, time-and-vehicle-disjoint trace partitions and eligible start times for one arrival window."""
    def __init__(self,cfg,topo,vehicles,window):
        self.cfg=cfg;self.topo=topo;self.window=window;b1,b2=cfg['mobility']['partition_bounds_s']
        self.horizon=math.ceil(window+cfg['workload']['deadline_s'][1])
        last=max(v['last'] for v in vehicles)+1
        self.bounds=dict(train=(min(v['first'] for v in vehicles),b1),validation=(b1,b2),test=(b2,last))
        self.vehicles={k:[v for v in vehicles if lo<=v['first']<hi] for k,(lo,hi) in self.bounds.items()}
        h=cfg['mobility']['history_fixes']
        self.starts={k:{n:eligible_starts(self.vehicles[k],self.bounds[k],n,h,self.horizon) for n in cfg['workload']['vehicles_per_episode']} for k in self.bounds}
        for k,by_n in self.starts.items():
            for n,s in by_n.items():
                if not len(s):raise ValueError(f'no {k} start time has {n} co-present eligible vehicles')

    def episode(self,part,n,start,seed):
        return Episode(self.vehicles[part],self.topo,self.cfg,seed,n,start,self.window,self.horizon)

def state_dims(topo):
    return len(topo.links)+2*topo.n+2

class Env:
    """Event-driven VCMN of Syu et al. Sec. II: one decision per task-offloading request event."""
    def __init__(self,episode,study):
        n=study.cfg['network'];w=study.cfg['workload'];topo=study.topo;k=len(episode.bits)
        self.e=episode;self.topo=topo;self.R=n['rsu_to_rsu_max_rate_bps'];self.C=n['rsu_max_computation_rate_bps']
        self.size_scale=w['task_size_bits'][1];self.deadline_scale=w['deadline_s'][1];self.dims=state_dims(topo)
        cap=2*k*max(1,topo.diameter);self.flow=np.zeros((cap,2));self.flow_link=np.zeros(cap,int);self.flows=0
        self.job=np.zeros((k,2));self.job_rsu=np.zeros(k,int);self.i=0

    def loads(self,t):
        """l_link (eq.1) and l_RSU (eq.5): flows on each link and tasks computing at each RSU at time t."""
        f=self.flow[:self.flows];j=self.job[:self.i]
        L=np.bincount(self.flow_link[:self.flows][(f[:,0]<=t)&(t<f[:,1])],minlength=len(self.topo.links))
        U=np.bincount(self.job_rsu[:self.i][(j[:,0]<=t)&(t<j[:,1])],minlength=self.topo.n)
        return L,U

    def transfer(self,path,bits,L):
        if not path:return 0.
        return bits/min(self.R/(1+L[k]) for k in path)+float(self.topo.delay[path].sum())  # eq.(2)-(4)

    def timing(self,target,L,U,where):
        """T_out, T_comp and T_back of eq.(8). `where(t)` locates the vehicle when the result is ready."""
        e=self.e;i=self.i;bits=e.bits[i]
        out=self.transfer(self.topo.path[e.source[i]][target],bits,L)
        comp=bits*(1+U[target])/self.C  # eq.(6)-(7): D(i) / (C^max / (1 + l_RSU))
        dest=self.topo.nearest(where(e.arrival[i]+out+comp))  # u_d: RSU closest to the vehicle at that time
        return out,comp,self.transfer(self.topo.path[target][dest],bits,L),dest

    def observation(self):
        """Eq.(10) loads plus the request's source RSU, size and deadline. No estimated delays are given."""
        e=self.e;i=self.i;L,U=self.loads(e.arrival[i]);src=np.zeros(self.topo.n);src[e.source[i]]=1
        state=np.concatenate([np.log1p(L),np.log1p(U),src,[e.bits[i]/self.size_scale,e.deadline[i]/self.deadline_scale]])
        return state.astype(np.float32),np.ones(self.topo.n,bool)

    def heuristic(self,name):
        e=self.e;i=self.i
        if name=='Nearest RSU':return e.source[i]  # Syu et al.'s greedy comparator
        if name!='Min estimated delay':raise ValueError('Unknown baseline: '+name)
        L,U=self.loads(e.arrival[i])
        forecast=lambda t:e.position[i]+e.velocity[i]*(t-e.arrival[i])  # causal constant-velocity guess of u_d
        return int(np.argmin([sum(self.timing(u,L,U,forecast)[:3]) for u in range(self.topo.n)]))

    def _flow(self,start,end,link):
        self.flow[self.flows]=(start,end);self.flow_link[self.flows]=link;self.flows+=1

    def step(self,action):
        e=self.e;i=self.i;t=e.arrival[i];v=e.vehicles[i];src=e.source[i]
        if not 0<=action<self.topo.n:raise ValueError('Unknown RSU')
        L,U=self.loads(t)
        out,comp,back,dest=self.timing(action,L,U,lambda tt:position_at(v,tt))
        total=out+comp+back
        for k in self.topo.path[src][action]:self._flow(t,t+out,k)
        self.job[i]=(t+out,t+out+comp);self.job_rsu[i]=action
        for k in self.topo.path[action][dest]:self._flow(t+out+comp,t+total,k)
        reward=e.deadline[i]-total  # eq.(12): r_i = T^const - T(i)
        row=dict(data_source='MunichIoT_SUMO_replay_with_Syu2025_VCMN_model',is_measured_network_delay=0,
          vehicles=len(e.bits),episode_seed=e.seed,start_s=e.start,step=i,vehicle=v['id'],arrival_s=t,
          source_rsu=src,target_rsu=int(action),destination_rsu=dest,
          hops_out=len(self.topo.path[src][action]),hops_back=len(self.topo.path[action][dest]),
          task_Mb=e.bits[i]/1e6,deadline_s=e.deadline[i],rsu_tasks_at_request=int(U[action]),
          transfer_out_ms=out*1000,compute_ms=comp*1000,transfer_back_ms=back*1000,total_ms=total*1000,
          success=int(total<=e.deadline[i]),reward=reward)
        self.i+=1;done=self.i==len(e.bits)
        ns,nm=(np.zeros(self.dims,np.float32),np.ones(self.topo.n,bool)) if done else self.observation()
        return ns,nm,float(reward),done,row

class Net(Network):
    """drl.Network sized for this state/action space. Initialisation mirrors drl.Network;
    forward, gradient, Adam update, save and copy are inherited unchanged."""
    def __init__(self,rng,inputs,outputs,hidden=64):
        sizes=[inputs,hidden,hidden,outputs];self.p=[]
        for a,b in zip(sizes[:-1],sizes[1:]):
            self.p.extend([rng.normal(0,math.sqrt(2/a),(a,b)).astype(np.float32),np.zeros(b,dtype=np.float32)])
        self.m=[np.zeros_like(p) for p in self.p];self.v=[np.zeros_like(p) for p in self.p];self.t=0

    @classmethod
    def load(cls,path):
        data=np.load(path);n=cls.__new__(cls);n.p=[data[f'p{i}'] for i in range(6)]
        n.m=[np.zeros_like(p) for p in n.p];n.v=[np.zeros_like(p) for p in n.p];n.t=0
        return n

class Replay(drl.Replay):
    """drl.Replay sized for this state/action space; put and sample are inherited unchanged."""
    def __init__(self,dims,actions,n):
        self.s=np.zeros((n,dims),np.float32);self.ns=self.s.copy();self.a=np.zeros(n,np.int64);self.r=np.zeros(n,np.float32)
        self.d=np.zeros(n,np.float32);self.mask=np.zeros((n,actions),bool);self.n=n;self.count=0

def evaluate(net,episodes,study,name='DDQN',collect=False):
    lam=study.cfg['evaluation']['paknejad_lambda'];rewards=[];summaries=[];rows=[]
    for ep in episodes:
        env=Env(ep,study);rr=[];total=0.
        for _ in range(len(ep.bits)):
            if net is None:a=env.heuristic(name)
            else:
                s,mask=env.observation();a=int(np.argmax(np.where(mask,net.forward(s),-1e9)))
            *_,r,_,row=env.step(a);total+=r;rr.append(row)
        T=np.array([r['total_ms'] for r in rr]);ok=np.array([r['success'] for r in rr])
        summaries.append(dict(vehicles=len(ep.bits),start_s=ep.start,episode_seed=ep.seed,policy=name,
          mean_ms=float(T.mean()),p95_ms=float(np.percentile(T,95)),success_pct=100*float(ok.mean()),
          reward_per_task=total/len(rr),remote_pct=100*float(np.mean([r['target_rsu']!=r['source_rsu'] for r in rr])),
          mean_hops=float(np.mean([r['hops_out']+r['hops_back'] for r in rr])),
          # Paknejad eq.(7): lambda * sum of latencies (s) of completed tasks + (1 - lambda) * dropped ratio
          paknejad_objective=float(lam*T[ok==1].sum()/1000+(1-lam)*(1-ok.mean()))))
        if collect:rows.extend(dict(policy=name,**r) for r in rr)
        rewards.append(total/len(rr))
    return float(np.mean(rewards)),summaries,rows

def train(seed,study,val,out):
    d=study.cfg['ddqn'];topo=study.topo;rng=np.random.default_rng(seed);dims=state_dims(topo)
    online=Net(rng,dims,topo.n,d['hidden_units']);target=Net(rng,dims,topo.n,d['hidden_units']);target.copy_from(online)
    memory=Replay(dims,topo.n,d['replay_capacity']);episodes=d['training_episodes']
    plan=[]
    for _ in range(episodes):
        n=int(rng.choice(study.cfg['workload']['vehicles_per_episode']))
        plan.append((n,int(rng.choice(study.starts['train'][n])),int(rng.integers(1,2**31))))
    decay=sum(n for n,_,_ in plan)*d['epsilon_decay_fraction']
    checkpoints={0,episodes//4,episodes//2,3*episodes//4,episodes}
    step=0;updates=0;best=-np.inf;logs=[];start=time.time()
    for k in range(episodes+1):
        if k in checkpoints:
            score,_,_=evaluate(online,val,study)
            if score>best:
                best=score;online.save(out/f'models/ddqn-seed-{seed}.npz',dict(seed=seed,checkpoint_episode=k,validation_reward=score,
                  optimizer_updates=updates,learning_rate=d['learning_rate'],gamma=d['gamma']))
            logs.append(dict(seed=seed,episode=k,steps=step,validation_reward=score,best_validation_reward=best,elapsed_s=time.time()-start))
            print(json.dumps(logs[-1]),flush=True)
        if k==episodes:break
        n,t0,ep_seed=plan[k];env=Env(study.episode('train',n,t0,ep_seed),study)
        for _ in range(n):
            s,mask=env.observation();eps=max(d['epsilon_final'],1.-step/decay)
            a=int(rng.choice(np.flatnonzero(mask))) if rng.random()<eps else int(np.argmax(np.where(mask,online.forward(s),-1e9)))
            ns,nmask,r,done,_=env.step(a);memory.put(s,a,r,ns,nmask,done);step+=1
            if memory.count>=d['warmup_steps'] and step%d['train_every']==0:
                ss,aa,rr,nss,mm,dd=memory.sample(rng,d['batch_size'])
                online.update(ss,aa,bellman(online,target,nss,mm,rr,dd,gamma=d['gamma']),lr=d['learning_rate']);updates+=1
                if updates%d['target_copy_every_updates']==0:target.copy_from(online)
    return Net.load(out/f'models/ddqn-seed-{seed}.npz'),logs

def summarize(metrics,seeds,ns,reps,rng):
    """Means with nominal 95% bootstrap intervals; DDQN resamples training seeds and episodes (crossed)."""
    summary=[];paired=[]
    for n in ns:
        for policy in BASELINES+['DDQN']:
            rr=[m for m in metrics if m['vehicles']==n and m['policy']==policy]
            for metric in ['mean_ms','p95_ms','success_pct','reward_per_task','remote_pct','mean_hops','paknejad_objective']:
                if policy=='DDQN':
                    a=np.array([[m[metric] for m in rr if m['training_seed']==s] for s in seeds])
                    boot=[a[rng.integers(len(a),size=len(a))][:,rng.integers(a.shape[1],size=a.shape[1])].mean() for _ in range(reps)]
                    mean=float(a.mean());lo,hi=np.percentile(boot,[2.5,97.5])
                else:mean,lo,hi=bootstrap_mean([m[metric] for m in rr],rng,reps)
                summary.append(dict(vehicles=n,policy=policy,metric=metric,mean=mean,ci_low=float(lo),ci_high=float(hi)))
        ref={b:np.array([m['mean_ms'] for m in metrics if m['vehicles']==n and m['policy']==b]) for b in BASELINES}
        drl_ms=np.array([[m['mean_ms'] for m in metrics if m['vehicles']==n and m['policy']=='DDQN' and m['training_seed']==s] for s in seeds])
        for b in BASELINES:
            delta=drl_ms-ref[b][None,:]
            boot=[delta[rng.integers(len(delta),size=len(delta))][:,rng.integers(delta.shape[1],size=delta.shape[1])].mean() for _ in range(reps)]
            paired.append(dict(vehicles=n,comparison='DDQN minus '+b,mean_difference_ms=float(delta.mean()),ci_low=float(np.percentile(boot,2.5)),
              ci_high=float(np.percentile(boot,97.5)),relative_mean_reduction_pct=float(100*(ref[b].mean()-drl_ms.mean())/ref[b].mean())))
        delta=ref['Min estimated delay']-ref['Nearest RSU'];mean,lo,hi=bootstrap_mean(delta,rng,reps)
        paired.append(dict(vehicles=n,comparison='Min estimated delay minus Nearest RSU',mean_difference_ms=mean,ci_low=lo,ci_high=hi,
          relative_mean_reduction_pct=float(100*(ref['Nearest RSU'].mean()-ref['Min estimated delay'].mean())/ref['Nearest RSU'].mean())))
    return summary,paired

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def run(args):
    cfg=json.loads(Path(args.config).read_text());w=cfg['workload'];d=cfg['ddqn'];ev=cfg['evaluation']
    if args.window is not None:w['arrival_window_s']=args.window
    if args.episodes is not None:d['training_episodes']=args.episodes
    if args.seeds:d['seeds']=args.seeds
    if args.test_episodes is not None:ev['test_episodes_per_n']=args.test_episodes
    if args.quick:d.update(training_episodes=8,seeds=[d['seeds'][0]],validation_episodes_per_n=1);ev['test_episodes_per_n']=3
    check_config(cfg);window=w['arrival_window_s'];root=Path(args.trace_root)
    out=Path(args.output) if args.output else STUDY/'results'/(f'arrival-window-{window:g}s'+('-quick' if args.quick else ''))
    (out/'data').mkdir(parents=True,exist_ok=True);(out/'models').mkdir(exist_ok=True)
    topo=load_topology(cfg,root);vehicles,trace_digest=load_vehicles(cfg,root);study=Study(cfg,topo,vehicles,window)
    ns=w['vehicles_per_episode'];seeds=d['seeds']
    (out/'data/topology.json').write_text(json.dumps(dict(
      rsus=[dict(rsu=u,dataset_ap_index=int(topo.sites[u]),grid_cell=topo.cell[u],x_m=float(topo.pos[u,0]),y_m=float(topo.pos[u,1])) for u in range(topo.n)],
      links=[dict(link=k,from_rsu=u,to_rsu=v,propagation_s=float(topo.delay[k])) for k,(u,v) in enumerate(topo.links)],
      num_rsus=topo.n,num_directed_links=len(topo.links),strongly_connected=True,diameter_hops=topo.diameter),indent=2))
    snapshot=dict(cfg,run=dict(arrival_window_s=window,quick=args.quick,trace_root=str(root),horizon_s=study.horizon,
      vehicles_loaded=len(vehicles),partition_vehicles={k:len(v) for k,v in study.vehicles.items()},
      partition_bounds_s={k:list(b) for k,b in study.bounds.items()},
      eligible_start_seconds={k:{str(n):int(len(s)) for n,s in by.items()} for k,by in study.starts.items()},
      source_script_sha256=sha256(__file__),learner_drl_py_sha256=sha256(DRL_CODE/'drl.py'),numpy_version=np.__version__,
      dataset_sha256=dict(aps=sha256(root/'Coordination/MunichCartSelectedAPeNB.csv'),test_area=sha256(root/'TestArea.json'),
        comm_delay=sha256(root/'EdgeCloudInfrastructure/CommDelaySC.csv'),vehicle_traces=trace_digest)))
    (out/'data/config.json').write_text(json.dumps(snapshot,indent=2))
    print(json.dumps(snapshot['run']),flush=True)
    val_rng=np.random.default_rng([ev['master_seed'],1])
    val=[study.episode('validation',n,int(s),int(val_rng.integers(1,2**31))) for n in ns
         for s in val_rng.choice(study.starts['validation'][n],size=d['validation_episodes_per_n'],replace=False)]
    models=[];logs=[]
    for seed in seeds:
        net,log=train(seed,study,val,out);models.append(net);logs.extend(log)
    dump_csv(out/'data/training.csv',logs)
    # Test episodes are built only after every checkpoint has been selected on validation reward.
    test_rng=np.random.default_rng([ev['master_seed'],2]);metrics=[];raw=[]
    for n in ns:
        test=[study.episode('test',n,int(s),int(test_rng.integers(1,2**31)))
              for s in test_rng.choice(study.starts['test'][n],size=ev['test_episodes_per_n'],replace=False)]
        for name in BASELINES:
            _,m,r=evaluate(None,test,study,name,True);metrics+=[dict(training_seed='baseline',**x) for x in m];raw+=[dict(training_seed='baseline',**x) for x in r]
        for seed,net in zip(seeds,models):
            _,m,r=evaluate(net,test,study,'DDQN',True);metrics+=[dict(training_seed=seed,**x) for x in m];raw+=[dict(training_seed=seed,**x) for x in r]
        print(json.dumps(dict(evaluated_vehicles=n,episodes=len(test))),flush=True)
    dump_csv(out/'data/test-episode-metrics.csv',metrics);dump_csv(out/'data/test-tasks.csv.gz',raw)
    summary,paired=summarize(metrics,seeds,ns,ev['bootstrap_replicates'],np.random.default_rng([ev['master_seed'],3]))
    dump_csv(out/'data/summary.csv',summary);dump_csv(out/'data/paired-comparisons.csv',paired)
    print(json.dumps(dict(output=str(out),summary=[s for s in summary if s['metric'] in ('mean_ms','success_pct')],paired=paired)),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--trace-root',default='MunichIoT-main')
    p.add_argument('--config',default=str(CONFIG))
    p.add_argument('--output',help='default: results/arrival-window-<window>s')
    p.add_argument('--window',type=float,help='override workload.arrival_window_s (0 = all tasks at once)')
    p.add_argument('--episodes',type=int);p.add_argument('--seeds',type=int,nargs='+');p.add_argument('--test-episodes',type=int)
    p.add_argument('--quick',action='store_true',help='tiny smoke run; never report these numbers')
    run(p.parse_args())
