#!/usr/bin/env python3
"""NumPy Double DQN and causal V2X queue simulation. No physical measurements."""
from __future__ import annotations
import argparse, csv, gzip, hashlib, json, math, os, time
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
MASTER=20261021
K=3
ACTIONS=K+2
DT=.2
STEPS=160
RADIUS=300.
FEATURES_GLOBAL=['log_input_KiB','log_Mcycles','deadline_100ms','speed_30mps','local_queue_100ms','cloud_queue_100ms','local_cost_100ms','cloud_cost_100ms']
FEATURES_EDGE=['available','distance_fraction','predicted_contact_10s','queue_100ms','upload_100ms','compute_100ms','total_100ms','is_previous_RSU','completion_contact_ratio']
DIM=len(FEATURES_GLOBAL)+K*len(FEATURES_EDGE)

def dump_csv(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    op=gzip.open if str(path).endswith('.gz') else open
    with op(path,'wt',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def fit_cv(history):
    t=np.arange(1-len(history),1,dtype=float);w=np.exp(t/2)
    d=np.column_stack((np.ones(len(t)),t))
    b=np.linalg.solve(d.T@(w[:,None]*d),d.T@(w[:,None]*history))
    return b[0],b[1]

def circle_exit(p,v,c,r=RADIUS):
    x=p-c; a=float(v@v);b=float(2*x@v);z=float(x@x-r*r)
    if z>=0:return 0.
    if a<1e-10:return 60.
    return min(60.,max(0.,(-b+math.sqrt(max(0,b*b-4*a*z)))/(2*a)))

def true_exit(points,t,c,r=RADIUS):
    """Future used only by simulator to score task outcomes, never in observations."""
    j=int(math.floor(t));alpha=t-j;p=points[j]*(1-alpha)+points[j+1]*alpha
    if np.linalg.norm(p-c)>r:return 0.
    last=p;elapsed=0.
    for end in range(j+1,min(j+12,len(points))):
        span=end-t-elapsed;v=(points[end]-last)/span
        if np.linalg.norm(points[end]-c)>r:return elapsed+circle_exit(last,v,c,r)
        elapsed=end-t;last=points[end]
    return elapsed

def load_data(trace_root,manifest_path):
    with open(manifest_path) as f:manifest=list(csv.DictReader(f))
    if len(manifest)!=240:raise ValueError('Expected audited manifest of 240 unique vehicles')
    tracks=[]
    for row in manifest:
        p=trace_root/row['source_file']
        if hashlib.sha256(p.read_bytes()).hexdigest()!=row['source_sha256']:raise ValueError('Changed source: '+str(p))
        a=np.loadtxt(p,delimiter=',',usecols=(0,2,3),ndmin=2)
        tracks.append(dict(id=row['vehicle_id'],points=a[:,1:3],source=row['source_file'],sha256=row['source_sha256']))
    perm=np.random.default_rng(MASTER).permutation(len(tracks))
    partitions={name:[tracks[int(i)] for i in part] for name,part in zip(['train','validation','test'],[perm[:144],perm[144:192],perm[192:]])}
    aps=np.loadtxt(trace_root/'Coordination/MunichCartSelectedAPeNB.csv',delimiter=',',skiprows=1)[:,:2]
    assert len(set(t['id'] for t in tracks))==240
    return partitions,aps

class Episode:
    """Exogenous paths/noise/tasks are fixed before any policy is evaluated.

    Queue workload is measured in nominal CPU-service seconds. Atomic reservation
    occurs at dispatch, then workloads drain with wall-clock time. This is a
    declared virtual-workload model, not a packet-level radio/FCFS simulator.
    """
    def __init__(self,track,aps,seed,steps=STEPS,load=1.):
        self.track=track;self.aps=aps;self.seed=seed;self.steps=steps;self.load=load
        rng=np.random.default_rng(seed);p=track['points'];self.start=int(rng.integers(6,len(p)-math.ceil(steps*DT)-13))
        self.times=self.start+np.arange(steps)*DT
        gps=p+rng.normal(0,3.,p.shape)
        self.positions=[];self.velocity=[];self.true_positions=[];self.contacts=[];self.candidates=[]
        for t in self.times:
            j=int(math.floor(t));a=t-j;pos,vel=fit_cv(gps[j-6:j+1]);pos=pos+vel*a
            truth=p[j]*(1-a)+p[j+1]*a
            dist=np.linalg.norm(aps-truth,axis=1)
            cand=np.flatnonzero(dist<=RADIUS)
            cand=cand[np.argsort(np.linalg.norm(aps[cand]-pos,axis=1),kind='stable')][:K]
            self.positions.append(pos);self.velocity.append(vel);self.true_positions.append(truth);self.candidates.append(cand)
            self.contacts.append({int(k):true_exit(p,t,aps[k]) for k in cand})
        self.positions=np.array(self.positions);self.velocity=np.array(self.velocity);self.true_positions=np.array(self.true_positions)
        self.payload=np.clip(rng.lognormal(math.log(96*1024),.65,steps),8*1024,512*1024)
        self.cycles=self.payload*8*260*rng.lognormal(0,.2,steps)
        self.deadline=rng.choice([.05,.1,.25],size=steps,p=[.4,.4,.2])
        m=len(aps)
        # Bursty background CPU reservations and noisy observations; all sampled
        # independently of actions, shared across policies for matched episodes.
        base_load=rng.uniform(.45,1.05,m)*load
        bursts=np.zeros((steps,m));z=rng.uniform(.6,1.4,m)
        for i in range(steps):
            z=.94*z+.06*rng.uniform(.2,2.,m)
            bursts[i]=rng.poisson(DT*base_load*z/.025)*.025
        self.background=bursts
        self.initial_edge=rng.uniform(0,.08,m)
        self.link=rng.lognormal(-.15**2/2,.15,(steps,m))
        self.link_error=rng.lognormal(0,.12,(steps,m))
        self.cpu=rng.lognormal(-.10**2/2,.10,(steps,m))
        self.queue_error=rng.lognormal(0,.15,(steps,m+2))
        self.local_cpu=rng.lognormal(-.08**2/2,.08,steps)
        self.cloud_link=rng.lognormal(-.1**2/2,.1,steps)

class Env:
    def __init__(self,episode):
        self.e=episode;self.i=0;self.edge=episode.initial_edge.copy();self.local=0.;self.cloud=0.;self.prev=-1
        self._cache=None

    def observation(self):
        if self._cache is not None:return self._cache[0],self._cache[1]
        e=self.e;i=self.i;b=e.payload[i]*8;c=e.cycles[i];m=len(e.aps)
        # Each action carries independently observable estimated cost components.
        localq=self.local*e.queue_error[i,m];cloudq=self.cloud*e.queue_error[i,m+1]
        components=[dict(upload=0.,queue=localq,compute=c/1.5e9,return_time=0.,handover=.002),
                    dict(upload=b/25e6+.065/2,queue=cloudq,compute=c/40e9,return_time=4096/100e6+.065/2,handover=0.)]
        mask=np.zeros(ACTIONS,dtype=bool);mask[:2]=True
        x=[math.log1p(e.payload[i]/1024)/7,math.log1p(c/1e6)/8,e.deadline[i]/.1,np.linalg.norm(e.velocity[i])/30,
           localq/.1,cloudq/.1,sum(components[0].values())/.1,sum(components[1].values())/.1]
        pred_contacts=[]
        for slot in range(K):
            if slot>=len(e.candidates[i]):
                components.append(None);pred_contacts.append(0.);x.extend([0.]*len(FEATURES_EDGE));continue
            k=int(e.candidates[i][slot]);mask[slot+2]=True
            fraction=min(1.,np.linalg.norm(e.aps[k]-e.positions[i])/RADIUS)
            rate=80e6*(1-.9*fraction*fraction)*e.link[i,k]*e.link_error[i,k]
            q=self.edge[k]*e.queue_error[i,k]
            h=.008 if self.prev!=k else .001
            co=dict(upload=b/rate+.002,queue=q,compute=c/12e9,return_time=4096/100e6+.002,handover=h)
            total=sum(co.values())
            # Shrink by assumed GPS uncertainty; contact forecast uses past fixes only.
            contact=circle_exit(e.positions[i],e.velocity[i],e.aps[k],RADIUS-6.)
            pred_contacts.append(contact);components.append(co)
            x.extend([1.,fraction,contact/10,q/.1,co['upload']/.1,co['compute']/.1,total/.1,float(self.prev==k),min(10.,total/max(.001,contact))])
        state=np.clip(np.asarray(x,dtype=np.float32),0,20)
        self._cache=(state,mask,components,pred_contacts)
        return state,mask

    def heuristic(self,name):
        self.observation();_,mask,co,contact=self._cache
        if name=='Local only':return 0
        if name=='Nearest RSU':return 2 if mask[2] else 0
        cost=np.array([sum(z.values()) if z else np.inf for z in co])
        if name=='Mobility heuristic':
            for a in range(2,ACTIONS):
                if mask[a] and contact[a-2]<1.2*cost[a]+.02:cost[a]=np.inf
        return int(np.argmin(cost))

    def step(self,action):
        self.observation();state,mask,estimated,pred_contacts=self._cache
        if not mask[action]:raise ValueError('Unreachable action')
        e=self.e;i=self.i;b=e.payload[i]*8;c=e.cycles[i];k=-1;contact=math.nan;failure=False
        if action==0:
            co=dict(upload=0.,queue=self.local,compute=c/(1.5e9*e.local_cpu[i]),return_time=0.,handover=.002)
            self.local+=co['compute'];channel='Local'
        elif action==1:
            co=dict(upload=b/(25e6*e.cloud_link[i])+.065/2,queue=self.cloud,compute=c/40e9,return_time=4096/100e6+.065/2,handover=0.)
            self.cloud+=co['compute'];channel='Cloud'
        else:
            k=int(e.candidates[i][action-2]);fraction=np.linalg.norm(e.aps[k]-e.true_positions[i])/RADIUS
            rate=80e6*(1-.9*fraction*fraction)*e.link[i,k]
            co=dict(upload=b/rate+.002,queue=self.edge[k],compute=c/(12e9*e.cpu[i,k]),return_time=4096/100e6+.002,handover=.008 if self.prev!=k else .001)
            self.edge[k]+=co['compute'];contact=e.contacts[i][k]
            failure=contact<sum(co.values());self.prev=k;channel='RSU edge'
        requested=sum(co.values())
        # A disconnected task is DROPPED after a timeout. Count it as a missed
        # deadline and retain its time-to-failure; no invented successful fallback.
        outcome_time=contact+.1 if failure else requested
        # Penalized delay prevents a fast drop from looking better than a delivered
        # task. This is a declared cost, never claimed as successful task latency.
        latency=requested+.1 if failure else requested
        miss=failure or latency>e.deadline[i]
        reward=-min(latency/.1,20.)-3.*miss-8.*failure
        row=dict(data_source='SUMO_trace_replay_with_assumed_network_and_CPU',is_measured_network_delay=0,
          vehicle_id=e.track['id'],episode_seed=e.seed,step=i,time_s=float(e.times[i]),action=int(action),channel=channel,station_index=k,
          task_KiB=e.payload[i]/1024,cycles=c,deadline_ms=e.deadline[i]*1000,
          latency_ms=latency*1000,time_to_outcome_ms=outcome_time*1000,estimated_ms=sum(estimated[action].values())*1000,
          upload_ms=co['upload']*1000,queue_ms=co['queue']*1000,compute_ms=co['compute']*1000,
          return_ms=co['return_time']*1000,handover_ms=co['handover']*1000,
          requested_completion_ms=requested*1000,deadline_miss=int(miss),contact_failure=int(failure),
          actual_contact_s=contact,predicted_contact_s=pred_contacts[action-2] if action>=2 else math.nan,reward=reward,
          predicted_x_m=e.positions[i,0],predicted_y_m=e.positions[i,1],vx_mps=e.velocity[i,0],vy_mps=e.velocity[i,1])
        self.edge=np.maximum(0,self.edge-DT)
        self.local=max(0,self.local-DT);self.cloud=max(0,self.cloud-DT)
        if i+1<e.steps:self.edge+=e.background[i+1]
        self.i+=1;self._cache=None;done=self.i==e.steps
        if done:next_state=np.zeros(DIM,dtype=np.float32);next_mask=np.ones(ACTIONS,dtype=bool)
        else:next_state,next_mask=self.observation()
        return next_state,next_mask,float(reward),done,row

class Network:
    def __init__(self,rng,hidden=64):
        sizes=[DIM,hidden,hidden,ACTIONS]
        self.p=[]
        for a,b in zip(sizes[:-1],sizes[1:]):
            self.p.extend([rng.normal(0,math.sqrt(2/a),(a,b)).astype(np.float32),np.zeros(b,dtype=np.float32)])
        self.m=[np.zeros_like(p) for p in self.p];self.v=[np.zeros_like(p) for p in self.p];self.t=0

    def forward(self,x,cache=False):
        z1=x@self.p[0]+self.p[1];h1=np.maximum(0,z1)
        z2=h1@self.p[2]+self.p[3];h2=np.maximum(0,z2)
        y=h2@self.p[4]+self.p[5]
        return (y,(x,z1,h1,z2,h2)) if cache else y

    def gradient(self,x,a,target):
        y,c=self.forward(x,True);xx,z1,h1,z2,h2=c
        error=y[np.arange(len(x)),a]-target
        loss=np.where(np.abs(error)<=1,.5*error**2,np.abs(error)-.5).mean()
        dy=np.zeros_like(y);dy[np.arange(len(x)),a]=np.clip(error,-1,1)/len(x)
        d2=(dy@self.p[4].T)*(z2>0)
        d1=(d2@self.p[2].T)*(z1>0)
        g=[xx.T@d1,d1.sum(0),h1.T@d2,d2.sum(0),h2.T@dy,dy.sum(0)]
        return float(loss),g

    def update(self,x,a,target,lr=.0004):
        loss,g=self.gradient(x,a,target)
        norm=math.sqrt(sum(float(np.sum(z*z)) for z in g));factor=min(1,10/max(norm,1e-12))
        self.t+=1
        for p,m,v,z in zip(self.p,self.m,self.v,g):
            z=z*factor;m*=.9;m+=.1*z;v*=.999;v+=.001*z*z
            p-=lr*(m/(1-.9**self.t))/(np.sqrt(v/(1-.999**self.t))+1e-8)
        return loss

    def copy_from(self,other):
        for p,q in zip(self.p,other.p):p[:]=q

    def save(self,path,metadata=None):
        np.savez_compressed(path,**{f'p{i}':p for i,p in enumerate(self.p)})
        if metadata is not None:Path(str(path)+'.json').write_text(json.dumps(metadata,indent=2))

    @classmethod
    def load(cls,path):
        n=cls(np.random.default_rng(0));data=np.load(path)
        for i,p in enumerate(n.p):p[:]=data[f'p{i}']
        return n

class Replay:
    def __init__(self,n=30000):
        self.s=np.zeros((n,DIM),np.float32);self.ns=self.s.copy();self.a=np.zeros(n,np.int64);self.r=np.zeros(n,np.float32)
        self.d=np.zeros(n,np.float32);self.mask=np.zeros((n,ACTIONS),bool);self.n=n;self.count=0

    def put(self,s,a,r,ns,mask,done):
        j=self.count%self.n;self.s[j]=s;self.ns[j]=ns;self.a[j]=a;self.r[j]=r;self.mask[j]=mask;self.d[j]=done;self.count+=1

    def sample(self,rng,batch=64):
        j=rng.integers(min(self.count,self.n),size=batch)
        return self.s[j],self.a[j],self.r[j],self.ns[j],self.mask[j],self.d[j]

def bellman(online,target,ns,mask,r,done,gamma=.96):
    chosen=np.argmax(np.where(mask,online.forward(ns),-1e9),axis=1)
    return r+gamma*(1-done)*target.forward(ns)[np.arange(len(ns)),chosen]

def evaluate(net,episodes,name='DDQN',collect=False):
    rewards=[];summaries=[];rows=[]
    for ep in episodes:
        env=Env(ep);rr=[];total=0
        for _ in range(ep.steps):
            s,mask=env.observation()
            a=env.heuristic(name) if net is None else int(np.argmax(np.where(mask,net.forward(s),-1e9)))
            _,_,r,_,row=env.step(a);total+=r;rr.append(row)
        summaries.append(dict(vehicle_id=ep.track['id'],episode_seed=ep.seed,policy=name,
          mean_ms=float(np.mean([r['latency_ms'] for r in rr])),p95_ms=float(np.percentile([r['latency_ms'] for r in rr],95)),
          miss_pct=100*np.mean([r['deadline_miss'] for r in rr]),failure_pct=100*np.mean([r['contact_failure'] for r in rr]),
          reward_per_task=total/ep.steps,edge_pct=100*np.mean([r['action']>=2 for r in rr]),cloud_pct=100*np.mean([r['action']==1 for r in rr])))
        if collect:rows.extend([dict(policy=name,**r) for r in rr])
        rewards.append(total/ep.steps)
    return float(np.mean(rewards)),summaries,rows

def train(seed,tracks,aps,val_episodes,out,episodes):
    rng=np.random.default_rng(seed);online=Network(rng);target=Network(rng);target.copy_from(online);memory=Replay()
    globalstep=0;best=-np.inf;logs=[];updates=0;start=time.time()
    checkpoints={0,episodes//4,episodes//2,3*episodes//4,episodes}
    for episode in range(episodes+1):
        if episode in checkpoints:
            score,_,_=evaluate(online,val_episodes)
            if score>best:
                best=score;online.save(out/f'models/ddqn-seed-{seed}.npz',dict(seed=seed,checkpoint_episode=episode,validation_reward=score,optimizer_updates=updates))
            logs.append(dict(seed=seed,episode=episode,steps=globalstep,validation_reward=score,best_validation_reward=best,elapsed_s=time.time()-start))
            print(json.dumps(logs[-1]),flush=True)
        if episode==episodes:break
        tr=tracks[int(rng.integers(len(tracks)))];env=Env(Episode(tr,aps,int(rng.integers(1,2**31)),load=float(rng.choice([.7,1.,1.25]))))
        for step in range(env.e.steps):
            s,mask=env.observation();eps=max(.05,1.-globalstep/(episodes*STEPS*.7))
            a=int(rng.choice(np.flatnonzero(mask))) if rng.random()<eps else int(np.argmax(np.where(mask,online.forward(s),-1e9)))
            ns,nmask,r,done,_=env.step(a);memory.put(s,a,r,ns,nmask,done);globalstep+=1
            if memory.count>=1000 and globalstep%4==0:
                ss,aa,rr,nss,mm,dd=memory.sample(rng)
                online.update(ss,aa,bellman(online,target,nss,mm,rr,dd));updates+=1
                if updates%200==0:target.copy_from(online)
    return Network.load(out/f'models/ddqn-seed-{seed}.npz'),logs

def forecast_metrics(tracks):
    rows=[]
    for number,tr in enumerate(tracks):
        p=tr['points'];rng=np.random.default_rng([MASTER,900,number]);gps=p+rng.normal(0,3,p.shape)
        for j in sorted(rng.choice(np.arange(6,len(p)-10),size=min(40,len(p)-16),replace=False)):
            pos,vel=fit_cv(gps[j-6:j+1])
            for h in [1,3,5,10]:
                for method in ['Constant position','Weighted velocity']:
                    pred=gps[j] if method=='Constant position' else pos+vel*h
                    rows.append(dict(vehicle_id=tr['id'],origin_index=int(j),horizon_s=h,predictor=method,FDE_m=float(np.linalg.norm(pred-p[j+h]))))
    return rows

def bootstrap_mean(values,rng,reps=3000):
    a=np.asarray(values);means=a[rng.integers(len(a),size=(reps,len(a)))].mean(1)
    return float(a.mean()),float(np.percentile(means,2.5)),float(np.percentile(means,97.5))

def run(args):
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    for folder in ['data','models','figures']:(out/folder).mkdir(exist_ok=True)
    parts,aps=load_data(Path(args.trace_root),Path(args.manifest))
    split=[dict(split=name,vehicle_id=t['id'],source_file=t['source'],sha256=t['sha256']) for name,tracks in parts.items() for t in tracks]
    dump_csv(out/'data/vehicle-splits.csv',split)
    config=dict(type='SIMULATION: SUMO replay + assumed network/CPU parameters; genuine trained DDQN',master_seed=MASTER,
      split_counts={n:len(v) for n,v in parts.items()},seeds=args.seeds,training_episodes=args.episodes,steps_per_episode=STEPS,dt_s=DT,
      radius_m=RADIUS,max_current_RSU_candidates=K,state_features=DIM,global_features=FEATURES_GLOBAL,per_edge_features=FEATURES_EDGE,
      actions=['Local','Cloud','Nearest currently discovered RSU','Second-nearest RSU','Third-nearest RSU'],
      network=[DIM,64,64,ACTIONS],optimizer='Adam + Huber loss + norm clip 10',learning_rate=.0004,gamma=.96,
      replay_capacity=30000,batch_size=64,warmup_steps=1000,train_every=4,target_copy_every_updates=200,
      epsilon='linear 1 -> .05 over first 70% of training interactions',
      checkpoint_selection='highest mean reward on 12 fixed validation vehicles; no test-based tuning',
      reward='-min(time_to_completion_or_failure_s / .1, 20) - 3 * deadline_miss - 8 * contact_failure',
      drop_semantics='failed edge task is dropped, never a successful completion; reported delay cost is requested duration + 100ms penalty, actual time to drop is separate; failed tasks always miss',
      simulation_clock='atomic CPU-work reservation at decision; waiting workload drains every .2s; transmission/compute overlap and late feedback are approximated',
      cpu_GHz=dict(local=1.5,edge=12,cloud=40),edge_background='compound Poisson 25ms CPU-work batches, spatially heterogeneous and temporally bursty',
      task_model=dict(median_KiB=96,log_sigma=.65,clip_KiB=[8,512],cycles_per_bit=260,deadline_ms=[50,100,250],deadline_probability=[.4,.4,.2]),
      communication=dict(edge_peak_Mbps=80,edge_boundary_Mbps=8,edge_roundtrip_ms=4,cloud_upload_Mbps=25,cloud_WAN_ms=65,return_bytes=512,download_Mbps=100,new_RSU_setup_ms=8,reuse_RSU_setup_ms=1,local_overhead_ms=2,drop_timeout_ms=100),
      source_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),numpy_version=np.__version__,
      test_plan='48 held-out vehicles for this DDQN run, one matched episode each per policy; no tuning after testing',
      provenance_note='The source 240 traces also appeared in the earlier heuristic baseline study; held-out here means excluded from this DDQN training/checkpoint selection, not never previously analyzed')
    (out/'data/config.json').write_text(json.dumps(config,indent=2))
    val=[Episode(t,aps,MASTER+1000+i) for i,t in enumerate(parts['validation'][:12])]
    models=[];logs=[]
    for seed in args.seeds:
        n,log=train(seed,parts['train'],aps,val,out,args.episodes);models.append(n);logs.extend(log)
    dump_csv(out/'data/training.csv',logs)
    # Test episodes are constructed only after all checkpoint selections are frozen.
    test=[Episode(t,aps,MASTER+2000+i) for i,t in enumerate(parts['test'])]
    allmetrics=[];raw=[]
    for name in ['Local only','Nearest RSU','Min estimated delay','Mobility heuristic']:
        _,metrics,rows=evaluate(None,test,name,True)
        allmetrics.extend([dict(training_seed='baseline',**r) for r in metrics]);raw.extend([dict(training_seed='baseline',**r) for r in rows])
    for seed,net in zip(args.seeds,models):
        _,metrics,rows=evaluate(net,test,'DDQN',True)
        allmetrics.extend([dict(training_seed=seed,**r) for r in metrics]);raw.extend([dict(training_seed=seed,**r) for r in rows])
    dump_csv(out/'data/test-episode-metrics.csv',allmetrics);dump_csv(out/'data/test-tasks.csv.gz',raw)
    preds=forecast_metrics(parts['test']);dump_csv(out/'data/movement-predictions.csv.gz',preds)
    summary=[];rng=np.random.default_rng(MASTER+999)
    for policy in ['Local only','Nearest RSU','Min estimated delay','Mobility heuristic','DDQN']:
        rr=[r for r in allmetrics if r['policy']==policy]
        for metric in ['mean_ms','p95_ms','miss_pct','failure_pct','reward_per_task','edge_pct','cloud_pct']:
            if policy=='DDQN':
                a=np.array([[r[metric] for r in rr if r['training_seed']==seed] for seed in args.seeds])
                # Crossed bootstrap: independently resample training seeds and held-out vehicles.
                values=np.array([a[rng.integers(len(a),size=len(a))][:,rng.integers(a.shape[1],size=a.shape[1])].mean() for _ in range(3000)])
                mean=float(a.mean());lo,hi=np.percentile(values,[2.5,97.5])
            else:mean,lo,hi=bootstrap_mean([r[metric] for r in rr],rng)
            summary.append(dict(policy=policy,metric=metric,mean=mean,ci_low=float(lo),ci_high=float(hi)))
    dump_csv(out/'data/summary.csv',summary)
    paired=[]
    for baseline in ['Local only','Nearest RSU','Min estimated delay','Mobility heuristic']:
        ref=np.array([r['mean_ms'] for r in allmetrics if r['policy']==baseline])
        drl=np.array([[r['mean_ms'] for r in allmetrics if r['policy']=='DDQN' and r['training_seed']==s] for s in args.seeds])
        delta=drl-ref[None,:]
        boot=np.array([delta[rng.integers(len(delta),size=len(delta))][:,rng.integers(len(ref),size=len(ref))].mean() for _ in range(3000)])
        paired.append(dict(comparison='DDQN minus '+baseline,mean_difference_ms=float(delta.mean()),ci_low=float(np.percentile(boot,2.5)),ci_high=float(np.percentile(boot,97.5)),relative_mean_reduction_pct=float(100*(ref.mean()-drl.mean())/ref.mean())))
    dump_csv(out/'data/paired-comparisons.csv',paired)
    prediction_summary=[]
    for method in ['Constant position','Weighted velocity']:
        for h in [1,3,5,10]:
            per=[np.mean([r['FDE_m'] for r in preds if r['vehicle_id']==t['id'] and r['predictor']==method and r['horizon_s']==h]) for t in parts['test']]
            mean,lo,hi=bootstrap_mean(per,rng);prediction_summary.append(dict(predictor=method,horizon_s=h,FDE_m=mean,ci_low=lo,ci_high=hi))
    dump_csv(out/'data/prediction-summary.csv',prediction_summary)
    # Export the model selected by VALIDATION reward, never by test performance.
    best_index=int(np.argmax([max(x['validation_reward'] for x in logs if x['seed']==s) for s in args.seeds]))
    chosen=models[best_index];seed=args.seeds[best_index]
    weights=dict(training_seed=seed,hidden_activation='relu',features=DIM,actions=ACTIONS,parameters=[p.tolist() for p in chosen.p],simulation_only=True)
    (out/'models/browser-model.json').write_text(json.dumps(weights))
    # First held-out episode is predetermined, not selected for a favorable result.
    ep=test[0];env=Env(ep);replay=[]
    for step in range(ep.steps):
        s,mask=env.observation();q=chosen.forward(s);action=int(np.argmax(np.where(mask,q,-1e9)))
        _,_,_,_,row=env.step(action)
        j=int(math.floor(ep.times[step]));pred=ep.positions[step];v=ep.velocity[step]
        replay.append(dict(state=s.tolist(),mask=mask.tolist(),q=q.tolist(),row=row,
          history=ep.track['points'][max(0,j-6):j+1].tolist(),position=pred.tolist(),velocity=v.tolist(),
          candidates=[dict(index=int(k),center=aps[k].tolist()) for k in ep.candidates[step]],
          forecast=(pred+np.arange(1,6)[:,None]*v).tolist()))
    (out/'data/browser-replay.json').write_text(json.dumps(dict(vehicle_id=ep.track['id'],seed=seed,radius_m=RADIUS,rows=replay),allow_nan=True).replace('NaN','null'))
    print(json.dumps(dict(summary=summary,paired=paired,prediction=prediction_summary,export_seed=seed)),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--trace-root',default='MunichIoT-main')
    p.add_argument('--manifest',default=str(ROOT/'data/source-manifest.csv'))
    p.add_argument('--output',default=str(ROOT))
    p.add_argument('--episodes',type=int,default=240)
    p.add_argument('--seeds',type=int,nargs='+',default=[41,42,43,44,45])
    run(p.parse_args())
