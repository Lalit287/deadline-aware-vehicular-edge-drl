#!/usr/bin/env python3
"""Paper figures from results/paper/data (written by paper.py). Values are read from the CSV logs only.
Sized for one IEEE column (3.5 in). Output: results/paper/figures/*.pdf and *.png."""
import argparse, csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SLOTS=['#2a78d6','#eb6834','#1baf7a','#eda100','#e87ba4']  # validated categorical slots 1-5, assigned in order per chart
MARKERS=['o','s','D','^','v']
INK,INK2,GRID,AXIS,SURFACE,NEUTRAL='#0b0b0b','#52514e','#e7e6e2','#b5b3ad','#ffffff','#8f8d86'
plt.rcParams.update({'font.size':7.5,'axes.titlesize':8,'axes.labelsize':7.5,'axes.edgecolor':AXIS,'axes.labelcolor':INK2,'xtick.color':INK2,
    'ytick.color':INK2,'axes.grid':True,'grid.color':GRID,'grid.linewidth':.5,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':SURFACE,
    'axes.facecolor':SURFACE,'savefig.facecolor':SURFACE,'legend.frameon':False,'legend.fontsize':6.8,'lines.linewidth':1.3,'lines.markersize':4.2,
    'text.color':INK,'axes.axisbelow':True,'font.family':'serif'})

def rows(p):
    with open(p) as f:return list(csv.DictReader(f))

def save(fig,out,name):
    fig.savefig(out/f'{name}.pdf',bbox_inches='tight');fig.savefig(out/f'{name}.png',dpi=300,bbox_inches='tight');plt.close(fig)

def series(ax,S,tag,policies,rates,labels=None):
    for i,p in enumerate(policies):
        m=[S[(tag,p,r)] for r in rates];y=np.array([a[0] for a in m]);err=np.array([[a[0]-a[1],a[2]-a[0]] for a in m]).T
        ax.errorbar(rates,y,yerr=err,color=SLOTS[i],marker=MARKERS[i],capsize=1.8,label=(labels or {}).get(p,p),markeredgecolor=SURFACE,markeredgewidth=.6)

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--results',default=str(Path(__file__).resolve().parents[1]/'results'/'paper'));a=a.parse_args()
    root=Path(a.results);out=root/'figures';out.mkdir(exist_ok=True)
    S={(r['experiment'],r['policy'],float(r['arrival_rate_per_s'])):(float(r['mean']),float(r['ci_low']),float(r['ci_high']))
       for r in rows(root/'data/summary.csv') if r['metric']=='success_pct'}
    F={(r['experiment'],r['policy'],float(r['arrival_rate_per_s'])):float(r['mean']) for r in rows(root/'data/summary.csv') if r['metric']=='feasible_task_pct'}
    rates=sorted({k[2] for k in S if k[0]=='main'});head=50.

    # 1. DRL agents vs the strongest rule across load
    fig,ax=plt.subplots(figsize=(3.5,2.5))
    ax.plot(rates,[F[('main','Earliest finish',r)] for r in rates],color=INK2,ls='--',lw=.8,label='Feasible on idle system')
    series(ax,S,'main',['Double DQN (ours)','PPO (same features)','DQN (same features)','DQN, one output per server','Earliest finish'],rates,
           {'Double DQN (ours)':'Double DQN, server scoring (ours)','PPO (same features)':'PPO, server scoring','DQN (same features)':'DQN, server scoring',
            'DQN, one output per server':'DQN, one output per server'})
    ax.set_xlabel('Arrival rate (tasks/s)');ax.set_ylabel('On time (%)');ax.set_xticks(rates);ax.set_ylim(45,88)  # zoomed: all series lie in 50-85%
    h,l=ax.get_legend_handles_labels();fig.tight_layout(rect=(0,.25,1,1));fig.legend(h,l,loc='lower center',ncol=2,bbox_to_anchor=(.5,0.));save(fig,out,'fig_agents')

    # 2. feature ablation at the headline rate
    pol=['Double DQN (ours)','w/o load features','w/o finish-time estimates','w/o deadline features','Earliest finish']
    m=[S[('main',p,head)] for p in pol];y=np.arange(len(pol))
    fig,ax=plt.subplots(figsize=(3.5,1.9))
    ax.barh(y,[v[0] for v in m],height=.6,color=[SLOTS[0]]+[NEUTRAL]*3+['#d0cec7'],edgecolor=SURFACE,linewidth=1.5)
    ax.errorbar([v[0] for v in m],y,xerr=np.array([[v[0]-v[1],v[2]-v[0]] for v in m]).T,fmt='none',ecolor=INK,capsize=2,lw=.7)
    for i,v in enumerate(m):ax.text(v[2]+.6,i,f'{v[0]:.1f}%',va='center',fontsize=6.8)
    lo=min(v[1] for v in m)-6;ax.set_xlim(lo,max(v[2] for v in m)+6);ax.set_yticks(y,['Full model (ours)']+pol[1:4]+['Earliest finish (rule)']);ax.invert_yaxis()
    ax.grid(axis='y',visible=False);ax.set_xlabel(f'On time at {head:g} tasks/s (%)');fig.tight_layout();save(fig,out,'fig_ablation')

    # 3. delayed status reports at the headline rate
    tags=sorted({k[0] for k in S if k[0].startswith('stale-')},key=lambda t:int(t[6:-2]));periods=[int(t[6:-2]) for t in tags]
    fig,ax=plt.subplots(figsize=(3.5,2.6))
    S2={(p,T):S[(t,p,head)] for t,T in zip(tags,periods) for p in ['Double DQN (ours)','Double DQN trained with 100 ms reports','Earliest finish','Earliest finish + triage']}
    series(ax,{('x',p,T):v for (p,T),v in S2.items()},'x',['Double DQN (ours)','Double DQN trained with 100 ms reports','Earliest finish','Earliest finish + triage'],periods,
           {'Double DQN (ours)':'Double DQN (trained on exact state)','Double DQN trained with 100 ms reports':'Double DQN (trained with 100 ms reports)'})
    ax.set_xlabel('Server status report period (ms)');ax.set_ylabel('On time (%)');ax.set_xticks(periods)
    h,l=ax.get_legend_handles_labels();fig.tight_layout(rect=(0,.22,1,1));fig.legend(h,l,loc='lower center',ncol=2,bbox_to_anchor=(.5,0.));save(fig,out,'fig_status_delay')
    print(f'figures written to {out}')
