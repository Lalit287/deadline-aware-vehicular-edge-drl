#!/usr/bin/env python3
"""Figures for the edge-server selection study. Every value is read from the CSV logs written by edge.py;
nothing is generated or smoothed here except the labelled rolling mean of the training curve.
Output: <results>/figures/*.png and *.pdf."""
import argparse, csv, gzip, json
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

STUDY=Path(__file__).resolve().parents[1]
ALL=['DDQN','Earliest finish + triage','Earliest finish','Deadline best-fit','Least loaded','Fastest CPU','Dataset assignment','Random','Nearest server']
LINES=['DDQN','Earliest finish + triage','Earliest finish','Least loaded','Dataset assignment']  # at most 5 series per line chart
COLOR=dict(zip(LINES,['#2a78d6','#eb6834','#1baf7a','#eda100','#e87ba4']))  # validated categorical slots 1-5, fixed order
MARKER=dict(zip(LINES,['o','s','D','^','v']))  # secondary encoding: identity is never colour alone
STATUS={'good':'#0ca30c','critical':'#d03b3b'}
COMPONENT={'Upload (incl. waiting for the device radio)':'#008300','Waiting in the server queue':'#6250d6','Processing':'#8f8d86'}
INK,INK2,GRID,AXIS,SURFACE,NEUTRAL='#0b0b0b','#52514e','#e7e6e2','#b5b3ad','#fcfcfb','#8f8d86'
plt.rcParams.update({'font.size':9,'axes.titlesize':10,'axes.labelsize':9,'axes.edgecolor':AXIS,'axes.labelcolor':INK2,'axes.titlecolor':INK,
    'xtick.color':INK2,'ytick.color':INK2,'axes.grid':True,'grid.color':GRID,'grid.linewidth':.6,'axes.spines.top':False,'axes.spines.right':False,
    'figure.facecolor':SURFACE,'axes.facecolor':SURFACE,'savefig.facecolor':SURFACE,'legend.frameon':False,'lines.linewidth':1.6,'lines.markersize':5.5,
    'text.color':INK,'axes.axisbelow':True})

def rows(path):
    with (gzip.open(path,'rt') if str(path).endswith('.gz') else open(path)) as f:return list(csv.DictReader(f))

def load_summary(path):
    return {(r['policy'],float(r['arrival_rate_per_s']),r['metric']):tuple(float(r[k]) for k in ('mean','ci_low','ci_high')) for r in rows(path)}

def save(fig,out,name):
    fig.savefig(out/f'{name}.png',dpi=200,bbox_inches='tight');fig.savefig(out/f'{name}.pdf',bbox_inches='tight');plt.close(fig)

def legend(fig,n=5):
    h,l=fig.axes[0].get_legend_handles_labels();fig.tight_layout(rect=(0,.09,1,1));fig.legend(h,l,loc='lower center',ncol=n,bbox_to_anchor=(.5,0.))

def line(ax,rates,S,metric,policy,scale=1.):
    m=[S[(policy,r,metric)] for r in rates];y=np.array([a[0] for a in m])*scale;err=np.array([[a[0]-a[1],a[2]-a[0]] for a in m]).T*scale
    ax.errorbar(rates,y,yerr=err,color=COLOR[policy],marker=MARKER[policy],capsize=2.5,label=policy,markeredgecolor=SURFACE,markeredgewidth=.8)

def fig_dataset(root,out):
    T=rows(root/'data/tasks.csv');info=json.loads((root/'data/dataset-summary.json').read_text())
    dl=np.array([float(t['deadline_s']) for t in T])*1e3;best=np.array([float(t['idle_best_completion_s']) for t in T])*1e3;ok=np.array([t['feasible_on_idle_system']=='1' for t in T])
    fig,ax=plt.subplots(figsize=(6.4,4.4));lim=[min(best.min(),dl.min())*.8,max(best.max(),dl.max())*1.2]
    ax.plot(lim,lim,color=INK2,lw=.9,ls='--',zorder=1);ax.text(lim[0]*1.5,lim[0]*1.5*1.3,'completion = deadline',rotation=33,color=INK2,fontsize=8,ha='left',va='bottom')
    for mask,c,lab in [(ok,STATUS['good'],f'Can meet its deadline on an idle system ({ok.sum()} tasks)'),(~ok,STATUS['critical'],f'Cannot, even on an idle system ({(~ok).sum()} tasks)')]:
        ax.scatter(dl[mask],best[mask],s=16,color=c,edgecolor=SURFACE,linewidth=.6,label=lab,zorder=2)
    ax.set_xscale('log');ax.set_yscale('log');ax.set_xlim(lim);ax.set_ylim(lim)
    ax.set_xlabel('Task deadline (ms, read from the dataset)');ax.set_ylabel('Best possible completion time on an idle system (ms)')
    ax.set_title(f"All {info['tasks']} tasks: {info['feasible_on_idle_system_pct']:.1f}% can meet their deadline at all",loc='left')
    h,l=ax.get_legend_handles_labels();fig.tight_layout(rect=(0,.1,1,1));fig.legend(h,l,loc='lower center',ncol=1,bbox_to_anchor=(.5,0.));save(fig,out,'01_dataset_feasibility')

def fig_training(root,out):
    tr=rows(root/'data/training.csv');va=rows(root/'data/validation.csv');seeds=sorted({r['seed'] for r in tr})
    fig,axes=plt.subplots(1,2,figsize=(10,3.4),sharey=True)
    for s,m in zip(seeds,['o','s','D']):
        e=np.array([int(r['episode']) for r in tr if r['seed']==s]);y=np.array([float(r['success_pct']) for r in tr if r['seed']==s]);k=10
        roll=np.convolve(y,np.ones(k)/k,mode='valid');axes[0].plot(e[k-1:],roll,color=COLOR['DDQN'],lw=1.2,alpha=.35+.25*seeds.index(s),label=f'seed {s}')
        ve=[int(r['episode']) for r in va if r['seed']==s];vy=[float(r['validation_success_pct']) for r in va if r['seed']==s]
        axes[1].plot(ve,vy,color=COLOR['DDQN'],marker=m,alpha=.35+.25*seeds.index(s),markeredgecolor=SURFACE,label=f'seed {s}')
    axes[0].set_title('Training episodes (10-episode rolling mean; exploration decays to 5%)',loc='left',fontsize=9)
    axes[1].set_title('Validation tasks, all arrival rates (best checkpoint kept)',loc='left',fontsize=9)
    for ax in axes:ax.set_xlabel('Training episode');ax.legend(loc='lower right')
    axes[0].set_ylabel('Tasks finished before deadline (%)');fig.tight_layout();save(fig,out,'02_training')

def fig_load(root,out,S,rates):
    fig,ax=plt.subplots(figsize=(7.2,4.4))
    feas=[S[('Random',r,'feasible_task_pct')][0] for r in rates];ax.plot(rates,feas,color=INK2,ls='--',lw=1.,label='Upper limit: feasible on an idle system')
    for p in LINES:line(ax,rates,S,'success_pct',p)
    ax.set_xlabel('Task arrival rate (tasks per second, all devices together)');ax.set_ylabel('Tasks finished before deadline (%)')
    ax.set_title('On-time tasks as load grows (held-out test tasks, 95% CI)',loc='left');ax.set_ylim(0,100);ax.set_xticks(rates)
    h,l=ax.get_legend_handles_labels();fig.tight_layout(rect=(0,.13,1,1));fig.legend(h,l,loc='lower center',ncol=3,bbox_to_anchor=(.5,0.))
    save(fig,out,'03_on_time_vs_load')

def fig_headline(root,out,S,rate):
    order=sorted(ALL,key=lambda p:S[(p,rate,'success_pct')][0]);m=[S[(p,rate,'success_pct')] for p in order]
    fig,ax=plt.subplots(figsize=(7,3.8));y=np.arange(len(order))
    ax.barh(y,[a[0] for a in m],height=.6,color=[COLOR['DDQN'] if p=='DDQN' else NEUTRAL for p in order],edgecolor=SURFACE,linewidth=2)
    ax.errorbar([a[0] for a in m],y,xerr=np.array([[a[0]-a[1],a[2]-a[0]] for a in m]).T,fmt='none',ecolor=INK,capsize=2.5,lw=.9)
    for i,a in enumerate(m):ax.text(a[2]+1,i,f'{a[0]:.1f}%',va='center',fontsize=8,color=INK)
    ax.set_yticks(y,order);ax.set_xlim(0,100);ax.grid(axis='y',visible=False);ax.set_xlabel('Tasks finished before deadline (%)')
    ax.axvline(S[('Random',rate,'feasible_task_pct')][0],color=INK2,ls='--',lw=.9);ax.text(S[('Random',rate,'feasible_task_pct')][0]+1,-.6,'feasible on\nidle system',ha='left',va='bottom',fontsize=7.5,color=INK2)
    ax.set_title(f'All policies at {rate:g} tasks/s (held-out test tasks, 95% CI)',loc='left');fig.tight_layout();save(fig,out,'04_policies_at_headline_load')

def fig_paired(root,out,rates):
    D=rows(root/'data/paired-differences.csv');fig,ax=plt.subplots(figsize=(7,3.8))
    for p in ['Earliest finish + triage','Earliest finish','Least loaded']:
        m=[next(d for d in D if d['versus']==p and float(d['arrival_rate_per_s'])==r) for r in rates];y=np.array([float(d['mean_difference']) for d in m])
        err=np.array([[float(d['mean_difference'])-float(d['ci_low']),float(d['ci_high'])-float(d['mean_difference'])] for d in m]).T
        ax.errorbar(rates,y,yerr=err,color=COLOR[p],marker=MARKER[p],capsize=2.5,label=f'DDQN minus {p}',markeredgecolor=SURFACE,markeredgewidth=.8)
    ax.axhline(0,color=INK,lw=.8);ax.set_xticks(rates);ax.set_xlabel('Task arrival rate (tasks per second)');ax.set_ylabel('Difference in on-time tasks (percentage points)')
    ax.set_title('DDQN gain over the strongest rules (same test tasks and arrivals, 95% CI)',loc='left');legend(fig,3);save(fig,out,'05_ddqn_gain')

def fig_usage(root,out,rate,info):
    U=rows(root/'data/server-usage.csv');srv=info['server_table'];order=sorted(range(len(srv)),key=lambda j:(srv[j]['site'],-srv[j]['cpu_mips']))
    pols=['DDQN','Earliest finish + triage','Earliest finish','Dataset assignment'];fig,axes=plt.subplots(4,1,figsize=(9,8),sharex=True,sharey=True)
    for ax,p in zip(axes,pols):
        c=defaultdict(float)
        for u in U:
            if u['policy']==p and float(u['arrival_rate_per_s'])==rate:c[int(u['server'])]+=int(u['subtasks'])
        tot=sum(c.values());y=[100*c[j]/tot for j in order]
        ax.bar(range(len(order)),y,width=.7,color=COLOR[p],edgecolor=SURFACE,linewidth=2);ax.set_title(p,loc='left',fontsize=9);ax.grid(axis='x',visible=False)
        for b in [i+.5 for i in range(len(order)-1) if srv[order[i]]['site']!=srv[order[i+1]]['site']]:ax.axvline(b,color=AXIS,lw=.8)
    axes[1].set_ylabel('Share of subtasks sent to the server (%)')
    axes[-1].set_xticks(range(len(order)),[f"{srv[j]['cpu_mips']:.1f}" for j in order],fontsize=7.5)
    axes[-1].set_xlabel('Edge server, labelled by CPU speed (MIPS); grouped by site 1-4 (vertical lines), fastest first')
    fig.suptitle(f'Where each policy sends work at {rate:g} tasks/s',x=.01,ha='left',fontsize=10);fig.tight_layout();save(fig,out,'06_server_usage')

def fig_breakdown(root,out,S,rate):
    pols=[p for p in ALL if not np.isnan(S.get((p,rate,'mean_upload_s'),(np.nan,))[0])];fig,ax=plt.subplots(figsize=(7.5,3.8));y=np.arange(len(pols))
    left=np.zeros(len(pols))
    for (lab,c),m in zip(COMPONENT.items(),['mean_upload_s','mean_queue_wait_s','mean_processing_s']):
        v=np.array([S[(p,rate,m)][0] for p in pols])*1e3;ax.barh(y,v,left=left,height=.6,color=c,edgecolor=SURFACE,linewidth=2,label=lab);left+=v
    ax.set_yticks(y,pols);ax.invert_yaxis();ax.grid(axis='y',visible=False);ax.set_xlabel('Mean time per subtask of on-time tasks (ms)')
    ax.set_title(f'Where the time goes for tasks that met their deadline ({rate:g} tasks/s)',loc='left');legend(fig,3);save(fig,out,'07_time_breakdown')

def fig_resources(root,out,S,rates):
    fig,axes=plt.subplots(1,2,figsize=(10,3.6))
    for p in LINES:line(axes[0],rates,S,'mean_server_utilisation',p,100.);line(axes[1],rates,S,'wasted_work_pct',p)
    axes[0].set_title('Mean server CPU utilisation',loc='left');axes[0].set_ylabel('CPU busy (%)')
    axes[1].set_title('CPU time spent on tasks that still missed their deadline',loc='left');axes[1].set_ylabel('Share of CPU time (%)')
    for ax in axes:ax.set_xlabel('Task arrival rate (tasks per second)');ax.set_xticks(rates);ax.set_ylim(bottom=0)
    legend(fig,5);save(fig,out,'08_resources')

def fig_sensitivity(root,out,rate,extra):
    panels=[('Default: sizes in megabits, deadlines in ms',root)]+[(l,Path(p)) for l,p in extra]
    panels=[(l,p) for l,p in panels if (p/'data/summary.csv').exists()]
    if len(panels)<2:return
    fig,axes=plt.subplots(1,len(panels),figsize=(4*len(panels),3.8),sharey=True)
    for ax,(lab,p) in zip(axes,panels):
        S=load_summary(p/'data/summary.csv');m=[S[(q,rate,'success_pct')][0] for q in ALL];y=np.arange(len(ALL))
        ax.barh(y,m,height=.6,color=[COLOR['DDQN'] if q=='DDQN' else NEUTRAL for q in ALL],edgecolor=SURFACE,linewidth=2)
        for i,v in enumerate(m):ax.text(v+1.5,i,f'{v:.1f}%',va='center',fontsize=7.5)
        f=S[('Random',rate,'feasible_task_pct')][0];ax.axvline(f,color=INK2,ls='--',lw=.9)
        ax.set_title(f'{lab}\n(feasible on idle system: {f:.1f}%)',loc='left',fontsize=8.5);ax.set_xlim(0,115);ax.grid(axis='y',visible=False);ax.set_xlabel('On time (%)')
    axes[0].set_yticks(np.arange(len(ALL)),ALL);axes[0].invert_yaxis()
    fig.suptitle(f'Effect of the unit assumptions at {rate:g} tasks/s (DDQN trained once, under the default)',x=.01,ha='left',fontsize=10)
    fig.tight_layout();save(fig,out,'09_unit_sensitivity')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--results',default=str(STUDY/'results'/'main'))
    p.add_argument('--sensitivity',nargs=2,action='append',default=[],metavar=('LABEL','FOLDER'),help='extra results folder evaluated under other units')
    a=p.parse_args();root=Path(a.results);out=root/'figures';out.mkdir(exist_ok=True)
    cfg=json.loads((root/'data/config-used.json').read_text());rates=[float(r) for r in cfg['workload']['arrival_rate_sweep_per_s']]
    rate=float(cfg['workload']['headline_arrival_rate_per_s']);S=load_summary(root/'data/summary.csv');info=json.loads((root/'data/dataset-summary.json').read_text())
    fig_dataset(root,out);fig_training(root,out);fig_load(root,out,S,rates);fig_headline(root,out,S,rate);fig_paired(root,out,rates)
    fig_usage(root,out,rate,info);fig_breakdown(root,out,S,rate);fig_resources(root,out,S,rates);fig_sensitivity(root,out,rate,a.sensitivity)
    print(f'figures written to {out}')
