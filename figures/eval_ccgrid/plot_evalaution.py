#!/usr/bin/env python3
"""ZkServe / CCGrid figure templates. Requires numpy and matplotlib.

All example numbers and timelines below are SYNTHETIC, not research results.
Replace the DATA section with your measurements, then set SYNTHETIC = False.
Until then, figures carry a synthetic label and default to synthetic_figures/.

Run: python plot_evaluation.py
     python plot_evaluation.py --figure 9 --format pdf
     python plot_evaluation.py --output figures --format both

Data convention: each scalar is a single observation (no error bar); a list
of scalars in one cell represents independent repetitions (mean +/- sample SD).
None = not measured; 'OOM', 'FAIL', 'TIMEOUT' = unsuccessful configuration.
Do not discard failed trials to compute a successful-run-only average.
All durations in seconds, memory and sizes in GiB, bandwidth in GiB/s.
"""
from pathlib import Path
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

# ========================== DATA: EDIT HERE ==========================
SYNTHETIC = False
MODELS = ['NanoGPT', 'ResNet20', 'MobileNetV1', 'VAE Decoder']
SYSTEMS = ['EZKL', 'EZKL (Parallel)', 'zkComposer*', 'ZkServe']
BURSTS = [1, 2, 4, 8]
NODES = [1, 2, 4, 8]
# F6: each row follows BURSTS. Latency is per-trial median request latency
# to completion of all proofs. Throughput is completed requests/hour,
# calculated per trial from actual campaign duration, including failures.
# The examples are illustrative, not estimates of EC2 feasibility.
SERVING = {
    'NanoGPT': {
        'latency': [[ 'OOM']*4, [704.12,913.77,1437.76,2890.58], [420,460,620,1100], [300,340,450,750]],
        'throughput': [['OOM']*4, [5.11,6.66,8.01,8.33], [8.3,14,19,21], [12,20,27,33]],
    },
    'ResNet20': {
        'latency': [['OOM']*4, [230,270,410,690], [200,240,350,620], [180,210,290,490]],
        'throughput': [['OOM']*4, [15,24,31,35], [18,27,36,40], [20,31,43,49]],
    },
    'MobileNetV1': {
        'latency': [['OOM']*4, [420,480,690,1220], [460,520,770,1390], [350,400,560,960]],
        'throughput': [['OOM']*4, [8.5,14,19,21], [7.8,12,16,18], [10,17,24,27]],
    },
    'VAE Decoder': {
        'latency': [[330,340,355,660], [160,190,300,550], [180,220,320,590], [140,160,250,430]],
        'throughput': [[10.8,20,39,40], [22,33,40,46], [20,29,36,43], [25,39,49,57]],
    },
}
# F7: fixed burst of 8; scaled burst of 2 requests per node.
# One representative workload; change label and numbers as necessary.
SCALING_MODEL = 'ResNet20'
SCALING = {
    'EZKL (Parallel)': {'makespan': [2400,1300,770,460], 'throughput': [10,18,35,62], 'latency': [550,560,570,620]},
    'ZkServe': {'makespan': [2100,1100,590,350], 'throughput': [13,24,49,82], 'latency': [410,420,490,520]},
}
# F8: single-node. Fixed thread count per process for this concurrency sweep.
CONCURRENCY = [1, 2, 4, 8]
CONCURRENCY_MODEL = 'NanoGPT'
CONCURRENCY_DATA = {'makespan': [3600,2350,1900,2020],
                    'cpu': [39,65,88,92], 'rss': [28,42,58,87]}
MEMORY_BUDGETS = [32,64,128]
ADMISSION = {'Fixed-2': [5.4,6.8,6.9], 'Fixed-4': ['OOM',7.4,7.8],
             'Fixed-8': ['OOM', 'OOM',8.0], 'ZkServe': [6.7,8.0,8.2]}
# F9: same circuit across representations. Independent bandwidth trials
# should measure actual remote transfer + local materialization (not proxies).
PK_MODEL = 'NanoGPT (monolithic)'
REPRESENTATIONS = ['Full', 'Reduced', 'Compact']
PK_SIZE = [150,35,15]
PK_DESERIALIZE = [85,25,18]
PK_RECONSTRUCT = [0,150,185]
PK_BANDWIDTH = [0.25,0.5,1.0,2.0,3.0]
# Optional observed acquisition time at each bandwidth. None = no measurement.
PK_OBSERVED = {'Full': [690,390,239,160,137], 'Reduced': [318,247,210,193,187],
               'Compact': [267,234,219,211,208]}
# F10: representative event traces, same time origin and units for both modes.
# Each tuple = (lane, start_s, end_s). Use measured coordinator-clock events
# or synchronized worker clocks, not incomparable machine-local timestamps.
PIPE_LANES = ['Preparation','Prover 1','Prover 2','Verification']
PIPE_TRACES = {
    'Batch': [(0,0,60),(1,60,115),(1,115,160),(2,60,112),(2,112,155),(3,160,190)],
    'Pipelined': [(0,0,60),(1,15,70),(1,70,115),(2,30,82),(2,82,125),(3,70,78),(3,82,90),(3,115,123),(3,125,131)],
}
PIPE_CONFIGS = ['Batch','Witness only','Verify only','Both']
# This figure intentionally includes verification in the latency metric.
PIPE_LATENCY = {'NanoGPT': [190,155,170,131], 'VAE Decoder': [155,130,142,117]}
# F11: original and optimized models; same hardware, valid proof semantics.
TELE_CONFIGS = ['EZKL','ZkServe']
TELE_LATENCY = {'Original': [450,180], 'TeleSparse': [260,125]}
TELE_THROUGHPUT = {'Original': [8,20], 'TeleSparse': [13,28]}
# ======================== END OF DATA SECTION ========================

# IEEE-ish dimensions in inches; preserve legibility when included in LaTeX.
FULL, COLUMN = 7.16, 3.45
COLORS = ['#858585','#7399B5','#C19A58','#246D83']
HATCHES = ['///','', '\\\\', '']
STYLE = dict(zip(SYSTEMS, zip(COLORS,HATCHES)))
STYLE.update({'Fixed-2':('#B8B8B8','///'), 'Fixed-4':('#858585',''),
              'Fixed-8':('#C19A58','\\\\'), 'Full':('#858585','///'),
              'Reduced':('#C19A58','\\\\'), 'Compact':('#246D83',''),
              'Original':('#858585','///'), 'TeleSparse':('#246D83','')})
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,
    'axes.labelsize':8,'axes.titlesize':8,'axes.linewidth':0.65,
    'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7,
    'xtick.major.width':0.6,'ytick.major.width':0.6,
    'pdf.fonttype':42,'ps.fonttype':42,'hatch.linewidth':0.55,
    'savefig.dpi':300,'axes.spines.top':False,'axes.spines.right':False})


def stats(cell):
    """Return mean, SD, status. Missing and unsuccessful cells stay missing."""
    if cell is None: return np.nan, 0., 'N/M'
    if isinstance(cell,str): return np.nan, 0., cell
    a = np.asarray(cell,dtype=float).reshape(-1)
    if not len(a) or not np.all(np.isfinite(a)) or np.any(a < 0):
        raise ValueError(f'Invalid observation: {cell!r}')
    return float(a.mean()), float(a.std(ddof=1)) if len(a)>1 else 0., ''


def axes_style(ax):
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#D9D9D9',linewidth=.5)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.set_ylim(bottom=0)
    
    ax.tick_params(length=2.5,pad=2)


def grouped(ax, categories, series, ylabel=None, width=.79):
    x=np.arange(len(categories)); n=len(series); w=width/n
    failures=[]
    for j,(name,cells) in enumerate(series.items()):
        if len(cells)!=len(categories): raise ValueError(f'{name}: wrong number of cells')
        pos=x+(j-(n-1)/2)*w
        vals=[stats(c) for c in cells]
        c,h=STYLE.get(name,(COLORS[j%len(COLORS)],HATCHES[j%len(HATCHES)]))
        for p,(v,e,status) in zip(pos,vals):
            if status: failures.append((p,status)); continue
            ax.bar(p,v,w*.92,color=c,hatch=h,edgecolor='#333333',linewidth=.4,
                   yerr=e if e else None,error_kw={'elinewidth':.65,'capsize':1.5,'capthick':.65})
    axes_style(ax); ax.margins(x=.04)
    ax.set_xticks(x,categories)
    if ylabel: ax.set_ylabel(ylabel)
    for p,status in failures:
        ax.text(p,.025,status,rotation=90,ha='center',va='bottom',fontsize=5.5,
                color='#555555',transform=ax.get_xaxis_transform())


def legend(fig,names,top=.99,ncol=None):
    handles=[Patch(facecolor=STYLE[n][0],hatch=STYLE[n][1],edgecolor='#333333',linewidth=.4,label=n) for n in names]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,top),ncol=ncol or len(names),frameon=False,columnspacing=1.0,handlelength=1.5)


def line(ax,x,cells,name,color,marker='o',linestyle='-'):
    z=[stats(c) for c in cells]; y=np.array([a[0] for a in z]); e=np.array([a[1] for a in z]);
    ax.errorbar(x,y,yerr=e if np.any(e) else None,color=color,marker=marker,
                markersize=3,linewidth=1.15,linestyle=linestyle,capsize=2,label=name)
    for xx,(_,_,status) in zip(x,z):
        if status: ax.text(xx,.02,status,transform=ax.get_xaxis_transform(),ha='center',fontsize=6)
    # Scale after every series, not just the first.
    ax.set_autoscaley_on(True)
    ax.autoscale_view(scalex=False)
    axes_style(ax)


def fig6():
    fig,axs=plt.subplots(2,4,figsize=(FULL,3.05),sharex=True)
    for j,model in enumerate(MODELS):
        for i,metric in enumerate(['latency','throughput']):
            ax=axs[i,j]; grouped(ax,BURSTS,dict(zip(SYSTEMS,SERVING[model][metric])))
            if i==0: ax.set_title(model,pad=4)
            if j==0: ax.set_ylabel('Median latency (s)' if i==0 else 'Throughput (req/h)')
            if i==1: ax.set_xlabel('Requests')
    legend(fig,SYSTEMS,top=.995)
    fig.subplots_adjust(left=.09,right=.99,bottom=.17,top=.83,wspace=.43,hspace=.33)
    return fig


def fig7():
    # Weak-scaling latency remains in SCALING for reporting in the text.
    fig,axs=plt.subplots(1,2,figsize=(COLUMN,1.85))
    for ax,metric,title in zip(axs,['makespan','throughput'],['(a) Strong scaling','(b) Weak scaling']):
        for j,(name,d) in enumerate(SCALING.items()):
            line(ax,NODES,d[metric],name,STYLE[name][0],['s','o'][j])
        ax.set_xticks(NODES); ax.set_xlabel('Prover nodes'); ax.set_title(title,pad=3)
        ax.set_ylabel({'makespan':'Makespan (s)','throughput':'Throughput (req/h)'}[metric],labelpad=2)
    v=stats(SCALING['ZkServe']['throughput'][0])[0]
    axs[1].plot(NODES,v*np.array(NODES),':',color='#666666',lw=.8,label='Ideal')
    axs[1].set_autoscaley_on(True); axs[1].autoscale_view(); axs[1].set_ylim(bottom=0)
    fig.legend(handles=[Line2D([],[],color=STYLE[n][0],marker=m,lw=1,label=n,markersize=3) for n,m in zip(SCALING,['s','o'])]+[Line2D([],[],color='#666666',ls=':',lw=.8,label='Ideal')],
               loc='upper center',ncol=3,frameon=False,fontsize=6.3,columnspacing=.65,handlelength=1.2)
    fig.subplots_adjust(left=.16,right=.98,bottom=.28,top=.72,wspace=.73)
    return fig


def fig8():
    fig,axs=plt.subplots(2,2,figsize=(COLUMN,2.85))
    for ax,metric,label,title in zip(axs.flat[:3],['makespan','cpu','rss'],['Makespan (s)','Mean CPU (%)','Peak RSS (GiB)'],['(a) Concurrency','(b) CPU utilization','(c) Memory usage']):
        line(ax,CONCURRENCY,CONCURRENCY_DATA[metric],'Fixed concurrency','#246D83')
        ax.set_xticks(CONCURRENCY); ax.set_xlabel('Active job limit'); ax.set_ylabel(label); ax.set_title(title)
    axs[0,1].set_ylim(0,105)
    ax=axs[1,1]; grouped(ax,MEMORY_BUDGETS,ADMISSION,'Throughput (req/h)'); ax.set_xlabel('Budget (GiB)'); ax.set_title('(d) Admission')
    legend(fig,list(ADMISSION),top=.995,ncol=4)
    fig.subplots_adjust(left=.17,right=.97,bottom=.18,top=.83,wspace=.64,hspace=.86)
    return fig


def fig9():
    fig,axs=plt.subplots(1,3,figsize=(FULL,2.05))
    x=np.arange(3); ax=axs[0]
    for i,n in enumerate(REPRESENTATIONS):
        v,e,_=stats(PK_SIZE[i]); ax.bar(i,v,.62,color=STYLE[n][0],hatch=STYLE[n][1],edgecolor='#333333',linewidth=.5,yerr=e or None,capsize=2)
        if np.isfinite(v): ax.text(i,v+e+max(stats(z)[0] for z in PK_SIZE)*.025,f'{v:g}',ha='center',fontsize=7)
    ax.set_xticks(x,REPRESENTATIONS); ax.set_ylabel('Serialized PK (GiB)'); ax.set_title('(a) Storage footprint'); axes_style(ax); ax.margins(y=.16)
    ax=axs[1]; d=np.array([stats(z)[0] for z in PK_DESERIALIZE]); c=np.array([stats(z)[0] for z in PK_RECONSTRUCT])
    ax.bar(x,d,.62,label='Deserialize',color='#7399B5',edgecolor='#333333',linewidth=.4)
    ax.bar(x,c,.62,bottom=d,label='Reconstruct',color='#C19A58',hatch='///',edgecolor='#333333',linewidth=.4)
    ax.set_xticks(x,REPRESENTATIONS); ax.set_ylabel('Materialization (s)'); ax.set_title('(b) Local loading'); axes_style(ax); ax.legend(frameon=False,loc='upper left',fontsize=7); ax.set_ylim(0,np.nanmax(d+c)*1.35 if np.any(np.isfinite(d+c)) else 1)
    ax=axs[2]; b=np.linspace(min(PK_BANDWIDTH),max(PK_BANDWIDTH),200)
    for i,n in enumerate(REPRESENTATIONS):
        s=stats(PK_SIZE[i])[0]; col=STYLE[n][0]
        ax.plot(b,s/b+d[i]+c[i],color=col,lw=1.25,ls=['-','--','-.'][i],label=n)
        obs=PK_OBSERVED.get(n,[None]*len(PK_BANDWIDTH)); y=[stats(z)[0] for z in obs]; err=[stats(z)[1] for z in obs]
        ax.errorbar(PK_BANDWIDTH,y,yerr=err if any(err) else None,fmt=['s','^','o'][i],ms=3,color=col,ls='none',capsize=1.5)
    ax.set_xlabel('Transfer bandwidth (GiB/s)'); ax.set_ylabel('Acquisition time (s)'); ax.set_title('(c) Remote acquisition'); axes_style(ax); ax.legend(frameon=False,fontsize=6.5)
    ax.text(.98,.03,'Lines: model; markers: trials',ha='right',va='bottom',transform=ax.transAxes,fontsize=6)
    fig.subplots_adjust(left=.085,right=.99,bottom=.22,top=.85,wspace=.45)
    return fig


def fig10():
    fig=plt.figure(figsize=(COLUMN,3.65)); gs=fig.add_gridspec(3,1,height_ratios=[1,1,1.4])
    xmax=max(e for t in PIPE_TRACES.values() for _,_,e in t)
    for i,(name,events) in enumerate(PIPE_TRACES.items()):
        ax=fig.add_subplot(gs[i]); ax.set_title(f'({chr(97+i)}) {name}',loc='left',pad=2)
        for lane,start,end in events:
            if end<start: raise ValueError('Invalid event interval')
            ax.barh(lane,end-start,left=start,height=.63,color=['#C19A58','#7399B5','#7399B5','#64997E'][lane],edgecolor='#333333',linewidth=.3)
        ax.set_yticks(range(len(PIPE_LANES)),PIPE_LANES); ax.invert_yaxis(); ax.set_xlim(0,xmax*1.03)
        ax.axvline(max(e for _,_,e in events),color='#555555',ls=':',lw=.8)
        ax.grid(axis='x',alpha=.25,lw=.5); ax.set_axisbelow(True)
        if i==0: ax.tick_params(labelbottom=False)
        else: ax.set_xlabel('Elapsed time (s)')
    ax=fig.add_subplot(gs[2]); grouped(ax,PIPE_CONFIGS,PIPE_LATENCY,'Verified latency (s)'); ax.set_title('(c) Pipeline ablation',loc='left')
    ax.legend(handles=[Patch(facecolor=COLORS[j],edgecolor='#333333',hatch=HATCHES[j],label=m) for j,m in enumerate(PIPE_LATENCY)],frameon=False,fontsize=6.5,ncol=2,loc='upper right'); ax.set_ylim(0,ax.get_ylim()[1]*1.27)
    fig.subplots_adjust(left=.25,right=.98,bottom=.12,top=.94,hspace=1.0)
    return fig


def fig11():
    fig,axs=plt.subplots(1,2,figsize=(COLUMN,1.85))
    grouped(axs[0],TELE_CONFIGS,TELE_LATENCY,'Latency (s)'); axs[0].set_title('(a) Request latency')
    grouped(axs[1],TELE_CONFIGS,TELE_THROUGHPUT,'Throughput (req/h)'); axs[1].set_title('(b) Throughput')
    legend(fig,['Original','TeleSparse'],top=.995)
    fig.subplots_adjust(left=.16,right=.98,bottom=.23,top=.72,wspace=.65)
    return fig


FIGURES={6:('serving_performance',fig6),7:('distributed_scaling',fig7),
         8:('resource_admission',fig8),9:('key_materialization',fig9),
         10:('pipelined_execution',fig10),11:('telesparse',fig11)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--figure',type=int,choices=FIGURES,nargs='+',default=list(FIGURES))
    p.add_argument('--format',choices=['png','pdf','both'],default='both')
    p.add_argument('--output',type=Path,default=None)
    args=p.parse_args(); out=args.output or Path('figures/eval_ccgrid/synthetic_figures' if SYNTHETIC else 'figures/eval_ccgrid/figures'); out.mkdir(parents=True,exist_ok=True)
    if SYNTHETIC: print('WARNING: synthetic example data; do not use as experimental evidence.')
    for num in args.figure:
        name,fn=FIGURES[num]; fig=fn()
        if SYNTHETIC:
            fig.text(.99,.005,'SYNTHETIC EXAMPLE',ha='right',va='bottom',fontsize=5.8,color='#9A3939')
        for ext in (['png','pdf'] if args.format=='both' else [args.format]):
            path=out/f'{name}.{ext}'; fig.savefig(path,dpi=300,facecolor='white'); print(path)
        plt.close(fig)

if __name__=='__main__':
    main()


# 3. Replacing the data
# For example, the end-to-end performance figure uses the following structure:

# BURSTS = [1, 2, 4, 8]

# SYSTEMS = [
#     "EZKL",
#     "EZKL (Parallel)",
#     "zkComposer*",
#     "ZkServe",
# ]

# SERVING = {
#     "NanoGPT": {
#         "latency": [
#             ["OOM", "OOM", "OOM", "OOM"],
#             [350, 390, 540, 930],
#             [420, 460, 620, 1100],
#             [300, 340, 450, 750],
#         ],
#         "throughput": [
#             ["OOM", "OOM", "OOM", "OOM"],
#             [10, 17, 22, 25],
#             [8.3, 14, 19, 21],
#             [12, 20, 27, 33],
#         ],
#     },
# }