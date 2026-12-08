#!/usr/bin/env python3
"""Plot measured PK storage/acquisition and optional serving latency ablation.
Run from repository root. Missing serving measurements are never synthesized.
"""
from pathlib import Path
import csv
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

RUNS = {
    'NanoGPT': 'pk_loading_nano_gpt_2_layers_32_embd_20261207_205826_877863',
    'ResNet20': 'pk_loading_resnet20_cifar100_20261208_064442_539089',
    'MobileNetV1': 'pk_loading_mobilenetv1_cifar10_20261208_110208_542800',
}
REPS = ['full', 'reduced', 'compact']
LABELS = ['Full', 'Reduced', 'ZkServe (Compact)']
COLORS = ['#858585', '#C19A58', '#246D83']
HATCHES = ['///', '\\\\', '']
STAGES = ['Download', 'Deserialize + other', 'Reconstruct']
STAGE_COLORS = ['#7399B5', '#B9BDC2', '#C19A58']

# Optional end-to-end ablation: mean proof-delivery latency (s) at R8.
# Use identical four-node settings except for PK representation.
# A list of independent trial means enables sample SD error bars.
LATENCY = {
    'NanoGPT': {'full': None, 'compact': None},
    'ResNet20': {'full': None, 'compact': None},
    'MobileNetV1': {'full': None, 'compact': None},
}

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,
    'axes.labelsize':8,'axes.titlesize':8,'xtick.labelsize':7,
    'ytick.labelsize':7,'legend.fontsize':7,'axes.linewidth':.65,
    'axes.spines.top':False,'axes.spines.right':False,
    'pdf.fonttype':42,'ps.fonttype':42,'hatch.linewidth':.5})

def load(root):
    data = {}
    for model, run in RUNS.items():
        p = root / run / 'model_statistics.csv'
        with p.open(newline='') as f:
            rows = list(csv.DictReader(f))
        if len(rows) != 3 or {r['representation'] for r in rows} != set(REPS):
            raise ValueError(f'Unexpected representation rows: {p}')
        for r in rows:
            if (r['status'] != 'completed' or r['completed_repeats'] != r['expected_repeats']
                or r['aggregation'] != 'sum_unique_keys'):
                raise ValueError(f'Incomplete or incompatible result: {p}')
        if len({r['unique_keys'] for r in rows}) != 1:
            raise ValueError(f'Inconsistent key counts: {p}')
        data[model] = {r['representation']:r for r in rows}
    return data

def style(ax):
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#D9D9D9',linewidth=.5)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.set_ylim(bottom=0)
    ax.tick_params(length=2.5,pad=2)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('experiments/runs'))
    p.add_argument('--output',type=Path,default=Path('figures/eval_ccgrid/figures'))
    p.add_argument('--include-latency',action='store_true',help='Include optional R8 latency panel; missing entries marked N/M', default=True)
    args=p.parse_args()
    data=load(args.root)
    models=list(RUNS)
    x=np.arange(len(models)); w=.24
    def vals(rep,field):
        return np.array([float(data[m][rep][field]) for m in models])
    fig, axes=plt.subplots(1,3 if args.include_latency else 2,figsize=(7.16,2.35))
    ax=axes[0]
    for j,rep in enumerate(REPS):
        ax.bar(x+(j-1)*w,vals(rep,'size_gib_mean'),w*.92,color=COLORS[j],
               hatch=HATCHES[j],edgecolor='#333333',linewidth=.4,label=LABELS[j])
    ax.set_ylabel('Aggregate PK size (GiB)'); ax.set_title('(a) Storage footprint')
    ax.set_xticks(x,models); style(ax)
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1.17),ncol=1 if args.include_latency else 3,
              frameon=False,columnspacing=.65,handlelength=1.2,fontsize=6.5)
    ax=axes[1]
    for j,rep in enumerate(REPS):
        pos=x+(j-1)*w
        stages=[vals(rep,'transfer_s_mean'),vals(rep,'deserialize_s_mean')+vals(rep,'materialization_other_s_mean'),vals(rep,'reconstruct_s_mean')]
        bottom=np.zeros(len(models))
        for stage,color in zip(stages,STAGE_COLORS):
            ax.bar(pos,stage,w*.92,bottom=bottom,color=color,hatch=HATCHES[j],edgecolor='#333333',linewidth=.4)
            bottom+=stage
        total=vals(rep,'loading_s_mean'); sd=vals(rep,'loading_s_std')
        if not np.allclose(total,bottom,rtol=1e-6,atol=1e-4):
            raise ValueError('Acquisition breakdown does not sum to measured total')
        ax.errorbar(pos,total,yerr=sd,fmt='none',ecolor='#333333',elinewidth=.65,capsize=1.5)
        for xx,yy,ss in zip(pos,total,sd):
            ax.annotate(['F','R','Z'][j],(xx,yy+ss),xytext=(0,3),textcoords='offset points',ha='center',fontsize=6)
    ax.set_ylabel('Cumulative acquisition (s)'); ax.set_title('(b) Key acquisition')
    ax.set_xticks(x,models); style(ax); ax.set_ylim(top=ax.get_ylim()[1]*1.12)
    ax.legend(handles=[Patch(facecolor=c,edgecolor='#333333',linewidth=.4,label=l) for c,l in zip(STAGE_COLORS,STAGES)],
              loc='lower center',bbox_to_anchor=(.5,1.17),ncol=1 if args.include_latency else 3,frameon=False,columnspacing=.65,handlelength=1.2,fontsize=6.5)
    if args.include_latency:
        ax=axes[2]
        for j,rep in enumerate(['full','compact']):
            for i,m in enumerate(models):
                pos=i+(j-.5)*.32; cell=LATENCY[m][rep]
                if cell is None or isinstance(cell,str):
                    ax.text(pos,.03,'N/M' if cell is None else cell,rotation=90,ha='center',va='bottom',fontsize=6,transform=ax.get_xaxis_transform()); continue
                a=np.asarray(cell,dtype=float).reshape(-1)
                if not len(a) or not np.all(np.isfinite(a)) or np.any(a<=0): raise ValueError('Invalid latency')
                ax.bar(pos,a.mean(),.29,yerr=a.std(ddof=1) if len(a)>1 else None,capsize=1.5,color=COLORS[0 if j==0 else 2],edgecolor='#333333',linewidth=.4,hatch=HATCHES[0 if j==0 else 2])
        ax.set_xticks(x,models); ax.set_xlim(-.55,len(models)-.45); style(ax)
        ax.set_ylabel('Mean request latency (s)'); ax.set_title('(c) Serving latency (R8)')
        ax.legend(handles=[Patch(facecolor=COLORS[i],hatch=HATCHES[i],label=l) for i,l in [(0,'ZkServe (Full)'),(2,'ZkServe (Compact)')]],loc='lower center',bbox_to_anchor=(.5,1.17),frameon=False,fontsize=6.5)
        for a in axes: a.set_xticks(x,['NanoGPT','ResNet20','MobileNetV1'],rotation=20,ha='right')
    fig.subplots_adjust(left=.09,right=.99,bottom=.22 if args.include_latency else .15,top=.64 if args.include_latency else .75,wspace=.48 if args.include_latency else .35)
    args.output.mkdir(parents=True,exist_ok=True)
    for ext in ['pdf','png']:
        path=args.output/f'key_materialization.{ext}'
        fig.savefig(path,dpi=300,facecolor='white'); print(f'Saved {path}')
    plt.close(fig)
    for m in models:
        f,c=data[m]['full'],data[m]['compact']
        fs,cs=float(f['size_gib_mean']),float(c['size_gib_mean'])
        ft,ct=float(f['loading_s_mean']),float(c['loading_s_mean'])
        print(f'{m}: storage reduction {fs/cs:.2f}x; acquisition reduction {100*(1-ct/ft):.1f}%')

if __name__=='__main__':
    main()
