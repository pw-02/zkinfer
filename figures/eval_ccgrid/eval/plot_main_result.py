#!/usr/bin/env python3
"""Four-node serving comparison. Requires numpy and matplotlib.
Run: python plot_serving_performance.py --output figures
Edit DATA below as experiments complete. No synthetic results.
A tuple is (mean proof-delivery latency seconds, proof-delivery makespan
seconds, completed requests). None = unavailable; FAIL, OOM, TIMEOUT
are observed unsuccessful configurations. Lists of tuples are repetitions.
Only compare matching four-prover, warm-cache experiments.
"""
from pathlib import Path
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

MODELS = ['NanoGPT', 'ResNet20', 'MobileNetV1', 'MLP']
SYSTEMS = ['EZKL', 'EZKL (Parallel)', 'ZkServe']
BURSTS = [1, 2, 4, 8]
# Each row is ordered by BURSTS: [1, 2, 4, 8].
# OOM denotes configurations exceeding per-node memory capacity.
# None denotes unavailable measurements.

DATA = {
    'NanoGPT': {
        # Monolithic peak RSS: 375.62 GiB
        'EZKL': ['OOM'] * 4,
        "EZKL (Parallel)": [
            (704.117844, 704.117844, 1),
            (913.766179, 1080.635843, 2),
            (1437.760220, 1798.530033, 4),
            (2676.236872, 3276.561268, 8),
        ],
        'ZkServe': [None, None, None, None],
    },

    'ResNet20': {
        # Monolithic peak RSS: 523.00 GiB
        'EZKL': ['OOM'] * 4,
        'EZKL (Parallel)': [
            (1033.2322, 1033.2322, 1),
            (1888.686536, 1939.772106, 2),
            (3584.4982775, 3733.283899, 4),
            'FAIL',
        ],
        'ZkServe': [None, None, None, None],
    },

    'MobileNetV1': {
        # Monolithic peak RSS: 260.84 GiB
        'EZKL': ['OOM'] * 4,
        'EZKL (Parallel)': [
            (1370.745943, 1370.745943, 1),
            None,
            None,
            None,
        ],
        'ZkServe': [None, None, None, None],
    },

    'MLP': {
        # Monolithic peak RSS: not yet measured
        'EZKL': [None, None, None, None],
        'EZKL (Parallel)': [None, None, None, None],
        'ZkServe': [None, None, None, None],
    },
}
# ================================================================
STYLE = {'EZKL': ('#858585', '///'),
         'EZKL (Parallel)': ('#7399B5', ''),
         'ZkServe': ('#246D83', '')}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,
    'axes.labelsize':8,'axes.titlesize':8,'axes.linewidth':.65,
    'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7,
    'xtick.major.width':.6,'ytick.major.width':.6,'pdf.fonttype':42,
    'ps.fonttype':42,'hatch.linewidth':.55,'savefig.dpi':300,
    'axes.spines.top':False,'axes.spines.right':False})

def stats(cell, metric, burst):
    if cell is None:
        return np.nan, 0., 'N/M'
    if isinstance(cell, str):
        if cell not in ('OOM', 'FAIL', 'TIMEOUT', 'N/M', 'INFEAS'):
            raise ValueError(f'Unknown status: {cell}')
        return np.nan, 0., cell
    trials = [cell] if isinstance(cell, tuple) else cell
    if not trials:
        raise ValueError('Empty repetition list; use None')
    values = []
    for trial in trials:
        if isinstance(trial, str) or trial is None:
            raise ValueError('Mixed successful/failed trials: report separately, not as success-only mean')
        latency, makespan, completed = trial
        if not np.isfinite([latency, makespan, completed]).all() or makespan <= 0 or latency < 0 or completed != burst:
            raise ValueError(f'Invalid or incomplete trial: {trial}; mark failures explicitly')
        values.append(latency if metric == 'latency' else 3600 * completed / makespan)
    return float(np.mean(values)), float(np.std(values, ddof=1)) if len(values)>1 else 0., ''

def plot():
    fig, axs = plt.subplots(2, 4, figsize=(7.16, 3.05), sharex=True)
    x = np.arange(len(BURSTS)); w = .79/len(SYSTEMS)
    for j, model in enumerate(MODELS):
        for i, metric in enumerate(('latency','throughput')):
            ax = axs[i,j]; missing = []; measured = False
            for k, system in enumerate(SYSTEMS):
                cells = DATA[model][system]
                if len(cells) != len(BURSTS): raise ValueError(f'{model}/{system}: wrong cell count')
                color, hatch = STYLE[system]
                for pos, burst, cell in zip(x+(k-(len(SYSTEMS)-1)/2)*w, BURSTS, cells):
                    v,e,status = stats(cell,metric,burst)
                    if status:
                        missing.append((pos,status)); continue
                    measured = True
                    ax.bar(pos,v,w*.92,color=color,hatch=hatch,edgecolor='#333333',linewidth=.4,
                           yerr=e if e else None,error_kw={'elinewidth':.65,'capsize':1.5,'capthick':.65})
            ax.set_axisbelow(True); ax.grid(axis='y',color='#D9D9D9',linewidth=.5)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4)); ax.set_ylim(bottom=0)
            ax.set_xlim(-.5,len(BURSTS)-.5); ax.set_xticks(x,BURSTS)
            ax.tick_params(length=2.5,pad=2)
            if not measured:
                ax.set_ylim(0,1); ax.set_yticks([])
            for pos,status in missing:
                ax.text(pos,.025,status,rotation=90,ha='center',va='bottom',fontsize=5.5,
                        color='#555555',transform=ax.get_xaxis_transform())
            if i==0: ax.set_title(model,pad=4)
            if j==0: ax.set_ylabel('Mean latency (s)' if i==0 else 'Throughput (req/h)')
            if i==1: ax.set_xlabel('Requests')
    handles=[Patch(facecolor=STYLE[s][0],hatch=STYLE[s][1],edgecolor='#333333',linewidth=.4,label=s) for s in SYSTEMS]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.995),ncol=3,frameon=False,columnspacing=1.,handlelength=1.5)
    fig.subplots_adjust(left=.10,right=.99,bottom=.17,top=.83,wspace=.48,hspace=.33)
    return fig

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=Path('figures'))
    p.add_argument('--format',choices=['png','pdf','both'],default='both')
    args=p.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    fig=plot()
    for ext in (['pdf','png'] if args.format=='both' else [args.format]):
        path=args.output/f'serving_performance.{ext}'
        fig.savefig(path,dpi=300,facecolor='white'); print(path)
    plt.close(fig)

if __name__=='__main__': main()
