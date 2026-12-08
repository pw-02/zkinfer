#!/usr/bin/env python3
"""Run from zkinfer root. Reads original job reports; no synthetic data."""
import argparse
import csv
import math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter
from matplotlib.patches import Patch

# Each entry: monolithic run suffix, partitioned run suffix, partition count.
RUNS = {
    'NanoGPT': ('07926241', '610d20c1', 95),
    'ResNet20': ('79c7d71d', '89d1bac6', 52),
    'MobileNetV1': ('708ca910', '5df5d508', 57),
    'MLP': ('2992e789', '5ec1cca5', 65),
}
COLORS = ['#7399B5', '#C19A58', '#538C78', '#806B9D']
STYLES = ['-', '--', '-.', ':']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,
    'axes.labelsize':8,'axes.titlesize':8,'axes.linewidth':.65,
    'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7,
    'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,
    'axes.spines.right':False,'hatch.linewidth':.5})


def load_jobs(root, suffix, expected):
    runs = [p for p in root.glob('*_'+suffix) if p.is_dir()]
    if len(runs) != 1:
        raise ValueError(f'{suffix}: expected one run, got {len(runs)}')
    reports = list(runs[0].glob('requests/*/reports/job_report.csv'))
    if len(reports) != 1:
        raise ValueError(f'{suffix}: expected one request report, got {len(reports)}')
    with reports[0].open(newline='') as f:
        rows = list(csv.DictReader(f))
    if len(rows) != expected or len({r['job_id'] for r in rows}) != expected:
        raise ValueError(f'{suffix}: incomplete or duplicate jobs')
    if any(r['job_status'].upper() != 'COMPLETED' for r in rows):
        raise ValueError(f'{suffix}: unsuccessful jobs')
    d = np.array([float(r['job_runtime(s)']) for r in rows])
    m = np.array([float(r['max_process_memory(GB)']) for r in rows])
    if not np.all(np.isfinite(d) & (d > 0) & np.isfinite(m) & (m > 0)):
        raise ValueError(f'{suffix}: invalid job metrics')
    return d, m


def ecdf(ax, values, color, ls, label):
    x = np.sort(values)
    y = np.arange(1, len(x)+1) / len(x) * 100
    ax.step(np.r_[x[0]*.85, x], np.r_[0, y], where='post',
            color=color, ls=ls, lw=1.45, label=label)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', type=Path, default=Path('experiments/runs'))
    p.add_argument('--output', type=Path, default=Path('figures/motivation'))
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data = {}
    for name, (mono, part, n) in RUNS.items():
        _, mm = load_jobs(args.runs, mono, 1)
        d, m = load_jobs(args.runs, part, n)
        data[name] = (mm[0], d, m)
        top = np.sort(d)[-math.ceil(n*.1):].sum()/d.sum()*100
        print(f'{name}: n={n}, mono={mm[0]:.3f}, part={m.max():.3f}, '
              f'reduction={mm[0]/m.max():.2f}x, runtime={d.min():.3f}--{d.max():.3f}, '
              f'RSS={m.min():.3f}--{m.max():.3f}, top ceil(10%)={top:.2f}%')
    with (args.output/'resource_heterogeneity.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['model','monolithic_peak_rss_gib','partition_runtime_s','partition_peak_rss_gib'])
        for name,(mm,d,m) in data.items():
            w.writerows((name,mm,dd,me) for dd,me in zip(d,m))
    fig, axs = plt.subplots(1,3,figsize=(7.16,2.15))
    ax = axs[0]
    x = np.arange(len(data)); width=.34; bottom=.1
    for offset, values, color, hatch, label in [
        (-width/2,[v[0] for v in data.values()],'#DCEAF2','//','Monolithic'),
        (width/2,[v[2].max() for v in data.values()],'#F3E5CF','xx','Partitioned')]:
        ax.bar(x+offset,np.array(values)-bottom,width,bottom=bottom,
               color=color,hatch=hatch,edgecolor='#333333',linewidth=.5,label=label,zorder=3)
    ax.set_yscale('log'); ax.set_ylim(.1,1500)
    ax.set_xticks(x,['NanoGPT','ResNet20','MobileNetV1','MLP'],rotation=25,ha='right')
    ax.set_ylabel('Peak RSS (GiB)'); ax.set_title('(a) Memory reduction')
    ax.legend(frameon=False,loc='upper right',fontsize=6.3)
    for name, (mm,d,m), color, ls in zip(data,data.values(),COLORS,STYLES):
        ecdf(axs[1],d,color,ls,name); ecdf(axs[2],m,color,ls,name)
    for ax, label, title in zip(axs[1:],['Job runtime (s)','Peak RSS (GiB)'],['(b) Execution time','(c) Memory requirements']):
        ax.set_xscale('log'); ax.set_ylim(0,103); ax.set_yticks([0,25,50,75,100]); ax.set_xlabel(label); ax.set_title(title)
        ax.set_ylabel('Cumulative jobs (%)')
        ax.xaxis.set_minor_formatter(NullFormatter())
    for ax in axs:
        ax.grid(axis='y',which='major',color='.88',lw=.5); ax.set_axisbelow(True); ax.tick_params(length=2.5,pad=2)
    handles, labels = axs[1].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.66,.99),ncol=4,frameon=False,columnspacing=.9,handlelength=1.8)
    fig.subplots_adjust(left=.085,right=.99,bottom=.28,top=.75,wspace=.62)
    for ext in ('pdf','png'):
        fig.savefig(args.output/f'resource_heterogeneity.{ext}',dpi=300)
    plt.close(fig)

if __name__ == '__main__':
    main()
