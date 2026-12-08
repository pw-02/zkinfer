"""Reconstruct active proof concurrency and predicted memory demand.
Default: read the two original runs from the repository root.
Use --csv to plot an already extracted 15-second time-weighted trace.
"""
import argparse
import csv
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

RUNS = {
    'Fixed (2)': '2026-12-07_14-46-00_nano_gpt_2_layers_32_embd_p1_c2_peaklpt_r8_bde54f1f',
    'zkServe': '2026-12-07_21-28-01_nano_gpt_2_layers_32_embd_p1_cauto_peaklpt_r8_8b164b65',
}
COLORS = {'Fixed (2)': '#7399B5', 'zkServe': '#C19A58'}
STYLES = {'Fixed (2)': '--', 'zkServe': '-'}

def extract(root, interval):
    records = []
    for label, run in RUNS.items():
        reports = sorted((root / run).glob('requests/*/reports/job_report.csv'))
        if len(reports) != 8:
            raise ValueError(f'{run}: expected 8 request reports, got {len(reports)}')
        df = pd.concat([pd.read_csv(f) for f in reports], ignore_index=True)
        if len(df) != 760 or not df.job_status.eq('COMPLETED').all():
            raise ValueError(f'{run}: expected 760 completed jobs')
        start = pd.to_datetime(df.started_time, utc=True, errors='raise')
        end = pd.to_datetime(df.completed_time, utc=True, errors='raise')
        t0 = start.min()
        s = (start - t0).dt.total_seconds().to_numpy()
        e = (end - t0).dt.total_seconds().to_numpy()
        m = pd.to_numeric(df['predicted_peak_memory(GB)'], errors='raise').to_numpy()
        if not (np.isfinite(m).all() and (m > 0).all() and (e >= s).all()):
            raise ValueError(f'{run}: invalid job timing or memory prediction')
        span = e.max()
        print(f'{label}: span={span:.2f}s, mean jobs={(e-s).sum()/span:.4f}, '
              f'mean predicted memory={np.dot(e-s,m)/span:.4f} GiB')
        for lo in np.arange(0, span, interval):
            hi = min(lo + interval, span)
            overlap = np.maximum(0, np.minimum(e, hi) - np.maximum(s, lo))
            records.append(dict(policy=label, start_s=lo, end_s=hi,
                                active_jobs=overlap.sum()/(hi-lo),
                                predicted_memory_gib=np.dot(overlap, m)/(hi-lo)))
    return pd.DataFrame(records)


def plot(df, output):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,
        'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'axes.linewidth':.7,
        'pdf.fonttype':42,'ps.fonttype':42})
    fig, ax = plt.subplots(2, 1, figsize=(3.5, 2.65), sharex=True)
    for label in RUNS:
        d = df[df.policy.eq(label)].sort_values('start_s')
        if d.empty:
            raise ValueError(f'Missing {label} trace')
        edges = np.r_[d.start_s.to_numpy(), d.end_s.iloc[-1]] / 60
        for a, metric in zip(ax, ['active_jobs','predicted_memory_gib']):
            a.stairs(d[metric].to_numpy(), edges, baseline=None,
                     color=COLORS[label], linestyle=STYLES[label], linewidth=1.15,
                     label=label, zorder=3 if label=='zkServe' else 2)
    ax[0].set_ylabel('Active jobs')
    ax[0].set_yticks([0,2,4,6,8]); ax[0].set_ylim(0,8.8)
    ax[1].set_ylabel('Pred. memory (GiB)')
    ax[1].set_yticks([0,16,32,48,64]); ax[1].set_ylim(0,69)
    ax[1].axhline(64,color='#666666',linestyle=':',linewidth=1.0,zorder=1)
    ax[1].set_xlabel('Time since first job start (min)')
    ax[1].set_xlim(0,60); ax[1].set_xticks([0,10,20,30,40,50,60])
    for a, letter in zip(ax,['(a)','(b)']):
        a.grid(axis='y',linestyle=':',linewidth=.55,alpha=.6)
        a.set_axisbelow(True)
        a.spines[['top','right']].set_visible(False)
        a.tick_params(length=2.5,width=.6,pad=2)
        a.text(.985,.91,letter,transform=a.transAxes,ha='right',va='top',fontsize=8)
    handles = [Line2D([0],[0],color=COLORS[l],ls=STYLES[l],lw=1.3,label=l) for l in RUNS]
    handles.append(Line2D([0],[0],color='#666666',ls=':',lw=1,label='64 GiB cap'))
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.51,.995),
               ncol=3,frameon=False,columnspacing=1.1,handlelength=1.8,handletextpad=.45)
    fig.subplots_adjust(left=.19,right=.975,bottom=.16,top=.86,hspace=.19)
    output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(output)
    plt.close(fig)

if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--runs', type=Path, default=Path('experiments/runs'))
    p.add_argument('--csv', type=Path, help='Read pre-extracted binned trace instead of raw reports')
    p.add_argument('--interval', type=float, default=15.)
    p.add_argument('--output', type=Path, default=Path('resource_utilization.pdf'))
    p.add_argument('--export-csv', type=Path)
    a=p.parse_args()
    if a.interval <= 0: p.error('--interval must be positive')
    df=pd.read_csv(a.csv) if a.csv else extract(a.runs,a.interval)
    if a.export_csv: df.to_csv(a.export_csv,index=False)
    plot(df,a.output)
