"""Render a QA summary from the pooled observation and support columns."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot(root):
    names = ['Probe', 'Levels', 'Transfers', 'Cycles', 'Creep', 'Validation']
    fields = ['l2_position', 'l2_orientation', 'tip_position', 'tip_orientation']
    fig, axes = plt.subplots(6, 2, figsize=(15, 11), width_ratios=(1, 1.2))
    fig.subplots_adjust(left=.10, right=.97, top=.86, bottom=.07, wspace=.2, hspace=.6)
    fig.text(.04, .955, 'SpiRob   /   Repeat quality', fontsize=22, weight='bold', color='#173348')
    fig.text(.04,.92, 'Three trials per protocol   •   Time in seconds   •   Missing observations have zero weight',
             fontsize=12, color='#486075')
    axes[0,0].set_title('Tip position spread across repeats (RMS, mm)', loc='left', pad=12)
    axes[0,1].set_title('Mean training weight over 1 s   (0 to 1)', loc='left', pad=12)
    for i, (name, (a,b)) in enumerate(zip(names, axes), 1):
        path = root/'mean'/('validation' if i==6 else '.')/f'run{i}.csv'
        with path.open() as f:
            rows = list(csv.DictReader(f))
        def values(key):
            return np.array([float(r[key]) if r[key] else np.nan for r in rows[:-1]]).reshape(-1,30)
        spread = values('tip_position_rms_mm')
        good = np.isfinite(spread).sum(1)
        x = np.arange(len(good)) + .5
        y = np.nansum(spread, axis=1)/np.maximum(good,1)
        y[good==0] = np.nan
        a.fill_between(x, 0, y, color='#8acdc0', alpha=.6)
        a.plot(x,y,color='#00766b',lw=1.4)
        a.set_ylabel(name, rotation=0, labelpad=15, ha='right', va='center', weight='bold')
        a.set_xlim(0,len(good))
        a.set_ylim(0, max(15, 1.1*np.nanmax(y)))
        a.grid(axis='y',alpha=.25)
        support = np.stack([values(f+'_support').mean(1) for f in fields])
        b.imshow(support, vmin=0, vmax=1, cmap='viridis', aspect='auto',
                 interpolation='nearest', extent=(0,len(good),4,0))
        b.set_yticks(np.arange(4)+.5, ['L2 xyz','L2 rot','Tip xyz','Tip rot'])
        for ax in (a,b):
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, labelsize=9, colors='#36536a')
    fig.text(.575, .018, 'Dark purple indicates low support. Yellow indicates full support.',
             fontsize=10, color='#36536a')
    fig.savefig(root/'mean'/'quality.png', dpi=140)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    plot(parser.parse_args().root)
