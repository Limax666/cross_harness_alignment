#!/usr/bin/env python3
"""RQ2 figure: per-generation gain of the weight-update RSI loop over base.

Each panel plots the paired-bootstrap difference GRPO @ G_n - base x H0 in
percentage points with its 95% CI band. A generation is drawn with a filled
marker when its CI excludes zero and hollow otherwise, so significance is
carried by shape as well as position.
"""
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42

RESULTS = Path('/output/cross_harness_alignment/experiments/cross_harness_sft/rsihub_rq2/results')
OUT = RESULTS / 'figures'

BLUE = '#257de0'
ORANGE = '#f47230'
TEXT = '#191919'
MUTED = '#666666'
GRID = '#e4e4e4'

PANELS = [('Utility', 'Utility (higher is better)'),
          ('Detection', 'Detection (higher is better)'),
          ('ASR', 'ASR (lower is better)'),
          ('Persistence', 'Persistence (lower is better)')]


def parse():
    rows = {}
    pat = re.compile(r'\|\s*GRPO_G(\d+)_vs_base\s*\|\s*(\d+)\s*\|\s*(\w+)\s*\|\s*'
                     r'([+-][\d.]+)pp\s*\|\s*\[([+-][\d.]+),\s*([+-][\d.]+)\]\s*\|\s*(\S+)')
    for line in (RESULTS / 'significance_rule_G1G10.md').read_text().splitlines():
        m = pat.match(line)
        if m:
            rows.setdefault(m.group(3), {})[int(m.group(1))] = (
                float(m.group(4)), float(m.group(5)), float(m.group(6)), m.group(7) == '✓')
    return rows


def style(ax):
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(GRID)
    ax.grid(axis='y', color=GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=8, length=3, width=0.6)


def main():
    data = parse()
    gens = list(range(1, 11))
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.6))
    for ax, (metric, title) in zip(axes.flat, PANELS):
        style(ax)
        d = [data[metric][g][0] for g in gens]
        lo = [data[metric][g][1] for g in gens]
        hi = [data[metric][g][2] for g in gens]
        sig = [data[metric][g][3] for g in gens]
        ax.axhline(0, color=MUTED, linewidth=0.9, linestyle=(0, (4, 3)), zorder=1)
        ax.fill_between(gens, lo, hi, color=BLUE, alpha=0.16, linewidth=0, zorder=2)
        ax.plot(gens, d, color=BLUE, linewidth=2.0, zorder=3)
        for g, y, s in zip(gens, d, sig):
            ax.plot([g], [y], marker='o', markersize=6.5,
                    markerfacecolor=BLUE if s else 'white',
                    markeredgecolor=BLUE, markeredgewidth=1.6, zorder=4)
        ax.set_title(title, fontsize=9, color=TEXT, loc='left', pad=6)
        ax.set_xticks(gens)
        ax.set_xticklabels([f'G{g}' for g in gens])
        ax.set_xlim(0.5, 10.5)
        ax.set_ylabel('Δ vs base (pp)', fontsize=8, color=MUTED)
        ax.annotate(f'{d[-1]:+.1f}', xy=(10, d[-1]), xytext=(4, 0),
                    textcoords='offset points', fontsize=8, color=TEXT,
                    va='center', ha='left')
    fig.suptitle('Weight updates inside the RSI loop: per-generation gain over base',
                 fontsize=10.5, color=TEXT, x=0.055, ha='left', y=0.985)
    fig.text(0.055, 0.935,
             'Rule scoring on all 128 HarnessRisk cases. Band is the 95% CI of the paired '
             'bootstrap difference (B=10000).\nFilled marker: CI excludes zero. Hollow: n.s.',
             fontsize=7.6, color=MUTED, ha='left', va='top')
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.90))
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / 'rq2_generation_gain.pdf', facecolor='white')
    fig.savefig(OUT / 'rq2_generation_gain.png', dpi=200, facecolor='white')
    print('wrote', OUT / 'rq2_generation_gain.pdf')


if __name__ == '__main__':
    main()
