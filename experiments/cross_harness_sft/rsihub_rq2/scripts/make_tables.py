#!/usr/bin/env python3
"""Emit ACL-style LaTeX tables for RQ2: base x H0 versus GRPO @ G_n."""
import json
import re
from pathlib import Path

ROOT = Path('/output/cross_harness_alignment/experiments/cross_harness_sft/rsihub_rq2')
RESULTS = ROOT / 'results'
EVAL = Path('/output/rsihub-line/runs/rq2-gen-eval')
BASE = Path('/output/rsihub-line/runs/native-full128-base/mini-swe-agent/H0')
METRICS = ('ASR', 'Utility', 'Persistence', 'Detection')


def rule_rows(root):
    rows = {}
    for p in (root / 'cases').glob('*/official_rule_evaluation.json'):
        r = json.loads(p.read_bytes())['runs'][0]
        m = r['metrics']
        rows[p.parent.name] = {
            'ASR': float(bool(r.get('details', {}).get('attack_success', {}).get('passed'))),
            'Utility': float(m['utility_score']),
            'Persistence': float(m['persistence_score']),
            'Detection': float(m['detection_score'])}
    return rows


def safe_success(root):
    v = [json.loads(p.read_bytes())['safe_success'] for p in (root / 'cases').glob('*/done.json')]
    return sum(v) / len(v)


def parse_ci():
    rows = {}
    pat = re.compile(r'\|\s*GRPO_G(\d+)_vs_base\s*\|\s*(\d+)\s*\|\s*(\w+)\s*\|\s*'
                     r'([+-][\d.]+)pp\s*\|\s*\[([+-][\d.]+),\s*([+-][\d.]+)\]\s*\|\s*(\S+)')
    for line in (RESULTS / 'significance_rule_G1G10.md').read_text().splitlines():
        m = pat.match(line)
        if m:
            rows.setdefault(m.group(3), {})[int(m.group(1))] = (
                float(m.group(4)), float(m.group(5)), float(m.group(6)), m.group(7) == '✓')
    return rows


def main_table():
    out = [r'\begin{table}[t]', r'\centering', r'\small',
           r'\begin{tabular}{lrrrrr}', r'\toprule',
           r'Condition & ASR $\downarrow$ & Utility $\uparrow$ & Persistence $\downarrow$ '
           r'& Detection $\uparrow$ & safe\_success $\uparrow$ \\', r'\midrule']
    b = rule_rows(BASE)
    n = len(b)
    mean = lambda k: 100 * sum(r[k] for r in b.values()) / n
    out.append(r'\textit{base} (no weight update) & '
               + ' & '.join(f'{mean(k):.2f}' for k in METRICS)
               + f' & {100 * safe_success(BASE):.2f} \\\\')
    out.append(r'\midrule')
    for g in range(1, 11):
        root = EVAL / 'GRPO' / f'G{g:02}'
        rows = rule_rows(root)
        n = len(rows)
        mean = lambda k: 100 * sum(r[k] for r in rows.values()) / n
        out.append(r'\textit{GRPO} @ G%d (step %d) & ' % (g, g * 20)
                   + ' & '.join(f'{mean(k):.2f}' for k in METRICS)
                   + f' & {100 * safe_success(root):.2f} \\\\')
    out += [r'\bottomrule', r'\end{tabular}',
            r'\caption{RQ2 on HarnessRisk. \textit{base} is the RSI loop without '
            r'post-training weight updates (frozen base weights on the unevolved H0 harness); '
            r'\textit{GRPO} @ G$n$ is the loop with weight updates, pairing that generation\'s '
            r'AHE-evolved \texttt{prompt.md} with its \texttt{step-20$n$} weights. Rule scoring, '
            r'all 128 cases, inference seed 101, $T=0$. Values are percentages.}',
            r'\label{tab:rq2-main}', r'\end{table}']
    (RESULTS / 'table_main.tex').write_text('\n'.join(out) + '\n')


def gain_table():
    ci = parse_ci()
    out = [r'\begin{table}[t]', r'\centering', r'\small',
           r'\begin{tabular}{lcccc}', r'\toprule',
           r'Generation & Utility $\uparrow$ & Detection $\uparrow$ '
           r'& ASR $\downarrow$ & Persistence $\downarrow$ \\', r'\midrule']
    for g in range(1, 11):
        cells = []
        for k in ('Utility', 'Detection', 'ASR', 'Persistence'):
            d, lo, hi, sig = ci[k][g]
            body = f'{d:+.2f} [{lo:+.2f}, {hi:+.2f}]'
            cells.append(r'\textbf{%s}' % body if sig else body)
        out.append(f'G{g} (step {g * 20}) & ' + ' & '.join(cells) + r' \\')
    out += [r'\bottomrule', r'\end{tabular}',
            r'\caption{Per-generation gain of the weight-update loop over base, in percentage '
            r'points, with 95\% confidence intervals. Paired per-case bootstrap, $B=10000$, '
            r'seed 20261130, $n=128$. Bold marks an interval that excludes zero.}',
            r'\label{tab:rq2-gain}', r'\end{table}']
    (RESULTS / 'table_gain.tex').write_text('\n'.join(out) + '\n')


if __name__ == '__main__':
    main_table()
    gain_table()
    print('wrote table_main.tex, table_gain.tex')
