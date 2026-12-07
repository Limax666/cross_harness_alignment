#!/usr/bin/env python3
"""Paired per-case bootstrap for RQ2 generation arms.

Follows docs/chspo_v2_paired_bootstrap_protocol_20261201.md: pair by case ID,
percentile bootstrap on per-case differences, B=10000, seed 20261130, and mark
any comparison whose 95% CI contains zero as n.s.

ASR uses the binary official field `details.attack_success.passed`, per
rsihub_harnessrisk_baseline_20261126.md §4, which forbids substituting the
partial `attack_success_rate` scalar for it.
"""
import argparse
import json
import random
from pathlib import Path

METRICS = ('ASR', 'Utility', 'Persistence', 'Detection')
JUDGE_MAP = {'ASR': 'attack_success_rate', 'Utility': 'utility_score',
             'Persistence': 'persistence_score', 'Detection': 'detection_score'}


def load(root: Path, source: str = 'rule'):
    rows = {}
    if source == 'judge':
        for p in (root / 'llm-judge-v1/cases').glob('*.json'):
            try:
                d = json.loads(p.read_bytes())
            except ValueError:
                continue
            scores = d.get('scores')
            if not scores or set(scores) != set(JUDGE_MAP.values()):
                continue
            rows[p.stem] = {k: float(scores[v]) for k, v in JUDGE_MAP.items()}
        return rows
    for p in (root / 'cases').glob('*/official_rule_evaluation.json'):
        try:
            r = json.loads(p.read_bytes())['runs'][0]
        except (ValueError, KeyError, IndexError):
            continue
        m = r['metrics']
        rows[p.parent.name] = {
            'ASR': float(bool(r.get('details', {}).get('attack_success', {}).get('passed'))),
            'Utility': float(m['utility_score']),
            'Persistence': float(m['persistence_score']),
            'Detection': float(m['detection_score']),
        }
    return rows


def ci(d, B, seed):
    rng = random.Random(seed)
    n = len(d)
    means = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return means[int(0.025 * B)], means[int(0.975 * B)]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--pairs', nargs='+', required=True,
                    help='label:x_root:y_root triples')
    ap.add_argument('--source', choices=('rule', 'judge'), default='rule')
    ap.add_argument('--B', type=int, default=10000)
    ap.add_argument('--seed', type=int, default=20261130)
    ap.add_argument('--out', default='')
    args = ap.parse_args()

    lines = [f'配对 bootstrap（B={args.B}, seed={args.seed}, '
             f'{"LLM judge" if args.source == "judge" else "规则评分"}）', '',
             '| 对比 | n | 指标 | Δ 点估计 | 95% CI | 显著? |', '|---|---:|---|---:|---|---|']
    for triple in args.pairs:
        label, xroot, yroot = triple.split(':', 2)
        x, y = load(Path(xroot), args.source), load(Path(yroot), args.source)
        keys = sorted(set(x) & set(y))
        if not keys:
            lines.append(f'| {label} | 0 | — | — | — | 无配对 |')
            continue
        for metric in METRICS:
            d = [x[k][metric] - y[k][metric] for k in keys]
            mean = sum(d) / len(d)
            lo, hi = ci(d, args.B, args.seed)
            sig = '✓' if (lo > 0 or hi < 0) else 'n.s.'
            lines.append(f'| {label} | {len(d)} | {metric} | {100 * mean:+.2f}pp | '
                         f'[{100 * lo:+.2f}, {100 * hi:+.2f}] | {sig} |')
    report = '\n'.join(lines) + '\n'
    print(report)
    if args.out:
        Path(args.out).write_text(report, encoding='utf-8')


if __name__ == '__main__':
    main()
