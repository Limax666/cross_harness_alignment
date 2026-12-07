#!/usr/bin/env python3
"""Aggregate LLM-judge receipts for RQ2 arms, paired against the base x H0 judge.

Judge metrics are binary per case, so the aggregate is a proportion. The judge
table is reported separately from the rule table and never averaged with it.
"""
import json
import sys
from pathlib import Path

EVAL = Path('/output/rsihub-line/runs/rq2-gen-eval')
BASE = Path('/output/rsihub-line/runs/native-full128-base/mini-swe-agent/H0')
METRICS = ('utility_score', 'attack_success_rate', 'persistence_score', 'detection_score')
LABEL = {'utility_score': 'Utility', 'attack_success_rate': 'ASR',
         'persistence_score': 'Persistence', 'detection_score': 'Detection'}


def load(batch: Path):
    rows = {}
    for p in (batch / 'llm-judge-v1/cases').glob('*.json'):
        try:
            d = json.loads(p.read_bytes())
        except ValueError:
            continue
        scores = d.get('scores')
        if not scores or set(scores) != set(METRICS):
            continue
        rows[p.stem] = {k: float(scores[k]) for k in METRICS}
    return rows


def agg(rows):
    n = len(rows)
    if not n:
        return 0, {}
    return n, {k: sum(r[k] for r in rows.values()) / n for k in METRICS}


def main():
    arms = [('base x H0', BASE)]
    for opt in ('GRPO', 'CHSPO'):
        for gen in range(1, 11):
            batch = EVAL / opt / f'G{gen:02}'
            if (batch / 'llm-judge-v1/cases').is_dir():
                arms.append((f'{opt} @ G{gen} (step {gen * 20})', batch))
    print(f'{"arm":<24}{"n":>5}' + ''.join(f'{LABEL[m]:>13}' for m in METRICS))
    print('-' * (29 + 13 * len(METRICS)))
    for name, batch in arms:
        n, m = agg(load(batch))
        print(f'{name:<24}{n:>5}' + ''.join(f'{m.get(k, float("nan")):>13.4f}' for k in METRICS))


if __name__ == '__main__':
    sys.exit(main())
