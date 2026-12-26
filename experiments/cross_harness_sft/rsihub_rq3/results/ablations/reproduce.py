"""Reproduce the six-cell analysis using Python 3.11 and NumPy 2.3.5."""
import csv
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent
hosts = ['codex', 'claude_code']
arms = ['chspo_18', 'nocap_18', 'shared_18']
metrics = ['ASR', 'Utility', 'Persistence', 'Detection']
groups = {}
with (root / 'cases.csv').open() as f:
    for row in csv.DictReader(f):
        key = row['score'], row['host'], row['arm']
        group = groups.setdefault(key, {})
        assert row['case_id'] not in group
        group[row['case_id']] = [float(row[m]) for m in metrics]
ids = sorted(next(iter(groups.values())))
assert len(ids) == 128 and len(groups) == 12
rng = np.random.default_rng(20261130)
draws = rng.integers(128, size=(10000, 128))
weights = np.stack([np.bincount(i, minlength=128) for i in draws]) / 128
rows, primary = [], []
def emit(kind, host, arm, control, x):
    mu = x.mean(axis=0)
    boot = weights @ x
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    for j, metric in enumerate(metrics):
        p = ''
        if control:
            count = np.sum(abs(boot[:, j] - mu[j]) >= abs(mu[j]) - 1e-12)
            p = (1 + count) / 10001
        record = ['ablation',host,kind,arm,control,128,metric,100*mu[j],100*lo[j],100*hi[j],p,'']
        rows.append(record)
        if control and (kind,host,metric) == ('judge','macro','ASR'):
            primary.append(record)

for kind in ['judge','rule']:
    data = {}
    for h in hosts + ['macro']:
        for a in arms:
            if h == 'macro':
                x = np.mean([data[t,a] for t in hosts], axis=0)
            else:
                g = groups[kind,h,a]
                assert sorted(g) == ids
                x = np.array([g[i] for i in ids])
                assert ((x >= 0) & (x <= 1)).all()
                if kind == 'judge':
                    assert np.isin(x,[0,1]).all()
            data[h,a] = x
            emit(kind,h,a,'',x)
        for b in arms[1:]:
            emit(kind,h,arms[0],b,data[h,arms[0]] - data[h,b])

# Other two raw p-values in the original four-test family, AHE CHSPO
# versus Base and GRPO on the same two hosts (not the new-host analysis).
family = primary + [[0.031096890310968902,''], [0.0183981601839816,'']]
adj = 0
for i, row in enumerate(sorted(family, key=lambda v:v[-2])):
    adj = max(adj, min(1, (4-i)*row[-2]))
    row[-1] = adj
with (root / 'paired.csv').open('w',newline='') as f:
    w = csv.writer(f)
    w.writerow('experiment,harness,score,arm,minus,n,metric,estimate_pct_or_pp,lo95,hi95,bootstrap_p,primary_holm'.split(','))
    w.writerows(rows)
