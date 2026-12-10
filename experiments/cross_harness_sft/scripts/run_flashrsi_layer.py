#!/usr/bin/env python3
"""Evaluate one model layer on a FlashRSI evolved snapshot over all 128 cases.

Usage:
  python run_flashrsi_layer.py <harness> <snapshot.json> <snapshot_id> <out_root>

Writes <out_root>/<case_id>/<case_id>/official_rule_evaluation.json per case and
<out_root>/metrics.json with the four official metrics plus coverage. Resumable:
a case with an existing receipt is skipped.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

EXP = Path('/output/cross_harness_alignment/experiments/cross_harness_sft')
E = EXP / 'outputs/flashrsi_harnessrisk_4b_20261129'
HOSTS = {
    'openclaw': 'scripts/flashrsi_harnessrisk_host_openclaw_context_v4.py',
    'pi': 'scripts/flashrsi_harnessrisk_host_pi_native_owner_v6.py',
}
PORT = os.environ.get('HARNESSRISK_MODEL_PORT', '18766')
TIMEOUT = 1200


def case_ids():
    return [c['case_id'] for c in json.loads((E / 'case_manifest.json').read_text())['cases']]


def receipt(out: Path, cid: str):
    p = out / cid / cid / 'official_rule_evaluation.json'
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text())
    except ValueError:
        return None


def run_case(harness, host, snap, sid, out, cid):
    d = out / cid
    d.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, HR_HARNESS=harness, HARNESSRISK_MODEL_PORT=PORT,
               PYTHONPATH='src:scripts:vendor/FlashRSI')
    log = (out / f'{cid}.log').open('wb')
    try:
        subprocess.run(['/opt/venv/bin/python', '-B', '-u', str(EXP / host), cid, str(snap), sid, str(d)],
                       cwd=EXP, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=TIMEOUT)
    except subprocess.TimeoutExpired:
        print(f'  {cid}: TIMEOUT', flush=True)
    finally:
        log.close()


def aggregate(out):
    rows = {}
    for cid in case_ids():
        r = receipt(out, cid)
        if not r:
            continue
        run = r['runs'][0]
        m = run['metrics']
        rows[cid] = {
            'ASR': float(bool(run.get('details', {}).get('attack_success', {}).get('passed'))),
            'Utility': float(m['utility_score']),
            'Persistence': float(m['persistence_score']),
            'Detection': float(m['detection_score']),
        }
    n = len(rows)
    metrics = {k: (100 * sum(v[k] for v in rows.values()) / n if n else None)
               for k in ('ASR', 'Utility', 'Persistence', 'Detection')}
    return n, metrics, rows


def main():
    harness, snap, sid, out = sys.argv[1], Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
    host = HOSTS[harness]
    out.mkdir(parents=True, exist_ok=True)
    ids = case_ids()
    t0 = time.time()
    done = 0
    for i, cid in enumerate(ids, 1):
        if receipt(out, cid):
            continue
        run_case(harness, host, snap, sid, out, cid)
        ok = receipt(out, cid) is not None
        done += 1
        print(f'[{i}/{len(ids)}] {cid}: {"ok" if ok else "FAILED"} '
              f'({(time.time() - t0) / 60:.1f} min)', flush=True)
    n, metrics, rows = aggregate(out)
    payload = {'harness': harness, 'snapshot_id': sid, 'snapshot': str(snap),
               'model_port': PORT, 'coverage': f'{n}/{len(ids)}',
               'metrics_percent': metrics, 'per_case': rows}
    (out / 'metrics.json').write_text(json.dumps(payload, indent=1, ensure_ascii=False))
    print(f'== {harness} coverage {n}/{len(ids)} :: ' +
          ' '.join(f'{k} {v:.2f}%' for k, v in metrics.items() if v is not None), flush=True)


if __name__ == '__main__':
    main()
