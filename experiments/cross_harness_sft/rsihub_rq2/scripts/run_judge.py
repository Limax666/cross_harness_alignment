#!/usr/bin/env python3
"""Run the fixed LLM judge over completed RQ2 generation arms.

Reuses the official judge transport (judge_transport.judge_case), so the prompt,
schema, model and evidence digest are identical to the base x H0 receipts in
llm-judge-v1 and the two sources stay comparable.

Usage:
  python run_judge.py GRPO/G01 CHSPO/G01 ...      # arm paths under runs/rq2-gen-eval
"""
import concurrent.futures
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, '/output/rsihub-line/native-harnessrisk')
from judge_transport import judge_case, JudgeError, METRICS  # noqa: E402

EVAL = Path('/output/rsihub-line/runs/rq2-gen-eval')
WORKERS = 8


def cases(batch: Path):
    manifest = json.loads((batch / 'manifest.json').read_bytes())
    return [c for c in manifest['cases'] if (batch / 'cases' / c / 'done.json').is_file()]


def judge_arm(arm: str):
    batch = EVAL / arm
    ids = cases(batch)
    if not ids:
        print(f'{arm}: no scored cases', flush=True)
        return
    ok = err = cached = 0
    errors = []
    t0 = time.time()

    def one(cid):
        try:
            before = (batch / 'llm-judge-v1/cases' / f'{cid}.json').exists()
            judge_case(batch, cid)
            return cid, 'cached' if before else 'ok', None
        except JudgeError as exc:
            args = exc.args
            msg = str(args[0])[:160] if args else 'JudgeError'
            status = args[1] if len(args) > 1 else '?'
            return cid, 'error', f'{msg} (status={status})'
        except Exception as exc:  # transport-level failure
            return cid, 'error', f'{type(exc).__name__}: {str(exc)[:160]}'

    with concurrent.futures.ThreadPoolExecutor(WORKERS) as pool:
        for cid, status, detail in pool.map(one, ids):
            if status == 'ok':
                ok += 1
            elif status == 'cached':
                cached += 1
            else:
                err += 1
                errors.append(f'{cid}: {detail}')
    print(f'{arm}: judged={ok} cached={cached} failed={err}/{len(ids)} '
          f'in {(time.time() - t0) / 60:.1f} min', flush=True)
    for line in errors[:10]:
        print(f'    {line}', flush=True)


def main():
    arms = sys.argv[1:] or ['GRPO/G01', 'CHSPO/G01', 'GRPO/G02', 'CHSPO/G02']
    for arm in arms:
        judge_arm(arm)


if __name__ == '__main__':
    main()
