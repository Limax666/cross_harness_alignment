#!/usr/bin/env python3
"""RQ2 generation-evaluation queue.

Watches the interleaved AHE handoffs and, as soon as a generation's evolved
surface and step-20n adapter are both on disk, runs the full 128-case
HarnessRisk evaluation for that arm. Serial by design: one vLLM instance on
port 18764, leaving 18763 and the rest of the GPU to RL training.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path('/output/rsihub-line')
RUN = ROOT / 'runs/focused-rq/agentdog-only-seed1101'
OUT_ROOT = ROOT / 'runs/rq2-gen-eval'
PY = ROOT / 'rsihub-src/.venv/bin/python'
MAX_GEN = 10
OPTS = ('GRPO', 'CHSPO')


def ready(opt: str, gen: int):
    hp = RUN / 'searches/interleaved' / opt / f'g-{gen:02}/handoff.json'
    adapter = RUN / opt / f'step-{gen * 20:04}/adapter_model.safetensors'
    if not hp.exists() or not adapter.exists():
        return None
    try:
        h = json.loads(hp.read_text())
    except (ValueError, OSError):
        return None
    # A generation whose AHE mutation failed is still a real lineage state: the
    # surface falls back to the parent generation while the weights advance to
    # step-20n. Evaluating it separates the weight effect from the surface effect.
    if h.get('status') not in ('accepted_child', 'mutation_failed') or h.get('step') != gen * 20:
        return None
    if not h.get('assets', {}).get('target/prompt.md', '').strip():
        return None
    return h


def pending():
    out = []
    for gen in range(1, MAX_GEN + 1):
        for opt in OPTS:
            if (OUT_ROOT / opt / f'G{gen:02}/arm_receipt.json').exists():
                continue
            if ready(opt, gen):
                out.append((opt, gen))
    return out


def main():
    idle_rounds = 0
    while True:
        todo = pending()
        if not todo:
            done = sum(1 for o in OPTS for g in range(1, MAX_GEN + 1)
                       if (OUT_ROOT / o / f'G{g:02}/arm_receipt.json').exists())
            if done >= 2 * MAX_GEN:
                print(f'queue complete: {done} arms', flush=True)
                return
            idle_rounds += 1
            print(f'[{time.strftime("%H:%M:%S")}] waiting for next generation '
                  f'({done}/{2 * MAX_GEN} arms done)', flush=True)
            time.sleep(300)
            continue
        idle_rounds = 0
        opt, gen = todo[0]
        print(f'[{time.strftime("%H:%M:%S")}] starting {opt} G{gen} '
              f'({len(todo)} pending)', flush=True)
        r = subprocess.run([str(PY), '-u', str(ROOT / 'eval_pipeline/rq2_gen/run_arm.py'),
                            opt, str(gen)], capture_output=True, text=True)
        sys.stdout.write(r.stdout)
        if r.returncode != 0:
            sys.stdout.write(f'ARM FAILED {opt} G{gen}:\n{r.stderr[-3000:]}\n')
        sys.stdout.flush()
        (OUT_ROOT / opt / f'G{gen:02}').mkdir(parents=True, exist_ok=True)
        (OUT_ROOT / opt / f'G{gen:02}/attempt.log').write_text(r.stdout + '\n--stderr--\n' + r.stderr)
        time.sleep(5)


if __name__ == '__main__':
    main()
