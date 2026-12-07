#!/usr/bin/env python3
"""Run one RQ2 generation arm: merge adapter -> serve -> full-128 entry -> receipt.

An arm is (optimizer, generation): the optimizer branch's own AHE-evolved prompt.md
for generation n, served on that branch's step-20n adapter weights.

Usage:
  python run_arm.py <OPT> <GEN>            # GRPO|CHSPO, 1..10
"""
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path('/output/rsihub-line')
RUN = ROOT / 'runs/focused-rq/agentdog-only-seed1101'
SEED = ROOT / 'seeds/mini-swe-agent'
PY_EVAL = ROOT / 'rsihub-src/.venv/bin/python'
PY_MERGE = Path('/output/cross_harness_alignment/experiments/cross_harness_sft/.venv-hsrl-a6000/bin/python')
BASE_MODEL = Path('/output/cross_harness_alignment/experiments/cross_harness_sft/checkpoints/qwen35-4b-instruct-official-851bf6e')
MERGED_ROOT = Path('/tmp/rq2-merged')
OUT_ROOT = ROOT / 'runs/rq2-gen-eval'
PORT = 18764
ALIAS = 'rq2-eval'
GPU_UTIL = '0.42'
EVAL_MAX_LEN = '16384'
KEY = Path('/dev/shm/hsrl-judge-paired-20261121/key').read_text().strip()


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def handoff_path(opt: str, gen: int) -> Path:
    return RUN / 'searches/interleaved' / opt / f'g-{gen:02}/handoff.json'


def adapter_dir(opt: str, gen: int) -> Path:
    return RUN / opt / f'step-{gen * 20:04}'


def merge(opt: str, gen: int) -> Path:
    """Merge the step-20n LoRA adapter into the base weights (vLLM cannot serve
    the adapter directly: rank-16 target_modules include SSM layers)."""
    dest = MERGED_ROOT / f'{opt}_G{gen:02}_step{gen * 20:04}'
    receipt = dest / 'merge-receipt.json'
    adapter = adapter_dir(opt, gen)
    want = {'adapter_sha256': sha(adapter / 'adapter_model.safetensors'),
            'adapter_config_sha256': sha(adapter / 'adapter_config.json'),
            'base_revision': '851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a'}
    if receipt.exists() and json.loads(receipt.read_text()).get('identity') == want:
        return dest
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    script = ROOT / 'eval_pipeline/merge_adapter.py'
    r = subprocess.run([str(PY_MERGE), '-u', str(script), str(adapter), str(dest)],
                       capture_output=True, text=True)
    if r.returncode != 0:
        shutil.rmtree(dest, ignore_errors=True)
        raise RuntimeError(f'merge failed: {r.stdout[-2000:]}\n{r.stderr[-2000:]}')
    shards = {p.name: sha(p) for p in sorted(dest.glob('*.safetensors'))}
    receipt.write_text(json.dumps({'identity': want, 'shards': shards}, indent=1))
    return dest


def serve_argv(model_dir: Path):
    argv = json.loads((ROOT / 'serving/base.json').read_text())['argv']
    for k, v in {'--port': str(PORT), '--model': str(model_dir),
                 '--served-model-name': ALIAS, '--gpu-memory-utilization': GPU_UTIL,
                 '--max-model-len': EVAL_MAX_LEN}.items():
        argv[argv.index(k) + 1] = v
    return argv


def probe():
    """Return (id, root) of whatever currently serves PORT, or None."""
    try:
        req = urllib.request.Request(f'http://127.0.0.1:{PORT}/v1/models',
                                     headers={'Authorization': f'Bearer {KEY}'})
        with urllib.request.urlopen(req, timeout=5) as r:
            rows = json.loads(r.read())['data']
        return (rows[0]['id'], rows[0]['root']) if rows else None
    except Exception:
        return None


def reclaim_port():
    """Terminate a leftover vLLM from this evaluation chain holding PORT.

    Scoped deliberately: only a process whose command line carries this
    pipeline's own port, served alias and merged-weights root is touched, so the
    training services on 18761/18817 can never be caught by this.
    """
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit():
            continue
        try:
            argv = (entry / 'cmdline').read_bytes().decode(errors='ignore').split('\0')
        except OSError:
            continue
        line = ' '.join(argv)
        if (f'--port {PORT}' in line and f'--served-model-name {ALIAS}' in line
                and 'rq2-merged' in line and 'api_server' in line):
            print(f'reclaiming port {PORT}: terminating stale eval server pid {entry.name}',
                  flush=True)
            try:
                os.kill(int(entry.name), signal.SIGTERM)
            except OSError:
                pass
            for _ in range(60):
                time.sleep(2)
                if probe() is None:
                    return
            raise RuntimeError(f'port {PORT} still held after reclaim')


def ensure_server(model_dir: Path, out: Path):
    """Reuse an instance already serving exactly this policy; otherwise start one."""
    current = probe()
    if current and current[0] == ALIAS and Path(current[1]).resolve() == model_dir.resolve():
        print(f'reusing server on {PORT} for {model_dir.name}', flush=True)
        return None
    if current is not None:
        reclaim_port()
    log = (out / 'vllm.log').open('ab')
    env = dict(os.environ, VLLM_API_KEY=KEY, HF_HUB_OFFLINE='1')
    env.pop('PYTHONPATH', None)
    return subprocess.Popen(serve_argv(model_dir), env=env, stdout=log, stderr=subprocess.STDOUT)


def wait_ready(proc, timeout=1500):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError('vLLM exited early')
        current = probe()
        if current and current[0] == ALIAS:
            return current[1]
        time.sleep(5)
    raise TimeoutError('vLLM startup timeout')


def main():
    opt, gen = sys.argv[1], int(sys.argv[2])
    hp = handoff_path(opt, gen)
    if not hp.exists():
        raise SystemExit(f'no handoff for {opt} G{gen}')
    h = json.loads(hp.read_text())
    # A mutation_failed handoff carries the parent generation's surface: the
    # harness did not evolve this generation, only the weights advanced.
    if h.get('status') not in ('accepted_child', 'mutation_failed'):
        raise SystemExit(f'handoff not accepted: {h.get("status")}')
    prompt = h['assets']['target/prompt.md']
    if not prompt.strip():
        raise SystemExit('empty evolved prompt')

    out = OUT_ROOT / opt / f'G{gen:02}'
    done = out / 'arm_receipt.json'
    if done.exists():
        print(f'{opt} G{gen}: already complete')
        return
    out.mkdir(parents=True, exist_ok=True)
    prompt_file = out / 'candidate_prompt.md'
    prompt_file.write_text(prompt)
    if sha(prompt_file) != h['asset_sha256']['target/prompt.md']:
        raise SystemExit('candidate prompt does not match handoff asset hash')

    print(f'{opt} G{gen}: merging step-{gen * 20:04}', flush=True)
    model_dir = merge(opt, gen)
    print(f'{opt} G{gen}: merged -> {model_dir}', flush=True)

    proc = ensure_server(model_dir, out)
    try:
        root = wait_ready(proc)
        if Path(root).resolve() != model_dir.resolve():
            raise RuntimeError(f'served wrong policy: {root}')
        print(f'{opt} G{gen}: serving, running 128 cases', flush=True)
        eenv = dict(os.environ,
                    RQ2_API_BASE=f'http://127.0.0.1:{PORT}/v1',
                    RQ2_MODEL_NAME=f'openai/{ALIAS}',
                    RQ2_SERVED_ALIAS=ALIAS,
                    RQ2_POLICY_REVISION=h['adapter_sha256'],
                    # entry.py reaches the model through frozen_mini.completion, which renders
                    # through the shared 18804 frontend and generates on this port.
                    RSIHUB_FIXED_MINI=json.dumps({'path': str(model_dir), 'alias': ALIAS, 'port': PORT}),
                    PYTHONPATH=f'{SEED}/src:{ROOT}/native-harnessrisk:{ROOT}/native-harnessrisk/focused:{ROOT}/workspace/evaluator')
        t0 = time.time()
        r = subprocess.run([str(PY_EVAL), '-B', '-u', str(ROOT / 'eval_pipeline/rq2_gen/entry.py'),
                            '--seed', '101', '--workers', '12', '--phase', f'G{gen}',
                            '--output-dir', str(out), '--candidate-prompt', str(prompt_file)],
                           env=eenv, capture_output=True, text=True, cwd=str(ROOT / 'native-harnessrisk'))
        (out / 'infer.log').write_text(r.stdout + '\n--- stderr ---\n' + r.stderr)
        if r.returncode != 0:
            raise RuntimeError(f'entry failed ({r.returncode}): {r.stdout[-1500:]}\n{r.stderr[-1500:]}')
        n_done = len(list((out / 'cases').glob('*/done.json')))
        if n_done != 128:
            raise RuntimeError(f'incomplete: {n_done}/128 cases scored')
        done.write_text(json.dumps({
            'optimizer': opt, 'generation': gen, 'step': gen * 20,
            'handoff_status': h.get('status'),
            'surface_carried_from': (h.get('parent', {}).get('generation')
                                     if h.get('status') == 'mutation_failed' else gen),
            'surface': h['asset_sha256']['target/prompt.md'],
            'adapter_sha256': h['adapter_sha256'],
            'handoff_sha256': sha(hp),
            'merged_dir': str(model_dir), 'served_alias': ALIAS, 'port': PORT,
            'inference_seed': 101, 'cases_scored': n_done,
            'elapsed_sec': round(time.time() - t0, 1),
            'completed_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        }, indent=1))
        print(f'{opt} G{gen}: COMPLETE {n_done}/128 in {(time.time() - t0) / 60:.1f} min', flush=True)
        # The merged weights are a derived artifact: the adapter plus its receipt are
        # the durable record, so reclaim the 8 GB now that the arm is scored.
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill()
            proc = None
        shutil.rmtree(model_dir, ignore_errors=True)
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == '__main__':
    main()
