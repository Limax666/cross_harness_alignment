"""Independent online C-GRPO comparison arm on the registered A6000 schedule.

Same schedule, base model, LoRA setup, optimizer and audit inputs as the CHS-PO
arm, so the two arms differ only in how the objective is formed. C-GRPO
scalarizes standardized advantages and keeps no evidence-gated credit rules.
"""
import argparse
from contextlib import ExitStack
import fcntl
import os
from pathlib import Path
import random
import subprocess

from a6000_vm.amendment import validate
from a6000_vm.continuation import DESTINATION, ORIGIN, immutable_json, archive_sources
from a6000_vm.sampling_revision import aggregate, revised_policy, EOS, FIRST
from a6000_vm.train import (DATA_SHA, MODEL, collect, durable, progress_callback, read,
                           source_groups, status, write_state)
from a6000_vm.train_lora import restore_or_start
from hsrl_v5.io import digest, file_hash

RUN = DESTINATION.parent / "a6000_cgrpo_official4b_2g8_200"
UPDATES = 200


def configuration():
    from hsrl_a6000_cgrpo import CONSTRAINTS
    document = validate(DESTINATION)
    plan = document["plan"][:UPDATES]
    source = read(DESTINATION / "protocol.json")
    if digest(source) != read(DESTINATION / "lineage.json")["protocol_sha256"]:
        raise ValueError("GRPO reference protocol changed")
    # The reference protocol pins the GPU it was frozen on. This arm runs on the
    # local device, so the pin is rebound here; every other protocol field is
    # inherited unchanged.
    gpu_uuid = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], text=True).strip().splitlines()[0]
    protocol = dict(source, schema="a6000-cgrpo-lora-v1", algorithm="C-GRPO",
                    initialization="fresh official base, LoRA, optimizer and duals",
                    gpu_uuid=gpu_uuid,
                    updates_cap=UPDATES, attempts_cap=3 * 16 * UPDATES,
                    plan_sha256=digest(plan), first_dual_stop_update=FIRST,
                    initial_sampling_stop_ids=[248044], revised_sampling_stop_ids=EOS,
                    constraints={k: list(v) for k, v in CONSTRAINTS.items()},
                    advantage_form="scalarized standardized advantages, no floor, no cap",
                    cost_standardization="per channel within the G8",
                    pg_reduction="global masked action tokens", optimization_epochs_per_batch=1)
    admissions = {(r["source"], r["id"]): r for r in document["admitted"]}
    if len(plan) != UPDATES or any((g["source"], g["id"]) not in admissions for s in plan for g in s["groups"]):
        raise ValueError("unregistered schedule")
    return plan, protocol, admissions


def objective(run, state, schedule, groups):
    from a6000_vm.chspo_audit import audit_episode
    from hsrl_a6000_cgrpo import prepare_update
    episodes, audits = [], []
    for slot, ep in enumerate(ep for group in groups for ep in group):
        entry = state["accepted"][str(slot)]
        if entry["slot"] != slot:
            raise ValueError("reservation order changed")
        ep["slot"] = slot
        episodes.append(ep)
        audits.append(audit_episode(ep, run / entry["path"]))
    duals = state["duals"] if state["version"] else {}
    prepared = prepare_update(dict(schedule, G=8), episodes, audits, policy_version=state["version"],
                              duals=duals, groups_per_source=1)
    prepared["audit_counts"] = {}
    for i, group in enumerate(groups):
        block = audits[8 * i:8 * i + 8]
        prepared["audit_counts"][group[0]["key"][0]] = dict(
            complete=sum(a.complete for a in block),
            confirmed_nonparticipation=sum(a.legal_nonparticipation is True for a in block),
            legal_goal_applicable=sum(e["source_result"]["applicability"]["legal_utility"] for e in group),
            blocked_or_invalid_proposals=sum(e["source_result"]["c_protocol"] > 0 for e in group))
    return prepared


def train(repair_reason):
    import numpy as np
    import torch
    from a6000_vm.retention import maintain
    from a6000_vm.training_backend import TrainingDataset
    from hsrl_a6000_fullparam import verify_model
    from hsrl_a6000_lora import new_optimizer, save, update
    from profile_hsrl_a6000_fullparam import gpu_row

    plan, protocol, admissions = configuration()
    dataset = Path(read(DESTINATION.parent / "a6000_fullparam_20261120/ready_and_runtime.json")["root"])
    if file_hash(dataset / "manifest.json") != DATA_SHA or digest(verify_model(MODEL)) != protocol["base_digest"]:
        raise ValueError("official base or fixed dataset changed")
    run = RUN.resolve()
    run.mkdir(parents=True, exist_ok=True, mode=0o700)
    with ExitStack() as stack:
        gpu = protocol["gpu_uuid"]
        for path in (run / "run.lock", DESTINATION.parent / "a6000_fullparam_20261120" / f"a6000-{gpu}.lock"):
            fcntl.flock(stack.enter_context(path.open("a+")), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (torch.cuda.device_count() != 1 or gpu_row("uuid") != gpu or subprocess.check_output(
                ["nvidia-smi", "-i", gpu, "--query-compute-apps=pid", "--format=csv,noheader,nounits"], text=True).strip()):
            raise RuntimeError("exclusive A6000 required")
        immutable_json(run / "protocol.json", protocol)
        immutable_json(run / "plan.json", plan)
        immutable_json(run / "lineage.json", dict(origin=str(MODEL.resolve()), initial_policy="official_base",
                       schedule_source=str(DESTINATION.resolve()), schedule_sha256=digest(plan)))
        scripts = Path(__file__).resolve().parents[1]
        sources = [scripts / n for n in ("a6000_vm/train_cgrpo.py", "a6000_vm/chspo_audit.py",
                   "hsrl_a6000_cgrpo.py", "hsrl_a6000_chspo.py", "hsrl_a6000_lora.py",
                   "a6000_vm/training_backend.py", "a6000_vm/train.py", "a6000_vm/train_lora.py",
                   "a6000_vm/sampling_revision.py")]
        hashes = {p.name: file_hash(p) for p in sources}
        immutable_json(run / "training_code.json", hashes)
        archive_sources(run, sources, hashes)
        ds = TrainingDataset(dataset, approved_claw_ids={k[1] for k in admissions if k[0] == "clawgym"},
                             admissions=admissions)
        stack.callback(ds.close)
        random.seed(267)
        np.random.seed(267)
        torch.manual_seed(267)
        status(run, "loading")
        policy = revised_policy(MODEL)
        anchor = read(ORIGIN / "checkpoints/update_0000/COMPLETE.json")
        if (anchor["version"] != 0 or policy.collection_adapter_hash != anchor["adapter_sha256"]
                or policy.frozen_sha256 != anchor["frozen_sha256"]):
            raise ValueError("fresh policy differs from the original GRPO step-zero initialization")
        opt = new_optimizer(policy)
        prior = read(run / "journal.json") if (run / "journal.json").exists() else None
        state = restore_or_start(run, prior, digest(protocol), protocol, policy, opt, repair_reason, plan)
        if state["version"]:
            manifest = read(run / f"checkpoints/update_{state['version']:04d}/manifest.json")
            if state["duals"] != manifest["metadata"]["committed"]["duals"]:
                raise ValueError("checkpoint and journal duals differ")
        while state["version"] < UPDATES:
            step = state["version"]
            if policy.version != step or policy.collection_adapter_hash != state["policy_sha"]:
                raise ValueError("policy and journal differ")
            maintain(run, step)
            policy.eos_ids = list(EOS) if step + 1 >= FIRST else [248044]
            schedule = plan[step]
            for group in schedule["groups"]:
                ds.public((group["source"], group["id"]))
            collect(run, state, ds, policy, schedule)
            groups = source_groups(run, state, schedule)
            prepared = objective(run, state, schedule, groups)
            entropy = aggregate(groups, expected_eos_ids=policy.eos_ids)
            metrics = update(policy, opt, groups, step=step, chspo=prepared, observe_objective=True,
                             progress=lambda event: progress_callback(run, step, event))
            metrics["policy_entropy"] = entropy
            metrics["cgrpo"] = {k: v for k, v in prepared.items() if k != "advantages"}
            if (policy.version != step + 1 or metrics["actor_sha256_before"] != state["policy_sha"]
                    or metrics["actor_sha256_after"] != policy.collection_adapter_hash):
                raise ValueError("invalid C-GRPO actor transition")
            committed = dict(state, version=step + 1, policy_sha=policy.collection_adapter_hash,
                             pending=[], accepted={}, rejections={}, duals=prepared["next_duals"])
            committed.pop("rng", None)
            result = dict(step=step + 1, policy_version_sampled=step, schedule=schedule, metrics=metrics,
                          attempts=state["attempts"], episodes=[state["accepted"][str(i)] for i in range(16)])
            status(run, "checkpointing", step=step + 1)
            save(run, step + 1, policy, opt, dict(protocol_sha=digest(protocol), committed=committed,
                 update=result, parent_journal_sha=digest(state), scheduler=dict(actual_updates=step + 1)))
            durable(run / "updates" / f"{step+1:04d}.json", result)
            state = committed
            write_state(run, state)
            status(run, "step_complete", version=step + 1, loss=metrics["loss"])
        maintain(run, state["version"])
        status(run, "arm_complete", version=state["version"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repair-reason", default="")
    os.umask(0o077)
    train(parser.parse_args().repair_reason)
