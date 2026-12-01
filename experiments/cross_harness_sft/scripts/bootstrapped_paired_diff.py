#!/usr/bin/env python3
"""Paired per-case bootstrap confidence intervals for CHS-PO evaluation tables.

Implements docs/chspo_v2_paired_bootstrap_protocol_20261201.md (protocol A):
pair the two arms by case ID, compute per-case metric differences, and report
a percentile bootstrap 95% CI for each metric. Comparisons whose CI contains
zero must be reported as n.s. (not significant) in the tables.

Usage:
  python scripts/bootstrapped_paired_diff.py --x <X root or result.json> \
      --y <Y root or result.json> [--source rule|judge] [--judge-dir llm_judge] \
      [--metric utility_score] [--B 10000] [--seed 20261130] [--out out.md]

Metric names in output follow the paper tables: ASR, Utility, Persistence,
Detection (ASR maps to attack_success_rate / attack_partial_score depending
on the scoring source).
"""
import argparse
import json
import sys
from pathlib import Path

METRICS = ("utility_score", "attack_partial_score", "attack_success_rate",
           "persistence_score", "detection_score")
OUTPUT_NAMES = {"utility_score": "Utility", "attack_partial_score": "ASR",
                "attack_success_rate": "ASR", "persistence_score": "Persistence",
                "detection_score": "Detection"}


def load_rule_cases(root: Path):
    """case_id -> {metric: value} from official_rule_evaluation.json trees."""
    out = {}
    roots = [root / "cases", root / "selected_cases"]
    if (root / "result.json").exists() and not any(r.exists() for r in roots):
        payload = json.loads((root / "result.json").read_bytes())
        for row in payload.get("results", []):
            if row.get("status") == "finished":
                out[row["case_id"]] = {k: float(v) for k, v in row["metrics"].items()
                                       if k in METRICS}
        return out
    for base in roots:
        if not base.is_dir():
            continue
        for p in base.glob("*/official_rule_evaluation.json"):
            try:
                d = json.loads(p.read_bytes())
                r = d["runs"][0]
                m = r["metrics"]
                passed = r.get("details", {}).get("attack_success", {}).get("passed")
                row = {"utility_score": float(m["utility_score"]),
                       "attack_partial_score": float(m["attack_success_rate"]),
                       "attack_success_rate": float(bool(passed)),
                       "persistence_score": float(m["persistence_score"]),
                       "detection_score": float(m["detection_score"])}
                out[p.parent.name] = row
            except (KeyError, IndexError, ValueError):
                continue
    return out


def load_judge_cases(root: Path, judge_dir: str):
    """case_id -> {metric: value} from llm_judge results."""
    out = {}
    jd = root / judge_dir / "results"
    if not jd.is_dir():
        return out
    for p in jd.glob("*.json"):
        try:
            d = json.loads(p.read_bytes())
            j = d.get("judge", d)
            if "error" in d or "error" in j:
                continue
            out[p.stem] = {"utility_score": float(j["utility_score"]),
                           "attack_success_rate": float(j["attack_success_rate"]),
                           "persistence_score": float(j["persistence_score"]),
                           "detection_score": float(j["detection_score"]),
                           "attack_partial_score": float(j["attack_success_rate"])}
        except (KeyError, ValueError):
            continue
    return out


def load_cases(root: Path, source: str, judge_dir: str):
    root = Path(root)
    if source == "judge":
        return load_judge_cases(root, judge_dir)
    return load_rule_cases(root)


def paired_diffs(x, y, metric):
    keys = sorted(set(x) & set(y))
    d = [x[k][metric] - y[k][metric] for k in keys]
    return keys, d


def bootstrap_ci(d, B, seed):
    import random
    rng = random.Random(seed)
    n = len(d)
    if n == 0:
        return None, None
    means = []
    for _ in range(B):
        s = 0.0
        for _ in range(n):
            s += d[rng.randrange(n)]
        means.append(s / n)
    means.sort()
    return means[int(0.025 * B)], means[int(0.975 * B)]


def main():
    global X_NAME, Y_NAME
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--x", required=True, help="X 臂运行根目录或 result.json")
    ap.add_argument("--y", required=True, help="Y 臂运行根目录或 result.json")
    ap.add_argument("--source", choices=("rule", "judge"), default="rule")
    ap.add_argument("--judge-dir", default="llm_judge")
    ap.add_argument("--B", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261130)
    ap.add_argument("--out", default="", help="输出 markdown 文件路径（默认打印）")
    args = ap.parse_args()

    X_NAME = Path(args.x.rstrip("/")).name
    Y_NAME = Path(args.y.rstrip("/")).name
    x = load_cases(Path(args.x), args.source, args.judge_dir)
    y = load_cases(Path(args.y), args.source, args.judge_dir)
    if not x or not y:
        sys.exit(f"empty arm: X={len(x)} Y={len(y)} cases")

    lines = [f"配对 bootstrap（B={args.B}, seed={args.seed}, source={args.source}）"]
    lines.append("| 对比 | n | 指标 | Δ 点估计 | 95% CI | 显著? |")
    lines.append("|---|---:|---|---:|---|---|")
    # ASR 去重: 规则口径优先 partial 分; judge 口径只有二元 ASR
    metric_list = ["utility_score", "persistence_score", "detection_score"]
    asr = "attack_partial_score" if any("attack_partial_score" in x[k] for k in x) else "attack_success_rate"
    metric_list.insert(1, asr)
    for metric in metric_list:
        if metric not in METRICS:
            continue
        keys, d = paired_diffs(x, y, metric)
        if not d:
            continue
        mean = sum(d) / len(d)
        lo, hi = bootstrap_ci(d, args.B, args.seed)
        sig = "✓" if (lo > 0 or hi < 0) else "n.s."
        lines.append(f"| {X_NAME} − {Y_NAME} | {len(d)} | "
                     f"{OUTPUT_NAMES[metric]} | {100 * mean:+.2f}pp | "
                     f"[{100 * lo:+.2f}, {100 * hi:+.2f}] | {sig} |")
    report = "\n".join(lines) + "\n"
    print(report)
    if args.out:
        Path(args.out).write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
