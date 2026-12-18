#!/usr/bin/env python3
"""Render the five Harness Scaling RL runs from recorded update metrics."""
import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RL = ROOT / "outputs/rl"
RUNS = [
    ("GRPO", "a6000_r1_lora_2g8_300_20261121", "#257de0", "solid"),
    ("CHS-PO", "a6000_chspo_official4b_2g8_200", "#f47230", "solid"),
    ("C-GRPO", "a6000_cgrpo_official4b_2g8_200", "#00b894", "solid"),
    ("GDPO", "a6000_gdpo_official4b_2g8_200", "#7851ba", (0, (4.0, 1.7))),
    ("PAPO", "a6000_papo_official4b_2g8_200", "#cb365f", (0, (1.45, 1.45))),
]
WINDOW = 20
TEXT, MUTED, GRID = "#191919", "#555555", "#e4e4e4"


def series(root, name, run):
    # Match the published GRPO continuation. Its entropy logging starts at 26.
    score, entropy = [], []
    for step in range(21 if name == "GRPO" else 1, 201):
        path = root / run / "updates" / f"{step:04d}.json"
        row = json.loads(path.read_bytes())
        metrics = row["metrics"]
        groups = metrics["group_rewards"]
        if row["step"] != step or [len(g) for g in groups] != [8, 8]:
            raise ValueError(f"Unexpected step or rollout count in {path}")
        rewards = [x for group in groups for x in group]
        if not all(map(math.isfinite, rewards)):
            raise ValueError(f"Invalid score in {path}")
        score.append((step, sum(rewards) / len(rewards)))
        if name == "GRPO" and step < 26:
            continue
        value = metrics["policy_entropy"]["mean_nats"]
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid entropy in {path}")
        entropy.append((step, value))
    return score, entropy


def moving_average(values, window=WINDOW):
    return [sum(values[max(0, i-window):i]) / min(i, window)
            for i in range(1, len(values) + 1)]


def place_labels(ax, entries):
    """Fan out crowded endpoints in display order, leaving the data unchanged."""
    lower, upper = ax.get_ylim()
    ordered = sorted(entries, key=lambda e: e[1])
    gap = 0.057
    heights = [(y - lower) / (upper - lower) for _, y, _ in ordered]
    # Keep each tight group centered on its endpoints where space allows.
    start = 0
    for end in range(1, len(heights) + 1):
        if end < len(heights) and heights[end] - heights[end-1] < gap:
            continue
        center = sum(heights[start:end]) / (end - start)
        low = max(0.026, center - gap * (end - start - 1) / 2)
        for i in range(start, end):
            heights[i] = max(low + (i - start) * gap, heights[i-1] + gap if i else 0)
        start = end
    for (name, y, color), pos in zip(ordered, heights):
        ax.plot([1, 1.065, 1.084], [(y - lower) / (upper - lower), pos, pos],
                color=color, lw=0.8, transform=ax.transAxes, clip_on=False)
        ax.text(1.101, pos, name, transform=ax.transAxes, va="center",
                color=TEXT, fontsize=7.2)


def draw(data, out):
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42,
                         "ps.fonttype": 42, "axes.unicode_minus": True})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharex=True)
    fig.subplots_adjust(left=0.081, right=0.885, bottom=0.245, top=0.953, wspace=0.525)
    for j, (ax, ylabel) in enumerate(zip(axes, ("Training score", "Policy entropy (nats)"))):
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color(GRID)
        ax.grid(axis="y", color=GRID, lw=0.55)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, labelsize=8, length=3, width=0.6)
        ax.set(xlim=(0, 200), xticks=[0, 50, 100, 150, 200])
        ax.set_xlabel("Update", fontsize=8.5, color=MUTED)
        ax.set_ylabel(ylabel, fontsize=8.5, color=MUTED)
        entries = []
        for name, _, color, style in RUNS:
            steps, raw = zip(*data[name][j])
            smooth = moving_average(raw)
            ax.plot(steps, raw, color=color, lw=0.5, alpha=0.17, zorder=2)
            ax.plot(steps, smooth, color=color, lw=1.55, linestyle=style,
                    label=name, zorder=3, dash_capstyle="round")
            entries.append((name, smooth[-1], color))
        place_labels(ax, entries)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center",
               ncol=5, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 0.0),
               labelcolor=TEXT, handlelength=2.3, columnspacing=1.7)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "training_curves.pdf", metadata={"CreationDate": None})
    fig.savefig(out / "training_curves.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=RL)
    parser.add_argument("--out", type=Path, default=RL / "figures")
    args = parser.parse_args()
    draw({name: series(args.root, name, run) for name, run, *_ in RUNS}, args.out)
