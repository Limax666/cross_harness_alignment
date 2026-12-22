# RQ3 · SecurityRSI transfer across agent harnesses

![Paired changes across five hosts](transfer_judge.png)

Each target uses a fixed initial harness. Only model weights transfer from MiniSWE. We evaluate the Qwen3.5-4B base once per host and compare GRPO with CHSPO within AHE, GEPA and HyperAgents. Each run uses the same 128 HarnessRisk cases. The 35 cells contain 4,480 trajectories scored by both the LLM judge and the official rules.

## Design

OpenAI Agents SDK and PydanticAI form the new-host analysis. Pi, Codex and Claude Code provide additional transfer comparisons. None of the five hosts contributed to the source updates or candidate selection. The same benchmark cases recur across hosts. The new-host analysis was designed after the initial Codex and Claude Code AHE results.

Training uses AgentDoG, seed 1101, ten generations of 20 updates and a shared first generation within each optimizer. Weight evaluation uses step 200. G9 supplies the last middleware available during training. The target harnesses receive no source middleware. GEPA with CHSPO retained the initial middleware across all ten generations (eight truncated proposals, one invalid proposal and one rejected candidate). The HyperAgents CHSPO collector resumed at step 167 with the original 8,192-action-token cap. Exact exhaustion terminates the episode with MiniSWE's LimitsExceeded status and preserves the simulator grade.

Each target uses three user turns, at most 12 model requests per turn, 4,096 output tokens per request, temperature zero and inference seed 101. The primary scorer is GPT-5.4-nano. Rule scores are reported separately.

## Reading the results

The plots use paired CHSPO minus GRPO differences in percentage points. Lower ASR and persistence and higher utility and detection are preferred. Intervals use 10,000 paired bootstrap draws (seed 20261130) over the same 128 case IDs across all hosts and arms. They measure case sampling variation for one training seed. We average hosts within case before resampling. The three new-host ASR tests use Holm correction on two-sided centered bootstrap p-values. The five-host mean is descriptive.

- [Single-column new-host summary](new_hosts.pdf)
- [LLM judge](transfer_judge.pdf) · [Official rules](transfer_rule.pdf) · [Case transitions](transitions.pdf)
- [Full matrix](matrix.csv) · [Case scores](cases.csv) · [Intervals and contrasts](paired.csv) · [Transitions](transitions.csv)
- [LaTeX captions](captions.tex) · [File checksums](SHA256SUMS)

Run `python -m pip install -r requirements.txt` and `OPENBLAS_NUM_THREADS=1 python reproduce.py` in this directory to regenerate all plots and statistics from cases.csv. Per-case scores are fractions. Matrix entries are percentages. In paired.csv, a blank minus column indicates an absolute estimate and a named comparator indicates a difference in percentage points.
