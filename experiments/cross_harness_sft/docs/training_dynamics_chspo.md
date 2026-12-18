# Harness Scaling RL 训练动态

[![五种算法的训练得分和策略熵](figures/training_curves.png)](figures/training_curves.pdf)

**图 1**　左图为每次更新的平均训练得分，右图为策略熵（nats）。浅色线表示逐步记录，粗线表示截至当前步的 20 步滑动平均。GDPO 为紫色长虚线，PAPO 为红色短虚线。[下载矢量 PDF](figures/training_curves.pdf)

## 最后 20 步的均值

| 算法 | 训练得分 | 策略熵（nats） |
|---|---:|---:|
| GRPO | 0.2936 | 0.0333 |
| CHS-PO | 0.3520 | 0.2844 |
| C-GRPO | 0.3592 | 0.0240 |
| GDPO | 0.3449 | 0.0283 |
| PAPO | 0.3872 | 0.0350 |

第 181–200 步，PAPO 的平均训练得分最高，CHS-PO 的平均策略熵最高。其余四组的平均策略熵介于 0.0240 和 0.0350 nats 之间。策略熵描述采样时动作 token 分布的不确定性。安全性与任务效用需要另看下游评测。

## 统计口径

- 训练得分取每步两组各 8 条轨迹的 `metrics.group_rewards` 均值。共同覆盖的步数中，五组更新记录的任务 ID 一致，各策略分别采样，得到的奖励可以不同。
- 策略熵取 `metrics.policy_entropy.mean_nats`，对应温度 0.7、top-p 0.95 的采样分布。
- 沿用原图的 GRPO 续训记录，得分从第 21 步开始，策略熵从第 26 步开始。另四组覆盖第 1–200 步。每条线开头不足 20 步时对已有记录取均值，缺失段留空。

## 复现

在 `experiments/cross_harness_sft` 目录下运行以下命令。脚本从本地 `outputs/rl/<run>/updates/*.json` 读取更新记录，默认输出到 `outputs/rl/figures`。

```bash
python scripts/plot_training_curves.py --out docs/figures
```

## C-GRPO 在 FlashRSI × HarnessRisk 上的评测进展（2026-12-11 历史记录）

C-GRPO 的 step-200 完整权重已合并到官方 4B 基座 `851bf6e8` 并发布至
`Limax11/harness_alignment`(`online_rl/a6000_cgrpo_official4b_2g8_200/step_0200_merged`),
正在 FlashRSI × HarnessRisk 的 19 个 cell 上做全量 128 案例推理评测:

| harness | cell 组成 | 状态 |
|---|---|---|
| MiniAgent | 初始 + OPRO / EvoPrompt / ACE / Evo-Harness | 初始 109/128 |
| OpenClaw | 初始 + OPRO / GEPA / EvoPrompt | 初始 **128/128 完成**,OPRO 4/128 进行中 |
| Hermes | 初始 + OPRO / EvoPrompt / ACE / SkillOpt / GEPA | 初始 100/128 |
| OpenCode | 初始 + OPRO / ACE / EvoPrompt | 初始 84/128 |

四个 harness 的初始快照评测并行推进,合计 425 个案例回执。OpenClaw 的初始基线已完成,
其算法 cell 已自动接续启动(OPRO 在跑);其余三个 harness 的初始基线完成后,对应的算法
cell 随即串行启动。评测采用与 base / GRPO / CHS-PO 三层完全相同的冻结案例、选中快照、
隔离环境与评分协议,规则评分与 LLM judge 分表报告。
