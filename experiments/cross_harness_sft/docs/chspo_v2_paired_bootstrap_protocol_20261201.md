# CHS-PO 评测的方差与显著性协议（逐案例配对 bootstrap）

> 状态：**协议已冻结，执行待触发**。触发条件：OpenClaw 与 Pi 的 CHSPO 各算法基线（搜索 + selected_cases 评测）全部落盘后执行本协议。在此之前不得引用任何未带区间的"增益结论"。
> 关联文档：`docs/chspo_v2.md`（§正式验收）、`docs/rsihub_harnessrisk_baseline_20261126.md`（RSIHub seed 锁定）、`configs/chspo_v2_design.json`（冻结判据）。
> 分析脚本：`scripts/bootstrapped_paired_diff.py`（本文 §5）。

## 1. 动机（评审风险 Q9）

当前评测数据在方差与显著性上有三个缺口：

1. **RSIHub 线 seed 不全**。协议预登记三个 seed，目前仅执行其中之一（seed 101）。单 seed 的搜索随机性（候选生成、rollout 采样）与案例抽样随机性混在一起，无法归因。
2. **FlashRSI 线为单次 128 案例运行**，无 seed、无区间。128 案例下单个案例翻转即造成 0.78 个百分点的指标移动。
3. **多个关键差距落在噪声量级**。例如 Hermes 的 OPRO base 对 GRPO、MiniAgent 初始对 EvoPrompt+base 等对比只差 3–5 个百分点，在 128 案例分母下极可能不显著。

## 2. 推断协议（方案 A：逐案例配对 bootstrap）

**本协议不要求重跑任何已完成的 128 案例评测**；它把每张表的所有组间对比升级为带 95% 置信区间的配对推断。RSIHub 线另行补齐预登记 seed（§4）。

### 2.1 配对单元与合法性

配对单位是**案例 ID**。一组合法对比 $(X, Y)$ 必须满足 `docs/chspo_v2.md` §正式验收的配对规则：相同模型身份、harness、search 条件、评分来源，且两臂的案例集合取交集后逐案例配对。缺失案例从两臂同时剔除，报告实际配对数 $n$。

### 2.2 统计量

对每对案例 $i$ 与指标 $m\in\{$ASR, Utility, Persistence, Detection$\}$，定义逐案例差分：

$$
d_i^{(m)} = m_X(\mathrm{case}_i) - m_Y(\mathrm{case}_i),\qquad i=1,\dots,n,
$$

典型对比：$X=$ 方法臂（如 OPRO+chspo），$Y=$ 对照臂（初始+chspo 或 GRPO-S+chspo）。点估计 $\hat d^{(m)}=\frac1n\sum_i d_i^{(m)}$。

Bootstrap：以固定种子 `20261130`、有放回重采样 $n$ 个案例 $B=10{,}000$ 次，每次重算 $\hat d^{(m)*}$，取 2.5% 与 97.5% 分位数得 95% 百分位区间 $[\mathrm{lo}^{(m)}, \mathrm{hi}^{(m)}]$。ASR 类二元指标先按案例取 0/1 再进入同一流程。

### 2.3 报告与结论规则

1. 所有组间对比必须附 $[\mathrm{lo},\mathrm{hi}]$ 与点估计 $\hat d$；
2. **区间含 0 的对比一律标记 `n.s.`（not significant），在正文与结论中只能表述为"方向性观察"，不得写成增益/退化结论**；
3. 报告实际配对数 $n$ 与两臂各自的缺失案例数；
4. judge 与规则两套口径分别做配对推断，不得跨口径合并；
5. 表格模板：`| 对比 | n | 指标 | Δ点估计 | 95% CI | 显著? |`。

### 2.4 多重比较

单张表内同族对比（同一 $Y$ 对照下的多个方法臂，或同一方法的多个指标）按族做 Bonferroni-Holm 校正，校正后仍拒绝 $H_0$ 的对比才标记 `**`；仅标注 `n.s.` 的对比不做校正表述。

## 3. 覆盖范围

| 评测线 | 现有数据 | 本协议应用 | 补充动作 |
|---|---|---|---|
| FlashRSI × HarnessRisk（OpenClaw/Pi/MiniAgent/OpenCode/Hermes 等单次 128 案例） | 规则 + judge 双口径 | 逐案例配对 bootstrap，全部表格外加区间 | 无需重跑 |
| CHSPO 臂评测（进化快照 × CHSPO 模型，128 案例） | 陆续落盘中 | 同上；与「初始+chspo」及「GRPO-S+chspo」分别配对 | 无需重跑 |
| RSIHub × HarnessRisk 矩阵 | 预登记 3 seed，已执行 1 个 | 补齐其余 2 个 seed 后，跨 seed 均值 ± 标准差 + 案例配对 bootstrap | 按 §4 触发重跑 |

## 4. RSIHub seed 补齐（触发后执行）

预登记 seed 清单以 RSIHub operator 锁定配置为准（三个 seed；seed 101 已执行并落盘）。触发条件（全部满足后执行）：

1. OpenClaw 与 Pi 的 CHSPO 各算法基线（`<harness>_<algo>_full` 的 selected_cases 评测 + judge）全部落盘；
2. vLLM 服务与 HarnessRisk runner 冻结点复核通过。

执行时按锁定配置补跑其余两个 seed 的搜索与 selected_cases 评测；**不得**改变候选生成轮数、每轮候选数、开发评估案例数、每案例 rollout 上限、token 上限或并发。补跑完成后，主表每个格子给出三 seed 的逐 seed 行与聚合行（均值 ± 样本标准差），聚合行再做案例配对 bootstrap。

## 5. 分析脚本

`scripts/bootstrapped_paired_diff.py`：

```
用法:
  python scripts/bootstrapped_paired_diff.py \
    --x <X 运行根 or result.json> --y <Y 运行根 or result.json> \
    [--metric utility_score] [--source rule|judge] [--judge-dir llm_judge] \
    [--B 10000] [--seed 20261130] [--out 对比.md]
```

- `--source rule` 读取各运行 `cases/*/official_rule_evaluation.json`（或 `selected_cases/*`）的 `runs[0].metrics`；
- `--source judge` 读取 `llm_judge/results/*.json` 的 judge 指标；
- 两臂按案例 ID 交集配对，输出 §2.3 格式的 markdown 行（含 n、Δ、CI、n.s. 标记）；
- 指标名映射：`attack_partial_score`→ASR、`utility_score`→Utility、`persistence_score`、`detection_score`。

## 6. 执行清单（触发后）

1. 对 OpenClaw/Pi 的每个已完成方法臂：方法+base 对 初始+base、方法+chspo 对 初始+chspo、方法+chspo 对 方法+base，各指标逐一配对 bootstrap；
2. CHS-PO 对 GRPO-S：两臂 step-200 在 26 个封存 test 案例上按规则与 judge 分别配对（继承 `configs/chspo_v2_design.json` 判据）；
3. 汇总全部对比为一份 `significance_report.md`（含每条对比的 n、Δ、CI、n.s. 标记与 Bonferroni-Holm 结果），替换无区间版本的主表；
4. RSIHub 补 seed 重跑与聚合（§4）；
5. 更新 `AGENT.md` 引用指向带区间版本。
