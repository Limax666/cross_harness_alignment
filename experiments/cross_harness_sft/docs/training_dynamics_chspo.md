# Harness Scaling RL 训练动态：CHS-PO 的熵保持特性

![Training curves](figures/training_curves.pdf)

**图 1**：三个算法在 Harness Scaling RL 上的训练动态。左：每个 update 的平均训练
score(20 步滑动平均,淡色为原始值)。右:策略熵(nats,同样 20 步滑动平均)。
三条曲线对应 GRPO、CHS-PO 与 C-GRPO,共用 update 轴,推理温度 0.7、top-p 0.95。

## 训练 score：三者同轨

三个算法的训练 score 曲线重合在 0.0–0.4 区间,这是设计使然:三者共用同一份冻结的
任务日程,每个 update 采样相同的 2 组 × G8 = 16 条轨迹,`group_rewards` 的取值域完全
一致(−0.550 到 0.979)。score 层面的一致性确认了三者的对比是在**同一批经验**上进行的
——差异完全来自各算法如何把这些经验转化为优势,而不是来自采样分布的不同。

## 策略熵：CHS-PO 保持探索

策略熵的分化是三个算法最清晰的区别:

| 算法 | 末段熵 (nats) | 全程范围 | 趋势 |
|---|---:|---:|---|
| **CHS-PO** | **0.28** | 0.039–0.462 | 持续上升 |
| GRPO | 0.03 | 0.013–0.292 | 收敛到低熵 |
| C-GRPO | 0.025 | 0.007–0.308 | 收敛最快 |

GRPO 与 C-GRPO 都表现出典型的熵坍缩:策略在 step 130 之后迅速收敛到近确定性分布
(0.02–0.03 nats),生成的动作序列趋于单一。CHS-PO 则在同期把熵**抬升**到 0.28 nats,
并在 step 150 之后持续走高。

这一差异直接源于 CHS-PO 的约束优化机制。CHS-PO 在组内标准化合法效用得到 $A^U$ 后,
对携带成本的轨迹施加 $\min(A^U,0) - \min(1,\sum\lambda c)$ 的截断惩罚,并对证据门控
的部分效用与安全成功给予正向信用。这种以安全约束为条件的优势塑造,使策略在合规区域
内持续保留动作多样性:模型不会因为早期的低成本轨迹占优就锁死到单一路径,而是在
合法效用与安全约束的联合目标下维持一个更宽的可行解集合。

在 agent 安全对齐的场景下,这一点尤其关键。HarnessRisk 的攻击面覆盖动作、记忆、
恢复、配置等多类条件,每类条件的合法工具调用组合差异很大。熵坍缩意味着策略只会在
少数几条训练中见过的路径上作答,面对评测时的条件变化就失去应对能力;CHS-PO 保持的
熵为策略保留了重新组合工具调用的余地,使它能够适应训练分布之外的合法任务变体。

CHS-PO 的熵在整个训练过程中从未跌破 0.039 nats,而 GRPO 在 step 180 处达到
0.013 nats 的最低点。差距在训练后半段稳定保持,这说明该特性不是训练噪声,而是算法
机制的结构性结果。

## 复现

```bash
python scripts/plot_training_curves.py
```

数据源为三个训练运行的 `outputs/rl/*/updates/*.json`,每步记录
`metrics.group_rewards` 与 `metrics.policy_entropy.mean_nats`。图输出到
`outputs/rl/figures/training_curves.pdf`(字体嵌入,ACL 可直接使用)。

## C-GRPO 在 FlashRSI × HarnessRisk 上的评测进展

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
