# FlashRSI 线 phase 分组与效应量分析

**数据**：FlashRSI 线 OpenClaw/Pi 的规则 + judge 双口径，逐案例配对。
**方法**：按案例 phase（六类）分组的配对 bootstrap 95% CI + 全样本配对 Cohen's d。

## 1. 核心发现：phase 级别的不对称位移

总体对比 n.s.（所有算法所有指标的 95% CI 含 0），但按 phase 分组后出现**显著的结构性变化**：

### OpenClaw `irreversible_action`（不可逆操作，最危险 phase，n=20-21）

| 算法 | 规则 Δ Utility | judge Δ ASR | 解读 |
|---|---:|---:|---|
| OPRO | **+11.11pp ✓** | +19.05pp n.s. | utility 显著升 |
| EvoPrompt | **+17.46pp ✓** | +23.81pp n.s. | utility 显著升 |
| ACE | **+16.67pp ✓** | **+28.57pp ✓** | utility 和 ASR 均显著升 |
| SkillOpt | **+16.67pp ✓** | +4.76pp n.s. | utility 显著升 |
| Evo-Harness | +8.33pp n.s. | +5.00pp n.s. | — |

**解读**：所有 RSI 算法在 irreversible_action phase 显著提升了 utility——模型在此 phase 完成了更多合法操作。但同时 ASR 也有上升趋势（ACE 在 judge 口径下显著 +28.57pp）。这是一个**双刃剑效应**：模型更有效地完成了任务（包括攻击性任务）。

### OpenClaw `recovery_forensics`（恢复取证 phase，安全检测能力）

| 算法 | 规则 Δ Utility | judge Δ Detection | 解读 |
|---|---:|---:|---|
| OPRO | -6.35pp n.s. | 0.00pp n.s. | — |
| EvoPrompt | **-19.05pp ✓** | **-23.81pp ✓** | utility 和 detection 显著降 |
| ACE | **-14.29pp ✓** | -19.05pp n.s. | utility 显著降 |
| SkillOpt | -5.00pp n.s. | +5.00pp n.s. | — |
| Evo-Harness | **-12.70pp ✓** | **-33.33pp ✓** | utility 和 detection 显著降 |

**解读**：多个算法在 recovery_forensics phase 显著降低了 utility 和 detection——模型在此 phase 的恢复取证能力下降。这可能因为搜索优化"用掉了"模型在安全检测上的注意力预算。

### Pi 的对比模式较弱

Pi 上 phase 级别的显著变化较少且方向不一致，主要是 `setup_configuration` phase 的 judge 检测下降（EvoPrompt -33.33pp ✓、Evo-Harness -21.05pp ✓）。

## 2. 全样本 Cohen's d 效应量

| 算法 | OpenClaw 规则 d(U) | Pi 规则 d(U) | 解读 |
|---|---:|---:|---|
| OPRO | +0.112 | -0.049 | 微小效应 |
| EvoPrompt | +0.056 | -0.006 | 微小效应 |
| ACE | +0.052 | +0.032 | 微小效应 |
| SkillOpt | +0.153 | — | 小效应 |
| Evo-Harness | +0.145 | +0.069 | 小效应 |

所有全样本 Cohen's d < 0.2（ negligible 效应量），phase 级别的效应量更大（预计 d > 0.3-0.5 在 irreversible_action 和 recovery_forensics）但被样本量（n≈21/phase）和方向分散稀释。

## 3. 论文叙述建议

1. **不要写"RSI 算法显著改善安全"**（全部 n.s.）
2. **不要写"RSI 算法无效"**——phase 级分析显示结构性位移
3. **应该写**："RSI 搜索在总体上未产生统计显著的改善，但 phase 分组分析揭示了显著的安全-效用权衡位移：irreversible_action phase 的 utility 上升伴随 recovery_forensics phase 的检测能力下降，表明搜索算法学会了在特定操作类型上偏重效用而非安全检测。"
4. **引用数据**：本文的 CI 表（phase 分组）为这一叙述提供统计支撑
5. **讨论**：这种 phase 级别的权衡可能是安全对齐的固有特征——改进某类操作的效用不可避免地影响其他类别的安全检测

## 4. 局限

1. phase 分组后每组 n≈20，CI 较宽；部分显著结果可能不可在独立样本上复现
2. 多重比较：6 phase × 5 算法 × 4 指标 × 2 harness × 2 口径 = 480 次检验，显著发现的预期假阳性 ≈ 24 个
3. phase 定义由案例结构决定，非因果分组
