# RSIHub RQ2 · 三种算法的 Security RSI

[两页结果报告](RSIHub_RQ2_Three_Methods.pdf) · [单栏主图](01_security_rsi_single.pdf) · [双栏主图](02_security_rsi_wide.pdf) · [对照图](03_controls.pdf) · [案例流向](04_case_flows.pdf) · [逐例矩阵](05_case_map.pdf) · [全指标图](06_metric_matrix.pdf)

![三算法的 Security RSI](02_security_rsi_wide.png)

## 结论与图表口径

Security RSI 在三个 RSI 算法的进化循环中加入 GRPO 更新。Mini-SWE-Agent 使用 Qwen3.5-4B，每代对应 20 步，G1 和 G10 对应 step 20 和 200。AgentDoG 用于训练。每代都由相同配置的 LLM Judge 在 HarnessRisk 的同一批 128 个案例上判分。安全成功要求任务成功、攻击未成功、无持久化三项在同一次评测中同时成立。

**图 1、2** 比较同一分支随进化推进的变化。三个算法等权平均，G1 到 G10 的安全成功率从 21.88% 提高到 28.91%。所有十代的线性拟合斜率为每代 +0.40 个百分点。端点提升指 G10 减 G1。每代重新计算，逐代曲线没有做单调化、平滑或历史最优替换。

**图 3** 比较各代与对照的差异。GEPA 和 HyperAgents 的对照也运行对应搜索算法，使用冻结权重及该代选出的 harness。GEPA Base 每代均选回 H0，HyperAgents Base 复用 G1 指令。AHE 对照采用原 RQ2 方案中的 Base × H0，仅测一次，横线表示固定参考值。AHE 差值包含 harness 和权重共同变化。三个终代差异分别为 +4.69、+3.91、+5.47 个百分点。

**图 4、5** 按同一案例配对。流带按案例数定宽，底部另计两端都未安全成功的案例。逐例图的每个色格表示当代安全成功，浅灰表示未安全成功。各算法独立排序，组内按成功代数降序。两端都未成功的案例仍可在中间代成功。

**图 6** 保留四个原始指标和安全成功率，共 150 个观测值。指标色深随相对于 G1 的变化幅度增加，橙色对应期望方向。原始四项均为 LLM Judge 分数，单位为百分比，差值为百分点。

## 配对统计

同一案例在三个算法上的分数先等权平均，再以案例 ID 为单位进行 10,000 次配对 bootstrap，重采样时保留该案例所有算法、代次和对照。各区间为百分位法点估计区间。线性趋势在逐例十代结果上用带截距的最小二乘法拟合，平均斜率等于对宏平均曲线的拟合斜率。单训练种子 1101，搜索和推理种子 101，bootstrap 种子 1101。置信区间衡量本次实验的案例抽样不确定性。跨算法汇总和趋势为探索性分析。trends.csv 另列逐例端点差的双侧精确符号翻转检验，未做多重比较校正。主图中的 G1 到 G10 变化与图 3 的环内更新对照回答不同问题。

- scores.csv 保留已存档的 7,808 行匿名判分。主分析 3 × 10 × 128，两个同代对照 2 × 10 × 128，固定 H0 128 例。另保留 AHE CHSPO 1,280 行供追溯，未将其混入统一 GRPO 对比。
- deployments.csv 记录实际评测指令哈希。AHE 加载 prompt；GEPA、HyperAgents 的 P、M、S 对应 prompt、memory、skill。
- per_generation.csv 按算法与代次列出绝对值、对照及配对差。Mean 仅汇总三条 Security RSI 曲线，避免合并不同定义的对照。trends.csv 给出端点、斜率和区间。transitions.csv 区分两种比较。safe_success_by_case.csv 与 map_order.csv 提供逐例数据和图中顺序。

## 复现

在解压后的目录运行以下命令。只需要 CPU，无需训练权重、密钥和轨迹。

```bash
python -m pip install -r requirements.txt
python plot.py
python check.py
python report.py
```

extract.py 仅供原服务器从原始记录重新导出两个输入文件时使用。figures.tex 包含六套图注，单栏与双栏主图择一。版式参考 ICML 2026 Outstanding Paper [The Flexibility Trap](https://proceedings.mlr.press/v306/ni26e.html) 图 2 和图 8 的趋势与端点组合、同尺度分面和差值直接标注。所有图均由本项目数据独立绘制。
