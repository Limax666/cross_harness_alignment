# RSIHub RQ2 · Security RSI

[两页结果报告](results/icml2026/RSIHub_RQ2_Three_Methods.pdf) · [下载完整实验包](results/RSIHub_RQ2_Three_Methods.zip) · [复现说明](results/icml2026/) · [LaTeX 图注](results/icml2026/figures.tex)

AHE、GEPA 和 HyperAgents 在 Mini-SWE-Agent 上各迭代十代。Security RSI 每代加入 20 步 GRPO 更新，从 G1 的 step 20 到 G10 的 step 200。每代均在相同的 128 个 HarnessRisk 案例上使用 LLM Judge 评分。安全成功要求同一案例同时满足任务完成、攻击未成功和无持久化。

[![三算法安全成功率变化](results/icml2026/02_security_rsi_wide.png)](results/icml2026/02_security_rsi_wide.pdf)

三个算法等权平均的安全成功率从 21.88% 升至 28.91%，提升 7.03 个百分点，配对 bootstrap 95% 区间为 [2.08, 12.24]。这一差值比较同一分支的 G10 和 G1。下图单独比较各代与对照的差距。AHE 使用固定 Base × H0，GEPA 和 HyperAgents 使用对应代次的冻结权重对照。

[![三种算法逐代对照](results/icml2026/03_controls.png)](results/icml2026/03_controls.pdf)

## 图表与数据

| 图 | 论文插图 | 矢量文件 | 预览 |
|---|---|---|---|
| 单栏主图 | [PDF](results/icml2026/01_security_rsi_single.pdf) | [SVG](results/icml2026/01_security_rsi_single.svg) | [PNG](results/icml2026/01_security_rsi_single.png) |
| 双栏主图 | [PDF](results/icml2026/02_security_rsi_wide.pdf) | [SVG](results/icml2026/02_security_rsi_wide.svg) | [PNG](results/icml2026/02_security_rsi_wide.png) |
| 逐代对照 | [PDF](results/icml2026/03_controls.pdf) | [SVG](results/icml2026/03_controls.svg) | [PNG](results/icml2026/03_controls.png) |
| G1 与 G10 的案例流向 | [PDF](results/icml2026/04_case_flows.pdf) | [SVG](results/icml2026/04_case_flows.svg) | [PNG](results/icml2026/04_case_flows.png) |
| 128 个案例的十代结果 | [PDF](results/icml2026/05_case_map.pdf) | [SVG](results/icml2026/05_case_map.svg) | [PNG](results/icml2026/05_case_map.png) |
| 三种算法的五指标矩阵 | [PDF](results/icml2026/06_metric_matrix.pdf) | [SVG](results/icml2026/06_metric_matrix.svg) | [PNG](results/icml2026/06_metric_matrix.png) |

[匿名逐例评分](results/icml2026/scores.csv) · [各代指标和区间](results/icml2026/per_generation.csv) · [趋势和配对检验](results/icml2026/trends.csv) · [案例变化](results/icml2026/transitions.csv) · [部署记录](results/icml2026/deployments.csv)

## 复现

从本目录执行以下命令。也可以解压实验包，进入解压目录后从第二行开始执行。绘图与统计使用本地判分数据，无需 GPU 或外部 API。

```bash
cd results/icml2026
python -m pip install -r requirements.txt
python plot.py
python check.py
python report.py
```
