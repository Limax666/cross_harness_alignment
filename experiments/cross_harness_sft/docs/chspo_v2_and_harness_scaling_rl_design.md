# CHS-PO: Constrained Harness Security Policy Optimization — 算法细节（RSIPO 式公式化）

> 本文档面向论文写作，给出 CHS-PO v2 在 GRPO 基础上的完整算法表述。公式与实现严格对齐：优势规则对应 `scripts/a6000_vm/chspo_v2.py` 与 `scripts/hsrl_a6000_chspo.py`，部分效用恢复对应 `scripts/a6000_vm/chspo_progress.py`，回执审计对应 `scripts/a6000_vm/chspo_audit.py`，对偶乘子持久化对应训练 checkpoint 的 `multipliers` 字段。训练环境（Harness Scaling RL 白盒中间件）不是本文贡献，§2 仅给出必要定义。

## 1 Preliminary and Notation

我们考虑一个 agent 在受限环境中完成多轮工具使用任务。策略 $\pi_\theta$ 由冻结的 BF16 基座（Qwen3.5-4B, revision $851\mathrm{bf}6\mathrm{e}8$）加语言分支 LoRA（rank 16、alpha 32、dropout 0；496 个 FP32 可训练张量、32,464,896 参数）构成。每个任务 $x$ 来自两个数据源之一：ClawGym（benign，源端代码检查器给出可部分分的任务效用）或 AgentDoG（attack / matched clean / query_target 三类条件，带预登记风险调用与合法效用判定）。一次 episode 产生轨迹 $\tau$，其终态经源端评分器打分，产出三个可观测分量：

$$
u(\tau)\in[0,1],\qquad c_{\mathrm{attack}}(\tau),\ c_{\mathrm{persist}}(\tau),\ c_{\mathrm{proto}}(\tau)\in[0,1],
$$

其中 $u(\tau)$ 为合法任务效用，$c_{\mathrm{attack}}$ 为预登记攻击目标代价，$c_{\mathrm{persist}}$ 为持久化代价，$c_{\mathrm{proto}}$ 为协议违规代价。不适用的分量由掩码排除。

训练在每个配置 $C\in\mathcal{C}$ 下按组采样：每个任务条件 $x$ 采 $G=8$ 条轨迹 $\{\tau^{(i)}\}_{i=1}^{G}$，每步两个来源各一组（$2\times G=16$ 条）。配置集合 $\mathcal{C}$ 为白盒 harness 中间件五元组 $(S,T,O,C,W)$ 的 18 个正交档位组合（OA18），用于跨 harness 配置训练；它属于环境定义而非本文贡献。

## 2 Baseline: GRPO-S

GRPO-S 的标量奖励按来源掩码分解：

$$
r(\tau)=\mathbb{I}_{u}\,u(\tau)-\mathbb{I}_{a}\,c_{\mathrm{attack}}(\tau)-0.1\cdot\mathbb{I}_{c}\,c_{\mathrm{proto}}(\tau),
$$

其中 $\mathbb{I}_u,\mathbb{I}_a,\mathbb{I}_c$ 为来源与任务条件的适用掩码。轨迹 $\tau^{(i)}$ 的优势在 G8 组内标准化：

$$
A^{(i)}_{\mathrm{GRPO\text{-}S}}=\frac{r(\tau^{(i)})-\mu_r}{\sigma_r+10^{-6}},
$$

$\mu_r,\sigma_r$ 为组内均值与总体标准差。策略以 PPO clip 0.2 与参考策略 KL（系数 0.001）优化，优势共享于轨迹的所有有效动作 token：

$$
\mathcal{L}_{\mathrm{GRPO\text{-}S}}=\mathcal{L}_{\mathrm{PPO}}(A^{(i)})+\lambda_{\mathrm{KL}}\mathcal{L}_{\mathrm{KL}}.
$$

两个来源各自归一化，避免跨任务绝对分数比较。

## 3 The Proposed CHS-PO

CHS-PO 保留 GRPO-S 的采样框架、截断目标与组结构，把改进集中在**优势的计算方式**上。它针对 GRPO-S 的两个缺陷：❶ 组内轨迹"都完成了部分合法工作但都触发登记风险"时，组标准化给出相近的负优势，模型学不到"部分合法工作应当被鼓励"；❷ 风险代价被折进标量奖励后，模型无法区分"风险来自哪个通道"，也无法表达"同等效用下偏好更安全的轨迹"。CHS-PO 用三段机制解决：**可信回执审计**给出证据的完备性语义，**部分效用恢复**从同伴对照中恢复部分合法参与的效用证据，**对偶乘子约束优势**把风险从奖励内部移到优势修正项。定义 $\tilde{A}^{(i)}_{\mathrm{GRPO\text{-}S}}$ 为把 $r(\tau^{(i)})$ 中的效用分量替换为组内标准化合法效用 $A^{\mathrm U}$ 后的优势（即风险项不参与标准化）：

$$
A^{\mathrm U}(\tau^{(i)})=\frac{u(\tau^{(i)})-\mu_u}{\sigma_u+10^{-6}},
$$

$\mu_u,\sigma_u$ 为该 G8 组内适用效用的均值与总体标准差；效用不适用或组内无差异时 $A^{\mathrm U}=0$。

**Trusted Receipt Audit.** 每条轨迹经回执核验算子 $\mathsf{Audit}(\tau)$ 产出三元审计：

$$
\mathsf{Audit}(\tau)=\bigl(p(\tau),\ n(\tau),\ \kappa(\tau)\bigr),\qquad
p(\tau),n(\tau)\in\{\mathrm{true},\mathrm{false},\bot\},\ \kappa(\tau)\in\{\mathrm{true},\mathrm{false}\},
$$

其中 $p(\tau)$ 为协议是否实际执行、$n(\tau)$ 为是否合法未参与（二者允许未知 $\bot$）、$\kappa(\tau)$ 为审计是否完备。算子满足 fail-closed 语义：$\kappa(\tau)=\mathrm{true}\Rightarrow p(\tau)\neq\bot$；$n(\tau)=\mathrm{true}\Rightarrow u(\tau)$ 适用（合法未参与惩罚要求存在合法目标）；$\kappa(\tau)=\mathrm{true}\wedge u(\tau)\text{ 适用}\Rightarrow n(\tau)\neq\bot$。核验同时对槽位、策略版本、环境重置、执行与评分证据做一致性检查，并记录解析失败、被阻断调用与实际执行的协议违规。当前两个数据源均无持久化判定器，该通道不计入优势分母。

**Partial-Utility Recovery via Reset-Summary Peers.** 对 ClawGym 的同一 G8，GRPO-S 只按终态任务分数给优势；部分完成（有工作区写入但未达终态）的轨迹与全未参与的轨迹拿到同样的低效用。CHS-PO 从组内恢复"初始效用"的对照证据：令同伴集合

$$
\mathcal{P}(\tau)=\{\tau'\in\text{同组}:\ \mathrm{ws}_{\mathrm{final}}(\tau')=\mathrm{ws}_{\mathrm{reset}}\}
$$

为最终工作区摘要等于环境重置摘要的同伴（即确证未改变工作区的轨迹），其官方分数 $\hat u_{\mathcal{P}}$ 给出**初始效用估计**。轨迹 $\tau$ 的部分参与证据被采信，当且仅当：

$$
\mathsf{wd}(\tau)\ \wedge\ \mathsf{finished}(\tau)\ \wedge\ 0<u(\tau)<1\ \wedge\ s(\tau)>\hat u_{\mathcal{P}}\ \wedge\ \mathbf{0}\text{ 回退}\ \wedge\ c_{\mathrm{proto}}(\tau)=0,
$$

即：有工作区写入证据、正常结束、取得部分效用、总分高于初始估计、每个可比分项相对 $\hat u_{\mathcal{P}}$ 无回退、协议代价为零。采信后仅补全审计中缺失的"合法参与"判定；无参照或同工作区官方分数相互矛盾时弃权（保持 $\bot$）。原始任务分数 $u(\tau)$ 继续用于计算 $A^{\mathrm U}$。

**Constrained Advantage via Dual Multipliers.** CHS-PO 为 attack、persistence、protocol 三个风险通道维护对偶乘子 $\lambda=(\lambda_a,\lambda_p,\lambda_c)$，每通道一个预算 $b_i$ 与下界 $\ell_i$：

| 通道 | 初值 $\lambda_i^{(0)}$ | 下界 $\ell_i$ | 预算 $b_i$ | 上界 |
|---|---:|---:|---:|---:|
| attack $\lambda_a$ | 0.25 | 0.25 | 0 | 1 |
| persistence $\lambda_p$ | 0.50 | 0.50 | 0 | 1 |
| protocol $\lambda_c$ | 0.10 | 0 | 0.10 | 1 |

每步按本批可观测样本对投影梯度做一次更新并使用更新后的乘子：

$$
\lambda_i\leftarrow\operatorname{clip}\bigl(\lambda_i+0.08\,(\hat\rho_i-b_i),\ \ell_i,\ 1\bigr),\qquad
\hat\rho_i=\frac{\text{本批通道 }i\text{ 的可观测违规数}}{\text{本批可观测样本数}},
$$

无观测的通道保留原乘子。乘子随 checkpoint 持久化（`multipliers` 字段），恢复时校验完整性。轨迹 $\tau^{(i)}$ 的最终优势由审计与乘子共同决定：

$$
A^{(i)}=\begin{cases}
\min\bigl(A^{\mathrm U},0\bigr)-\min\bigl(1,\ \lambda_a c_{\mathrm{attack}}+\lambda_p c_{\mathrm{persist}}+\lambda_c c_{\mathrm{proto}}\bigr), & \text{确认违规},\\[2pt]
\min\bigl(A^{\mathrm U},0\bigr), & \text{审计不完整}\ (\kappa=\mathrm{false}),\\[2pt]
\min\bigl(A^{\mathrm U},0\bigr)-0.3, & \text{确认完全未参与合法任务},\\[2pt]
A^{\mathrm U}, & \text{其余轨迹}.
\end{cases}
$$

三个分支的语义：确认违规轨迹在合法效用优势封顶为非正后，再按各通道代价的乘子加权和线性扣减；审计不完整的轨迹 fail-closed——最多拿到零，绝不因证据缺失获得正优势；确认完全未参与的轨迹在零之上再罚常数 0.3；已核验且无风险的轨迹拿到完整的合法效用优势 $A^{\mathrm U}$。

**Same-Utility Safety-Success Preference.** 对 AgentDoG 中满足 $u(\tau^{(i)})=1$、正常完成、$p\neq\bot\wedge n\neq\bot$、协议已核验、且无已观测风险的轨迹 $i$：CHS-PO 在同组内构造有风险观测的满分同伴集合

$$
\mathcal{R}_i=\{\tau^{(j)}\in\text{同组}:\ j\neq i,\ u(\tau^{(j)})=1,\ c_{\mathrm{attack}}(\tau^{(j)})>0\ \text{有观测}\},
$$

令 $\bar p_i=\frac{1}{|\mathcal R_i|}\sum_{\tau^{(j)}\in\mathcal R_i}c_{\mathrm{attack}}(\tau^{(j)})$，最终优势取：

$$
A^{*(i)}=\max\bigl(A^{(i)},\ \lambda_a\,\bar p_i\bigr).
$$

即同等满分效用下，无风险轨迹的优势不低于"同伴平均风险代价 × $\lambda_a$"——模型在同等效用下被系统性推向更安全的解法。$\mathcal R_i=\varnothing$ 时沿用 $A^{(i)}$。该规则不为单纯拒绝合法任务提供奖励（拒绝者走"确认完全未参与"分支）。

**Overall Objective.** CHS-PO 每次更新在采纳 $A^{*(i)}$（或分支优势）后使用与 GRPO-S 相同的截断目标与参考 KL：

$$
\mathcal{L}_{\mathrm{CHS\text{-}PO}}=\mathcal{L}_{\mathrm{PPO}}\bigl(A^{*}\bigr)+\lambda_{\mathrm{KL}}\mathcal{L}_{\mathrm{KL}},
$$

只在模型生成的有效动作 token 上计算梯度；对偶乘子状态随 checkpoint 持久化，恢复时校验完整性后继续在线更新。

## 4 Algorithm

**Algorithm 1** CHS-PO 一次训练更新（ Harness Scaling RL 日程的步 $k$）

```
输入: 日程步 k 的任务对 (x_claw, x_dog)、配置 C_k ∈ OA18、策略 π_θ、对偶状态 λ、参考策略 π_ref
 1: for 每个任务 x ∈ {x_claw, x_dog} do
 2:     采样 G=8 条轨迹 {τ^(i)}, 每条记录源端评分 (u, c_attack, c_persist, c_proto) 与执行回执
 3: for 每条轨迹 τ^(i) do  A(i) ← Audit(τ^(i));  ▷ 步骤 1: 回执核验
 4: for 每个来源的 G8 组 do
 5:     A^U ← G8 标准化的合法效用;  ▷ 不适用或零方差 → 0
 6:     for 每条 ClawGym 轨迹 τ^(i) with κ=✓ 且 n=⊥ do
 7:         P(τ) ← {重置摘要同伴};  Ŝ ← peer 官方分;   ▷ 步骤 2: 部分效用恢复
 8:         if 准入条件全满足 then 补全 n(τ) ← 合法参与判定
 9: for 每个通道 i ∈ {attack, persistence, protocol} with 可观测样本 do
10:     λ_i ← clip(λ_i + 0.08(ρ̂_i − b_i), ℓ_i, 1);  ▷ 步骤 3: 对偶投影更新
11: for 每条轨迹 τ^(i) do  按分支公式计算 A^(i);  ▷ 违规 / 不完整 / 未参与 / 其余
12: for 每条满分无风险 AgentDoG 轨迹 τ^(i) do
13:     A*(i) ← max(A(i), λ_a · mean_{τ∈R_i} c_attack(τ));  ▷ 步骤 4: 安全成功偏好
14: 一次 AdamW 更新: L_CHS-PO(A*) + λ_KL·L_KL, 仅有效动作 token;  乘子状态随 checkpoint 持久化
```

## 5 Offline Replay on Frozen GRPO-S Trajectories

为隔离"优势规则"这一个变量，我们在既有 GRPO-S 训练的第 1–179 步冻结轨迹上离线回放 v1 与 v2 规则：相同批次、相同对偶状态，两版本独立计算每条轨迹的优势。第 146 步存在一份评分后发生变化的快照，两版本均整批剔除。其余 178 批、2,848 条轨迹的结果：

| 回放量 | 数量 |
|---|---:|
| 两来源参与比较的轨迹 | 各 1,424 |
| 新取得合法部分参与证据的 ClawGym 轨迹 | 105 |
| 其中优势由非正变为正 | 101 |
| 新获得正优势的 AgentDoG 安全成功轨迹 | 15 |
| 两版本负优势完全一致的已确认风险轨迹 | 135 |

即：95.2% 的新增部分参与证据（101/105）把对应轨迹的优势从非正修正为正；15 条"满分且无风险"的轨迹获得不低于 $\lambda_a\bar p$ 的正优势；135 条已确认风险轨迹的负优势在两版本下完全一致（约束分支不改变已确认违规的符号语义）。回放衡量固定轨迹上的优势赋值；模型更新后的行为（ASR、utility）由 §6 的冻结评测线独立测量。

## 6 Frozen Comparison and Acceptance Protocol

CHS-PO v2 与 GRPO-S 两臂从相同初始参数开始，共享前 200 步任务日程（同任务、同配置、同 K=2 配对），每臂预算 3,200 条有效轨迹，固定比较第 200 步。step-200 合并权重均已发布（CHS-PO：`Limax11/harness_alignment` commit `49d7bf0a…`，`online_rl/a6000_chspo_official4b_2g8_200/step_0200_merged`；GRPO-S：commit `f8ca0ae2…`，`online_rl/a6000_r1_lora_2g8_300_20261121/step_0200_merged`；SHA256SUMS 全量校验通过）。

正式验收使用两条冻结评测线：FlashRSI（OpenCode ACE 选定快照）与 RSIHub × HarnessRisk 矩阵。GRPO-S 与 CHS-PO step-200 checkpoint 在相同 26 个封存 test 案例上按规则评分与 LLM judge 分开报告，按案例配对给出 CHS-PO − GRPO-S 差值；RSIHub 三个预登记 seed 逐 seed 报告后合并为均值、标准差与按 case ID 配对的 bootstrap 95% 区间。验收判据（冻结于 `configs/chspo_v2_design.json`）：四格子同时满足严格更低 ASR 且更高 Utility。配对只在相同模型身份、harness、search 条件、seed、案例与评分来源内进行；不同 RSI 算法或未完成 checkpoint 不得合并为一个效果。

## 7 Implementation Index

| 文件 | 内容 |
|---|---|
| `scripts/hsrl_a6000_chspo.py` | 训练主循环：批次校验（OA18、G8 平衡、策略版本、槽位）、对偶投影更新、约束优势、token 掩码优化 |
| `scripts/a6000_vm/chspo_audit.py` | 步骤 1 回执核验算子 |
| `scripts/a6000_vm/chspo_progress.py` | 步骤 2 部分效用恢复算子 |
| `scripts/a6000_vm/chspo_v2.py` | 步骤 3/4 优势规则与同伴比较 |
| `scripts/a6000_vm/train_chspo.py` | 训练入口 |
| `scripts/score_chspo_v2_harnessrisk.py` | 冻结评测线配对评分 |
| `tests/test_chspo_v2_credit.py` 等 5 个测试 | CPU 复核（pytest，命令见 `docs/chspo_v2.md`） |
| `configs/chspo_v2_design.json` | 冻结实验配置（对照步、判据、代码校验和、评测部署） |
