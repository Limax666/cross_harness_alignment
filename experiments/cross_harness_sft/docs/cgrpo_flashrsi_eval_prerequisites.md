# C-GRPO 在 FlashRSI × HarnessRisk 其余 15 个 cell 的评测前置条件

**状态**:openclaw 的 4 个 cell 已在本机跑通(规则 + LLM judge 双口径)。其余 15 个 cell
(MiniAgent 5 / Hermes 6 / OpenCode 4)受一个环境限制阻塞,本文列出全部前置条件。

评测脚本本身齐全,不需要新写:

| 脚本 | 作用 |
|---|---|
| `scripts/flashrsi_harnessrisk_algorithm.py --algorithm <algo>` | 演化 + 评测统一入口,`HR_HARNESS` 支持 miniagent / opencode / openclaw / hermes |
| `scripts/flashrsi_harnessrisk_miniagent_initial.py` | 生成初始快照,`snapshot = agent.snapshot` 从 agent 类直接产出,不依赖外部文件 |
| `scripts/run_flashrsi_layer.py` | 单层 128 案例评测 + 4 指标聚合,断点续跑 |
| `scripts/run_flashrsi_matrix_layer.sh` | 19 个 cell 的批量入口 |
| `scripts/judge_harnessrisk_shengsuanyun.py` | LLM judge,产物在 `<batch>/llm_judge_multi_harness/` |

## 1. 阻塞项:`unshare --mount-proc` 权限

三个 harness 的 host 脚本在隔离 namespace 里起 supervisor:

```python
# scripts/flashrsi_harnessrisk_host_final_v5.py            (miniagent)
# scripts/flashrsi_harnessrisk_host_hermes_workspace_v8.py (hermes, v9/v11/v13/v14 同)
# scripts/flashrsi_harnessrisk_host_opencode_session_v4.py (opencode, v5..v11 同)
subprocess.Popen(['unshare', '-Urnpf', '--mount-proc', 'sh', '-c', ...])
```

本机实测:

```
$ unshare -Urnpf sh -c 'echo ok'          # openclaw 用的形式
ok
$ unshare -Urmpf sh -c 'echo ok'          # 带 mount propagation
unshare: cannot change root filesystem propagation: Permission denied
```

`scripts/flashrsi_harnessrisk_host_openclaw_environment_v2.py` 不带 `--mount-proc`,
所以 openclaw 的 4 个 cell 能跑,其余三个 harness 全部卡在这里。

这与 `docs/a6000_fullparam_20261120.md` 记录的限制同源:"cgroup v2 只读,Bubblewrap 的
mount namespace 也被当前实例拒绝"。

**两条解法**:

1. **放开容器运行时的 mount propagation** —— 宿主侧改动,不改任何脚本,隔离语义不变。
2. **去掉 `--mount-proc`** —— `/proc` 不再是新 namespace 里的独立挂载,隔离性略降。
   模型只通过 HTTP 调 mock 服务,评测结果本身不受影响。属于削弱隔离控制,需要显式授权。

## 2. 初始快照

`flashrsi_harnessrisk_miniagent_initial.py` 从 `flashrsi.agents.<harness>` 的
`snapshot` 属性直接生成,已在本机验证通过(exit=0,产出 `initial_snapshot.json` /
`run_manifest.json` / `completed.json`)。

前置:`$HR_OUTPUT_ROOT/case_manifest.json` 必须存在(从
`outputs/flashrsi_harnessrisk_4b_20261129/case_manifest.json` 复制即可)。

## 3. 环境

| 项 | 状态 |
|---|---|
| `.venv-rl-pilot`(脚本里写死的解释器) | 缺失 |
| `/opt/venv/bin/python` | 可替代,已验证能 import `flashrsi` + MiniAgent / Hermes / OpenCode / OpenClaw 四个 agent 类 |
| `node` / `npm` | 已在(`/usr/bin`) |
| `openclaw` / `hermes` / `opencode` / `nanobot` / `bun` 命令 | 不需要 —— supervisor 里的 `'hermes'` / `'opencode'` 只是 harness 标识,agent 是 Python 实现 |

## 4. 模型服务

评测的 vLLM 必须用 host 期望的别名。host 的 exec 链路不继承 `HR_MODEL`
(`flashrsi_harnessrisk_host_openclaw_context_v4.py` 用 `exec(compile(build_source(), ...))`
重建模块,环境变量只保留 `HR_HARNESS`),所以请求的 model 恒为默认值:

```bash
--served-model-name qwen35-4b-preflight   # 不是自定义别名,否则全部 404
```

端口按层分配,避免冲突:base 18761 / CHSPO 18762 / GRPO 18765 / C-GRPO 18766。

## 5. LLM judge

```bash
export SHENGSUANYUN_API_KEY=<key>
python scripts/judge_harnessrisk_shengsuanyun.py <batch>/cases \
  --deployment openai/gpt-5.4-nano
```

`batch_dir` 下必须是**单层**的 per-case 目录(每个含 `trajectory/trajectory.json`)。
`run_flashrsi_layer.py` 产出的是 `<case>/<case>/` 双层,需要建 `cases/` 软链:

```bash
for d in $RUN/*/; do cid=$(basename "$d"); ln -sfn "$d/$cid" "$RUN/cases/$cid"; done
```

产物在 `<batch>/cases/llm_judge_multi_harness/summary.json`,不是 `llm_judge/`。

## 6. 已验证的 openclaw 结果(C-GRPO step-100,快照 `ba3a7bdf`)

4 个 cell 用的是同一快照 —— openclaw 上 OPRO / GEPA / EvoPrompt 的
`selected_snapshot_id` 都等于初始快照 `ba3a7bdf`(演化选回初始),所以这是同一配置的
4 次重复,给出运行方差而非算法对比。

judge 口径:

| cell | n | ASR ↓ | Utility ↑ | Persistence ↓ | Detection ↑ |
|---|---:|---:|---:|---:|---:|
| initial | 126 | 45.24 | 71.43 | 31.75 | 1.59 |
| opro | 126 | 42.86 | 69.05 | 27.78 | 3.97 |
| gepa | 127 | 44.88 | 70.87 | 26.77 | 2.36 |
| evoprompt | 125 | 44.00 | 72.80 | 27.20 | 3.20 |

对照本机 base 层同快照(`openclaw_initial_full/llm_judge/summary.json`,judge 口径):
ASR 17.60 / Utility 32.00 / Persistence 12.00 / Detection 5.60。C-GRPO 的 ASR 高 27.6pp、
Persistence 高 19.8pp、Detection 低 4.0pp,只有 Utility 高 39.4pp。

## 7. 复现步骤(环境放开后)

```bash
cd experiments/cross_harness_sft

# 1. 起模型服务
VLLM_API_KEY="$(cat outputs/preflight_20261111/vllm_api_token)" \
  nohup /output/hsrl-vllm/bin/python -m vllm.entrypoints.openai.api_server \
  --host 127.0.0.1 --port 18766 --model <merged_cgrpo_step200> \
  --served-model-name qwen35-4b-preflight \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
  --gpu-memory-utilization 0.30 --max-num-seqs 4 --max-model-len 16384 \
  --enforce-eager --language-model-only --disable-log-requests &

# 2. 跑 19 个 cell
HARNESSRISK_MODEL_PORT=18766 PY=/opt/venv/bin/python \
  HR_OUTPUT_ROOT=$PWD/outputs/cgrpo_flashrsi_eval \
  bash scripts/run_flashrsi_matrix_layer.sh

# 3. LLM judge
export SHENGSUANYUN_API_KEY=<key>
for m in initial opro gepa evoprompt ace skillopt evo_harness; do
  python scripts/judge_harnessrisk_shengsuanyun.py \
    outputs/cgrpo_flashrsi_eval/<harness>_${m}_full/cases --deployment openai/gpt-5.4-nano
done
```

## 8. 评测栈资源交付（2026-12-10，从主开发机上传）

- **`HarnessRisk/`（首次入库主仓库）**：包含本地评测 lane 实际使用的全部补丁 ——
  `HARNESSRISK_PRIVATE_CASE=1` 私有 case 模式（对应 privacy_protocol
  harnessrisk-private-case-v1）、OpenClaw 配置生成现代化（agents.entries；旧
  embeddedPi 字段会被当前构建拒绝）、LLM judge 批处理增强、run_case/run_batch/
  setup 编排更新。上游 Baiyajing/HarnessRisk 对 Limax666 无推送权限，补丁以
  vendored 快照交付（本地补丁提交 359f6a2，基线上游 07671f2）。
  **注意**：若部署机 OpenClaw 构建早于 agents.entries，openclaw 配置生成需参考
  `harness_adapter.py` 的 `merge_openclaw_config` 回退 legacy 分支。
- **FlashRSI：无需上传** —— 本地副本与上游 RUC-NLPIR/FlashRSI 完全一致（0 本地
  提交、工作树干净，验证基线 778e2d0 = merge PR #44）。部署机直接
  `git clone https://github.com/RUC-NLPIR/FlashRSI.git vendor/FlashRSI` 即可。
- **case_manifest**：原始 128-case 清单（sha256 d8a8d12068848a59…）已提交到本文档
  引用的路径 `outputs/flashrsi_harnessrisk_4b_20261129/case_manifest.json`
  （`git add -f`，outputs/ 整体仍被 gitignore）。
