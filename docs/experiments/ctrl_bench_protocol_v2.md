# `ctrl_bench` 协议 v2（现行 v2.1，见 §四；`re_control` 的 v2.2 试跑见 §五）

> **状态**：✅ 冻结，2026-12-26（用户同意）。**除下面两行外，全部沿用 [`ctrl_bench_protocol_v1.md`](ctrl_bench_protocol_v1.md)**，臂、主指标、统计与死亡条件 D-C1–D-C3 不变。
> **这是看过 v1 pilot 之后的修改**，论文必须写明，不得写成事前设计。v1 与 v2 的数字不得混排。

## 一、改了什么

| 项 | v1 | v2 |
|---|---|---|
| 单侧约束的目标 | 压在合格线上（至少 N → N；少于 N → N−1） | 从合格线向合格一侧移一段余量 $m$。精确值与双侧区间不变 |
| 目标用在哪 | — | 四个黑盒臂（`fixed_target` / `random` / `greedy_h1` / `kompas`）**用同一个目标**；候选集以它为中心 ±40% |

$m=\max(1,\lceil\min(\sigma,0.4)\,r\rceil)$，$r$ 是合格线。$\sigma$ 是拟合模型在 `excite` 数据上的一步残差标准差（除以 $r$ 之后），按（模型，seed，列，单位）各算一个，**只用拟合题，不看评测题**。
向下移时不低于 1（关键词频次为 0）。`excite` 仍以 $r$ 为中心采集，所以四个黑盒臂都要先有 `excite` 的产物。
`base`、`tmpc`、`re_control` 不用目标值，不受影响。

## 二、为什么改

v1 pilot（22555359；IFEval-WC，Qwen3-4B，34 题，1 seed，第 5 轮；**不作结果用**）：

| 臂 | 通过率 | $\lvert y-r\rvert/r$ |
|---|---|---|
| `base` | 0.765 | 0.319 |
| `fixed_target` | 0.853 | 0.184 |
| `greedy_h1` | 0.735 | 0.143 |
| `kompas` | 0.529 | 0.112 |

控得最准的臂通过率最低：读数贴着合格线，稍有波动就不合格（`kompas` 16 次失败中 11 次离线不到 10%）。`fixed_target` 因模型习惯性写多或写少而碰巧留了余量。
评测集 651 题里 287 题（44%）是单侧约束。v1 的目标没有表达“过线即可”，测的是控制精度与合格线的错位。

余量取一个残差标准差是事先可说明理由的取值，**没有在评测题上调过**，以后也不调。v2 pilot 里 `kompas` 若仍不如 `fixed_target`，照实报告，不再改目标。

## 三、代码

`scripts/ctrl_bench/common.py` 的 `with_target`；残差标准差在 `src/koopman_ae/command_mpc.py` 的 `one_step_residual_sd`，存进 `command_models.json`。每行记录同时有 `reference`（$r$）与 `target`。
`pilot_check.py` 离线重算四个黑盒臂的目标与命令。pilot：`slurm/run_ctrl_bench_pilot_v2.sbatch`。

## 四、v2.1（2026-12-26，E1 全量开跑之前；用户同意加臂）

1. **新臂 `calibrated`**：每题一个命令，第 2–5 轮不变，不看读数。命令 = 假设读数已在目标上时，拟合模型的单步 argmin。目标、候选集、指令模板与其他黑盒臂相同。**进表。**
   起因是 E3b：`sentence_length` 上它与反馈臂分不开（[结果](core_closed_loop_results.md)）。没有它，`kompas` 胜过 `fixed_target` 时分不清是校准还是反馈的功劳。
2. **预签读法 D-C4**（与 D-C1–D-C3 同口径，逐模型）：`kompas − calibrated` 的 Avg 区间含 0 → 增益归因于“辨识后校准命令”，不写“反馈有用”；区间 > 0 → 可写“反馈在校准之外还有增益”；区间 < 0 → 照实写反馈有害。
3. **运行设置**（不改方法）：`max_model_len` 16384 → 24576，因为最长题 9,939 token，五轮后可能越界；RE-Control 按 token 预算分批，防爆显存。

## 五、v2.2（2026-12-27，用户同意试跑；只影响 `re_control`）

看过 seed 0 结果与[排查](ctrl_bench_results.md)（§四）之后的修改，论文必须写明。其他臂不变，v2.1 的产物仍有效。

**试跑**：Qwen3-4B seed 0，复用已训练的价值网络，在 80 道验证题（拟合题的 1/4，价值网络没见过）上各采 4 条，步长 0（不干预）/ 3 / 10 / 30。不碰评测题。

| 准入 | 内容（运行前写定） |
|---|---|
| 过了 → | 10 或 30 档的平均奖励减不干预，按题 bootstrap 95% 区间下界 > 0 → 步长网格改为 {0.1, 0.3, 1, 3, 10, 30}，6 格 `re_control` 都按新网格跑（seed 0 重跑，另存目录） |
| 不过 → | 不再调 RE-Control。其余 5 格按 v2.1 原设置补跑，论文写“我们的重新实现没有测出效果”，不写“胜过 RE-Control” |
| 它填论文哪张表 | Table 2 的 `re_control` 列 |

提交 6 格或 5 格的作业前仍需用户批准。`common.py` 的版本号等 v2.1 作业全部验收后再改。
