# `ctrl_bench` 协议 v2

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
