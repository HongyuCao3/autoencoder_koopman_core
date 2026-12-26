# `core` 闭环结果（E3b）

> **状态**：完成，2026-12-26。规格 [`tmlr_identifiability_robustness_plan.md`](tmlr_identifiability_robustness_plan.md) §二；账本 [`../LEDGER.md`](../LEDGER.md) §十一。

Qwen3-4B，采样解码，关 thinking，3 seed。指标是第 2 轮到最后一轮 $\lvert y-r\rvert$ 的平均（规格没写死指标，这是看到结果时才选定的；末轮误差与平方误差也在产物里，`sentence_length` 的各条结论不变）。方括号为按题重抽的配对 bootstrap 95% 区间。读数由程序计数或固定分类器给出，不是自判。

| 臂 | `sentence_length`（词；42 题） | `sentiment`（0–1；10 题） |
|---|---|---|
| `fixed_target`（每轮要目标值） | 12.5 ± 1.6 | 0.076 ± 0.007 |
| `error`（手写静态反馈） | 12.5 ± 1.2 | 0.084 ± 0.011 |
| `calibrated`（拟合模型给的固定命令，不看读数） | 9.1 ± 1.4 | 0.077 ± 0.008 |
| `greedy_h1` | 9.0 ± 0.8 | 0.073 ± 0.010 |
| `kompas` | 9.3 ± 1.1 | 0.074 ± 0.015 |

| 对比 | `sentence_length` | `sentiment` |
|---|---|---|
| `greedy_h1` − `fixed_target` | **−3.6** [−5.5, −1.6] | −0.003 [−0.011, +0.005] |
| `kompas` − `fixed_target` | **−3.3** [−5.2, −1.2] | −0.002 [−0.011, +0.008] |
| `calibrated` − `fixed_target` | **−3.4** [−5.3, −1.5] | +0.001 [−0.005, +0.008] |
| `greedy_h1` − `calibrated` | −0.2 [−1.0, +0.8] | −0.004 [−0.011, +0.001] |
| `kompas` − `calibrated` | +0.1 [−0.9, +1.2] | −0.003 [−0.010, +0.002] |
| `kompas` − `greedy_h1` | +0.3 [−0.7, +1.4] | +0.001 [−0.002, +0.003] |

加粗 = 区间不含 0。

## 判词

- **能说**：在 `sentence_length` 上，辨识命令通道并据此校准命令，使跟踪误差从 12.5 词降到约 9 词。
- **不能说“反馈有用”或“多步规划有用”**：不看读数的 `calibrated` 与两个反馈臂分不开。收益来自纠正模型系统性写短（`fixed_target` 平均偏 −12.1 词，`calibrated` 偏 −0.8 词）。
- `sentiment` 上各臂分不开；`fixed_target` 本来就几乎无偏（+0.01）。只有 10 题，小差异测不出来。

`calibrated` 是**看过 `sentence_length` 前四臂结果之后**加的，读法在它运行之前写进规格；论文须写明。
vLLM 逐次运行不完全可复现，第 1 轮在各臂间有极小差异（平均误差差 ≤0.1 词）。

产物：`persona_drift_control/outputs/core_closed_loop_{sentence_length,sentiment}_<arm>_s<seed>/`；`scripts/analyze_core_closed_loop.py` → `results/core_closed_loop/summary.json`。作业 22555361、22556249、22556250。
