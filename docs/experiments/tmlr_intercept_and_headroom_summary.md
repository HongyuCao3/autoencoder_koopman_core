# E6 截距分解（全部列）与 E7(a) 反馈余量汇总

> **状态**：E6 ✅；E7(a) ✅；E7(b) ✅ 过（2026-12-27，§三）。
> 本页只汇总已落盘的数，没有新的拟合。规格 [`tmlr_identifiability_robustness_plan.md`](tmlr_identifiability_robustness_plan.md) §四、§五。

## 一、E6：论文七列的截距分解

规格 §四 写「现状只有 `constraint` 与 `Joint-3`」，与产物不符：其余五列在 2026-09-16/17 已经跑过，口径就是 M2。
因此没有加 `--columns`，也没有建 `results/item_intercept_all_columns/`。`core` 四列今天重跑到 scratch，与落盘 JSON 最大差 1.5e-13。

全部对比用同一训练窗口，区间为配对 bootstrap 95%，★ = 不含 0。「截距占比」= 截距买到的 ÷ 记忆增益，只在记忆增益不含 0 的列上有意义。

| 论文列 | 代号 | 记忆增益（ours − Markov） | 截距买到 | 去截距后剩余 | 截距占比 |
|---|---|---|---|---|---|
| `sentence_length` | `sentence_length_t10` | +0.109 [+0.035, +0.175] ★ | +0.068 [−0.042, +0.149] | +0.041 [−0.011, +0.104] | 62% |
| Joint-2 | `vector_count_stage1_t10` | +0.133 [−0.063, +0.261] | +0.133 [−0.025, +0.242] | +0.000 [−0.086, +0.063] | — |
| Joint-3 | `vector_count_stage2_t10` | +0.229 [+0.166, +0.302] ★ | +0.154 [+0.118, +0.188] ★ | **+0.075 [+0.020, +0.145] ★** | 67% |
| `sentiment` | `sentiment_t5` | +0.155 [+0.017, +0.223] ★ | +0.161 [+0.006, +0.238] ★ | −0.006 [−0.016, +0.011] | 104% |
| CEFR | `tsar_cefr` | +0.005 [−0.004, +0.017] | +0.004 [−0.024, +0.036] | +0.001 [−0.020, +0.020] | — |
| `constraint` | `constraint` | +0.231 [+0.174, +0.274] ★ | +0.186 [+0.102, +0.249] ★ | **+0.045 [+0.015, +0.086] ★** | 81% |
| `defense` ⚠自判 | `defense` | −0.033 [−0.103, +0.013] | −0.064 [−0.138, +0.025] | +0.031 [−0.109, +0.128] | — |

`defense` 为 `judge_kind=self`：自判是单向漏检，systematically 低估效应。

**读法**：同窗口下记忆增益在 4/7 列不含 0；去截距后剩余部分在 **2/7 列**不含 0（Joint-3、`constraint`）。
claims 文档 C1 按「成立」一行走，k = 2。`sentiment` 只有 10 条测试轨迹，`sentence_length` 的截距与剩余两段都分不开，不宜写成「全由截距解释」。
CEFR 与 `defense` 是同窗口下没有增益可分解，不能与 `constraint` 写成同一机制。

产物：`results/mechanism_item_effect/`、`persona_drift_control/outputs/mechanism_item_effect_{behavioral,tsar_cefr}/`；
原判词 [`paper_side_experiments_results.md`](paper_side_experiments_results.md) §三、§6.2。

## 二、E7(a)：三列的反馈余量

三个数的量纲和对手都不同，**不能横向比大小**，只能各自对自己的 MDE 或区间读。

| 列 | 量 | 值 | 对照尺度 | 口径 | 出处 |
|---|---|---|---|---|---|
| `tsar_cefr` | 反事实树上最优反馈策略对手写 `greedy_reactive` 的余量 | 0.0130（0.7752 对 0.7882，越低越好） | MDE 0.095 | 点估计，无区间 | [`../tsar_cefr_postmortem_and_next_tasks_2026-09-16.md`](../tsar_cefr_postmortem_and_next_tasks_2026-09-16.md) §2 |
| `tsar_cefr` | 同一上界对最优**开环**日程 | +0.2241 [+0.1417, +0.3056] ★ | — | 等步数（固定 4 步、不早停），**不是等代价** | [`../operational_plan_tsar_cefr_line_2026-09-13.md`](../operational_plan_tsar_cefr_line_2026-09-13.md) |
| `defense` ⚠自判 | 因果 oracle（in-sample）对 `fixed_t5` | +0.0063 [−0.0167, +0.0292] | 区间含 0 | late `y`（t3–5） | [`adaptivity_ceiling_results.md`](adaptivity_ceiling_results.md) |
| `constraint` | `koopman_mpc − best_fixed_schedule`（实测，**不是上界**） | +0.0014 ± 0.0145 (n=3) [−0.0174, +0.0191] | 0.05×MDE | late t15–20，独立重判 | [`constraint_results.md`](constraint_results.md) §S3 |

**写正文前必须注意**：`tsar_cefr` 上「反馈没有余量」只对手写反应式规则成立；对开环日程，等步数口径下反馈有显著余量。
`constraint` 一行是我们控制器的实测差，不能当作「任务没有余量」的上界证据。规格 §五(a) 只列了三个数，第二行是本页补上的。
E7(b) 已过，打平的解读见 §三。

## 三、E7(b)：合成正对照（2026-12-27，22575464，仅 CPU）

设置与判定规则见 [规格](tmlr_identifiability_robustness_plan.md) §五。平均绝对误差（归一化读数，第 2–10 轮），越低越好；方括号为按 20 个种子配对的 95% t 区间。

| 自持续项之和 | `fixed_target` | `calibrated` | `greedy_h1` | `kompas` | `greedy_h1` − `fixed_target` | `greedy_h1` − `calibrated` | `kompas` − `greedy_h1` |
|---|---|---|---|---|---|---|---|
| 0.116（实测） | 0.110 | 0.101 | 0.100 | 0.100 | −0.0100 [−0.0114, −0.0087] | −0.0016 [−0.0021, −0.0012] | +0.0007 [+0.0005, +0.0010] |
| 0.3 | 0.111 | 0.112 | 0.100 | 0.104 | −0.0111 [−0.0123, −0.0099] | −0.0115 [−0.0130, −0.0101] | +0.0043 [+0.0036, +0.0049] |
| **0.6（主判定）** | 0.152 | 0.157 | 0.102 | 0.117 | −0.0503 [−0.0539, −0.0467] | −0.0553 [−0.0600, −0.0507] | +0.0149 [+0.0134, +0.0164] |
| 0.8 | 0.219 | 0.224 | 0.104 | 0.129 | −0.1146 [−0.1227, −0.1064] | −0.1195 [−0.1289, −0.1101] | +0.0244 [+0.0222, +0.0265] |

- **判：过。** 系统有惯性时，同一份控制器代码显著优于固定目标：主判定档误差从 0.152 降到 0.102。故意弄反 $B$ 符号的控制器误差 0.592，说明检验抓得出这类错误。
- **能写**：E2 里 `greedy_h1` 与 `fixed_target` 打平（4B +0.011 [−0.003, +0.026]，8B +0.003 [−0.012, +0.019]）不是控制器写错造成的；按闸门读作“任务本身反馈余量小”。
- **实测惯性下的余量**：`sentence_length` 的参数上，反馈比校准过的固定命令只好约 0.0016（1.6%），与 E3b 测不出差别一致。
- **不要写过头**：合成系统是线性、噪声同分布的，且起点只取自 `sentence_length`。`ctrl_bench` 各子任务拟合出的自持续项从约 0 到 0.97 不等，“余量小”在那里没有逐任务验证；通过率也比误差粗。
- `kompas` 在四档上都略差于 `greedy_h1`，与合成扫描一致。

产物 `results/synthetic_positive_control/`；代码 `scripts/synthetic_positive_control.py`。
