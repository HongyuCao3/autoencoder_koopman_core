# TMLR 补强：命令通道（E3）、第二模型族（E4）、截距分解（E6）、反馈余量（E7）

> **状态**：▶ 待执行（2026-12-26 立项，主计划 [`tmlr_resubmission_2026-12-26_master_plan.md`](tmlr_resubmission_2026-12-26_master_plan.md)）。
> 控制线（E0/E1/E2/E5）在 [`ctrl_bench_rerun_plan.md`](ctrl_bench_rerun_plan.md)。GPU 部分 **agent 只写到 sbatch 干跑，不提交**。

## 一、各项要回答的审稿问题

| 项 | 问题 | 审稿出处 |
|---|---|---|
| E3a | `sentiment` 的命令系数在激励数据上能否辨识，区间多大 | 5pUM Q4；M9nu W |
| E3b | 命令可辨识后，预测控制对固定日程的排名会不会变 | M9nu Q1 |
| E4 | 建模结论是不是 Qwen3-4B 专属；自判问题怎么处理 | M9nu Q2（R5） |
| E6 | 记忆增益里题目截距占多少，剩余部分是否非零（全部列） | 5pUM W1（R2） |
| E7 | 打平是“任务没有反馈余量”，还是“控制器坏了” | 解释 E2 / D-C2 |

## 二、E3：命令通道

### E3a `core` 激励扩展到 `sentiment_t5`（GPU，方法/辨识）

- 代码：`scripts/run_core_collection_arm.py` 的 `RANDOM_BUILDERS` 加 `sentiment_t5`，命令范围写进同文件的范围表。按 `../../.claude/code.md`：只加条目，默认行为不变，新条目带单测（仿照 `sentence_length_t10`）。
- 采集：与 4b 同协议（落盘的 turn-1 prompt、`--disable-thinking`、3 个 `--command-seed`；解码按 2026-12-26 裁决改为采样 T=0.7 / top_p=0.8 / top_k=20）。sbatch 从 `slurm/run_core_excite_sentence_length.sbatch` 整段抄环境块（含 `PYTHONNOUSERSITE=1` 与两行 vLLM 变量）。
- 分析：`scripts/core_excite_b_identifiability.py` 加 `--task`，产物写 `results/core_excite_b_identifiability_sentiment/`。
- 运行时：同量级于 4b（4b 实测 6m11，3 seed）；`sentiment` 回复长度相近，估 0.25–1 h，干跑时按实际轨迹数重估。

| 闸门准入三行 | |
|---|---|
| 过了 → | `sentiment` 的 $CB$ 进附录 F 新表；`sentiment` 加入 E3b 闭环 |
| 不过 → | 该列写“激励数据上命令通道仍不可辨识”，**关闭，不重采** |
| 它填论文哪张图/表 | 附录 F：逐任务命令方差与 $B$ ± 区间表（5pUM Q4） |

`Joint-2/3` 是向量命令，原日志没有逐轮标量命令。是否也做随机向量命令采集：**待用户裁**，默认不做，在表里写“未测”。

### E3b `core` 闭环：命令可辨识后对固定日程（GPU，方法/闭环评测）

- 对象：`sentence_length_t10`（必做）、`sentiment_t5`（E3a 过了才做）。$K,B,b$ 用**采样解码重采**的激励数据拟合（2026-12-26 裁决，取代 11-05“用 4b v1”）。
- 臂：`fixed_target`（每轮问目标值）/ `error`（原采集协议：手写静态反馈）/ `greedy_h1` / `kompas`。指令模板相同，只有所问数值不同。评测用测试集 42 条 prompt，与拟合用的 prompt 不重叠。
- **补充臂 `calibrated`（用户 2026-12-26 批准，看过 `sentence_length` 结果之后加的）**：每题一个命令，由激励数据拟合的模型定，全程不变、不看读数。`greedy_h1 − calibrated` 区间含 0 → 只能写“校准命令有用”，不能写“反馈有用”。
- runner：新写 `scripts/run_core_closed_loop.py`。**滚动打分优先复用 E0 审计后确认的同一份控制器实现**，两条线用同一个控制器；无法共用时先报告用户。
- **已裁（用户 2026-12-26）**：闭环用模型默认采样，seed 0/1/2 控制采样，辨识数据同口径重采。
- 死亡条件（预签）：`kompas − fixed_target` 区间含 0 → 论文写“在三个命令可辨识的自建任务上（`constraint`、`tsar_cefr`、`sentence_length`），预测控制与固定日程打平”，不再加任务。
- 产物 `outputs/core_closed_loop_<task>_<arm>_s<seed>/`；它填附录 D 的等预算表（新增一行）。

## 三、E4：第二模型族与 judge

1. **建模侧以收尾为主**（零 GPU）。在服务器上盘点 `backbone2`：`sacct` 查 16035913 的终态；核 `outputs/core_gemma4_*`、`outputs/surrogate_rows_behavioral_gemma4/*.json`；补完 `constraint`、`tsar_cefr` 的六行拟合；`gsm8k_sharded` 的判词等用户裁（LEDGER §六）。结果写 `second_backbone_results.md`。Qwen `core` 臂 16035914 无效（thinking 未关），**不进任何表**。
2. 盘点若发现缺口（例如 `core` gemma 臂失败）→ 写 sbatch 干跑 → 停，等裁决。不默认重采。
3. **`defense`**：线已关闭，独立 rejudge 没有量程。按 `.claude/global.md`，**不第二次修 judge**。只剩去留问题（主计划 §六.2）：留在 Table 1 并带自判局限句，或移到附录。
4. **控制侧**：第二模型族并入 `ctrl_bench` 臂表（主计划 §六.3），不在这里另开。

## 四、E6：去题目截距分解扩到全部列（零 GPU）

- 现状：只有 `constraint`（81%）与 `Joint-3`（67%）。补 `sentence_length`、`Joint-2`、`sentiment`、`CEFR`、`defense`（⚠自判，同址带局限句）。
- 代码：`scripts/paper_side_experiments.py` 的 M2 加 `--columns`，默认值保持旧的两列；产物写新目录 `results/item_intercept_all_columns/`，存在即报错。
- 口径同 M2：截距在评分窗口外的轮次上估计；配对 bootstrap 2000 次。
- 它填 Fig. 2(c) 全列。不设闸门：每列如实报“截距占比 / 剩余部分区间是否含 0”。记 LEDGER（零 GPU、只读、写 `results/`）。

## 五、E7：反馈余量汇总与合成正对照（零 GPU）

**(a) 汇总（不重算）**：一张表列出已有的余量数——`tsar_cefr` $G_{\text{plan}}$ = 0.0130（MDE 0.095）；`defense` causal oracle +0.006 [−0.017, +0.029]；`constraint` S3 主量 +0.0014 ± 0.0145 (n=3)。逐项注明出处与口径。

**(b) 合成正对照**：用一个已知有惯性的线性系统（参数以 `sentence_length` 4b 拟合的 $K,B$ 为起点，把自持续项放大到会过冲），加与实测同量级的读出噪声。在**同一份控制器代码**上跑 `fixed_target` / `greedy_h1` / `kompas`，20 个随机种子。

| 闸门准入三行 | |
|---|---|
| 过了 →（`greedy_h1` 显著优于 `fixed_target`；`kompas` 减 `greedy_h1` 只如实报告，不设门槛） | E2 / E3b 的 `greedy_h1` 与 `fixed_target` 打平可以读作“任务本身反馈余量小”，写进正文 |
| 不过 → | 控制器实现有误，**修控制器代码（换仪器）**，修好之前不解读 E2 / E3b |
| 它填论文哪张图/表 | 附录新图：合成系统上三臂代价 |

产物 `results/synthetic_positive_control/`。

> **2026-12-26 用户重签**（上表为重签后的三行；原条件另要求 `kompas` 显著优于 `greedy_h1`）。重签发生在看过合成扫描**之后**，论文里不得写成事前预签。
> 依据：用真实模型扫描 546 个系统，按本节参数（$B≈0.73$）`kompas` 不优于 `greedy_h1`，原因是命令直接作用在下一步读数上，不是控制器有误。见 [`ctrl_bench_protocol_v1.md`](ctrl_bench_protocol_v1.md) §六。

**(b) 的具体设置（2026-12-27，全量运行前写定；此前只跑过 1 个种子的冒烟）**

- 起点：E3b 用的采样激励数据，lag=3，$K$ 第一行与 $B$ 取 3 seed 平均（自持续项之和 0.116，$B$ 0.713），噪声为实测一步残差标准差 0.124。截距取“要 0.5 就停在 0.5”，不留可供校准利用的固定偏差。
- 放大：第一行整体缩放，使其和为 **0.6（主判定）**，此时每轮要目标值的稳态增益 1.78，会过冲。另报实测值、0.3、0.8 三档，不设门槛。
- 控制器看不到真系统：每个种子用 210 条随机命令轨迹重新拟合，再走 `select_command`。$T=10$、$H=6$、96 个候选，与 E3b 相同；42 条轨迹，20 种子，各臂共用噪声。
- **判**：主判定档上 `greedy_h1 − fixed_target` 的平均绝对误差（第 2–10 轮），按种子配对的 95% t 区间上界 < 0 → 过。
- 只报告：`kompas`、`calibrated`、均方误差，以及把 $B$ 符号弄反的 `greedy_h1`（它应当明显变差，否则这个检验抓不出错误）。

## 六、完成 = 什么

E3a 判词与 $B$ 表落盘；E3b 等预算行落盘（或按 E3a 不过只做 `sentence_length`）；`second_backbone_results.md` 写完；E6 全列落盘；E7(a) 表与 E7(b) 判词落盘。
