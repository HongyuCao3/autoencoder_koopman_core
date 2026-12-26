# `ctrl_bench`：控制线重跑（IFBench / IFEval / COLLIE）与四臂等预算消融

> **状态**：▶ 待执行（2026-12-26 立项，主计划 [`tmlr_resubmission_2026-12-26_master_plan.md`](tmlr_resubmission_2026-12-26_master_plan.md) E0/E1/E2/E5）。
> 本仓库此前没有这条线（论文 App. D：独立管线）。按 `../../.claude/experiments.md` *开一条新任务线* 的四步，§一 与 §六 给出 3 句话、表空壳和死亡条件；代号已登记 `../NAMING.md`，账本 `../LEDGER.md` §十一。
> **agent 只写到 sbatch 干跑，不提交。**

## 一、它在论文里那段（3 句）与表空壳

1. 在 IFBench / IFEval / COLLIE 的 11 个子任务上，我们在相同指令预算下比较七个臂，被控模型为 Qwen3-4B、Qwen3-8B（及 §六.3 裁定的第二模型族）。
2. 每格报告满足率 `mean ± std (n=3 seed)`，并报告两个配对对比的 95% 区间：KOMPAS − fixed_target、KOMPAS − greedy_h1。
3. “预测控制是否比每轮重述指令更好”“多步规划是否比单步更好”只由这两个对比回答。

**表空壳**：新 Table 2 = 行（模型 × 臂）× 列（11 子任务 + Avg）；新 Table 2b = 行（模型）× 列（两个对比的 Avg 差与区间，加逐基准差）。旧 Table 2 的数字**整体作废**，不与新表混排。

## 二、E0：合作者代码审计（零 GPU，只读；非闸门）

1. 把 zip 放到约定路径（主计划 §三，默认 `/home/hcao2/external/ctrl_bench_src/`），记录 `sha256sum`，解压到同名新目录。**不改合作者原文件**，所有修改走仓库内的补丁或 wrapper。
2. 逐条填下表，写成 `ctrl_bench_code_audit.md`。每行三列：论文怎么说 / 代码实际怎么做（文件:行号）/ 一致？

| # | 审什么 | 为什么要审 |
|---|---|---|
| Q1 | 单轮基准如何变成多轮：轮数 T、后续轮内容、约束在哪一轮给出 | 论文没写；决定“多轮”主张是否成立 |
| Q2 | 每个子任务的标量命令、取值范围、候选集大小、参考值 $r$ | 5pUM Q3；论文没报告 |
| Q3 | KOMPAS 臂的控制器：是否为最小二乘拟合的 $K,B,b$ + H 步滚动 argmin；$L$、$H$ 取值；拟合数据从哪来、是否与评测 prompt 分开 | 不一致则方法节要改写 |
| Q4 | RE-Control 是否用激活；TMPC 是否用激活 | 论文给 TMPC 标“白盒”，但其论文是文本级 |
| Q5 | 解码与随机性：温度、seed 是否可设；greedy 下多 seed 是否有意义 | 多 seed 报告的前提 |
| Q6 | 满足率口径：是否官方检查器；按末轮、按全部轮平均，还是别的 | 决定指标定义 |
| Q7 | 结果是否全部由运行产生（有无硬编码数字或读缓存） | 例行核查 |

3. 不一致的条目**交用户逐条裁决**（主计划 §六.7），agent 不自行选。审计不写 `outputs/`、不花 GPU，按 *先跑后补三行* 的边界当天记 LEDGER。

## 三、协议 v1（E0 裁决后冻结，任何 GPU 之前）

冻结为 `ctrl_bench_protocol_v1.md`，逐项给出取值与出处（代码行号或用户裁决日期）：
被控模型与解码 / seed 集合 / 每个基准用哪个 split、多少 prompt / 多轮构造（Q1）/ 每子任务命令与候选集（Q2）/ $L$、$H$、拟合数据来源（Q3）/ 主指标与副指标（Q6；**主指标事先只选一个**）/ 指令预算相等的定义。
**冻结后改任何一项 = 协议 v2**，已跑产物按 `.claude/experiments.md` *仪器修复触发重跑时* 处理，不默认全量重跑。

## 四、E1 + E2：臂表（同一批作业）

| 臂 | 访问 | 每轮指令 | 命令怎么选 | 进表？ |
|---|---|---|---|---|
| `base` | — | 无 | — | 是 |
| `fixed_target` | 黑盒 | 1 条 | $c_t = r$ | 是 |
| `random` | 黑盒 | 1 条 | 候选集均匀抽 | 是 |
| `calibrated` | 黑盒 | 1 条 | 拟合模型给的固定命令，不看读数（协议 v2.1，2026-12-26 加） | 是 |
| `greedy_h1` | 黑盒 | 1 条 | $H=1$ 的 argmin | 是 |
| `kompas` | 黑盒 | 1 条 | $H=H^\*$ 的 argmin（协议 v1） | 是 |
| `re_control` | 白盒（激活） | 按其方法 | — | 是 |
| `tmpc` | 按 E0 Q4 | 按其方法 | — | 是 |
| `excite` | 黑盒 | 1 条 | 随机，**只用拟合用 prompt** | 否（辨识数据） |

- 四个黑盒指令臂（`fixed_target` / `random` / `greedy_h1` / `kompas`）用**同一个指令模板**，只有命令值不同。这就是“等预算”的含义。
- `kompas` 与 `greedy_h1` 的 $K,B,b$ 来自 `excite` 臂，拟合与评测的 prompt 不重叠。
- seed ≥ 3；模型 Qwen3-4B、Qwen3-8B，加主计划 §六.3 的第二模型族。

### pilot（基建 smoke，不是闸门）

IFEval-WC × Qwen3-4B × seed 0 × 全部八臂，小规模（≤50 prompt）。验收：每臂行数齐；检查器解析率 100%；截顶 ≤5%/题；每个 run 目录记 `git rev-parse HEAD`、合作者 zip 的 sha256、协议版本；`kompas` 臂能复现离线滚动打分（同一状态下离线重算的 argmin 与日志动作一致）。
验收不过 → 修 harness 或 env 后重跑 pilot，最多一次；第二次不过 → 停下来报告用户。

### 统计

每子任务每 seed 一个满足率 → `mean ± std (n=seed 数)`；样本数另写。两个对比用按 prompt 的配对 bootstrap（2000 次，跨 seed 合并），逐模型报告 Avg 与逐基准值。检查器是程序化判分，不是自判，满足 `.claude/global.md` *报告口径* 的“独立判分”要求。

### 运行时估计

E0 之前估不准，缺三项：每基准 prompt 数、轮数 T、回复 cap。公式：prompt 数 × T × 8 臂 × 3 seed × 模型数 ÷ 吞吐。吞吐从 pilot 实测，**不跨线搬倍率**（教训见 LEDGER §六 16021868）。全量 sbatch 写好时给出数量级与依据。

## 五、E5：控制轨迹上的预测精度（零 GPU，E1 之后）

在 `kompas`、`greedy_h1`、`fixed_target` 三臂的轨迹上计算拟合模型的 $\text{Skill}_H$（同 `surrogate_eval/skill.py`），与 `excite` 留出集上的 $\text{Skill}_H$ 并列，配对 bootstrap 给区间。产物 `results/ctrl_bench_prediction/`。回答 5pUM Q3 后半句。

## 六、死亡条件与预签读法（看结果之前签）

| 编号 | 条件（逐模型；区间 = §四 配对 bootstrap 95%） | 预签后果 |
|---|---|---|
| D-C1 | `kompas − base` 的 Avg 在两个 Qwen 模型上区间都含 0 | Table 2 写成负结果；C3 删“提升满足率” |
| D-C2 | `kompas − greedy_h1` 在 ≥2/3 个基准上区间含 0 | 删 key insight（“在预测轨迹上打分”）；写“本文任务上未观察到多步规划增益” |
| D-C3 | `kompas − fixed_target` 的 Avg 区间含 0 | 增益归因改为“每轮重述指令”，不归因于预测 |
| D-C4 | `kompas − calibrated` 的 Avg 区间含 0（E1 开跑前加，协议 v2.1 §四） | 增益归因于“辨识后校准命令”，不写“反馈有用” |

四条都**只改主张，不改实验**：判了就按 [`../article/tmlr_claims_revision_2026-12-26.md`](../article/tmlr_claims_revision_2026-12-26.md) 改写，判了之后不加臂、不换指标重判。

## 七、产物与谱系

`persona_drift_control/outputs/ctrl_bench_<model>_<arm>_s<seed>/`，提交前核不存在。run 配置记：git sha、合作者 zip sha256、协议版本号、解码参数。每个作业一行 LEDGER §十一（类别：`excite` 记**方法/辨识**，其余臂记**方法/闭环评测**）。

## 八、完成 = 什么

审计文档与协议 v1 落盘；新 Table 2 / 2b 全部格子满足报告口径；D-C1–D-C3 逐条判定写进结果文档 `ctrl_bench_results.md`；E5 结果落盘。
