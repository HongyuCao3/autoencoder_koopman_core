# TMLR 转投主计划（2026-12-26）——主计划（▶ 活跃，唯一活跃计划）

> **状态**：▶ 活跃。开于 2026-12-26，取代 [`post_meeting_2026-10-25_master_plan.md`](post_meeting_2026-10-25_master_plan.md)（已写收尾横幅）。
> 规则不重抄：硬约束 `../../.claude/global.md`，实验 `../../.claude/experiments.md`，文档 `../../.claude/docs.md`，论文 `../../.claude/paper.md`。
> 术语 [`../NAMING.md`](../NAMING.md)（本计划新登记 `ctrl_bench`）。账本 [`../LEDGER.md`](../LEDGER.md) §十一。
> **偏离声明**：`.claude/docs.md` 要求 outline 由用户写。§零 是 agent 按用户 2026-12-25/26 的对话决定整理的，**请用户确认或改写**。

## 零、outline（≤10 行）

1. ICLR 2027 Submission 45409（评分 2/1/1）撤稿，转投 TMLR。TMLR 按“主张是否被证据支撑”录用，不比贡献大小。
2. 走路线 A：用合作者的控制线代码（服务器上的 zip）重跑 Table 2。原始日志由我们重新产生。
3. 代码缺的部分按论文补（A′）。协议先冻结、后运行，不为对齐旧 Table 2 调参。
4. 兑现 2026-11-18 rebuttal 的四项公开承诺：四臂等预算消融、≥3 seed 加区间、跨模型族、逐子任务报配置。
5. 主张按结果收窄，改写规则见 [`../article/tmlr_claims_revision_2026-12-26.md`](../article/tmlr_claims_revision_2026-12-26.md)。
6. 各闸门的准入三行写在子规格里。

## 一、任务与子规格

| # | 任务 | 子规格 | 类型 | 前置 | 回应审稿 |
|---|---|---|---|---|---|
| E0 | 合作者控制线代码审计 | [`ctrl_bench_rerun_plan.md`](ctrl_bench_rerun_plan.md) §二 | 零 GPU，只读 | zip 放到服务器约定路径 | 5pUM Q3 |
| E1 | 控制线多 seed 重跑（Table 2） | 同上 §四 | GPU（**不自行提交**） | E0、协议冻结、pilot | M9nu、5pUM Q2 |
| E2 | 四臂等预算消融（与 E1 同批） | 同上 §四 | GPU（同上） | 同 E1 | 5pUM W2 / Q1 |
| E5 | 控制轨迹上的预测精度 | 同上 §五 | 零 GPU | E1 产物 | 5pUM Q3 |
| E3 | 命令通道：`core` 激励扩展 + `sentence_length` 闭环对固定日程 | [`tmlr_identifiability_robustness_plan.md`](tmlr_identifiability_robustness_plan.md) §二 | GPU（同上） | env 可用 | M9nu Q1、5pUM Q4 |
| E4 | 第二模型族 / judge | 同上 §三 | 建模侧零 GPU 收尾；控制侧并入 E1 | `backbone2` 产物 | M9nu Q2（R5） |
| E6 | 去题目截距分解扩到全部列 | 同上 §四 | 零 GPU | 无 | 5pUM W1（R2） |
| E7 | 反馈余量汇总 + 合成正对照 | 同上 §五 | 零 GPU | 无 | 解释 E2 打平 |

## 二、执行顺序（不并行开两条写 `outputs/` 的事）

```
W1  E0 审计 → 差异清单 → 用户裁决 → 冻结 ctrl_bench 协议 v1
W1  并行零 GPU：E6；E4 建模侧（backbone2 收尾）；E7(a) 汇总
W1  E3a 代码（sentiment 随机命令 builder）+ sbatch 干跑 → 停，等裁决
W2  ctrl_bench pilot（1 子任务 × Qwen3-4B × seed 0 × 全部臂）sbatch 干跑 → 停，等裁决 → 跑 → 验收
W2–4 E1/E2 全量（按模型分批）；E3a/E3b 作业
W4–5 E5、E7(b)；按 claims 文档改写规则逐条判定 → 交写作
```

## 三、执行位置

全部在服务器上做（`git pull` 后）。本地 Windows clone 只改文档。
合作者 zip **不进 git**：默认解压到 `/home/hcao2/external/ctrl_bench_src/`，仓库内只提交 wrapper、补丁与 sbatch（路径与是否 vendor 待用户裁，§六.1）。

## 四、agent 的硬边界（本计划内）

1. **不提交任何 GPU 作业**。写 sbatch、用真实 argparse 干跑、给运行时估计，然后停。
2. **不碰 `paper/`**。claim 改写只写在 `docs/article/tmlr_claims_revision_2026-12-26.md`。
3. 新产物只写新目录（`outputs/ctrl_bench_*`、`results/<新目录>/`），存在即报错不覆盖。
4. 每个作业或零 GPU 探针当天记 `LEDGER.md` §十一，“它改变了哪个决定”必须填得出来。
5. 预签的死亡条件判了，就按预签执行，不改统计量重判。
6. 计划外的判断题停下来问用户。合作者代码与论文描述不一致时，**不自行选一边**。

## 五、与已有结论的衔接（防止重开已关的门）

| 已有结论 | 出处 | 对本计划的约束 |
|---|---|---|
| `constraint`、`tsar_cefr` 的 $B$ 可辨识（随机动作），且等预算下与最佳固定日程打平 | `command_channel_identifiability_results.md`；论文 App. D | M9nu Q1 在这两列**已有答案**（打平），不重跑；E3b 只补 `core` 一列 |
| `core` 八列 $B$ 在原数据上不可辨识；`sentence_length` 激励后 $CB$ = 0.734 ± 0.009 (n=3) | `core_excite_b_identifiability_results.md` | E3a 只扩到 `sentiment_t5`；`sentence_length` 不重采 |
| `tsar_cefr` 规划余量 $G_{\text{plan}}$ = 0.0130，对 MDE 0.095；`defense` causal oracle +0.006 [−0.017, +0.029] | `tsar_cefr_postmortem…`；`adaptivity_ceiling_results.md` | E7(a) 汇总引用，不重算 |
| `defense` ⛔ 已关闭；独立 rejudge 无量程，只能走自判具名例外 | `.claude/global.md` 具名例外 | **不再修 judge**（同一仪器只修一次）。去留见 §六.2 |
| `backbone2`（gemma-4-E4B-it）已有 `tsar_cefr` / `constraint` / `gsm8k_sharded` 采集；Qwen `core` 臂 16035914 无效（thinking 未关） | `second_backbone_plan_2026-09-17.md`；LEDGER §六、§十 | E4 建模侧以收尾为主，不新开采集，除非 §三 盘点发现缺口 |
| 谱分析 null；闭式解 vs 枚举判 future work | `spectral_saturation_probe.md`；`controllability_closed_form_evidence3.md` | 不进 TMLR 正文主张 |

## 六、待用户裁决（agent 不得自行决定）

1. 合作者 zip 的服务器路径；是否 vendor 进仓库（涉及合作者同意与许可）。默认不 vendor。
2. `defense` 列：留在 Table 1（自判 + 局限句），还是移到附录。
3. 控制侧第二模型族：默认 `google/gemma-4-E4B-it`（`backbone2` 已验 vLLM 可用），或换别的模型。
4. 标题与方法名是否去掉或弱化 “Koopman”。
5. ICLR 撤稿的时间点（TMLR 投稿前必须撤）。
6. TMPC 的 Access 标签：以 E0 审计结果为准（按其论文是文本级、不碰激活）。
7. E0 差异清单里每一条“代码 ≠ 论文”的处置。

## 七、完成判据

E0–E7 各自有结果文档或判词；claims 文档里每一条都标了“保留 / 收窄 / 删除”，并附证据出处。届时本横幅改 ✅，`../README.md` 顶部状态同步。

## 八、进度（2026-12-26 起，随做随改）

| # | 状态 | 说明 |
|---|---|---|
| E0 | 替代路径完成 | 合作者 harness 未到；用户 2026-12-26 裁决用公开组件自建，协议 [`ctrl_bench_protocol_v1.md`](ctrl_bench_protocol_v1.md) 已冻结。代码到了再补审计 |
| E1 / E2 / E5 | v1 pilot 验收通过；[协议 v2](ctrl_bench_protocol_v2.md) 已冻结，v2 pilot 验收通过；**E1 / E2 完成**，完整表与 D-C1–D-C4 判定见 [结果](ctrl_bench_results.md) §七、§八（8B 触顶率略超验收线，用户裁决保留）；**E5 完成**，见 [结果](ctrl_bench_prediction_results.md) | 含自写的 Qwen3 版 RE-Control；`slurm/run_ctrl_bench_pilot.sbatch` ，job id 见 LEDGER §十一。**D-C2 事前预期见协议 §六** |
| E3a | ✅ 过 | 反馈不带方向句、采样解码（均为用户 2026-12-26 裁决）；与 E3b 的辨识数据合在 `slurm/run_core_excite_sampled.sbatch` |
| E3b | ✅ [结果](core_closed_loop_results.md)：校准命令有用（`sentence_length`），反馈与多步规划没有测出额外收益 | 采样 seed 0/1/2，$K,B,b$ 用采样重采的数据拟合（取代 11-05“用 4b v1”的裁决）；`scripts/run_core_closed_loop.py`、`slurm/run_core_closed_loop.sbatch`，须排在上一作业之后 |
| E4 | ✅ 六列完成 | [`second_backbone_results.md`](second_backbone_results.md)：`tsar_cefr`、`constraint` 进表；`gsm8k_sharded` 不进主表，附录注明分辨不出来并写负结果（用户裁决）；`core` 四任务两模型完成，`even_odd` 无定义 |
| E6 | ✅ | [`tmlr_intercept_and_headroom_summary.md`](tmlr_intercept_and_headroom_summary.md) §一；k = 2/7 |
| E7(a) / (b) | ✅ / ✅ 过 | (a) 见上 §二。(b) 用户 2026-12-26 重签：只要求 `greedy_h1` 优于 `fixed_target`，多步对单步只报告（依据见协议 §六）。2026-12-27 判：过，见同文 §三。主张逐条判定见 [claims](../article/tmlr_claims_revision_2026-12-26.md) §四 |
| 论文定位 | 用户 2026-12-27 裁决 | 不写负结果或分析型论文；打平就分析原因、改进方法 |
| 方法改进（v3） | 诊断 ✅；开发阶段 ✅ 闸门过；**正式测试 ✅：胜过重述目标与来回换命令；没有胜过原控制器，多步无用** | 诊断：重复命令会引发逐字照抄，原控制器没有表示（[诊断](ctrl_bench_copying_diagnosis.md)）。新方法：随机 Koopman 算子（照抄 = 恒等，重写 = 原仿射模型）+ 命令全枚举。拟合题上 `switch_enum` 减 `fixed_target` +0.033 [+0.014, +0.052]，减 `dither` +0.022 [+0.002, +0.043]，减 `kompas` +0.012 [−0.000, +0.025]，与只看一步的 `switch_h1` 分不开（[结果](ctrl_bench_v3_results.md)，不作论文结果）。正式测试 22581202：两模型 × 3 seed，651 道评测题 + 497 道 COLLIE 新题，方法冻结，读法见 [协议 v3](ctrl_bench_protocol_v3.md) §六 |
| 方法改进（v4） | ⛔ 开发闸门不过，已关闭 | 同时控制两个数量：`joint` 胜过重述目标，但没有测出比各控各的更好，见 [结果](ctrl_bench_v4_results.md) |
| 方法改进（v5） | ⛔ 开发闸门不过，已关闭 | 由 $B$ 选命令哪个量：远胜重述目标，但与只放宽命令范围、与每次多要 50% 都分不开，见 [结果](ctrl_bench_v5_results.md) |
| 下一步 | 停止改控制器，用 v3 写作 | [主张稿](../article/tmlr_claims_draft_2026-12-28.md)与[中文译稿](../article/tmlr_claims_draft_2026-12-28_zh.md)已写，用户 2026-12-28 认可故事，要求加深 Koopman 理论与激活证据；[规格](koopman_theory_activation_plan.md)的实验已做完：A1 过、A2 支持、**A3 不过**（[结果](koopman_activation_results.md)），已并入主张稿；[措辞消融](wording_ablation_results.md)过（主要是换数字打破照抄），第一、第四条贡献已改。不再做实验（用户裁决） |
| 论文初稿 | ✅ 2026-12-29 写完，**待用户审阅** | `paper/`（TMLR 模板，15 页），旧 ICLR 版备份在 `paper/_archive_2026-12-29_iclr_version/`。论文里的 KOMPAS 指 v3 `switch_enum`（用户同意）。独立审查 0 个阻断问题，记录在 `paper/audit/`。[中文译稿](../article/译稿/)每章一个文件 |

### 待办（2026-12-29 记，用户之后处理）

1. 审阅译稿。改英文时同步对应译稿和文件头日期。
2. 把 `paper/bib_candidates_2026-12-29.bib` 的 11 条合入 `main.bib`；之后 agent 把红色的 `\citetodo` 换成正式引用。
3. 定作者名单；请第二个人核对附录 A 的证明。
4. 引言和结论里“胜过来回换”是否写明只指通过率（数量达标率分不开，目前只在 §4.3 说明）。
5. 是否在 §4.3 写明 4B 的收益集中（agent 建议写）。依据是论文表 3 的逐子任务通过率，事后计算，只有点估计，没有区间：

| KOMPAS 减对照，通过率 | 全部 11 个子任务 | 去掉 IFBench 不同词数 |
|---|---|---|
| 4B，减重述目标 | +0.0288 | +0.0154 |
| 4B，减来回换 | +0.0154 | +0.0032 |
| 8B，减重述目标 | +0.0268 | +0.0218 |
| 8B，减来回换 | +0.020 | +0.0197 |
