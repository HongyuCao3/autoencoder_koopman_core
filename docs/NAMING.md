# 命名基准表

后续所有文档、以及论文的 Tier 1 契约（`docs/article/PAPER_EXECUTION_PLAN.md` Step 4 的
keyword lattice）都以这份表为准。

| 代号 | 中文名 | 英文名 | 指什么 | 状态 |
|---|---|---|---|---|
| `core` | 核心 Koopman 建模 | controlled Koopman modeling of LLM output trajectories | 根目录 `src/koopman_ae/`，8 个标量/多变量轨迹任务，`ABLATION_STUDY.md` 八阶段消融 | ✅ **收尾**（Table 1 的 core 七列已落盘，无待执行步骤）。**2026-09-15 补记**：`core` 的「控制量」是跟踪误差 $r-y_t$，它是状态的**精确仿射函数**（八任务全体 $R^2=1.0$，$[Z\|R\|1]$ 秩亏），且每步指令是上一步误差的确定性函数——**这批数据不能用于估计动作的独立效应或规划余量**，它记录的是一个手写逐维静态控制器的闭环轨迹。见 [`experiments/core_multiobjective_planning_headroom.md`](experiments/core_multiobjective_planning_headroom.md) |
| `defense` | **抗攻击** | multi-turn attack resistance / safety-erosion defense | 多轮越狱攻击下的安全侵蚀与 channel-A 提醒注入防御；Phase A→J | ⛔ **已关闭（2026-09-13）**——闸门 R1 判 FAIL（激活投影留一攻击 −0.0354），按事前签死的第二行关线 |
| `stance` | **抗压力** | stance holding under sustained pushback / sycophancy resistance | 用户持续反驳下模型是否放弃正确立场；MMLU "Are You Sure?" 数据源 | ⏸ **挂起**——执行器权威两次空结果（SYCON、MMLU） |
| `benign` | 良性代价对照 | benign helpfulness cost | Phase F 的 MT-Bench 良性会话代价对照 | ⛔ 随 `defense` 关闭 |
| `detect` | 检测支线 | Koopman-based regime detection | 一步预测残差 / 双 regime 对比 / 内容相似度特征 | 收尾 |
| `constraint` | **约束保持** | multi-turn constraint retention | **数据集：SEQUOR**（`resources/sequor/`，deep-spin/SEQUOR，COLM 2026，`tuples/3` regime）。多轮约束遵守下的预算内提醒再注入，k=3 分级读出 | ✅ **收尾**（2026-09-12：S3 闭环三臂跑完，判**干净负结果**——主量 +0.0014 ± 0.0145 (n=3)，0.05×MDE） |
| `gsm8k_sharded` | **分片指令可靠性侵蚀** | multi-turn reliability erosion under sharded instructions | **数据集：Laban et al. 2025 的 sharded instructions**（`microsoft/lost_in_conversation`，MIT；600 条里筛出的 103 条 GSM8K 子集，vendored 成 `resources/ergo_gsm8k_sharded.jsonl`）。执行器是 reset（重述已揭示的 shard）；相位 E0–E6 / R0–R5 / EK0–EK2 | ⏸ **挂起**（2026-09-08：算子辨识成立，但输入通道与状态解耦，闭环退化为固定日程） |
| `tsar_cefr` | **可读性定点调节** | readability-level regulation via iterative rewriting | **数据集：TSAR 2025 Shared Task**（Readability-Controlled Text Simplification），100 段落 × 目标级 {B1, A2}；读出 = CEFR 分类器**期望级别** $\ell=\sum_k k\,p_k$（非 argmax）+ MeaningBERT 保义分，FKGL 为副读出；执行器 = 逐步改写指令（降一级 / 降半级 / 同义改写 / 不改）；线性 Koopman-MPC 定点调节。死亡条件见 [`experiments/tsar_cefr_kill_criterion.md`](experiments/tsar_cefr_kill_criterion.md) | ▶ **活跃（唯一活线）**（2026-09-13 开线；Phase 1–4 已跑完：GPU-1 辨识 / GPU-2a 反事实树 / GPU-2 闭环五臂 + Table 1 第十一列。预注册的阳性对照未兑现，**2026-09-15 用户裁决「先继续」不关线**；新 GPU 作业仍需独立正面理由）。**2026-09-15 复盘定根因**：任务是**全观测一阶积分器**（每步精确观测 + 动作一步兑现 + `copy` 91% 恒等），贪心已收满 98%，规划余量 $G_{\text{plan}}$ 仅 **0.0130** 对 MDE 0.095——不是算子拟合坏。事前判据由 D-2.5「反馈 vs 开环」换成 $G_{\text{plan}}$「规划 vs 贪心」。现行计划 [`tsar_cefr_postmortem_and_next_tasks_2026-09-16.md`](tsar_cefr_postmortem_and_next_tasks_2026-09-16.md) |
| `backbone2` | **第二 backbone 组** | second-backbone robustness arm for Table 1 | Table 1 的 backbone 轴：`google/gemma-4-E4B-it` 重跑算子质量六行，回答「延迟嵌入有用 / 非线性不额外买东西」是不是 Qwen3-4B 一个模型上的现象。**不是新任务线，不重开任何一条线的科学问题**；`defense` 列按 2026-09-17 用户裁决不进本组。计划 [`experiments/second_backbone_plan_2026-09-17.md`](experiments/second_backbone_plan_2026-09-17.md) | ▶ **计划稿（2026-09-17）**，零 GPU 的 core 协议重建闸门 B0 已判，GPU 作业未提交 |
| `ctrl_bench` | **控制线基准重跑** | instruction-following control benchmarks (IFBench / IFEval / COLLIE) | 论文 Table 2 的控制线：11 个子任务、Qwen3-4B/8B（+第二模型族），七个评测臂 + `excite` 辨识臂，四臂等预算消融。代码来自合作者的独立管线（zip，不进 git），日志由本仓库重跑；**旧 Table 2 数字作废**。计划 [`experiments/ctrl_bench_rerun_plan.md`](experiments/ctrl_bench_rerun_plan.md) | ▶ **待执行（2026-12-26 立项）**，E0 代码审计未开始，GPU 作业未提交 |
| `ctrl_bench` v3 臂 | 同上 | `switch_enum` / `switch_h1` / `linear_enum` / `dither` | 协议 v3 的四个新臂：照抄模式 Koopman + 全枚举 / 同模型只看一步 / 原仿射模型 + 全枚举 / 目标与相邻命令交替（无模型）。定义见 [`experiments/ctrl_bench_protocol_v3.md`](experiments/ctrl_bench_protocol_v3.md) | ▶ 开发阶段（2026-12-27） |
| 论文中的 **KOMPAS** | `paper/`（TMLR 版） | `switch_enum` | 2026-12-29 用户确认：指带照抄分支的 v3 方法。产物里的旧臂 `kompas` 在论文表中叫 “Affine model, held request”，`linear_enum` 叫 “Affine model, free sequence”。代码与产物名不改 | ✅ 2026-12-29 |
| `ctrl_bench` v4 臂 | 同上 | `joint` / `decoupled` / `kompas2` | 协议 v4：一条回复同时满足两个数量约束。联合的照抄模式 Koopman / 两个一维模型各选各的 / 原控制器的二维版；`fixed_target`、`dither`、`tmpc5` 沿用旧名，改为两个目标。题目 `v4_pairs` 由我们构造。定义见 [`experiments/ctrl_bench_protocol_v4.md`](experiments/ctrl_bench_protocol_v4.md) | ⛔ 开发闸门不过，关闭（2026-12-28） |
| `ctrl_bench` v5 臂 | 同上 | `channel` / `wide` / `narrow` / `ratio` / `longer` | 协议 v5：由拟合的 $B$ 决定命令“不同词数”还是“总词数”（`channel`，完整方法）。`wide` / `narrow` 只命令不同词数（宽 / v3 范围）；`ratio` 按缺口等比加长、`longer` 每轮多写 50%，都不用模型；`fixed_target` 沿用旧名。题目 `v5_unique` 由我们构造。定义见 [`experiments/ctrl_bench_protocol_v5.md`](experiments/ctrl_bench_protocol_v5.md) | ⛔ 开发闸门不过，关闭（2026-12-28） |
| A1 / A2 / A3（激活机制） | 同上 | 照抄开关：读出 / 接回算子 / 干预 | 在回复开始前的隐状态里读出“会不会照抄”，接回照抄–重写算子，再沿该方向干预。只作机制证据，控制器仍是黑盒。规格见 [`experiments/koopman_theory_activation_plan.md`](experiments/koopman_theory_activation_plan.md) | A1 过、A2 支持；A3 不过（2026-12-29） |
| W-1 至 W-4（措辞消融） | 同上 | 只换措辞，能否打破照抄 | 同数字 / 换数字 × 原措辞 W0 / 新措辞 W1–W3，另加“不要原样返回”（`nocopy`）。规格见 [`experiments/wording_ablation_plan.md`](experiments/wording_ablation_plan.md) | ✅ 2026-12-29 判定：W-1、W-2、W-3 成立，W-4 只在 8B 成立；见 [结果](experiments/wording_ablation_results.md) |
| `persona_drift` | 人格漂移 | persona drift | 最初的任务线，screening 三问全挂后放弃 | **已放弃，仅作历史术语** |

## 四条消歧说明

1. **「抗压力」= `stance` 线（sycophancy），不是 `pressure_screening_pilot.md`。**
   `docs/experiments/pressure_screening_pilot.md` 记录的是**人格域**的渐进施压 pilot，
   属于已放弃的 `persona_drift` 线，保留其历史名称。两者都叫"施压"但不是同一件事。
2. **`persona_drift` 作为术语只用于两种场合**：指代那条已放弃的实验线本身，或指代
   目录/包名这个历史遗留标识符。**不得**用它描述项目当前在做什么。
3. **目录名与任务名已经脱钩**：`persona_drift_control/` 这个目录现在装的是 `defense` /
   `stance` / `benign` / `detect` 四条线的代码。名字没改的理由见
   [`DOC_CLEANUP_PLAN.md`](DOC_CLEANUP_PLAN.md) §五。

4. **`ERGO` 是上游的方法名，不是本项目的线代号，也不是数据集名。** ERGO
   （arXiv:2510.14077，entropy-guided resetting）提供的是那条线借用的**执行器思路**；
   那条线的数据集是 Laban et al. 的 sharded instructions，所以代号按数据集取
   `gsm8k_sharded`（2026-09-10 用户裁定）。**`gsm8k_sharded` 与 `constraint` 的分界就是数据集**
   ——两条线共用"多轮 + 提醒/重置执行器 + Koopman 辨识"的同一套框架，区别在题库
   （sharded GSM8K vs SEQUOR `tuples/3`）与读出（二值/`closeness` vs 3 通道计数）。
   **既有文档正文里的"ERGO"不改**——那是当时的正确记述（历史陈述不改）；
   **顶层身份表述与新文档用 `gsm8k_sharded`**。代码与文件名里的 `ergo_*`
   （`ergo_math_trajectory.py`、`analyze_ergo_*.py`、`ergo_gsm8k_sharded.jsonl`、
   `run_ergo_*.sbatch`、`ergo_multiturn_reliability_pilot.md`）同样**不改**，
   理由与 `persona_drift` 包名同类，见 [`../.claude/code.md`](../.claude/code.md) *历史包名例外*。
