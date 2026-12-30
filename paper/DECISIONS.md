# DECISIONS — 用户裁决日志

> 本文件是**最高优先级**的规则源。任何与 `~/.claude/skills/neurips-write*`、`.claude/*.md`
> 或 `WRITING_PLAN_2026-09-18.md` 冲突的地方，以这里为准。
> 新裁决追加在表后，编号连续，注明日期。不删除、不改写既有条目；改变主意就加一条新的并写明覆盖了谁。

## 裁决表

| # | 日期 | 裁决 | 覆盖了什么规则 |
|---|---|---|---|
| D1 | 2026-09-18 | 放弃 `sections/` 的负结果论文（*When Not to Close the Loop*）。旧 `contract.yaml` / `semantic.md` / `sections/*.tex` **归档不删**，落在 `_archive_2026-09-18_negative_paper/`。 | — |
| D2 | 2026-09-18 | 卖点一（预测）：线性延迟嵌入作为同事 AE-Koopman 模型的**特例**（$E_\phi = D_\psi = \mathrm{id}$），主表 Ours 行即此特例。 | — |
| D3 | 2026-09-18 | 卖点二（控制）：**正面口径**。同事 IFBench / IFEval / COLLIE 数据全部保留、暂视为可靠。Base = 不加任何控制；TMPC / RE-Control 为同事复现。 | 覆盖 `.claude/global.md` 的报告口径（≥3 seed、独立重判）与 `.claude/paper.md` 的数字准入 |
| D4 | 2026-09-18 | 负结果**进附录**：等成本固定调度打平（A4）、训练窗口收缩（A3）、四小样本列（A2）、一步误差（A5）。 | 覆盖 `.claude/paper.md` 诚实性红线"打不赢等代价 periodic 必须进正文" |
| D5 | 2026-09-18 | 写作顺序：Introduction → Method → Experiments（分四小节）→ Abstract + Conclusion。Related Work 待参考文献阶段再写。 | 覆盖 skill A9 顺序（PF → Method → Exp → Intro → Abstract） |
| D6 | 2026-09-18 | 正文生成用 **Sonnet** 子代理；Opus 只做编排、审核、triage，不自己写正文段落（≤2 句的 cosmetic 修补除外）。 | 覆盖 `.claude/paper.md` "正文生成用 Fable" |
| D7 | 2026-09-18 | 暂不加参考文献。prose 里用 `% CITE: <key>` 行注释标位置，正文不出现 `\cite`。 | — |
| D8 | 2026-09-18 | 句子硬约束：单句 ≤ 30 个单词；逻辑转折 ≤ 2 次（Rule 9 的 token 表）。每章编译通过后用户审核，实验章每小节审一次。 | 比 skill 更严 |
| D9 | 2026-09-18 | 允许叙述与实验之间的小幅不严谨，登记在 `story_framework_2026-09-18.md` §八，之后再修，不阻塞写作。 | — |
| D10 | 2026-09-18 | 方法名 **KOMPAS** = **KO**opman **M**odel-**P**redictive **A**lignment at the prompt **S**tep。标题改为 *KOMPAS: Koopman Model-Predictive Alignment at the Prompt Step*。 | 满足 skill Rule 6 |
| D11 | 2026-09-18 | Tier-1 冷审 f1：接受"**控制实验即命令通道的检验**"这个口径。`choice_2` 改挂 rq1，不补 no-command 消融。同时加 `nc_1` / `nc_8` 两条不声称，正文不得声称预测实验支持命令通道。 | 覆盖冷审 f1 的"补实验"建议 |
| D12 | 2026-09-18 | Tier-1 冷审 f2：**Intro 带一句限定，Abstract 不带**。`nc_3.appears_in` 扩到 abstract/intro；Abstract 只给增幅、不写 measured，Intro 一个从句说明是三个公开基准上的点估计，实验章与结论章再展开。 | 细化 D3 |
| D13 | 2026-09-19 | 控制线三条 claim（现 `c5`–`c7`）**保持 `scoped`，不上调为 `strong`**。理由不是证据不足以支撑更强措辞，而是数据之后会同步；等同事补齐 seed 与区间再重评。 | 收束冷审 f2 的第二种处理 |
| D14 | 2026-09-19 | 标题改为 *KOMPAS: Koopman **Dynamics Modeling** and **Predictive Control** of Multi-Turn LLM Behavior*。两条要求：用 dynamics modeling 而不是 prediction（贡献是动力学模型，不是预报分数）；control 必须在标题里明写，不能藏在 model-predictive 里。acronym 展开同步改为 **KO**opman dyna**M**ics modeling and **P**redictive control of **A**ttributes at the prompt **S**tep。 | 细化 D10 |
| D15 | 2026-09-19 | 叙事第一句要给出漂移的**候选成因**，不能只陈述现象。采用"一条只说一次的指令，要和它之后累积的每一轮竞争"。这是借自漂移文献的候选解释，本文不检验它，记为 `prior_4` 并加 `nc_9`。 | — |
| D16 | 2026-09-19 | `non_claim_ledger` 改为**审查工具，不是正文**。Tier 2 / Tier 3 一律不写"we do not claim X"式句子；每条新增 `mode: audit_only` 与 `candidate_explicit`（若将来提升为显式，会落在哪）。正文写完后由用户挑出少数几条显式说明，避免限定句淹没主线。**例外**：D3 / D12 要求的点估计口径不走这条路，它挂在 `c5.notes` / `c6.notes` 上，跟着数字走。 | 覆盖 skill 对 non_claim 的默认用法 |
| D17 | 2026-09-19 | claim 与实验章**都**改成**先建模线、后控制线**：`c1`–`c4` 预测，`c5`–`c8` 控制，`c9` 桥。实验章 `03b` 为预测、`03c` 为控制。全文一条线：建模 → 验证模型 → 用模型控制。代价是最强的数字（+14.5）往后挪一页。 | 覆盖 WRITING_PLAN §5 的 CP3b/CP3c 内容分配 |
| D18 | 2026-09-19 | **主文恰好两张表**：Table 1 建模线（`tab_prediction`），Table 2 控制线（`tab_control`）。四个小样本列那张是附录 A2（`tab:prediction_small_app`），不计入主文。 | 明确 D4 |
| D23 | 2026-09-19 | Problem Formulation 拆成**独立的 §2**，内部再分 Modeling / Control 两个小节；新增建模目标公式 `eq:modeling_objective`（$H$ 步逐步平方误差，要求整个 horizon 上都小）；`eq:prompt_protocol` 移进 Method 的算子小节；删掉三处"我们不关心 X"式的排除性句子。编号变为 §1 Intro / §2 Problem / §3 Method / §4 Experiments / §5 Conclusion / §6 Related。**由另一会话按用户指示执行**，本会话只把它登记进 contract（两个新符号 `s_yhat`、`s_ell`，一个新公式）。 | 覆盖 WRITING_PLAN §2.1 的章节布局 |
| D24 | 2026-09-19 | 用 `neurips-write` skill 的机械闸门（`tools/mech_audit.sh`：sentence_gate + equation_gate）首次审计 §2 Problem Formulation / §3 Method，修了 3 处超字数句子（35/42/35 词，拆句降到 ≤30 词）和 2 处符号漏 gloss（`02_method.tex` 里 `eq:memory_state` 的 $y_t$、`eq:prompt_protocol` 的 $\mathcal{H}_t$，拆分到独立文件后各自在本文件内首次出现即在方程里，方程后 18 行没有再提及，遂在 gloss 句里补一句并指回 \S\ref{sec:problem_modeling}）。顺手把三处方程后小写开头的 "where ..." 统一改成大写 "Here ..."：`sentence_gate.py` 把方程块前后当句子边界，只有句首大写才真正断句，小写 "where" 会和方程前的直觉句合并成一句超长句，这是拆分前就有的写法，本次借闸门顺便统一。`contract.yaml` 的 `symbol_lattice` 里 `s_x/s_ptheta/s_r/s_hist/s_u/s_o/s_y/s_V` 的 `first_defined`/`appears_in` 同步改成 `problem_formulation`（此前误标 `method`，是 D23 拆分前的遗留）。两个文件跑 `mech_audit.sh` 全绿；`latexmk` 编译 7 页无报错。 | 覆盖 SKILL.md Rule 9（句子复杂度）、Rule 14a（符号引入纪律） |
| D21 | 2026-09-19 | CP1 **approved**。用户改变审核节奏：**不再逐 checkpoint 停下**，一口气把全文过一遍，之后统一回看。闸门、冷审、每 checkpoint 一次 commit 全部照旧，只是不等用户答复就进下一阶段。 | 放宽 D8 的"每章审核"与 WRITING_PLAN §5 的停点 |
| D20 | 2026-09-19 | 用户通读 `contract_zh_2026-09-19.md` 后**签字**，Tier-1 contract 生效。Phase 1 开工。后续任何对 contract 的改动都要回到用户，不能由写作会话自行修改。 | — |
| D22 | 2026-09-19 | 全文**禁用 alignment 描述本方法**。`02_method.tex` 开篇改为 "multi-turn attribute tracking"；`02_problem.tex` 的 alignment error 改为 **tracking error**（控制论标准叫法）；`semantic.md` §3.1 P1/P3 同步；`contract.yaml` `subfield` 改为 "inference-time attribute control..."（D20 要求用户签字，已于本日获准）。理由不是该词在文献中不存在（ARGS / Aligner / best-of-N / test-time preference optimization 构成一条明确的线），而是那条线的 alignment 指向偏好与 reward model，本文的对象是把标量属性追踪到参考值、评测跑在 IFBench / IFEval / COLLIE 上，两者对不上，会被记成 overclaim；且与 D14 已定的标题定位自相矛盾。**例外**：Related Work 中把 alignment 作为**他人工作的名称**引用不受限制。**不改**：`DECISIONS.md` D10 / 历史条目、`audit/`、`_archive_*`、`_colleague_backup_*`（历史记录与冻结副本）；`evidence/numbers.yaml` 的 alignment 指时间索引对齐，与本条无关。 | 覆盖 D10 遗留、细化 D14 |
| D19 | 2026-09-19 | 四个设计选择并成三个：**联合训练目标降进附录 A1**（连同 `eq:training_transition`、`eq:training_objective`），主文留 有限记忆状态 / 命令条件化算子 / 预测式候选选择。**三个 Why 段全部改成论证"实例化"而不是论证机制**：延迟嵌入、仿射输入列、提升空间 MPC 都是学界共识（Korda & Mezić 2018），再论证一遍只会招来"这不就是把它套到文本上"。 | 覆盖 WRITING_PLAN §2.2 的四条 design_choice_lattice |
| D25 | 2026-09-19 | Method 章**重写**而非改造，小节**按组件切**：3.1 模型 / 3.2 从交互数据学模型 / 3.3 带重规划的预测式指令选择 / 3.4 预测精度买到什么。小节数不再等于设计选择数（`choice_1` 与 `choice_2` 同住 3.1，状态窗口降为段落）。同事 `3-method.tex` 的**公式可复用**，骨架、开篇、Why 段、符号携带不复用。理由见项目文档 `claude/method_rewrite_plan_2026-09-19.md`：旧骨架是控制器论文，建模线在方法章无落点。 | 覆盖 `WRITING_PLAN_2026-09-18.md` §5 Phase 2「改造不重写」 |
| D26 | 2026-09-19 | `contract.yaml` 的 `choice_2` 改名 **"Koopman Dynamics Model on Delay Coordinates"**，主 `rq_id` 由 rq1 改为 **rq2b**，rq1 降为 `secondary_rq`；`why_keyword` 换成**建模论证**（有限维线性算子凭什么近似多轮属性序列，正面回答"这不就是 ARX 吗"）；`finding_keyword` 换成 c4 + c2。三个设计选择的证据分布因此变为 **2 建模 : 1 控制**，与标题 D14 和 claim 顺序 D17 一致。D11 的口径不变：控制实验仍是命令通道唯一的检验，只是不再做 `choice_2` 的**主**证据。 | 覆盖 D11 的「choice_2 挂 rq1」 |
| D27 | 2026-09-19 | 新小节 **3.2 Learning the Model from Interaction Data** 进主文：三元组 $(s_t,c_t,s_{t+1})$ 的构造（从 A1 搬回）+ 新公式 `eq:identification`（线性特例的最小二乘）+ 参数量以十计的一句 + 覆盖性一句。附录 A1 只留学习 lifting 的三项损失。D19 砍的是"损失项组合是卖点"，不是"模型怎么从数据得到"。 | 部分修正 D19 |
| D28 | 2026-09-19 | c9 保留，3.4 为**独立短节**，内容是 `Proposition 1`（在 $s$ 空间陈述）+ 一句证明思路 + 一句边界；`eq:residual_assumptions`、`eq:cost_bound` 与完整证明迁入**新附录 A6**（$\xi$ 空间、$L_g$、$\kappa$ 都留在那里）。理由：该界未经检验却占原方法章三分之一篇幅，是控制器论文的典型配置；压缩可逆，审稿人要求时可抬回。 | — |
| D29 | 2026-09-19 | 术语禁用表进 `tools/mech_audit.sh` 第 8 关：`test-time`、`test time`、`intervention`、`alignment cost`、`align(ed|ment)`。替换规则：test-time → inference-time / during control；intervention → **instruction**（正文）/ **input**（控制论语境）。Related Work 引他人工作名用同一行 `% GATE-EXEMPT: term <词> -- <理由>` 豁免；`\begin{aligned}` 不计。 | 细化 D22 |
| D30 | 2026-09-19 | Problem §2.2 加"满足 ⇔ $y_t\in\mathcal{Y}$，参考值 $r$ 取在 $\mathcal{Y}$ 内"的桥，把标量参考与实验报告的约束满足率接上。**具体措辞等同事的度量定义**，到位前正文写 `TODO(data)`，不转述、不编。 | 补 D23 |
| D31 | 2026-09-19 | 图 1 模块 C（现画训练目标）的去向：**本轮不裁决**（用户 2026-09-19 明示），留到 Phase R3 开工前再定。两个候选仍是 (a) 改画"辨识 + 线性特例"或 (b) 降为附录图、主图三模块加闭环。 | FIG_STATE Q1，挂起 |
| D32 | 2026-09-19 | Rule 24 放宽：每小节 Why 段**至多**一个，可以没有；小节边界按组件切，不为安放 Why 段而开节。原 3.1 的"被窗口化的是验证器读数"论证**前移到 §2.1 Problem / Modeling**，写成可观测性事实（黑箱调用者只拿得到 $V$ 的读数），不再是 Why 段；`choice_1.why_keyword` 相应改写。 | 覆盖 skill Rule 24 |
| D33 | 2026-09-19 | **learned lifting 留在主文**：3.1 一段推广、3.2 一句指向 A1、Table 1 "KOMPAS (learned lifting)" 一行保留。条件是**首次出现处给一段白话解释**（4–6 句、无公式），依次说清：它是什么（换坐标）、为什么有人这么做（一个类比，单摆角度换正弦余弦坐标 **或** 给线性回归选特征，二选一）、本文汇报的是恒等 lifting 而学习的那版只作对照、以及读数是标量时它没多少结构可暴露。目标读者是没读过 Koopman 文献的 ML 审稿人；`mech_audit.sh` 做粗筛，达标与否由冷审定向问题 (3) 判。 | — |
| D34 | 2026-09-19 | 3.3 加 **Algorithm 1**（滚动时域循环），`main.tex` 加 `algorithm` / `algorithmic` / `amsthm` 与 `\newtheorem{proposition}`；伪代码受 Rule 21 约束（不得出现结果数字）；`equation_gate.py` 跳过 `algorithmic` 环境、并识别 `proposition` 环境内的公式（直觉句检查放宽为"Proposition 之前一段有直觉句"）。 | — |
| D35 | 2026-09-19 | 编号勘误：`WRITING_PLAN_2026-09-19.md` §2.3 说 D22 重号，核对后**不成立**——Problem Formulation 拆分那条现登记为 D23，表里 D22 只出现一次。不做任何改号；本条留作记录，避免下一个会话重新去"修"它。 | 覆盖 v2.1 计划 §2.3 |

| D36 | 2026-09-19 | **待签字。** Fig. 1 放弃 2×2 四模块，改为一张整体图：左半是 Koopman 交换图（下行文本空间的非线性黑箱一步，上行延迟坐标上的线性一步，验证器读数为竖直观测映射，命令 $c_t$ 一格两箭头同时进入 $\mathcal{P}$ 与 $B$），右半是控制（$K^h$ 闭式滚动、候选评分、argmin），$c_t^\star$ 沿底部回路成为下一步命令。学习不占版面（图注一句）；左栏、A 的两趋势小图、lifting 通道不画（D33 由正文白话段满足）。同事 `figs/method.png` 退役进 `_colleague_backup_2026-09-18/`。 | 覆盖 FIG_PLAN v2 的 1/4+3/4 版式与 Q1 的 2×2 裁决；细化 D31 |
| D37 | 2026-09-22 | Table 1 `defense` 列的同址义务**改落在附录 A2**。用户裁决：正文表的 caption 与 §4.2 正文**都不加** caveat，该列的加粗/下划线**保留**；自判（judge = agent）、`n_seed=2`、重采样单位 = 按攻击、"本设计分辨不出来"四项写进 `sections/appendix/A2_small_columns.tex`（§4.1 已有指向 A2 的句子，正文零行数成本）。**本条偏离 `.claude/global.md` 具名例外的"每一处引用同址带局限句 + 标注 judge_kind=self"与 `docs/article/MAIN_TABLE_DESIGN.md` 裁决 6 的 caption 义务**；按本文件最高优先级以本条为准，偏离本身登记在此，投稿前复核时不必重新辩论。证据与出处见 `audit/step1_facts_and_gaps_2026-09-22.md` §G1。 | 覆盖 `.claude/global.md` 具名例外的同址条款、MAIN_TABLE_DESIGN.md 裁决 6 的 caption 义务 |
| D38 | 2026-09-22 | §4.6 等代价交叉检查**只写 Table 1 里有的三列**（defense / constraint / CEFR），**不提 `gsm8k_sharded`**（它只在附录 A2）。措辞由 "four additional self-built tasks ... ties" 改为"三列中两列打平、defense 按主口径不如最优等代价固定日程"，并补一句效应量阶梯（动作本身 0.12–0.14 对重排预算 ≤0.03）。附录 A4 仍按 `MAIN_TABLE_DESIGN.md` 登记四列，且 defense 必须同时给按攻击与按轨迹两个重采样单位。依据见 `audit/step1_facts_and_gaps_2026-09-22.md` §四。 | 修正 `04d_analysis.tex` 原措辞（"additional"/"ties" 两处与证据不符） |
| D39 | 2026-09-22 | `main.bib` 仍由用户手工维护（2026-09-17 裁决不变）。`PLAN_finish_2026-09-22.md` **Step 6a 整条交回用户**：agent 只提供缺失键 → 正文引用位置 → arXiv 链接的清单，不写入任何 bib 条目、不改 `unknown*` 键名、不合并重复条目。`% CITE:` → `\cite` 的转换等 bib 齐了一次性做。清单见 `audit/step1_facts_and_gaps_2026-09-22.md` §G2。 | 确认 2026-09-17 裁决，覆盖 PLAN_finish Step 6a |
| D40 | 2026-09-23 | Conclusion 的限制**只写应用范畴**（两条：每轮有 verifier 打分且指令沿单一 command 轴变化；相对固定日程的优势要求指令效果依赖状态，自建任务不满足故与等预算日程打平），**不重复点估计告诫**，也不写基线为复现。点估计告诫的家改为 Intro 贡献 3 从句与 §4.4 两段 Findings。同步：`contract.yaml` c5.notes 改写、nc_3.candidate_explicit 去掉 conclusion。用户当轮指令视为 D20 签字。 | 修改 D12 的第三处（Conclusion 重复）；c5.notes、nc_3 |
| D41 | 2026-09-23 | 标题改为 *KOMPAS: Koopman Dynamics Modeling and **Black-Box** Predictive Control of Multi-Turn LLM **Reply Attributes***。理由：(i) "behavior" 在正文出现 0 次，全文用 reply attribute（Abstract 4 次、Intro 7 次、Conclusion 4 次），旧标题许诺大于正文兑现；(ii) KOMPAS 展开式说 "Attributes at the prompt Step"，与旧标题的 behavior 自相矛盾；(iii) 黑箱访问是与隐空间控制器的核心差异（Intro 缺口句、贡献 3、Related Work B 类），应进标题。D14 的两条硬要求（dynamics modeling 明写、control 明写）保留。 | 细化 D14 |
| D42 | 2026-09-23 | 删除附录 A5（一步误差）。D4 把它列为负结果附录，但证据账本里达到 Table 1 口径的一步误差只有旧 core 线单任务、E2 caveated 的条目，无法成表；正文也从未引用 `app:A5_onestep`。文件归档到 `_archive_2026-09-22_plans/A5_onestep_removed_2026-09-23.tex`，`main.tex` 留注释。同日：A2 填表 + 样本量告诫；A3 补两张表（逐任务设置、匹配窗口）并更正两处口径（state depth 2–4 而非 1–4；主表七列轨迹数 10–100 而非 40–100）；A4 写控制线来源段 + 等预算闭环表；04d 的 "same number of instructions" 改为 "same instruction budget"，因为三任务的实际花费不同（A4 表列出）。 | 覆盖 D4 的 A5 项 |
| D43 | 2026-12-30 | 每句话的逻辑转折不超过两次，**对论文所有内容生效**：正文、摘要、附录、证明、图表标题。冒号、分号和表示因果、推论、对比的连接词都算转折；一句话并列两个独立结果时拆成两句。`tools/sentence_gate.py` 已相应扩展（原先跳过摘要和图表标题，也不数冒号与 since / then / therefore 等）。中文译稿同步拆句。 | 扩展 D8 |
| D44 | 2026-12-30 | 方法图拆成两张：Figure 1（引言）讲 what + why，Figure 2（方法）讲 how，仿 ConceptAttentionPlus 的 whatwhy / method4。**实验章之前的图不用实验数据**，只用自拟数字，图注写明 schematic。脚本 `tools/fig_explainer.py`；旧图脚本 `fig_method.py` 保留但不进论文。 | — |
| D45 | 2026-12-30 | 所有数据图与示意图采用 Clemson 配色，色值取自 clemson.edu/brand/color，统一放在 `tools/palette.py`，画图脚本不得另写色值。示意图：橙 = 照抄，紫（Regalia）= 重写，绿（Bowman）= 达标 / KOMPAS。数据图：紫 = Qwen3-4B 或算子，橙 = Qwen3-8B 或线性模型，深灰 = 实测。橙色小字改用 Campus Brick 以保证对比度。 | — |
| D46 | 2026-12-30 | 实验分析段**不重复图表中已有的数字**，只写趋势和解释；没有直接证据的解释写成 may / suggests。正文只保留图表里没有的关键数（随机要求下的照抄率）和两个主对比的百分点。成对差值与区间移到附录三张表 `tab_pairs`、`tab_rollout`、`tab_number`，由 `tools/build_tmlr.py` 从结果 json 生成。 | — |
| D47 | 2026-12-30 | 两张实验数据图（照抄、停滞）合并为一张全宽四面板图 `fig_behavior`，一行排开。(a, b) 紫 / 橙 = Qwen3-4B / 8B；(c, d) 改用深灰 = 实测、绿 = 算子、浅灰虚线 = 线性模型，同一张图内一色一义。柱上不标数值，精确值见附录表。 | 细化 D45 的数据图配色 |

## 已执行的操作性裁决（不进表，但有约束力）

- **2026-09-18（Phase 0.1）**：删除 `paper/iclr2027_koopman_alignment/`。理由是它与
  `_colleague_backup_2026-09-18/` 逐字节相同（`diff -r` 验证），仓库里不保留两份同事原稿。
  计划 §2.1 里"同事目录原样搬入归档目录"这一句作废，同事原稿的唯一冻结副本是
  `_colleague_backup_2026-09-18/`。
- **2026-09-18**：`main.tex` 标题暂用同事原题 *Test-time Alignment for Large Language Models via
  Koopman Model*，D10 定名后再改。标题里不放未经检验的主张。

## D5 的风险与缓解（写入日志，避免新会话重新辩论）

skill 的 A9 规定先写技术核心再写 Intro，理由是 Intro 是对别处决定的总结。这里先写 Intro 之所以
可接受，是因为三件事已经就位：Method 已由同事写完、两组实验数字已在手、故事框架已定。

缓解措施有两条。第一，Phase 0 先把 Tier 1 `contract.yaml` 完整重建并让用户签字，Intro 只从
contract 抽取，**不新增任何 claim**。第二，Phase 3 实验章写完后，Phase 4 开头加一次"Intro 回看"，
只允许收窄措辞，不允许放大。

## 待裁决

### （D10 已裁决，见上表）

命名时排除了 TEMPO 和 PACE：arXiv 上两者都已被多篇 LLM 论文占用。KOMPAS 未搜到 ML 领域同名方法
（websearch，2026-09-18）。acronym 按 `rhetoric_patterns.md` §1 只在 Abstract Move 4 和 Introduction P4
各揭示一次，其余位置直接写 KOMPAS。

### D19 的依据（共识扫描摘要）

完整调研见项目文档 `claude/method_novelty_scan_2026-09-19.md`。三句话：

1. **延迟嵌入**（choice_1 的机制）是处理部分观测的标准做法；**仿射输入列 + 提升空间 MPC**
   （choice_2 / choice_4 的机制）是 Korda & Mezić 2018 的经典结果。三个机制都是教科书内容。
2. 唯一**没有**学界共识的是 Koopman 自编码器的**损失项组合**（arXiv 2412.04578 直言文献差异很大）
   ——而它恰好是我们最辩护不了的：没有 term-removal 消融，且 D2 的线性特例根本不用自编码器。
3. 本文的 novelty 不在任何一个模块，而在**实例化的那一层**：状态是验证器量出的回复属性，
   输入是经固定协议编码的自然语言指令，被控对象是黑箱随机文本生成器，时钟是一次交互。

因此三个幸存的 Why 段要论证的是：为什么被延迟的是**验证器读数**、一条指令**凭什么**有标量命令坐标、
为什么候选评估**必须黑箱**。

### 仍然悬着的两件事

1. **c7 的 driver 缺机制**。LSTM 在 character_length 和 constraint 两列赢且 CI 不含 0，目前没有解释。
   Rule 1 要求每个数字跟一句 driver。CP3c 之前要么查清楚，要么这两列不带 driver 报出来。
   登记在 `story_framework_2026-09-18.md` §12。
2. **同事数据的来源**。一旦同事补齐 seed / 区间 / 指标定义，`numbers_benchmark.yaml` 的 `ci` 与
   `supersede_reason` 要同步更新，D3 与 D12 的限定措辞可以放宽。

### D13 及以后

用户在 checkpoint 审核时给出的意见，若属于**规则性裁决**，由 Opus 逐条抄进上表；若属于
**具体修改意见**，落在 `audit/user_notes_<CP>.md`，不进本文件。两类都不留在对话里。
