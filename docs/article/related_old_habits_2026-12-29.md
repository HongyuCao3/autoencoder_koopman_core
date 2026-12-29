# 五篇最接近的论文与我们的异同（2026-12-29）

> **状态**：▶ 待用户审阅。五篇都由子代理读网页全文（正文 + 附录）后汇总；没看图和代码。§一至§四讲 2603.03308（v2，2026-05-17），§五讲另外四篇，**§六是合起来的结论**。**引用前请核对原文**。不加 bib，不改 `paper/`。
> 论文：Simhi, Barez, Tutek, Belinkov, Cohen, *Old Habits Die Hard: How Conversational History Geometrically Traps LLMs*，arXiv 注明 ICML 2026 接收。

## 一、它做了什么

- **问题**：某现象（幻觉、拒答、迎合）这一轮出现，会不会让下一轮更容易出现。
- **行为**：每轮打一个“有 / 无”标签，数频率得到 2×2 转移矩阵，用迹衡量惯性，迹 $=1+\lambda_2$，大于 1 就是有惯性。话题相近时平均 1.31，拒答最强（约 1.57–1.59）。
- **内部**：取每条回答第一个 token 的隐状态（85% 深度），算“有”“无”两类均值的夹角。夹角与迹的 Spearman 相关 0.78。
- **设置**：每轮换一个**不同的**问题；3 个开源模型，另有 GPT-5 与 Claude Opus 4.5 只做行为部分。
- **自认的局限**：只有相关，不是因果；没有做干预。

## 二、异同

| | 2603.03308 | 我们 |
|---|---|---|
| 时间步 | 一轮对话 | 一轮对话（**相同**） |
| 惯性的数学量 | 转移矩阵的第二特征值 | 算子特征值 $p+(1-p)a^n$（**同一思路**） |
| 状态 | 二值标签 | 连续读数 + 是否照抄 |
| 外部输入 | 不进模型；只比较话题相近与打乱 | 要求 $c$ 进模型，且随机抽取 |
| 惯性指什么 | 同类现象再次出现，内容不同 | 一字不差交回上一条回复 |
| 激活证据的单位 | 数据集层面：3 模型 × 6 数据集 = 18 个点 | 单条回复：没见过的题上预测这一次会不会照抄，胜过外部特征和打乱激活 |
| 取激活的位置 | 回答的第一个 token | 回复开始之前 |
| 干预 | 无 | 有，但事先定的检验没过：8B 有效果，4B 没测出 |
| 预测、控制 | 无 | 有 |
| 模型覆盖 | **更广**：3 个家族 + 2 个闭源 | 同一家族的两个模型 |

## 三、对主张的影响

**不能再当作新意**
1. 多轮对话有惯性，可以用转移算子的特征值衡量。
2. 行为惯性在隐状态里有对应。

**仍可以写**
1. 同一要求重复时，模型逐字照抄；换一个数字就大幅下降。它没有研究这件事。
2. 把要求作为输入，同时预测连续读数，并用来选要求。
3. 激活在单条回复层面、开口之前就能预测照抄，而且接回算子后预测更准。

“首次”一律不写：我们没有系统检索。合并另外四篇后的最终说法见 §六。

## 四、它对我们的提醒

- **静态区分不等于惯性。** 它打乱话题后，夹角几乎不变，惯性却基本消失（平均迹 1.06）。同理，我们能读出照抄倾向，不等于找到了造成照抄的机制。这与 A3 的谨慎写法一致。
- **题目本身会冒充惯性。** 它固定问题后再比较（只在 LLaMA 上），由表 4 算得迹约 1.03–1.20，多数低于主表（主表是三模型平均，不能严格相比）。我们的要求是随机抽的，所以“重复要求 → 照抄”不受此影响；但“上一轮照抄 → 这一轮又照抄”仍可能混有题目差异，正文不要写成因果。
- **审稿人可能问的**：为什么只有 Qwen。它的覆盖面更广，这是我们的弱点。
- **引用时**：它的表 4 有几格与表 1 的行像是对调了（NQ、TriviaQA、S-neg），不要引单格数字。

## 五、另外四篇

| 论文 | 它已经说了什么 | 它没有做什么 |
|---|---|---|
| **2507.14295** *A Simple "Try Again"…*（v2，2025-08） | 反复说“再试一次”时模型会重复答案：连错五轮的题里，70% 五轮答案完全相同（单轮 RL 训练后的模型）。没做 RL 的模型也重复，RL 使之加重。用训练来缓解 | 没说清按全文还是按最终答案判“相同”；没比较“同一反馈”与“换反馈”；理论假设各轮独立，不含历史；无预测、控制、激活分析 |
| **2510.00777** *In-Place Feedback*（v3，2026-10；注明 EMNLP 2026 杰出论文） | 把“忽略反馈、重现旧错误”列为三种失败之一；轮数越多，被指出的错误越难改掉；猜测与归纳头式的照抄有关 | 没有量照抄率；猜测没有检验；没比较重复与改变要求；无动力模型、无自动选择反馈 |
| **2601.05637** *GenCtrl*（v1，2026-01） | 把对话写成随机控制系统，定义可达与可控，并给估计保证；报告冲过头、偏差和校准差；用过 Qwen3-4B | 明说不研究怎么选输入，控制器留给以后；不拟合响应模型；没试过“要一个不等于目标的值”；没有把停滞作为发现 |
| **2510.07777** *Drift No More?*（v2，2025-11，workshop） | 以轮为时间步，对“与参考模型的 KL”拟合一维线性递推并求平衡点；在固定轮次重申目标，KL 降 6%–12%，评分升 | 提醒没有作为输入项进模型；不选时机和内容；没有误差棒；没分析重复提醒是否失效；没提照抄 |

**两点对我们有利**
- GenCtrl 的反馈模板每轮重申原目标，并附上一轮的实测值，与我们的 `fixed_target` 是同一种做法。所以这个基线代表已发表的常见做法，不是我们立的靶子。
- GenCtrl 附录的一段示例对话里，读数停在 99.6 左右，后几条只改结尾几个字，且第 5 条与第 2 条相同。作者没有讨论。这是旁证，只能说“一例”。

**与“重申目标有用”不矛盾**：*Drift No More?* 只提醒两次，量的是漂移；我们看连续四次纠正。我们也测出重述有用（+0.10 左右），之后才停滞。

**引用 *Drift No More?* 要小心**：由它的表算，六个拟合里五个记忆很弱或振荡，一个（Llama-8B 加提醒）斜率绝对值超过 1，不稳定；正文与表也有几处对不上。引它的思路，不引它的平衡值。

## 六、合起来：主张该怎么写

| 说法 | 判 |
|---|---|
| 多轮纠正时，模型会重复旧答案、忽略反馈 | **已知**，要引 2507.14295、2510.00777 |
| 以轮为时间步的线性动力模型、特征值或平衡点 | **已知**，要引 2603.03308、2510.07777 |
| 用控制论看对话；要的值与得到的值有偏差 | **已知**，要引 2601.05637 |
| **随机改变要求，测出“同一要求”使逐字照抄率由约 0.15–0.19 升到 0.66–0.80** | 五篇都没有，可作主要发现 |
| **把“照抄 / 重写”和要求输入放进同一个算子，解释停滞** | 五篇都没有 |
| **用拟合的模型主动选一个不等于目标的要求** | 五篇都没有；GenCtrl 明说留给以后 |
| 单条回复层面、开口之前从激活预测照抄 | 五篇都没有；归纳头照抄的猜测与此相关，但我们也没有证明机制 |

- 这里的“五篇都没有”不等于没人做过。正文写“we are not aware of”，投稿前再补一次系统检索。
- **已改（2026-12-29）主张稿第一条贡献的侧重**：不是“模型会重复回复”，而是“**是同一个要求引起了重复，换个数字就能打破**”。随机抽取要求是这条能成立的关键，应放在第一句。
- **已改（2026-12-29）第四条贡献**：写明沿用已有的“轮次动力学”视角，新增的是照抄分支与要求输入。
- 审稿人可能问的消融：换数字之外，**只换措辞、不换数字**能否同样打破照抄。**2026-12-29 已做**，五篇都没有：主要是换数字起作用，平均来看换措辞做不到；但 4B 上“不要原样返回”与我们的方法分不开。见[结果](../experiments/wording_ablation_results.md)。

## 七、建议的相关工作段落（英文草稿，供用户取用；引用键由用户填）

> **Repetition under feedback.** Models asked to try again often return the same answer, and training on single-turn rewards makes this worse (Liu et al., 2025). Choi et al. (2025) list ignored feedback among the main failures of multi-turn refinement and conjecture that copying from the history plays a part. We measure copying directly and vary the request at random, which shows how much of it comes from repeating the request.
>
> **Conversations as dynamical systems.** Simhi et al. (2026) model a conversation as a two-state Markov chain over the presence of a behaviour such as refusal, and relate its persistence to the geometry of hidden states. Dongre et al. (2025) fit a scalar recursion to drift from a reference model and study its equilibrium under goal reminders. We share the turn-level view. In our model the request is an input, and the state is a measured quantity together with whether the reply was copied.
>
> **Control of conversations.** Cheng et al. (2026) define reachability and controllability for dialogue and estimate which attribute values a model can reach when the target is restated each turn; they leave controller design to future work. We address that next step for countable attributes: a fitted model chooses what to ask for, and the best request is often not the target.

## 八、前人把失败归因到哪里（2026-12-29，用户认可，作故事第一、二句的依据）

七篇由子代理读 arXiv 网页全文后汇总，**引用前核对原句**。Self-Refine 附录末尾几张提示词图，以及另两篇的部分附录没有逐字读到。

| 归因 | 论文 | 原文要点 | 对策 |
|---|---|---|---|
| 反馈不准 | 2303.17651 *Self-Refine* §4 | 失败例中 33% 是反馈找错位置，61% 是反馈给错改法，只有 6% 是改的一步没做好 | 更具体的反馈 |
| 反馈不准 | 2406.01297 综述 §7 | “LLMs can refine their responses given reliable feedback” | 可靠的外部反馈、微调 |
| 不会判断对错 | 2310.01798 §3.3 | “LLMs cannot properly judge the correctness of their reasoning” | 外部反馈；首轮提示写全 |
| 训练 | 2507.14295 §2.3、附录 B | 单轮强化学习使输出分布变尖，因而重复 | 多轮强化学习加重复惩罚 |
| 历史 | 2510.00777 §1、§5.3 | 错误的上下文逐轮累积（作者称为假设） | 直接改上下文 |
| 历史 | 2505.06120 §6.2 | 过度依赖自己之前的错误回答 | 汇总后重开对话 |
| 不归因 | 2601.05637 §3.2、§6 | 明说不研究怎么选输入 | 留给以后 |

- **共同的空缺**：七篇都没有把“这一轮要什么”当作与目标分开的选择，也没有比较“重复同一要求”和“换一个要求”。这是读过的范围内的说法，正文写 “we are not aware of”。
- **不要写过头**：2510.00777 与 Self-Refine 的反馈内容会随上一条回复变化，所以不能说“前人的反馈都一字不变”；不变的是目标。2507.14295 比过几种措辞，结果一致，但没有说在同一段对话里换。2505.06120 不是纠错循环，要求是分批透露的。
- **我们补上的**：读数由程序数出，反馈完全准确，仍然停滞；随机改变要求后，照抄大减。所以在可数的属性上，瓶颈不只是反馈质量。
- §七第一段前可加的英文：

> **Why correction fails.** Studies of self-correction locate the bottleneck in the feedback: most failures trace back to it (Madaan et al., 2023), models judge their own reasoning poorly (Huang et al., 2024), and they refine well when it is reliable (Kamoi et al., 2024). Others point to single-turn training (Liu et al., 2025) or to errors that build up in the history (Choi et al., 2025; Laban et al., 2025). In these studies the goal also serves as the request. We separate the two. With exact feedback on countable attributes, correction still stalls while the request stays the same, and copying drops sharply once the request changes.
