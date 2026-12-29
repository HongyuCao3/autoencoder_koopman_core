# 与 arXiv 2603.03308 的异同（2026-12-29）

> **状态**：▶ 待用户审阅。由子代理读完 v2（2026-05-17）的网页全文（正文 + 附录）后汇总；没看图、v1 和代码。**引用前请核对原文**。不加 bib，不改 `paper/`。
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

“首次”一律不写：我们没有系统检索。可写“据我们所知未见报道”，前提是先读完 §五的论文。

## 四、它对我们的提醒

- **静态区分不等于惯性。** 它打乱话题后，夹角几乎不变，惯性却基本消失（平均迹 1.06）。同理，我们能读出照抄倾向，不等于找到了造成照抄的机制。这与 A3 的谨慎写法一致。
- **题目本身会冒充惯性。** 它固定问题后再比较（只在 LLaMA 上），由表 4 算得迹约 1.03–1.20，多数低于主表（主表是三模型平均，不能严格相比）。我们的要求是随机抽的，所以“重复要求 → 照抄”不受此影响；但“上一轮照抄 → 这一轮又照抄”仍可能混有题目差异，正文不要写成因果。
- **审稿人可能问的**：为什么只有 Qwen。它的覆盖面更广，这是我们的弱点。
- **引用时**：它的表 4 有几格与表 1 的行像是对调了（NQ、TriviaQA、S-neg），不要引单格数字。

## 五、还应读的（只看了检索摘要，按重要性排）

| 论文 | 为什么 |
|---|---|
| arXiv 2510.00777 *In-Place Feedback* | 摘要称模型会忽略反馈、重现先前错误；**最可能影响“照抄”的新意** |
| arXiv 2507.14295 *A Simple "Try Again"…* | 摘要提到多轮修改时出现重复回答 |
| arXiv 2601.05637 *GenCtrl* | 用控制论定义对话的可达与可控；**最可能影响“控制”的新意** |
| arXiv 2510.07777 *Drift No More?* | 把多轮漂移建成动力过程，重申目标可降低漂移；与我们“重述会停滞”要对得上 |

## 六、建议的相关工作段落（英文草稿，供用户取用）

> Simhi et al. (2026) model a conversation as a two-state Markov chain over the presence of a behaviour such as refusal, and find that its persistence correlates with the separation of the two states in hidden space. We share the turn-level view and the use of an eigenvalue to measure persistence. Our setting differs in three ways: the user's request enters the model as an input, the state is a measured quantity together with whether the reply was copied, and the model is used to choose the next request. The persistence we study is also more literal: the model returns the same text.
