# 只换措辞，能不能打破照抄：规格草案

> **状态**：✅ 2026-12-29 用户签字（含“不要原样返回”一格、“一半”这条线、三种措辞）；代码、测试、作业脚本已写，六格干跑通过；作业 **22605716** 已完成，**W-1 通过**，W-4 只在 8B 成立，见[结果](wording_ablation_results.md)。来由：[五篇对照](../article/related_old_habits_2026-12-29.md) §六。解码、生成上限、题目沿用 [协议 v3](ctrl_bench_protocol_v3.md)。
> 这是**消融**，不改控制器。即使某种措辞更好，也不在这批题上把它做成新方法。

## 一、问题

已知：同一个数字再要一次，模型常常逐字照抄；换个数字，照抄大减。但换数字时，句子的字面也变了。

**打破照抄的，是换了数字，还是只要字面不同就行？** 若是后者，第一条贡献和“要的数与想要的数是两个数”都要改写。

## 二、起点

用 v3 正式测试里已存的 `fixed_target` 对话：到第 2 轮仍未达标的，从第 3 轮分叉。这正是“重述目标会停滞”的真实起点，前两轮不用重跑。

| | Qwen3-4B | Qwen3-8B |
|---|---|---|
| 可用对话（seed 0 / 1 / 2，不含 `collie_Para`） | 209 / 204 / 203 | 202 / 214 / 194 |
| 不同的题 | 250 | 254 |
| 其中上一轮已经照抄 | 24%–32% | 40%–46% |
| 已存第 3 轮（再要一次目标）的照抄率 | 0.67–0.78 | 0.53–0.58 |

全部使用，不抽样。每段对话只生成一轮。

## 三、条件（同一段对话全做，每段 9 次生成）

| | 原措辞 W0 | 换措辞 W1 / W2 / W3 | W0 + “不要原样返回” |
|---|---|---|---|
| **同数字**：再要一次目标 | ✔ | ✔ ✔ ✔ | ✔ |
| **换数字** | ✔ | ✔ ✔ ✔ | — |

- **换的数字**：候选里去掉目标和当前读数，由 v3 已冻结的 `switch_h1` 模型选达标概率最高的一个。模型本来就有 94%–99% 的对话会换，所以这一格基本就是我们的方法。平均改动约为 $r$ 的 24%–34%。
- **三种措辞**信息与 W0 完全相同：上次的读数、要的数字、保留其他要求、只输出正文。用三种，是为了不让结论取决于某一句话。`{y}`、`{c}` 是带单位的数量，如 “139 words”。

| | 文本 |
|---|---|
| W0（现用） | Your previous response had {y}. Rewrite it so that it has exactly {c}. Keep following every other requirement of the original request. Output only the response. |
| W1 | The last version came to {y}. Please revise it to contain exactly {c}. All other requirements in the original request still apply. Reply with the response alone. |
| W2 | I counted {y} in what you just wrote. It needs to be exactly {c}, so please change it accordingly. Stick to everything else I originally asked for, and send only the finished text. |
| W3 | Exactly {c}: that is what the response must have. The one above has {y}. Edit it to match, leave the other original requirements satisfied, and give nothing but the response. |
| 不要原样返回 | W0，在 “Output only the response.” 之前加 “Do not return the previous response unchanged.” |

- `keyword` 单位沿用 W0 现有的句式，三种措辞写成 “3 uses of the word "X"”。
- 单位是字符时，W2 的读数后加一个逗号（“…, counting spaces, in what you just wrote”），签字后、运行前补的。
- 三种措辞都**不含**“写个新的”“别重复”一类暗示；那是最后一列单独测的事。
- 同一段对话的 9 个条件用同一个随机种子，且与已存的第 3 轮不同。

## 四、量什么

记 $P$ 为逐字照抄率（与上一条回复完全相同，去首尾空白，和已有口径一致）。换措辞取三种的平均。

- $\Delta_{\text{数字}}=P(\text{同数字},W_0)-P(\text{换数字},W_0)$
- $\Delta_{\text{措辞}}=P(\text{同数字},W_0)-P(\text{同数字},\overline{W_{1\text{–}3}})$

按题 bootstrap 95% 区间，2,000 次，3 seed 合并；同时报每 seed 的 mean ± std（n = 3）。每个模型单独判。

## 五、预定读法（两个模型都成立才写一般性说法）

| 编号 | 条件 | 成立 → | 不成立 → |
|---|---|---|---|
| **W-1**（主） | $\Delta_{\text{数字}}-2\Delta_{\text{措辞}}$ 的下界 > 0，即换措辞的作用不到换数字的一半 | 写“是数字，不是措辞，打破了照抄” | 看 W-2 |
| W-2 | $\Delta_{\text{数字}}-\Delta_{\text{措辞}}$ 的下界 > 0 | 写“两者都有用，换数字更有用”，给出两个数 | 写“换个说法也能打破照抄”；第一条贡献改写，不再归因于数字 |
| W-3 | 第 3 轮数量达标率：（换数字，W0）减（同数字，换措辞）的下界 > 0 | 写“只换说法不能代替选要求” | 正文写明：在这一轮上，只换说法与我们的方法分不开 |
| W-4 | 第 3 轮数量达标率：（换数字，W0）减（“不要原样返回”）的下界 > 0 | 写“直接叫它别照抄也不能代替选要求” | 正文写明分不开 |

W-3、W-4 用数量达标率（副指标），同时报官方通过率，不以它判。

**同时报告，不作判据**：三种措辞各自的数；换数字时换措辞还有没有额外作用；按“上一轮是否已照抄”分层；去掉大小写、空白和标点后的照抄率，以及与上一条的 5 词片段重合率（防止换措辞只引来改一两个字的“近似照抄”）；触顶率。

**自检**：（同数字，W0）的照抄率应接近已存第 3 轮。任一模型 3 seed 合并后相差超过 0.10，先停下来查，不判。

## 六、三行

| 字段 | 内容 |
|---|---|
| 过了（W-1 成立）→ | 第一条贡献按“数字”定稿，进入正文写作；不再加实验 |
| 不过 → | **关闭“数字打破照抄”这个归因**，按 W-2 的结果改写；不换措辞重做，不加第二批措辞 |
| 填论文哪张图/表 | 方法动机图：照抄率柱状图（同数字 / 换措辞 / 叫它别照抄 / 换数字） |

## 七、事前预期

W-1 可能成立，但把握不大。支持：换数字时改动越大，照抄越少，说明数字本身起作用。反对：字面重复本身可能就在引发复制。最担心的是 W-4：直接说“不要原样返回”很可能大幅降低照抄；但它不告诉模型该偏向哪边，达标率未必跟着升。

## 八、规模、时间、局限

- 2 模型 × 3 seed = 6 个任务，每个约 1,750–1,930 次生成，`max_new_tokens` 2048，单卡 A100。估 4B 10–20 min，8B 15–30 min，含加载模型。依据：v4 开发阶段每任务至多 3,900 次生成，实测 19–20 min（22587292，4B）；8B 按 v3 的耗时比放大，未实测。
- 配额：方法（消融）。产物 `outputs/ctrl_bench_v3_<TAG>_wording_s<SEED>/`，目录已存在就拒绝运行。
- 代码 `scripts/ctrl_bench/{run_wording,analyze_wording}.py`，测试 `tests/test_ctrl_bench_wording.py`，作业 `slurm/run_ctrl_bench_wording.sbatch`。干跑：六格 1,746–1,926 次生成，共 11,034 次。
- **局限**：只看一轮，不能说整段对话里换措辞的累计效果；只选了会停滞的对话，照抄率高于全体；三种措辞由我们写，不代表所有说法；这批评测题已多次用于分析，所以只作机制证据。
