# 引言草稿（2026-12-29）

> **状态**：▶ 待用户审阅。英文为正文候选，中文逐段对照。依据[主张稿](tmlr_claims_draft_2026-12-28_zh.md)；不改 `paper/`。
> `[引: …]` 是引用占位，由用户填键；引用前核对原句，出处见[相关工作笔记](related_old_habits_2026-12-29.md) §八。KOMPAS 指 v3 新方法，命名待用户最后确认。

## 第 1 段：问题

A reply from a language model often misses a stated requirement: a summary runs over its word limit, or a story has too few sentences.
The usual response is to say so in the next turn and ask again.
For attributes that a program can count, this correction can be exact: it can state how many words the reply has and how many are wanted.
We study this loop with black-box access.
A controller reads each reply, chooses the next request, and never sees weights or logits.

> 语言模型的回复常常不满足写明的要求：摘要超了字数，故事少了几句。通常的做法是下一轮指出来，再要一次。对程序能数的属性，这种纠正可以完全准确：回复有多少词、想要多少词，都能说清楚。我们在黑盒条件下研究这个循环：控制器读每条回复，选择下一个要求，看不到权重或 logits。

## 第 2 段：前人把失败归因到哪里，漏了什么

Why does correction over several turns fail?
Studies of self-correction point to the feedback: most failures trace back to it [引: 2303.17651], and models refine well when it is reliable [引: 2406.01297].
Others point to training on single-turn rewards, which makes models repeat their answers [引: 2507.14295], or to errors that build up in the history [引: 2510.00777, 2505.06120].
Each diagnosis suggests a remedy: better feedback, different training, or an edited context.
Control-theoretic work asks which attribute values a conversation can reach, and leaves the choice of inputs to future work [引: `cheng2026genctrl`].
Across these studies the goal also serves as the request.
We are not aware of work that treats what to ask for at each turn as a choice separate from the goal.

> 多轮纠正为什么会失败？研究自我纠错的工作归因于反馈：多数失败出在反馈上；反馈可靠时，模型能改好。也有人归因于单轮奖励的训练，它使模型重复答案；或归因于历史里越积越多的错误。每种诊断对应一种对策：更好的反馈、不同的训练、改过的上下文。控制论方向的工作研究对话能达到哪些属性值，把怎么选输入留给以后。在这些研究里，目标同时充当了要求。据我们所知，还没有工作把“每一轮要什么”当作与目标分开的选择。

## 第 3 段：我们的发现

We find that exact feedback is not enough.
In our tests every correction states the true count and the exact target.
After four corrections, 63% (Qwen3-4B) and 50% (Qwen3-8B) of the prompts missed at first are still out of range.
By the fourth correction, 94% and 85% of the replies are word-for-word copies of the reply before.
Two explanations fit this stall: the model can do no better, or the request no longer moves it.
While the request stays fixed, the two look the same.
We therefore draw requests at random.
Asked for the same number twice in a row, the models return their previous reply 80% and 66% of the time; asked for a different number, 19% and 15%.
The number matters more than the wording: in stalled conversations, rewording the request around the same number still leaves copy rates of 70% and 62% on average.

> 我们发现，反馈准确还不够。实验里每次纠正都给出真实读数和确切目标。纠正四次后，首轮没达标的题仍有 63%（Qwen3-4B）和 50%（Qwen3-8B）不达标。到第四次纠正时，94% 和 85% 的回复一字不差地照抄上一条。这种停滞有两种解释：模型只能做到这样，或者这个要求已经推不动它。要求不变时，两者看起来一样。所以我们随机抽取要求。连续两次要同一个数字，模型有 80% 和 66% 的时候交回上一条回复；换一个数字，只有 19% 和 15%。数字比措辞更要紧：在已经停滞的对话里，数字不变只换说法，照抄率平均仍有 70% 和 62%。

## 第 4 段：核心洞见

**The key insight is that a request is an input, not only a statement of the goal.**
A request does two jobs: it tells the model what is wanted, and it drives the next reply.
Restating the goal every turn holds that drive fixed.
The goal is given, but the number we ask for is ours to choose, and the best choice is not always the goal.
Choosing it requires a prediction of what each request will bring.
Alternating between nearby numbers without such a prediction captures only part of the gain.

> **核心洞见：要求是一个输入，不只是对目标的说明。** 要求有两个作用：告诉模型想要什么，也推动下一条回复。每轮重述目标，就把这个推动固定住了。目标是给定的，要哪个数却由我们选，最好的选择不一定是目标。要选，就得预测每个要求会引来什么。不做预测、只在相近的数字之间来回换，只能得到一部分收益。

## 第 5 段：方法

We present **KOMPAS**, which treats each request and reply as one step of a controlled system.
At each step the model either copies its last reply, which leaves the count unchanged, or rewrites it, which moves the count by an amount that an affine model predicts from recent counts and the request.
The chance of a copy depends on the request, above all on whether it repeats the last one.
One stochastic Koopman operator holds both cases, and we fit it from replies to randomly chosen requests.
The operator also accounts for the stall: with the request held fixed and a constant chance of copying, copies slow the approach to the resting point without moving it.
At each turn KOMPAS sends the request with the highest predicted chance of bringing a reply into range.

> 我们提出 **KOMPAS**，把每次“提要求、收回复”看作受控系统走了一步。每一步，模型要么照抄上一条回复，读数不变；要么重写，读数移动多少由一个仿射模型根据最近的读数和要求预测。照抄的概率取决于要求，首先看它是否重复了上一个。一个随机 Koopman 算子同时表示两种情况，用随机要求换来的回复拟合。算子也解释了停滞：要求固定、照抄概率为常数时，照抄让读数更慢地接近终点，但不移动终点。每一轮，KOMPAS 提那个预测达标概率最高的要求。

## 第 6 段：结果与贡献

On 651 prompts from three public benchmarks, KOMPAS raises the pass rate over the first reply by 13 points on both models.
Under the same stopping rule and the same limit of five replies, it beats restating the goal by 2.9 and 2.7 points, and alternation without a model by 1.5 and 2.0 points.

Our contributions are as follows.

1. **A diagnosis of the stall.** Correction stalls even with exact feedback. Randomly drawn requests show that repeating the number brings back the same reply, and that asking for another number breaks most of this copying.
2. **A model of the reply with two branches, copy or rewrite.** It takes the request as an input and holds both branches in one stochastic Koopman operator. With the copy branch removed, it reduces to a delay regression with an external input.
3. **A black-box controller built on that model.** It chooses what to ask for at each turn, and it beats both restating the goal and alternating without a model, on both language models.
4. **An account of why correction stalls, checked in behaviour and inside the model.** The operator foresees the stall better than a linear model does. The hidden state just before a reply predicts copying better than the controller's features do, and putting that reading into the operator improves its predictions.

> 在三个公开基准的 651 道题上，KOMPAS 的通过率在两个模型上都比首轮回复高 13 个百分点。在同样的停止规则和最多五条回复下，它比重述目标高 2.9 和 2.7 个百分点，比不用模型的来回换高 1.5 和 2.0 个百分点。
>
> 贡献：（1）**对停滞的诊断**：反馈准确也会停滞；随机抽取的要求表明，重复同一个数字会引来同一条回复，换个数字能打破大部分照抄。（2）**有照抄、重写两条分支的回复模型**：以要求为输入，两条分支放进同一个随机 Koopman 算子；去掉照抄分支，就退回带外部输入的延迟回归。（3）**建在模型上的黑盒控制器**：每轮选择要什么，在两个语言模型上都胜过重述目标和不用模型的来回换。（4）**解释为什么停滞，并在行为上和模型内部做了检验**：算子比线性模型更能预见停滞；回复开始前的隐状态比控制器的特征更能预测照抄，把这个读数接回算子，预测更准。

## 数字出处

| 引言里的数 | 完整值（4B / 8B，n = 3 seed） | 来源 |
|---|---|---|
| 63% / 50% 仍不达标 | 0.630 ± 0.032 / 0.496 ± 0.026 | `results/koopman_theory/open_loop_*.json`，`fixed_target/observed`，1 − cumulative |
| 第四次纠正照抄 94% / 85% | 0.940 ± 0.023 / 0.846 ± 0.030；分母是**仍在纠正的对话** | 同上，`copied` 末项 |
| 80% / 66%，19% / 15% | 0.795 ± 0.023 / 0.655 ± 0.011；0.193 ± 0.009 / 0.146 ± 0.009 | 主张稿 §四第 1 条 |
| 换措辞后 70% / 62% | 0.702 ± 0.018 / 0.618 ± 0.015 | [措辞消融](../experiments/wording_ablation_results.md) §一 |
| 13；2.9 / 2.7；1.5 / 2.0 | 主张稿 §四第 3 条、英文稿 §8 | [v3 结果](../experiments/ctrl_bench_v3_results.md) |

## 起草时的取舍

- 引言不写局限清单。范围写在句子里：程序能数的属性、两个 Qwen3 模型。TMPC 更强、新题没有优势，写在主表旁。
- 不写“首次”、不写“措辞无关”、不写“看得更远”。
- 内部干预（A3）不出现。
