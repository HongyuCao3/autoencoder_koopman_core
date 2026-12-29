# TMLR claims draft (2026-12-28)

> **Status**: ▶ draft for the user's review; theory, activation and wording evidence added 2026-12-29; does not touch `paper/`. Chinese version for reading: [`tmlr_claims_draft_2026-12-28_zh.md`](tmlr_claims_draft_2026-12-28_zh.md). Claim-by-claim rulings it follows: [`tmlr_claims_revision_2026-12-26.md`](tmlr_claims_revision_2026-12-26.md) §四.
> Here **KOMPAS** means the v3 method (`switch_enum`). The ICLR controller (`kompas` in the tables) becomes its ablation "without the copy branch". The user approved this naming on 2026-12-29.

## 1. The story in four sentences

1. Work on multi-turn correction mostly blames failure on inaccurate feedback, on training, or on accumulated history. Yet correction stalls even when the feedback is exact.
2. What this leaves out is that a request does two jobs: it states the goal, and it drives the next reply. Restating the goal every turn holds that drive fixed, and the model often hands back the reply it already gave. Ask for another number, and it moves again.
3. What to ask for should therefore be chosen separately from what we want. That takes a prediction of what each request will bring: a copy, or a rewrite of predictable size. One small Koopman model holds both.
4. A controller that asks for whatever is most likely to land in range beats restating the target, and beats alternating requests without a model, with no access to weights or logits.

**Key insight.** *A request is an input, not only a statement of the goal.* While the input is held fixed, a model that cannot comply and an input that no longer moves it look the same. Varying the input tells them apart. The goal stays fixed; the number we ask for is ours to choose.

**How far this goes.** Most of the earlier findings come from reasoning tasks, and we test attributes a program can count. So we write "exact feedback is not enough here", not "earlier work is wrong". Changing the number breaks the copying but does not ensure success: one turn after a stall, 0.179 ± 0.010 (4B) and 0.334 ± 0.022 (8B) of the replies land in range, even though our model chose the number. That the choice matters is shown by another comparison: KOMPAS beats alternating without a model (§4.3). Sources: [`related_old_habits_2026-12-29.md`](related_old_habits_2026-12-29.md) §八.

## 2. Title

- Title: **Ask for the Number That Works, Not the Number You Want: Koopman Control of Multi-Turn LLM Replies** (chosen by the user, 2026-12-29)
- Alternative, closest to the submitted title: KOMPAS: Koopman Dynamics Modeling and Black-Box Control of Multi-Turn LLM Reply Attributes

## 3. Abstract

Work on multi-turn correction mostly blames failure on inaccurate feedback, on training, or on accumulated history.
We find that correction stalls even when the feedback is exact.
A request does two jobs: it states the goal, and it drives the next reply.
Restating the goal every turn holds that drive fixed.
When two Qwen3 models are asked for the same number twice in a row, they return their previous reply word for word 80% and 66% of the time.
Asking for a different number lowers this to 19% and 15%.
What to ask for is therefore a control problem, separate from the goal, and the best request is not always the target.
We present **KOMPAS**, which treats each request and reply as one step of a controlled system.
At each step the model either copies its last reply or rewrites it, and a rewrite moves the measured attribute by an amount that a linear model predicts.
One stochastic Koopman operator holds both cases, and we fit it from replies to randomly chosen requests, without weights or logits.
KOMPAS then sends the request most likely to bring the reply into the allowed range.
On 651 prompts from three public benchmarks, it raises the pass rate by 13 points over the first reply.
It beats restating the target by 2.9 and 2.7 points, under the same stopping rule and the same limit of five replies.
It also beats alternating between nearby requests without a model, by 1.5 and 2.0 points.
Inside the model, the hidden state just before a reply predicts copying better than the features the controller uses.

## 4. Contributions

1. **Asking for the same number again makes the model repeat its reply; asking for another number largely breaks the repetition.** Correction stalls even when the feedback is exact (§5). Requests in this test were drawn at random. An unchanged number brings back an identical reply with probability 0.795 ± 0.023 (Qwen3-4B) and 0.655 ± 0.011 (Qwen3-8B); a changed one, 0.193 ± 0.009 and 0.146 ± 0.009 (n = 3 seeds). The number matters more than the wording. In conversations that had stalled, the same number in three new wordings was still copied 0.702 ± 0.018 and 0.618 ± 0.015 of the time, against 0.735 ± 0.044 and 0.541 ± 0.010 in the original wording. Another number in the original wording gave 0.257 ± 0.030 and 0.173 ± 0.034. Later correction turns are often spent on copies.
2. **A model of the reply with two branches: copy or rewrite.** Copying is the identity on the reading. Rewriting is an affine Koopman model with the request as input. A logistic model gives the chance of each. With the copy branch removed, it reduces to a delay regression with an external input.
3. **A black-box controller built on that model.** It picks the request with the highest predicted chance of landing in range. It beats restating the target on both models, +0.029 [+0.016, +0.042] and +0.027 [+0.013, +0.043], and beats model-free alternation, +0.015 [+0.003, +0.028] and +0.020 [+0.007, +0.036].
4. **An account of the stall, checked in behaviour and inside the model.** Earlier work already models conversations turn by turn with linear or Markov dynamics. We add a copy branch and make the request an input. The operator says that copying leaves the resting point where it is and slows the approach to it (§5a). It foresees the stall better than a linear model does. The copying tendency can also be read from the hidden state before the reply starts, and putting that reading into the operator improves its predictions.

## 5. What the experiments teach

Each paragraph is a candidate lead sentence for the experiments section.

- **Exact feedback is not enough.** Every correction gives the true count and the exact target. After four such corrections, 0.630 ± 0.032 (4B) and 0.496 ± 0.026 (8B) of the prompts missed at first are still out of range (n = 3 seeds).
- **Correcting at all gives most of the gain; choosing the request well gives the rest.** The pass rate goes 0.488 → 0.592 → 0.621 on Qwen3-4B and 0.511 → 0.616 → 0.643 on Qwen3-8B (first reply → restating → KOMPAS). Choosing the request accounts for about one fifth of the total.
- **A model can deliver less than it is asked for, by a predictable amount.** On our sentence-length task, asking for the target leaves replies 12.1 ± 1.8 words short on average; the corrected number brings this to 0.8 ± 1.5. The tracking error falls from 12.5 ± 1.6 to 9.1 ± 1.4 words (n = 3).
- **The copy branch does what it was built for, but does not raise the pass rate by itself.** Verbatim copies in later turns fall from 0.579 ± 0.026 to 0.293 ± 0.018 (4B) and from 0.497 ± 0.019 to 0.282 ± 0.028 (8B) against the version without it. The count lands in range more often, +0.020 [+0.010, +0.030] and +0.039 [+0.027, +0.051] (secondary metric). The pass rate does not separate: +0.003 [−0.005, +0.012] and +0.007 [−0.004, +0.017].
- **We measured no gain from planning further ahead.** Looking one reply ahead does as well within error: +0.000 [−0.008, +0.008] and +0.004 [−0.005, +0.014].
- **Past readings tell us more about the prompt than about momentum.** Adding history improves prediction on 4 of 7 attributes. Once each prompt has its own constant, the improvement stays clear of zero on 2 of 7. This fits the previous point, though we did not test the link.
- **The model's hidden state carries part of the copying tendency before the first word.** Adding it to the controller's features lowers the log loss for copying by 0.075 [0.061, 0.091] (4B) and 0.059 [0.047, 0.071] (8B). AUC rises from 0.869 to 0.916 and from 0.878 to 0.922.
- **Putting that reading into the operator makes it more accurate.** With the rewrite branch unchanged, the log loss for landing in range falls from 0.228 ± 0.011 to 0.212 ± 0.013 (4B) and from 0.244 ± 0.036 to 0.230 ± 0.030 (8B), n = 3 seeds. The controller itself stays black-box.

## 5a. The theory behind the stall

Let $p$ be the chance of a copy, and let a rewrite follow $y' = ay + Bc + b + \varepsilon$. These are statements about the fitted model, not about the LLM. Proofs are in [`tmlr_theory_appendix_2026-12-29.md`](tmlr_theory_appendix_2026-12-29.md), checked numerically.

- **Copying slows the approach and moves no resting point.** With the request fixed, $p$ constant and $|a|<1$, the eigenvalues on polynomials are $p + (1-p)a^n$, and the stationary mean does not depend on $p$. Every mode slows down when $a\ge0$; a negative mode can speed up. The mean and the slowdown of the largest positive root carry over to the two-reading model we fit.
- **A linear model with the same mean misses the stall.** Its eigenvalues are $(p+(1-p)a)^n$, which are smaller for $n \ge 2$ when $0 \le a < 1$ and $0<p<1$. It can match the average next reading but never the full distribution, because a copy leaves a spike at the old reading.
- **A good request must avoid a copy and land well.** From a reply that is out of range, the chance of success is $(1-p)q$, where $q$ is the chance that a rewrite lands in range. Choosing by estimates loses, in one step, at most $2\max_c(|\hat p-p|+|\hat q-q|)$.
- **Inside the fitted model, planning has almost nothing to gain.** Dynamic programming gives the best possible policy only +0.008 ± 0.003 (4B) and +0.004 ± 0.001 (8B) in-range rate over looking one step ahead (n = 3 seeds). This matches the measured tie in §5. We do not have a simple reason for it: our general bound, based on how similar the states are, allows 0.10 to 0.12. The model is also optimistic about control: it expects one-step control to beat restating by 0.12, and we measured 0.03.

**Check, from the first reading only (post hoc).** By turn 5, restating the target brings 0.370 ± 0.032 (4B) and 0.504 ± 0.026 (8B) of the missed prompts into range. The operator predicts 0.310 ± 0.008 and 0.417 ± 0.023; a linear model predicts 0.535 ± 0.011 and 0.601 ± 0.020. The operator is too pessimistic, and on 8B its error is nearly as large as the linear model's. The clearer difference is the stall itself: new successes at turn 5 are 0.004 / 0.040, against 0.017 / 0.042 from the operator and 0.112 / 0.136 from the linear model.

## 6. Limits, and where each one goes

Rule (user, 2026-12-29): the main text follows the argument. A limit appears there only when a claim reaches it.

**6a. Main text, one sentence beside the claim it qualifies.** Without it, a reader would take the claim too far.

- **More sampling wins on pass rate.** TMPC, with 24 generations and the official checker choosing among them, is ahead by 0.058 and 0.062. With five generations it does not separate from KOMPAS, which uses 2.26 and 2.18 replies on average. → *Beside the main table.*
- **On fresh prompts the advantage did not show.** On 223 new COLLIE exact-count prompts, the in-range rate against restating is −0.009 [−0.042, +0.021] and −0.024 [−0.063, +0.015]. The pass rate there is at most 0.007 for every arm, since those prompts also fix word positions that the controller does not read. → *Beside the main table.*
- **The main test is not fully independent.** We found the copying habit while analysing an earlier version on the same 651 prompts. The method was then developed on other prompts and frozen before the final run. → *Experimental setup.*
- **Simple prompts can come close on the smaller model.** One turn after a stall, changing the number brings more replies into range than rewording does on average, +0.082 [+0.051, +0.115] (4B) and +0.179 [+0.137, +0.223] (8B). Adding "Do not return the previous response unchanged" does not separate from it on 4B, +0.032 [−0.005, +0.072], and does worse on 8B, where changing the number leads by +0.103 [+0.064, +0.146]. One of the three wordings also does not separate on 4B, +0.010 [−0.019, +0.042]; we computed this comparison after seeing the results. → *Beside the copy-rate figure, one sentence: on 4B, telling the model not to return the same reply does not separate from ours on the in-range rate. The rest goes to the appendix.*
- **The stall check is post hoc.** It was run after the main results were known. → *Two words where the check is reported.*
- **Scope.** Attributes a program can count; two models of one family for control; 1,610 replies per model and seed to fit; requests limited to within 40% of the target. → *Setup and conclusion.*

**6b. Appendix only.** No claim in the main text reaches these points. If a later draft extends a claim to one of them, the limit moves back beside it.

- **Pushing the hidden state along the copying direction changes copying on 8B; we did not detect this on 4B.** Against a random direction of the same length, the effect on the copy rate is +0.241 [+0.193, +0.287] (8B) and +0.022 [−0.001, +0.046] (4B). The 8B push was stronger and applied to every generated token. Our preset test for a separable switch failed on both models (next point). → *The whole intervention (A3) goes to the appendix, effect and failed test together (user, 2026-12-29).*
- **We do not claim a separable internal switch.** The preset test asked for two things: the copying direction beats a random one, and the rewrite response $B$ stays within ±20%. On 4B the first failed. On 8B the second was inconclusive, −0.121 [−0.204, −0.039], and broken replies rose from 0.004 to 0.020. Reporting the 8B effect despite the failed test was decided after seeing the results.
- **The two branches are an approximation.** Copying is graded: when copying is more likely, rewrites also keep more of the old text and respond about 12% (4B) and 14% (8B) less to the request. → *The method section calls the model an approximation.*
- **Wording has an effect of its own, in either direction.** One wording lowered copying on 4B to 0.563 ± 0.032; another raised it on both models, to 0.807 ± 0.041 and 0.727 ± 0.019. We wrote the wordings ourselves, tested one turn only, and used only conversations that had stalled, on prompts we had analysed before. → *We never write that wording does not matter.*
- **A good fixed schedule can be enough.** On our constraint-retention and readability tasks, the earlier controller ties the best equal-budget schedule.
- **Two later extensions did not pass their development tests** (steering two counts jointly; letting the model choose which count to request). We report that they were tried and stopped.
- Our RE-Control reimplementation had no measurable effect. We do not claim to beat RE-Control.

## 7. What changes from the ICLR version

| ICLR claim | Now |
|---|---|
| Existing remedies act a turn late or overshoot | Removed: no evidence. Replaced by the copying result |
| Key insight: score the predicted trajectory while the attribute is still moving | Removed: no gain from looking ahead. Replaced by "a request is an input, not only a statement of the goal" |
| +14.5 / +14.8 over no control; +5.3 / +5.7 over a latent controller | Removed with the old Table 2. Replaced by the numbers above |
| A model that predicts well also selects well (selection bound) | **Does not cover the new method**: the bound is for a squared cost with one request held fixed, while KOMPAS now maximises the chance of landing in range. Keep it for the ablation only. The one-step bound in §5a replaces it for KOMPAS |
| Linear ranks first on 4 of 7; learned features win on none | Narrowed: a learned feature map gave no consistent gain; it did help on the largest dataset |

## 8. Evidence

| Numbers | Source |
|---|---|
| Pass rates, §4.3, §5 first and third to fourth points, §6 first two points | [`ctrl_bench_v3_results.md`](../experiments/ctrl_bench_v3_results.md) formal test; `results/ctrl_bench_v3/confirm_qwen3_{4b,8b}.json` |
| +0.133 [+0.109, +0.159] / +0.132 [+0.107, +0.156] over the first reply | same JSON, `switch_enum - first_reply` |
| Copy probabilities (turns 3–5, `collie_Para` excluded, 560 / 550 repeated and 6,017 / 6,033 changed requests) | [`ctrl_bench_copying_diagnosis.md`](../experiments/ctrl_bench_copying_diagnosis.md); per-seed values recomputed 2026-12-28 from the same runs. Within subtask and previous-copy status the difference is 0.540 / 0.471 |
| Number against wording (§4.1, §6) | [`wording_ablation_results.md`](../experiments/wording_ablation_results.md); 616 / 610 stalled conversations; `results/ctrl_bench_wording/qwen3_{4b,8b}{,_posthoc}.json` |
| Exact feedback is not enough (§5) | one minus the `fixed_target/observed` cumulative rate at turn 5, `results/koopman_theory/open_loop_qwen3_{4b,8b}.json`; prior work in [`related_old_habits_2026-12-29.md`](related_old_habits_2026-12-29.md) §八 |
| Sentence length | [`core_closed_loop_results.md`](../experiments/core_closed_loop_results.md); 42 prompts, Qwen3-4B. On the public benchmarks a corrected but fixed request did not beat restating ([`ctrl_bench_results.md`](../experiments/ctrl_bench_results.md) §七) |
| History and per-prompt constants; equal-budget ties | [`tmlr_intercept_and_headroom_summary.md`](../experiments/tmlr_intercept_and_headroom_summary.md) §一; paper App. D |
| Learned features | [`lifting_ceiling_results.md`](../experiments/lifting_ceiling_results.md) |
| Theory and the stall check | [`koopman_theory_activation_plan.md`](../experiments/koopman_theory_activation_plan.md) §二, §三; `results/koopman_theory/open_loop_qwen3_{4b,8b}.json` |
| Activation reading, operator with that reading, graded copying, intervention (last two: appendix only) | [`koopman_activation_results.md`](../experiments/koopman_activation_results.md) §一, §二, §三, §五; `results/koopman_theory/{a1,a2,soft_copy,a3}_qwen3_{4b,8b}.json` |
| Proofs; planning gain inside the fitted model | [`tmlr_theory_appendix_2026-12-29.md`](tmlr_theory_appendix_2026-12-29.md); `results/koopman_theory/planning_gain_qwen3_{4b,8b}.json` |
