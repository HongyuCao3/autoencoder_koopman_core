# Appendix draft: theory of the copy–rewrite operator (2026-12-29)

> **Status**: ▶ draft for the user's review; proofs written and checked numerically (`tests/test_copy_spectrum_theory.py`), not yet read by a second person. Does not touch `paper/`. Main text: [`tmlr_claims_draft_2026-12-28.md`](tmlr_claims_draft_2026-12-28.md) §5a.
> All statements concern the fitted model, not the LLM. The mathematics is elementary; we do not present it as new theory.

## 1. Setting

The reading is $y$, the request is $c$. With probability $p$ the reply is a copy and the reading stays; otherwise it is rewritten:
$$y'=y \ \text{ with prob. } p,\qquad y'=ay+u+\varepsilon \ \text{ with prob. } 1-p,\qquad u=Bc+b .$$
The noise $\varepsilon$ is independent of the past, with mean zero. For an observable $g$, the Koopman operator is
$$(\mathcal P g)(y)=p\,g(y)+(1-p)\,(\mathcal Q g)(y),\qquad (\mathcal Q g)(y)=\mathbb E\,g(ay+u+\varepsilon).$$
Sections 2 and 3 hold $c$ fixed and take $p<1$ constant, $|a|<1$, and all moments of $\varepsilon$ finite. The fitted $p$ depends on the state and the request, so there they describe a stretch of repeated requests only approximately. Sections 4 and 5 need none of this.

## 2. Copying moves the spectrum toward one and keeps the resting point

**Proposition 1.** (i) On polynomials of degree at most $N$, the eigenvalues of $\mathcal P$ are $\lambda_n=p+(1-p)a^n$, $n=0,\dots,N$. (ii) $\mathcal P$ and $\mathcal Q$ have the same stationary laws; in particular the stationary mean $u/(1-a)$ does not depend on $p$. (iii) In stationarity, with positive variance, the lag-1 autocorrelation is $p+(1-p)a$. (iv) $1-\lambda_n=(1-p)(1-a^n)$. If $a\ge0$, then $\lambda_n>a^n$ for every $n\ge1$ and $p>0$: every mode decays more slowly.

*Proof.* (i) Expanding, $\mathcal Q y^n=a^n y^n+$ terms of lower degree. In the basis $1,y,\dots,y^N$ the matrix of $\mathcal Q$ is triangular with diagonal $a^n$, so that of $\mathcal P=pI+(1-p)\mathcal Q$ is triangular with diagonal $p+(1-p)a^n$. (ii) $\pi\mathcal P=p\,\pi+(1-p)\,\pi\mathcal Q$, which equals $\pi$ exactly when $\pi\mathcal Q=\pi$, since $p<1$. Taking means in $\pi\mathcal Q=\pi$ gives $\mu=a\mu+u$. (iii) $\mathbb E[y'\mid y]=(p+(1-p)a)\,y+(1-p)u$, and in stationarity the slope of this line is the autocorrelation. (iv) is algebra; for $a\ge0$, $0\le a^n<1$. ∎

**The condition $a\ge0$ matters.** Eigenvalues always move toward 1, but a negative mode can become faster on the way: $a=-0.5$, $p=0.3$ gives $\lambda_1=-0.05$. The number of turns until the next rewrite is geometric with mean $1/(1-p)$, for any $a$.

**Two readings of history.** The fitted model uses $y'=a_1y+a_2y_{-}+u+\varepsilon$ for a rewrite, where $y_-$ is the reading before $y$. The mean then follows the polynomial $f_p(\lambda)=\lambda^2-(p+(1-p)a_1)\lambda-(1-p)a_2$.

**Proposition 2.** Any stationary law with finite mean has mean $u/(1-a_1-a_2)$ for every $p<1$, provided $a_1+a_2\ne1$. If $f_0$ has both roots inside the unit circle and its largest root $\lambda_0$ is real with $0<\lambda_0<1$, then for $0<p<1$ the largest real root of $f_p$ lies in $(\lambda_0,1)$.

*Proof.* Stationarity gives $\mu=p\mu+(1-p)((a_1+a_2)\mu+u)$; cancel $1-p$. For the root, $f_p(\lambda)=(1-p)f_0(\lambda)+p\,\lambda(\lambda-1)$. So $f_p(\lambda_0)=p\,\lambda_0(\lambda_0-1)<0$. Both roots of $f_0$ lie below 1, so $f_0(1)>0$ and $f_p(1)=(1-p)f_0(1)>0$: there is a root in $(\lambda_0,1)$. For $\lambda\ge1$ both terms are nonnegative and the first is positive, so no root lies at or beyond 1. ∎

Unlike with one lag, only the mean is preserved, not the whole law.

*On the fits* (12 groups × 2 models × 3 seeds = 72): 71 are stable. The exception is `collie_Sent` by character, 4B, seed 0, with largest root 1.005. In 54 fits the largest real root is positive; in 9 the roots are complex, where Proposition 2 is silent; in the other 9 both roots are at most 0.02 in size, and the rewrite forgets at once.

## 3. A linear model with independent noise cannot reproduce this

Let $\ell=p+(1-p)a$ and take the linear model $y'=\ell y+(1-p)u+e$, with mean-zero $e$ independent of $y$. It has the same conditional mean as the copy–rewrite model.

**Proposition 3.** (i) Its eigenvalues are $\ell^n$. If $a\ge0$ and $0<p<1$, then $p+(1-p)a^n>\ell^n$ for all $n\ge2$. (ii) For $0<p<1$ no choice of the law of $e$ gives the copy–rewrite model's next-reading distribution at every $y$.

*Proof.* (i) The first part is Proposition 1 with $p=0$ and $a=\ell$. For the inequality, let $X$ be $1$ with probability $p$ and $a$ otherwise; $x\mapsto x^n$ is strictly convex on $[0,\infty)$ for $n\ge2$ and $X$ is not constant, so $\mathbb E X^n>(\mathbb E X)^n$. (ii) If it did, the law of $y'-\ell y$ under the copy–rewrite model would be the same for every $y$. A copy puts mass at least $p$ on the point $(1-\ell)y$. Since $\ell<1$, these points differ for different $y$, and one law would carry mass at least $p$ on infinitely many points. ∎

**What this does not say.** It does not prove that a linear model always overrates restating the target. Starting far from the target, a linear model can be the more pessimistic one on the first turn. That it overrates restating in our data is a measurement ([plan](../experiments/koopman_theory_activation_plan.md) §三), not a theorem.

## 4. Choosing a request: avoid a copy and land well

**Proposition 4.** Let the current reading be outside the target range. For request $c$, let $p_c$ be the chance of a copy and $q_c$ the chance that a rewrite lands in range. The chance of success is $h_c=(1-p_c)q_c$. If $\hat c$ maximises $\hat h_c=(1-\hat p_c)\hat q_c$ over a finite set, then
$$\max_c h_c-h_{\hat c}\ \le\ 2\max_c\big(|\hat p_c-p_c|+|\hat q_c-q_c|\big).$$

*Proof.* A copy keeps the reading out of range, so only a rewrite can succeed. Since $1-p_c$ and $\hat q_c$ lie in $[0,1]$, $|h_c-\hat h_c|=|(1-p_c)(q_c-\hat q_c)+\hat q_c(\hat p_c-p_c)|\le|q_c-\hat q_c|+|p_c-\hat p_c|=:\delta_c$. With $c^\star$ the true best, $h_{c^\star}-h_{\hat c}\le(\hat h_{c^\star}+\delta_{c^\star})-(\hat h_{\hat c}-\delta_{\hat c})\le2\max_c\delta_c$. ∎

This replaces the bound of the submitted version, which was for a squared cost with one request held fixed. It covers one step.

## 5. How much planning can gain

**Proposition 5.** Suppose the process stops at the first success and $H$ requests remain. Let $h^\star(x)=\max_c h_c(x)$ in state $x$, let $x_1$ be the known current state, and for $t=2,\dots,H$ let $M_t$ and $m_t$ be the supremum and infimum of $h^\star$ over the states reachable at step $t$ without success. Let $V^\star$ be the best chance of success within $H$ requests, and $V^{g}$ that of the greedy rule, which maximises $h_c$ at each step. Then
$$0\le V^\star-V^{g}\le(1-h^\star(x_1))\Big[\prod_{t=2}^{H}(1-m_t)-\prod_{t=2}^{H}(1-M_t)\Big]\le(1-h^\star(x_1))\sum_{t=2}^{H}(M_t-m_t).$$

*Proof.* The chance of failing throughout is the product of the conditional chances of failing at each step. Under any policy, step $t$ fails with conditional chance at least $1-M_t$, and step 1 with at least $1-h^\star(x_1)$. Under the greedy rule, step 1 fails with chance exactly $1-h^\star(x_1)$, and step $t$ with at most $1-m_t$. Subtract; the last inequality is the telescoping bound for products of numbers in $[0,1]$. ∎

**On the fitted models the bound is too loose to explain the result.** We solved the planning problem by dynamic programming for every evaluation prompt whose first reply missed (about 280 of 651 per seed). Figures weight the 11 columns equally and count a prompt already in range as zero gain; mean ± std, n = 3 seeds.

| Chance of landing in range by turn 5 | Qwen3-4B | Qwen3-8B |
|---|---|---|
| Fitted model: best policy − greedy | +0.008 ± 0.003 | +0.004 ± 0.001 |
| Fitted model: greedy − restating the target | +0.123 ± 0.019 | +0.121 ± 0.010 |
| Proposition 5, upper bound on the first row | 0.125 ± 0.011 | 0.101 ± 0.027 |
| $\max_t(M_t-m_t)$, median prompt | 0.189 ± 0.017 | 0.188 ± 0.023 |
| Measured on the LLM: `switch_enum` − `switch_h1` | +0.000 ± 0.003 | −0.008 ± 0.017 |
| Measured on the LLM: `switch_h1` − `fixed_target` | +0.032 ± 0.016 | +0.034 ± 0.013 |

- **What we can say:** inside the fitted model, no policy beats one step ahead by more than about one point on average. This agrees with the measured tie, and it covers every policy, not only the enumeration we ran.
- **What we cannot say:** that similar states explain it. The best one-step chance varies by about 0.19 across reachable states.
- **It is an average.** The largest gain on a single prompt is 0.29 ± 0.06 (4B) and 0.13 ± 0.05 (8B); three quarters of the missed prompts gain less than 0.01.
- **The model is optimistic about control.** It expects greedy to beat restating by 0.12; we measured 0.03. Its small planning gain is a statement about the model, supported by the measured tie, not a guarantee for the LLM.
- This analysis was run after the measured tie was known. In-range rates here are a secondary metric, not the pass rate.

**Computation.** Readings are binned into about 30 cells per prompt, with the target range as its own cell and the first reading kept exact. On 36 prompts per model with 20 bins, the greedy value differs from an unbinned simulation by 0.001 on average (0.002 in absolute value). Doubling to 40 bins moves the mean gain from 0.009 to 0.011 (4B) and from 0.0075 to 0.0077 (8B). Code `scripts/ctrl_bench/planning_gain.py`; output `results/koopman_theory/planning_gain_qwen3_{4b,8b}.json`, code at `aebef0a` (marked dirty only because documents were being edited).
