# Tier 2: semantic outline, TMLR version (2026-12-29)

IDs resolve in `contract.yaml`. No full sentences. Build order: §2, §3, §4, §6, §5, §1, abstract.

## §2 Problem Formulation
  P1 (task): states task for [k1]; counts only; black box
  P2 (definition): defines [s_y, s_c, s_Y, s_r, s_T] for [k1]; constraints numbered: no weights or logits, at most T replies, readings only
  P3 (objective): introduces [eq_goal] for [k1]; defines [s_pi, s_o]; metric = official checker; bridge to §3

## §3 Method
### §3.1 Overview
  P1 (intuition): restates [k4] @2; instantiates [ex_1] (made-up numbers, fig_whatwhy) via [prior_1]; no symbols
  P2 (overview): fig_method (how, schematic); walks [k5a → k5b → k5c]; references [choice_1, choice_2, choice_3]; no equations
### §3.2 A Koopman Operator with a Copy Branch
  P1 (Why-X): restates [k5a] @4; opens from [k4]; states [as_1] at approximate strength; formula-free
  P2 (Eq + gloss): expands [k5a] @4; introduces [eq_operator, eq_rewrite], one intuition sentence before each; defines [s_x, s_m, s_g, s_p, s_f, s_eps, s_a, s_B]; reduction to delay regression
  P3 (How-X): explains [m1] for [k5a]; eigenvalues, resting point, linear model of equal mean; proofs to appendix
### §3.3 Fitting from Randomly Drawn Requests
  P1 (Why-X): restates [k5b] @4; opens from cost of [choice_1]; explains [m2]; formula-free
  P2 (Eq + gloss): expands [k5b] @4; introduces [eq_copy]; defines [s_w, s_phi, s_sigma, s_w0]; two separate fits
### §3.4 Asking for the Number Most Likely to Land
  P1 (Why-X): restates [k5c] @4; opens from cost of [choice_2]; explains [m3]; formula-free
  P2 (Eq + gloss): expands [k5c] @4; introduces [eq_land], then [eq_plan]; defines [s_C, s_q, s_h]; sequence version as run; one-step bound to appendix
  P3 (closing): stop rule and delivery rule for [k5c]

## §4 Experiments
Findings state trends and reasons; values shown in a figure or table are not repeated. Paired differences and intervals: appendix tables tab_pairs, tab_rollout, tab_number (D46).
### §4.1 Setup
  P1 (setup): restates [k6] @2; three benchmarks, two models, seeds, decoding
  P2 (setup): arms grouped by what they know, for [k6]; metric and intervals; development history
### §4.2 Does repeating the number cause the copying?
  P1 (RQ + Setup): asks rq1 for [k6]; tests [k2, k4]; relates to [k3] @1
  P2 (Findings): [c1] for [k2]; figure panel a
  P3 (Findings): [c2] for [k4]; driver [m2]
  P4 (Findings): [c3] for [k4]; both effects given; panel b; no-copy sentence and its tie on 4B; in-range rate after the change; scopes out [nc_8]
  P5 (closing): answers rq1 for [k6]
### §4.3 Does choosing the request beat restating it?
  P1 (RQ + Setup): asks rq2 for [k6]; tests [k5c]
  P2 (Findings): [c4] for [k5c]; driver = fitted response, [m3]; main table; restating supplies about four fifths
  P3 (Findings): copying less is not enough; Alternate vs affine vs KOMPAS as two kinds of knowledge
  P4 (Findings): ablations, [c5, m4] for [k5a]; affine model result stated; scopes out [nc_3, nc_7]
  P5 (Cross-check): larger budgets and fresh prompts for [k5c]; scopes out [nc_5, nc_6]
  P6 (closing): answers rq2 for [k6]
### §4.4 Does the operator foresee the stall?
  P1 (RQ + Setup): asks rq3 for [k6]; post hoc label
  P2 (Findings): [c6] for [k5a]; driver [m1]; figure panels c, d
  P3 (closing): answers rq3 for [k6]
### §4.5 Is the copying tendency visible inside the model?
  P1 (RQ + Setup): asks rq4 for [k6]
  P2 (Findings): [c7] for [k5a]; table; [m5]; conversation type and repeated-request result on 8B; prediction only
  P3 (closing): answers rq4 for [k6]

## §6 Conclusion
  P1 (takeaway): restates [k2] @2; takeaway [k4]; a request can be chosen → needs a prediction → realization [k5a, k5b, k5c]; late stall [c6]; one number [c4] for [k6]
  P2 (limits → next step): scope, [nc_6]; failures with the count in range → conditions KOMPAS cannot read → why a checker with samples is ahead [nc_5] → one future item

## §5 Related Work
  P1 (category-X): correction and repetition, [k3]
  P2 (category-X): conversations as dynamical systems, [k3]
  P3 (category-X): control of language models, [k3]
  P4 (category-X): Koopman models with inputs, [k5a]

## §1 Introduction
  P1 (motivation): external limits make a miss unusable; misses common; trimming no remedy; each correction costs a reply; restates [k1] @3
  P2 (gap): expands [k3] @3; respects [nc_4]; `we are not aware of`
  P3 (motivation): expands [k2] @3 with [c1, c2, c3]
  P4 (motivation): expands [k4] @3; fig_whatwhy (what, why; schematic)
  P5 (contributions): [k5a, k5b, k5c] @2 plus the check inside the model [c6, c7]; headline [c4] for [k6]

## §0 Abstract
  P1 (gap): symptom [k2]; diagnosis [k4], logic only, no example or copy rates; method [k5a, k5b, k5c]; result [c4] for [k6]; mechanism [c7]

## Appendix
  A (theory): propositions and proofs, [k5a, k5c]
  B (details): data, prompts, fitting, delivery rule, per-subtask table, [k5b, k6]
  C (wording): four wordings, all cells, one wording that ties on 4B, [k4]; scopes out [nc_1]
  D (hidden state): readout, graded copying, intervention with its failed test, [k5a]; scopes out [nc_2]
  E (tried): schedules that suffice, two stopped extensions, RE-Control, [k6]
