# Reinforcement learning from AI feedback

In the energy perturbation study (P1), two AI teachers selected problems by agreeing on their solutions. Exact mathematical checks determined the student’s reward. This distinction matters when interpreting the released reinforcement learning from AI feedback (RLAIF) adapter.

We compared **group relative policy optimization (GRPO)**, which ranks performance relative to other attempts at the same problem, with **proximal policy optimization (PPO)**, which used a learned estimate of success. Each attempt had to finish and produce a parseable answer to count as usable. [Methods](learning.md) · [Benchmark tables](benchmarks.md) · [Historical studies](#historical-studies)

## Findings at a glance

- **Prespecified validation (P0) missed its criterion.** On 128 fresh P1 problems with two draws each, GRPO seed 1 scored 152/256 and the frozen base 132/256. The gain of 7.81 percentage points had a 95% paired interval of −0.78 to +16.02. The plan required a lower bound above zero. [Validation](#p0-results)
- **Everything after P0 is exploratory.** A second GRPO seed led base by 9.38 points (+1.17 to +17.58) on another fresh panel and by 3.12 points on the controls panel. On the controls panel, seed 1 scored 156/256, rewarding any usable answer gave 154/256 and base 133/256. Seed 1 minus format-only was +0.78 points (−7.42 to +8.98), so the added value of correct labels is uncertain. [Reward controls](#format-and-shuffle-controls)
- **The gains depend on the decoder.** With 256 of the 3,072 tokens reserved for the answer, most responses were usable. Without that reservation, all 896 attempts in the decoding check reached the cap. [Native decoding](#native-decoding-sensitivity)
- **PPO trailed GRPO** by 10.55 points on the validation panel (−18.75 to −1.95). Its learned value estimate did no better than a running average. [Online comparison](#online-comparison-at-3072-tokens)

**What "AI feedback" means for the released adapter.** Two frozen teachers solved each problem separately, exchanged worksheets and revised once. Their agreement admitted 96 of 106 candidate problems. All 96 keys matched the independently computed coefficients, and the training code graded the student against these exact references, using 48 problems in the released run. Teacher agreement therefore selected the problems. No AI judge scored the student. [Reward construction](learning.md#how-the-reward-was-constructed) · [P1 findings and limitations](#p1-findings-and-limitations)

**Terms.** *Held-out* results use paired evaluation on problems disjoint from training, scored by the exact verifier. *Development screens* guided method choices and are not held out. *Within-training diagnostics* describe rollouts on the training pool. A *usable* answer parsed and finished within the token cap, whether or not it was correct. *Format-only* rewarded every usable answer. A *shuffle* control permuted rewards within each problem to remove their link to correctness.

The study numbers below follow the original experimental sequence. We present the final comparison first. [Earlier studies](#historical-studies) cover direct judging, operator algebra, table correction and preference learning.

## 13. P1 PPO feasibility

The [offline value probe](../tools/rlaif/p1_ppo_value.py) uses 768 logged training draws from both evolving GRPO policies. A ridge regression predicts terminal reward from frozen base hidden states at the prompt and after 704, 1,408, 2,112 and 2,816 reasoning tokens. Six folds keep all eight draws for each problem together. We require both upper 95% bounds on the paired mean squared error differences to fall below zero before recommending a preliminary feasibility test.

**The probe met the prespecified average error criteria.** Across 96 held-out problems (402 exact draws out of 768), mean squared error was 0.2427 versus 0.2497 for the training-fold mean (difference −0.0070, 95% interval −0.0107 to −0.0032) and 0.3171 for the other three draws (−0.0745, −0.0963 to −0.0525). Prediction error was lowest late in reasoning. At 704 and 1,408 tokens it exceeded the constant baseline. The reduction relative to the constant was only 2.8%. Averaging just three binary rewards gives a noisy comparison. This off-policy result supports a two-update test per arm. The probe measured prediction error only.

### Online comparison at 3,072 tokens

After a two-update feasibility test, both methods restarted from the base model for 12 matched updates (48 problems, 192 rollouts each). The teachers supplied 96 agreed keys from 106 candidates. An exact full triple earned one, with zero for malformed or capped answers. The actor used the same clipped objective and filtered sampling probabilities in both arms. Injected closing tokens were masked. PPO subtracted a detached pre-action value estimate from terminal reward. GRPO standardized rewards within four draws per problem. PPO's pre-update mean squared error averaged 0.24915 versus 0.24884 for a running constant.

On 32 fresh problems with two paired draws each, base scored 31/64 exact, PPO 28/64 and GRPO 47/64. The primary PPO minus GRPO contrast was −29.69 percentage points (95% paired problem bootstrap interval −46.88 to −12.50). GRPO led base by 25 points (+10.94 to +39.06). Parsed counts were 51, 47 and 59 respectively. These intervals condition on one training seed. The earlier 4,096-token shuffled controls used different reward eligibility and decoding. The earlier 3,072-token study used a different likelihood ratio.

[Training](../tools/rlaif/p1_online_train.py) · [Evaluation](../tools/rlaif/p1_online_eval.py) · [Continuation](../tools/rlaif/p1_continue.py) · [Update statistics](figures/training.csv)

<!-- Frozen study record. The P0 and follow-up readers hash the raw text between headings.
### Replication protocol

P0 and P1 below name study stages. Both use ordinary energy perturbation problems, the same 3,072-token decoder with 256 reserved for answering, and two paired draws per problem. Freeze exclusions, seeds and final checkpoint identities before evaluation. Keep the original holdout sealed. Resample whole problems 10,000 times with all draws and policies together for percentile 95% intervals. Score all scheduled draws, counting malformed and capped answers as failures.

- **P0, checkpoint validation.** Exclude the 6,713 historical groups and the 32 online evaluation groups. Evaluate base, PPO and GRPO on 128 new groups. Advance only if the lower 95% bound for GRPO minus base full exact accuracy exceeds zero. PPO contrasts, exact e₂, parsing, truncation and correctness among mutually usable draws are secondary. Score once after all 768 draws.
- **P1, conditional replication.** Start two fresh GRPO fits from base with the same 12-batch budget and safety checks. Use an independent order and sampling seed for seed 2. Reuse the original 12-update GRPO seed 1 checkpoint for evaluation. Match the shuffled arm to its archived prompt schedule and sampling seeds. Each policy generates its own on-policy draws. Uniformly permute binary rewards within each problem among parsed uncapped responses, keeping invalid rewards at zero and all four responses in the normalization. Record permutation seeds, changed labels, mixed groups, updates and tokens. This preserves the incentive to give usable answers. Uniform eligible labels provide no content contrast.
- Evaluate base, both GRPO seeds and the shuffled adapter on a separate 128-group panel excluding P0 as well. Report seed 2 minus base for replication and seed 1 minus shuffled for content supervision, with pointwise paired intervals. For each contrast, a strictly positive lower bound supports the corresponding hypothesis. Treat the two intervals as separate exploratory results. Require both fits to complete and pass before evaluation. If grading audits disagree, withhold conclusions, report the discrepancy and reconcile against the saved draws before rescoring. Avoid checkpoint selection on either panel.

### P0 results

The frozen GRPO checkpoint scored 152/256 exact (59.4%), base 132/256 (51.6%) and PPO 125/256 (48.8%). GRPO minus base was +7.81 percentage points (95% paired interval −0.78 to +16.02). The lower bound fell below zero, so P1 training and evaluation did not start. The original holdout remains sealed.

PPO minus base was −2.73 points [−11.72, +6.64] and PPO minus GRPO was −10.55 [−18.75, −1.95]. These secondary comparisons condition on the same single training seed. GRPO and base each capped 16 draws. They produced 215 and 221 usable answers respectively. Among the 182 draw positions usable for both, GRPO scored 134 exact and base 110. This subset depends on both models' outputs.

An independent scoring audit reproduced the counts and intervals across all 768 draws. The local report and frozen receipts are under `artifacts/p1-replication-v1/`. [Runner](../tools/rlaif/p1_replication.py) · [Scoring](../tools/rlaif/p1_replication_eval.py) · [Conditional training](../tools/rlaif/p1_replication_train.py)

### Exploratory follow-up

On December 17, after seeing the P0 result, the user authorized both fits despite the missed advancement criterion. The P0 decision stands. The gain estimate warrants investigation, and the interval includes zero. Record the exception separately before training.

Use the conditional replication design above, including a new 128-group panel disjoint from 6,873 prior groups. Draw the independent seed's 48 training problems from the 96-key pool and report overlap with the archived schedule. Compare seed 2 with base and archived seed 1 with the shuffled control. Also report seed 1 versus base on this panel as a secondary check. Keep panels separate. All contrasts are exploratory. A difference compatible with zero leaves the mechanism unresolved. Finish with an audit and report before deciding on further work.

## End of frozen study record -->

### Replication protocol

We fixed the checkpoints, sampling seeds and excluded problems before evaluation. We drew two responses per problem with 256 of the 3,072 tokens reserved for answering. The paired bootstrap resampled whole problems 10,000 times, keeping all policies and draws together. Incorrect, capped and malformed answers all counted as failures. [Protocol and evaluation code](../tools/rlaif/p1_replication.py)

### P0 results

The prespecified validation stage (P0) tested the same checkpoints on 128 fresh problems after excluding 6,713 historical groups and the 32 initial evaluation groups. GRPO scored 152/256 (59.4%), base 132/256 (51.6%) and PPO 125/256 (48.8%). The GRPO gain over base was 7.81 percentage points (95% paired interval −0.78 to +16.02).

**The validation criterion was missed.** The lower confidence bound had to exceed zero to proceed under the original plan. The conditional runs stopped at this decision. The original holdout was never scored.

PPO minus base was −2.73 points [−11.72, +6.64] and PPO minus GRPO was −10.55 [−18.75, −1.95]. These secondary comparisons condition on one training seed. GRPO and base each reached the cap 16 times. They produced 215 and 221 usable answers respectively. Of the 182 paired attempts where both answers were usable, GRPO got 134 right and base 110. This subset depends on both models’ outputs.

An independent scoring audit reproduced the counts and intervals across all 768 draws. [Validation counts](figures/results.csv) · [Paired differences](figures/contrasts.csv) · [Scoring](../tools/rlaif/p1_replication_eval.py)

### Exploratory follow-up

After seeing the validation result, we made a separate decision to run two exploratory fits. The original decision stands. We trained a second GRPO seed and a control that shuffled rewards among usable answers to each problem. The control retained zero reward for invalid answers and used the seed-1 prompt schedule. Each policy sampled its own responses.

We tested both fits, the original seed and base on 128 further problems excluding 6,873 earlier groups. We compared the second seed with base and the original seed with the shuffle. The original seed versus base was a secondary contrast. No follow-up comparison changes the prespecified conclusion. [Follow-up design](../tools/rlaif/p1_exploratory.py)

## Exploratory results

Both new fits completed 12 updates. Seed 2 shared 29 of 48 training groups with seed 1. The shuffled run reproduced the archived first batch before training and changed 46 of 192 binary labels across the run. The control preserves incentives for parsed, uncapped answers.

On 128 new problems with two paired draws each, base scored 124/256, seed 1 scored 159/256, seed 2 scored 148/256 and shuffled scored 148/256. Seed 2 led base by 9.38 percentage points (95% paired interval +1.17 to +17.58). The secondary seed 1 gain over base was 13.67 points (+5.47 to +21.88). The matched seed 1 gain over shuffled was 4.30 points (−3.52 to +12.11). The contribution of correct mathematical labels remains uncertain. The intervals condition on these checkpoints and reflect variation across problems. All 1,024 draws passed independent scoring audit. The original holdout remains sealed.

[Exploratory runner](../tools/rlaif/p1_exploratory.py) · [Tests](../tests/rlaif/test_p1_exploratory.py) · [Paired differences](figures/contrasts.csv)

The within-usable shuffle changed 46 reward labels, close to the 48.17 expected under independent uniform permutations of those groups. In the 31 groups with both correct and wrong usable answers, 42 of 65 positive rewards landed on correct draws, against 40.9 expected by chance. The permutation therefore removed the within-problem association between reward and correctness among usable answers. Unusable answers kept zero reward, so the control still rewarded completing a parseable answer. A later panel did not reproduce this control's apparent gain over base (see below).

## Format and shuffle controls

After the exploratory follow-up we added two reward controls. Both replayed archived seed 1's 12 scheduled batches, prompts and sampling seeds from the frozen base, with the same 3,072-token decoder and optimizer gates. Each fit reproduced the full archived first batch before its first update.

- **Format-only** rewarded any parsed, uncapped answer regardless of correctness. It changed 51 labels relative to exact rewards. Attempt 13 had all 16 rewards equal to one, so AdamW skipped that batch and the fit made 11 updates.
- **Fully shuffled** permuted the exact binary rewards uniformly across all four responses of each problem, including unusable ones. It moved 72 labels, placing 12 positive rewards on malformed responses and four on capped responses. It made 12 updates.

Peak post-update reference KL was 0.00145 for format-only and 0.00130 for fully shuffled. An endpoint audit checked every reward vector, permutation, action mask and checkpoint lineage.

### Six-policy evaluation

A new panel of 128 ordinary problems excluded all 7,001 earlier groups. All six policies were paired on the same prompts, sampling seeds and GPU blocks with two draws per problem. All 1,536 draws were scored, with malformed and capped answers counted as failures. An independent audit reproduced every count and interval. The two primary exploratory contrasts were format-only minus base and fully shuffled minus base.

| Policy | Full exact / 256 | Exact e₂ / 256 | Parsed uncapped / 256 | Capped |
|---|---:|---:|---:|---:|
| Frozen base | 133 | 135 | 213 | 27 |
| Format-only | 154 | 156 | 227 | 7 |
| Fully shuffled | 123 | 129 | 212 | 18 |
| GRPO seed 1 | 156 | 159 | 216 | 24 |
| GRPO seed 2 | 141 | 143 | 211 | 23 |
| Within-usable shuffle | 114 | 117 | 207 | 24 |

| Contrast | Role | Full exact, pp [95% interval] | Exact on mutually usable draws, pp [95% interval] |
|---|---|---:|---:|
| Format-only − base | Primary | +8.20 [+0.78, +15.62] | +2.63 [−5.52, +10.94] (190 draws) |
| Fully shuffled − base | Primary | −3.91 [−12.50, +4.30] | −3.39 [−12.99, +6.11] (177) |
| Seed 1 − base | Secondary | +8.98 [+0.39, +17.58] | +10.06 [+0.60, +19.30] (179) |
| Seed 2 − base | Secondary | +3.12 [−4.69, +11.33] | +3.31 [−5.91, +12.37] (181) |
| Seed 1 − format-only | Secondary | +0.78 [−7.42, +8.98] | +4.71 [−4.30, +13.71] (191) |
| Seed 1 − within-usable shuffle | Secondary | +16.41 [+8.20, +24.61] | +20.44 [+11.17, +29.67] (181) |
| Within-usable − format-only | Secondary | −15.62 [−23.83, −7.42] | −12.97 [−21.83, −3.85] (185) |
| Within-usable − fully shuffled | Secondary | −3.52 [−11.72, +4.69] | −0.58 [−9.88, +8.77] (172) |

Intervals use 10,000 paired whole-problem bootstrap resamples and are pointwise, conditional on the fixed checkpoints. The mutually usable subset depends on both policies' outputs, so it describes where gains occur rather than isolating a mechanism.

### Paired response transitions

For each draw position, a post-hoc breakdown compared each policy's outcome with base's. The table gives exact answers gained from each base failure type minus exact answers lost to it, so each row sums to the full exact difference. A local rerun of the calculation on the audited captures reproduced every value.

| Policy | Net vs valid wrong | Net vs capped | Net vs malformed | Total net exact |
|---|---:|---:|---:|---:|
| Format-only | +5 | +8 | +8 | +21 |
| GRPO seed 1 | +18 | +6 | −1 | +23 |
| GRPO seed 2 | +6 | +3 | −1 | +8 |
| Fully shuffled | −6 | +5 | −9 | −10 |
| Within-usable shuffle | −12 | −3 | −4 | −19 |

Format-only and seed 1 reached similar totals in different places. Most of format-only's gain came from base responses that were capped or malformed. Most of seed 1's gain came from base answers that were parseable but wrong. Both shuffle controls lost exact answers that base had answered correctly. These are descriptive paired counts from one fit per arm.

[Training runner](../tools/rlaif/p1_controls_train.py) · [Audit](../tools/rlaif/p1_controls_audit.py) · [Tests](../tests/rlaif/test_p1_controls.py) · [Transition figure](figures/transitions.png)

## Native decoding sensitivity

The P1 comparisons above reserve 256 of the 3,072 tokens for the answer. If reasoning is still open after 2,816 tokens, the decoder inserts a two-token closing sequence. That leaves up to 254 tokens, including the end-of-sequence token. If reasoning has already closed, the model can use all 256 remaining tokens. An end-of-sequence token stops generation immediately.

Two post-hoc diagnostics replayed the same prompts and seeds without that intervention, keeping the 3,072-token cap.

- **768 native draws:** base, seed 1 and the within-usable shuffle, on all 128 control-panel problems with two draws each.
- **128 native draws:** format-only, on the first 64 problems, two draws each. The native base and seed 1 draws for those positions were reused from the first diagnostic.

**Every native draw hit the cap, so none produced a usable answer.** Reserved decoding on the same positions gave 636 of 768 usable answers in the first diagnostic. The seed 1 − base gap went from +8.98 points reserved to zero native (change −8.98 [−17.58, −0.39]). On the 64-problem subset, reserved exact counts were 74 for base, 79 for seed 1 and 83 for format-only, against zero for all three native.

Each native trace matched its reserved trace token for token up to token 2,816 or an earlier end of sequence. A draw that finished before the split would therefore have finished natively too. Since every native draw capped, no evaluated draw finished within 2,816 tokens, and every usable reserved answer followed the injected close. Independent audits regraded the raw traces, confirmed cap flags from tokens and reproduced all estimates. These diagnostics establish that the reported gains require the reserved decoder at this budget. They say nothing about accuracy with a longer native budget, which was not tested.

[Reserved and unreserved evaluation counts](figures/results.csv) · [Completion rates](figures/reservation.png)

<a id="p1-closeout-findings-and-limits"></a>

## P1 findings and limitations

### What the evidence supports

1. **Under the reserved 3,072-token decoder, GRPO seed 1 modestly outscored the frozen base on three independent 128-problem panels.** No panel was used to select or tune the checkpoint.

   | Panel | Base exact / 256 | Seed 1 exact / 256 | Seed 1 − base, pp [95% interval] |
   |---|---:|---:|---:|
   | P0 validation | 132 | 152 | +7.81 [−0.78, +16.02] |
   | Exploratory follow-up | 124 | 159 | +13.67 [+5.47, +21.88] |
   | Reward controls | 133 | 156 | +8.98 [+0.39, +17.58] |

   Summed post hoc over the three panels, seed 1 had 78 more exact answers than base out of 768 draws (+10.2 points). This sum is descriptive and has no interval. P0's prespecified gate, a positive lower bound, was not met, and that decision stands. The 32-problem online panel (47/64 versus 31/64) was smaller and is not pooled.

2. **The added benefit of correct labels over a format reward remains uncertain.** Format-only reached nearly the same total as seed 1 (154 versus 156), mainly by cutting capped responses from 27 to 7. Seed 1's gain over base was concentrated on parseable wrong answers, and it beat the within-usable shuffle by 20.4 points on mutually usable draws. Those two observations together suggest labels and format rewards work through different channels, but one fit per arm cannot separate them.

3. **Gains are seed-dependent.** Seed 2 scored +9.38 points over base on the exploratory panel and +3.12 on the controls panel.

4. **Single-panel control results were unstable.** The same frozen within-usable shuffle checkpoint led base by 24 exact answers on the exploratory panel and trailed by 19 on the controls panel. Pointwise intervals that condition on fixed checkpoints understate how much these comparisons can move between panels.

5. **The gains depend on the reserved decoder.** Every native draw capped at 3,072 tokens for every policy tested.

6. **PPO with a learned value baseline trailed GRPO** in the online comparison (28/64 versus 47/64) and on P0 (−10.55 [−18.75, −1.95]). Its critic did not beat a running constant (MSE 0.24915 versus 0.24884), so the comparison measures this critic configuration rather than value baselines in general.

### Limits

- One training run per arm for every control, and two GRPO seeds. Training variance is largely unmeasured.
- Every P1 RL policy trained on the same pool of 96 problems with agreed teacher keys, and each evaluation panel came from the same ordinary problem generator. Structural and out-of-distribution generalization was not tested in the RL studies.
- We chose to run the follow-up and control studies after P0 missed its criterion. They are exploratory, and the archived seed 1 and base have now been scored on several panels.
- Contrasts are reported with pointwise intervals and no multiplicity adjustment.
- Results apply to Qwen3-14B with rank-8 LoRA on attention projections, at a 3,072-token budget with the reserved decoder.

### Study workflow

Each confirmatory or exploratory stage froze its exclusion inventory, panel, sampling seeds and checkpoint identities by SHA-256 before evaluation. Policies were paired on identical prompts, seeds and GPU blocks. Every scheduled draw was scored, with malformed and capped answers counted as failures. A second grader and an independent bootstrap audit had to reproduce each score receipt.

### Released adapter

The released RLAIF adapter is the 12-update GRPO seed 1 checkpoint from the online comparison. All 96 teacher-agreed keys matched the exact references. Use the reserved decoder, since native decoding at 3,072 tokens produced no usable answers. We evaluated this adapter on a narrow family of perturbation problems. See the [pinned release and inference instructions](index.md#research-adapters).

## Public evidence

| File | What readers can check |
|---|---|
| [Evaluation counts](figures/results.csv) | Recalculate exact, usable and capped rates by policy for the online comparison, validation, follow-up, controls and decoding checks. |
| [Paired differences](figures/contrasts.csv) | Inspect reported accuracy differences and interval endpoints in percentage points. |
| [Training statistics](figures/training.csv) | Compare mixed groups and the reference penalty over 12 updates for each online training arm. |
| [Figure code](../tools/report/figures.py) | Regenerate the [report figures](index.md#reproduce-the-figures) from published aggregates and historical tables. |

The CSVs cover the later perturbation experiments. Earlier studies report their results in the tables and text below. The SHA-256 values identify the underlying records. Raw responses, private run logs and some historical training scripts are unavailable publicly. The aggregates let readers check rates and reproduce plots. Regrading individual answers or repeating the paired bootstrap requires the original per-problem data.

## Historical studies

The sections below record the earlier studies in the order they were run: reference-free judging, AI-generated answer keys for operator algebra, fermionic and bosonic GRPO, ToTTo, linear systems, P1 preference learning and the first P1 GRPO runs. They support the current study's design choices and the null results summarized in the [project report](index.md#benchmark-results). Numbers here use each study's own panels, budgets and scoring rules.

## 1. Reference-free judge qualification (history)

The first plan used a frozen local judge to score each final answer without a reference. The judge received no reference solution, verifier outcome, or student reasoning. [Project reward protocol](../cmt_rl_project_plan.md#rlaif-reference-free-final-answer-judging)

- **Initial judge test.** The judge returned 152 valid scores for 260 scheduled observations. The other 108 were truncated because the reasoning never terminated, and all eight tuning gates failed.
- **Capped development screen.** Qwen3.8-27B used 3,584 reasoning tokens within a 4,096-token total. All 30 observations across six groups returned scores. The screen missed the correct-class, equivalence and graded-partial gates.

The acceptance partition was never opened. Reference-free graded judging was then replaced by AI-generated answer keys. The judge code remains in `src/cmt_rl/judge_*.py`.

## 2. AI-generated answer keys

Two local teachers, Gemma4-31B and Qwen3.8-27B, propose exact answers under a frozen agreement and abstention rule. An incorrect admitted key fails the offline audit for the entire release. During GRPO, a parsed student answer earns binary reward by matching the frozen key.

- **Preliminary feasibility test.** Linear systems of four equations, 22 training and 6 holdout problems, keys cross-checked with Cramer's rule. After 4 verified updates, held-out exact went from 3/12 to 4/12. This is operational evidence only.
- **Bosonic reproduction.**
  - Both teachers solved the 27 unit operator words. Exact composition then gave 96 training keys.
  - Replaying the archived rank-8 and rank-32 RLVR training draws gave 0 reward mismatches in each, with 1,920 draws per rank. Positive rewards were 298 and 394, matching the archive.
  - **[Held-out]** A live rank-8 RLAIF run of 120 updates scored 19/256 exact, against 8/256 for the starting adapter with zero initial contribution. The difference is +4.30 points, case-bootstrap CI [−0.39, +10.16], sign-flip p = 0.25.
  - The archived RLVR rank-8 adapter scored 21/256. The reproduction minus the archive is −0.78 points, CI [−3.52, +1.17].
  - The recovered rewards matched on every archived draw. The holdout uses operator words already seen in training, which limits the scope of the reproduction.

- **Fermionic teacher rules.** The target is a scalar coefficient of a normal-ordered expression on three fermionic modes. Qualification required at least 26/32 correct keys, zero wrong keys, and at least 22/24 sign probes explicitly rejected.

  | Rule | Result |
  |---|---|
  | Screen, word lengths 4/6/8 | Agreement only at length 4 (7/8) |
  | Length-4 confirmation, 32 problems | Gemma 29/32, Qwen 21/32. 22 agreed, 1 shared wrong. Failed coverage |
  | Gemma draft + Qwen verifier, 16 checks | 8 correct accepts, 7 wrong rejects, 1 unavailable |
  | Rule confirmation, 32 fresh problems | Draft with verifier yielded 25 correct, 0 wrong, and 7 abstentions. The screen rejected 13/16 sign probes and missed its gates |
  | Sign regression and accept recheck | Both missed their gates |
  | Iterative revision | 31 correct, 1 probe falsely accepted. Failed |
  | **Cascade, fresh validation** | **27/32 correct, 0 wrong, 5 abstain, 24/24 probes rejected. Passed** |

  The cascade first tries Qwen independent contraction, falls back to Qwen occupation amplitude, and then uses Gemma amplitude with a Qwen check if both Qwen attempts were unavailable. It produced the verified 86-key fermionic training pool.

## 3. Fermionic student results before reserved-thinking GRPO

- **[Held-out] Direct-mode RLAIF.** Rank 8, 24 updates in 37 attempts, 48 holdout problems × 8 draws.
  - The base scored 25/384 and the adapter scored 29/384, a gain of 1.04 points with CI [−2.08, +4.17] and p = 0.316.
  - Inconclusive. Most training groups were all-wrong.

- **[Development] Supervised warm starts** (24 problems × 4 draws, direct mode). None passed its gate.
  - The base scored 8/96, the two-family SFT adapter scored 3/96, and the CMPhysBench SFT adapter scored 0/96 with 87 zero answers.
  - Targeted SFT used 36 examples, rank 8, and one pass. It scored 3/96, with zero answers down from 48 to 23.

- **[Development] Transfer from the bosonic RLVR rank-32 adapter.** Both the adapter and base scored 3/128, with three paired gains and three losses.
- **[Development] Reserved thinking.** The decoder used 4,096 total tokens and closed an open reasoning block at token 3,840.
  - The base scored 31/96 exact on the development set, with 27 caps.
  - Forcing a final answer onto the 27 capped draws produced 26 parses and 0 correct answers.
  - On 32 fresh verified problems × 4 draws, base reserved thinking scored **52/128**, against 13/128 direct. It produced 11/32 mixed-correctness groups, capped 43/128 draws, and parsed 84/85 uncapped completions. The two settings generated 492,628 and 149,122 tokens respectively.
  - An occupation-state prompt scored 5/128 and failed every gate.
  - The comparison used the base student with different decoding settings.


## 4. Reserved-thinking GRPO at 4,096 tokens

The common settings were rank 8, alpha 16, four groups of four sampled completions per attempt, a 256-token answer reserve, zero reward on capped draws, and a KL ceiling of 0.1.

- **[Held-out, operational] Pilot.** 4/4 updates committed in 83.6 min. On 24 of the original 48 holdout problems × 4 draws, the base scored 35/96 and the adapter scored 34/96, with CI [−15.6, +14.6] points. The base capped 31 draws and the adapter capped 34. Those 24 problems are now development data.
- **[Within-training] 18-hour run.** It stopped after 2 attempts with 0 updates. The batches had 9/16 and 12/16 caps, and the frozen rule stopped the run after two consecutive batches over 8/16.
  - The **answer-tail test** used the same 32 cached prefixes. Extending the answer reserve to 512 recovered one correct answer among the 21 original caps. Prefilling `<final>` recovered zero correct answers.
  - In the **fresh-seed resample**, the same eight problems capped 21/32 again. Eight other training problems capped 12/32.

    The repeat suggests that problem mix contributed to the opening cap rate in this small screen.

- **[Within-training] Balanced-order run.** 7 updates committed over 12 attempts in 4 h 54 min. It stopped under the rolling-skip rule (at least 5 skips in 7 attempts), with final checkpoint attempt-010. The held-out panel stayed sealed, because 7 is below the minimum of 12 updates.
  - 73/192 draws capped, and four mixed-correctness groups were discarded across three batches that failed only the cap gate.
  - KL after each update was about 8×10⁻⁴.


## 5. Longer reasoning budget (inference only, within-training)

The same cached 3,840-token base prefixes on eight training problems were continued to an 8,192-token total, with 256 reserved and a forced close at 7,936. Exact answers rose from 11/32 to 23/32, caps fell from 14/32 to 2/32, and 10 previously capped answers became correct. Six problems improved and two tied. The diagnostic took 39 minutes. Half the problems came from a known high-cap group, so the effect size applies to this sample.

## 6. Completed 8,192-token fermionic GRPO run

The rank-8, alpha-16 run started from the initial policy with zero adapter contribution and allowed up to 20 updates in 28 attempts. The decoder could generate 8,192 tokens and reserved 256 for the final answer. Each attempt sampled four groups of four completions. A group qualified when all its uncapped draws parsed and at least one parsed answer was correct and one was incorrect. An update required at least two qualified groups and used only qualified groups. Training masked the two injected closing tokens in the policy loss and KL. Rolling stops applied above 24 caps in four attempts or at five skips in seven attempts.

The preliminary feasibility test took about 43 minutes and peaked at 46.9 GiB of reserved GPU memory. The adapter, optimizer state, and logits matched on reload. The December 4 interruption saved 10 verified updates and three rollout groups from attempt 11. The resumed run reached its planned cap of 20 updates in 21 attempts and sealed at `training/attempt-021/checkpoint`.

| Training measurement | Attempts 1–10 |
|---|---:|
| Exact answers | 82/160 |
| Capped completions | 16/160 |
| Parsed among uncapped | 144/144 |
| Qualified groups | 32/40 |
| Mean generated tokens per draw | 6,123 |
| Masked KL per update | 6.9×10⁻⁴ to 8.0×10⁻⁴ |

The completed paired evaluation used the same 8,192-token decoder for both policies on 48 problems with four draws each. The adapter scored 94/192 exact and the starting policy scored 103/192, a change of −4.69 percentage points with a 95% case-bootstrap interval of [−14.06, +4.17] points. Eight of the nine fewer correct answers came from the new-operator cohort.

<a id="7-bosonic-multi-seed-campaign-and-audited-key-closeout"></a>

## 7. Bosonic training across multiple seeds

Five rank-8 runs completed 120 updates each on the same 96 training problems. A shared single-GPU runner used a matched verifier and audited-key pair at seed A, a matched audited-key and format-only pair at seed B, and an independent audited-key run at seed C. The two exact scorers agreed on all 9,600 saved training draws. The direct-decoding holdout used eight draws per problem with 60 ordinary and 40 structural problems.

| Policy | Ordinary exact | Ordinary parsed | Structural exact |
|---|---:|---:|---:|
| Starting policy | 6/480 | 195/480 | 0/320 |
| RLVR, seed A | 18/480 | 394/480 | 0/320 |
| Audited keys, seed A | 24/480 | 412/480 | 0/320 |
| Audited keys, seed B | 15/480 | 365/480 | 0/320 |
| Format-only, seed B | 12/480 | 452/480 | 0/320 |
| Audited keys, seed C | 20/480 | 388/480 | 0/320 |

Mean ordinary exact accuracy across the three key seeds rose from 1.25% to 4.10%, a gain of 2.85 percentage points with a 95% case-bootstrap interval of [−0.49, +7.29] points. The matched correctness-versus-format gain was 0.625 points with an interval of [−0.42, +2.29]. The structural cohort covers four unseen operator-word types. [Training script](../tools/rlaif/bosonic_seed_campaign.py)

Audited-key student training is closed for these bosonic and fermionic tasks. Reward parity is established on the audited draws. Evidence for an ordinary algebra gain beyond formatting remains inconclusive, and the structural panel showed no exact transfer. The completed fermionic run also supplied no evidence of a held-out improvement.

## 8. Limits of the physics studies

- **Held-out fermionic results.** The direct and reserved-thinking GRPO comparisons both had confidence intervals spanning zero and used one training seed per run.
- **Decoder effects.** The reserved-thinking and 8,192-token gains are decoder effects. An RL claim requires adapter against base under the same decoder.
- **Problem family.** The two-summand family is nearly exhausted for novel problems. Fresh problems mostly share input-pair families with training.
- **Holdout composition.** The completed fermionic reserved-thinking panel contains 24 archived holdout problems unused in the earlier reserved-thinking pilot and 24 new normalized operator-and-target groups. The new problems use familiar input-pair families.

## 9. ToTTo factual correction

The student uses a table to fix one date or number in a human-written sentence while preserving the surrounding text. Gemma 4 31B judged the table, draft, and candidate with the clean sentence reserved for independent scoring. It matched 719/720 held-out probe labels (359/360 on compact tables and 360/360 on eight-row tables), with zero false accepts. Splits grouped shared pages and tables. [ToTTo dataset and license](https://github.com/google-research-datasets/totto#getting-started)

**GRPO screening.** Direct and two-key lookup produced too few prompts with both a correct and a factually wrong draw. Many early direct answers merely repeated correct facts. Factual correction had the same reward-variation bottleneck with fewer format errors. Each row below has 48 development prompts and four draws per prompt.

| Correction screen | Exact | Prompts with both a correct and a factually wrong draw |
|---|---:|---:|
| Qwen3-14B, compact tables | 160/192 | 0/48 |
| Qwen3-4B, compact tables | 25/192 | 1/48 |
| Qwen3-14B, eight-row tables | 166/192 | 1/48 |
| Qwen3-14B, eight-row tables, temperature 0.95 | 167/192 | 1/48 |

These screens ended before optimizer updates. **DPO** used alternatives built solely from public table values. Gemma selected the preferences, and the independent scorer confirmed all 124 released pairs. A single-seed rank-8 pilot used the same 96 pairs and 24 updates in each fit, with half the labels flipped in the control. On 100 separate pages with two draws each, exact correction was **173/200 base, 172/200 DPO, and 173/200 shuffled**. DPO changed one answer from base. All three policies scored 40/48 on the swapped-table diagnostic.

In a post-hoc comparison of fixed alternatives, base already favored the correct sentence on 98/100 cases. DPO increased the mean correct-versus-wrong log-probability margin by 0.70 nats (shuffled, 0.04), with 98/100 favored in every arm. Of the 27 base generation misses, 10 copied the draft, 13 failed formatting or preservation, and four substituted another wrong value. Training on actual student errors is the next hypothesis and requires a fresh holdout for confirmation. We did not run the proposed 20-hour study.

<a id="10-linear-system-dpo-closeout"></a>

## 10. Linear-system DPO results and limitations

The student corrects one specified coordinate of a proposed four-component solution. Qwen3.8-27B labeled candidates by substituting them into the four public equations. Exact substitution independently confirmed all 704 complete preferences used in the offline fit. The corresponding live cohorts returned 93.0–96.2% of scheduled verdicts and missed the 98% availability gate. The separately recorded offline run used the complete pairs, four pairs per update, rank 8, and 176 updates per fit at each of two seeds. The matching control flipped half the labels.

The primary test used 192 disjoint systems, four draws per system, and matched non-thinking decoding with a 160-token cap and `[` prefilled. All counts below are out of 768 per policy. The DPO drop was 22.9 percentage points against base at each seed (95% paired case-bootstrap interval [−28.5, −17.4]).

| Policy | Exact | Parsed and uncapped | Capped |
|---|---:|---:|---:|
| Base | 176 | 650 | 3 |
| DPO, seed 80051 | 0 | 0 | 766 |
| DPO, seed 87970 | 0 | 0 | 767 |
| Shuffled, seed 80051 | 178 | 652 | 5 |
| Shuffled, seed 87970 | 175 | 656 | 3 |

In a post-hoc diagnostic, each of 48 held-out pairs contained the exact vector and a wrong base-model draw that differed only at the specified coordinate. When both vectors were supplied for scoring, base and the two shuffled controls favored the exact vector 4/48 times each, compared with 24/48 and 26/48 for DPO. The panel deliberately selects base errors, so the ranking rates apply to those pairs. Both DPO adapters also assigned lower end-of-sequence probability after the supplied correct vector. Any follow-up fit needs a fresh generation holdout.

**Longer-cap replay.** Parseable base and shuffled responses took 12–13 generated tokens, including the stop token. A three-system diagnostic at 768 tokens found five correct vectors after explanations across six DPO draws. The full 1,024-token replay then used the same 192 systems, four draws, and five policies. It reproduced all 3,840 original token prefixes. A secondary exact score accepted a vector at the end of a complete response, including a boxed vector after an explanation.

| Policy | Vector-only exact | Terminal vector exact | Capped |
|---|---:|---:|---:|
| Base | 176/768 | 179/768 | 0/768 |
| DPO, seed 80051 | 0/768 | 747/768 | 17/768 |
| DPO, seed 87970 | 0/768 | 748/768 | 18/768 |
| Shuffled, seed 80051 | 178/768 | 183/768 | 0/768 |
| Shuffled, seed 87970 | 175/768 | 177/768 | 1/768 |

The pooled terminal-vector gain was 74.0 percentage points against base (95% paired case-bootstrap interval [68.5, 79.4]) and 73.9 against shuffled controls ([68.4, 79.3]). The two DPO arms averaged about 609 and 634 generated tokens. The longer cap exposed a numerical gain on this indicated-coordinate repair task, and the vector-only response requirement still failed. The replay and terminal extraction were designed after inspecting the original holdout, so future confirmation requires fresh problems and a prespecified output rule.

<a id="11-p1-dpo-closeout"></a>

## 11. P1 DPO results and limitations

P1 generation used the [reserved-answer policy](p1_reserved_inference.md).

Qwen3.8-27B and Gemma4-31B independently solved each public four-level perturbation problem, exchanged worksheets, and revised once. They admitted a rational triple only on exact agreement. On the fresh 32-problem teacher audit, correct agreements rose from 27 to 29 after revision, with zero wrong admissions. After reviewing the audit, we proceeded with the pilot despite missing the original 31-of-32 threshold. Model agreement supplied the training keys. The exact verifier scored teacher qualification and final evaluation.

The 12-pair, three-update pilot scored 21/24 exact, versus 18/24 for base and 17/24 for shuffled labels. In a separate 16-pair development check disjoint from that fit and evaluation, the pilot DPO adapter increased the correct-minus-wrong content log-probability margin by 0.242 nats against shuffled, with increases on 10 pairs. All three models ranked the correct answer first on 6/16 pairs.

The scaled study sampled three base responses per problem on 128 new ordinary P1 groups. Fifty-eight groups had distinct parseable answers, and the teachers agreed on 55 keys that all passed the verifier audit. Each matched fit used 64 pairs (53 new and 11 from the pilot), rank 8, one pass, 16 updates, learning rate `5e-6`, and DPO beta 0.1. Training scored canonical final blocks after the native reasoning close. The generation comparison used matched 4,096-token reserved-thinking decoding and an independent exact verifier on 48 untouched groups, with two draws per group.

| Policy | Ordinary full exact | Ordinary exact e₂ | Ordinary parsed | Ordinary capped | Interior full exact | Cancellation full exact |
|---|---:|---:|---:|---:|---:|---:|
| Base | 48/64 | 49/64 | 60/64 | 3/64 | 13/16 | 11/16 |
| DPO, seed 960733 | 45/64 | 46/64 | 57/64 | 6/64 | 14/16 | 14/16 |
| Shuffled, seed 960733 | 47/64 | 47/64 | 57/64 | 5/64 | 10/16 | 11/16 |
| DPO, seed 961211 | 44/64 | 44/64 | 58/64 | 3/64 | 13/16 | 13/16 |
| Shuffled, seed 961211 | 50/64 | 51/64 | 60/64 | 4/64 | 10/16 | 7/16 |

The ordinary full-exact gain from the pilot did not repeat. Pooled DPO minus shuffled was −6.25 percentage points for full exact and exact e₂, with paired case-bootstrap intervals of [−16.4, +3.9] points. Full exact versus base was −5.5 points [−16.4, +5.5]. Both structural panels favored DPO over their shuffled controls. Comparisons against base were uncertain on eight groups per structure. This was the final offline DPO comparison at these settings.

### Final-answer DPO convergence follow-up

Six matched fits used the same 64 two-teacher-labeled pairs. Each reached the prespecified training-loss plateau by update 256, with absolute loss changes below 0.005 over two consecutive 16-update windows. All three DPO fits ranked 64/64 training pairs correctly. Their development losses were lowest at updates 144–160 and rose with further training. Checkpoint selection used 48 separate verifier-labeled development pairs.

The generation test used 48 fresh P1 problems with two 4,096-token draws per problem. The base model scored 73/96 exact. The intervals resample problems, keeping each problem's two draws together.

| Configuration | DPO step | DPO exact | Shuffled exact | DPO minus shuffled, percentage points (95% interval) |
|---|---:|---:|---:|---:|
| Rank 8, `2e-5`, first seed | 160 | 75/96 | 75/96 | 0.0 [−10.4, +10.4] |
| Rank 8, `2e-5`, second seed | 144 | 70/96 | 73/96 | −3.1 [−14.6, +7.3] |
| Rank 32, `1e-5`, first seed | 144 | 80/96 | 75/96 | +5.2 [−5.2, +15.6] |
| Rank 8, `2e-5`, first seed, early checkpoint | 16 | 75/96 | 74/96 | +1.0 [−10.4, +12.5] |

The P1 DPO phase is complete. The final-answer protocol reached its training plateau without establishing an exact-generation gain over base or shuffled labels. The first rank-8 seed had the same exact count at steps 16 and 160. Rank 8 could fit the training pairs. The rank-32 model had fewer truncated draws than base (1 versus 8), and both models scored 72/83 exact on the draws that both parsed. The generation effect of changing rank remains uncertain because the learning rates differed and rank 32 had one seed. The separate 40-pair full-trace fit ended before establishing a plateau.

## 12. P1 GRPO convergence study

### Matched runs at 4,096 tokens

An early eight-update pilot scored 48/64 exact for teacher rewards, 46/64 for shuffled rewards and 45/64 for base. The arms updated on different prompt batches. Subsequent comparisons required both arms to pass the same batch, including at least two problems per arm with both correct and valid wrong answers.

The first seeds at `1e-5` and `3e-5` stopped for insufficient policy movement after 16 and seven matched updates, respectively. Among 53 previously mixed problems, only 24 remained mixed for the teacher arm on fresh draws and 12 were mixed in both arms. Eight draws improved mixing at twice the sampling cost. Adaptive sampling passed four of six confirmation batches, below the required five.

### P1 student token-budget screen

The frozen Qwen3-14B base model answered 24 audited training problems four times each. The 48 keys outside the earlier eight-draw studies were split into 24 screening and 24 confirmation cases. For each draw, five budgets shared a sampled reasoning prefix. At each split the decoder closed open reasoning and generated a fresh answer with a 256-token reserve including the closing marker. All 480 outcomes used that intervention. A capped answer exhausted the total budget. A mixed group contained both a correct and an incorrect parseable, uncapped answer to the same problem. [Decoder](../tools/rlaif/p1_budget_generate.py)

| Total budget | Exact / 96 | Parsed / uncapped | Capped / 96 | Mixed / 24 | Mixed per million tokens |
|---:|---:|---:|---:|---:|---:|
| 4,096 | 65 | 86/89 | 7 | 16 | 42.7 |
| 3,072 | 40 | 71/84 | 12 | 18 | 64.6 |
| 2,048 | 2 | 39/80 | 16 | 2 | 10.9 |
| 1,536 | 0 | 23/73 | 23 | 0 | 0 |
| 1,024 | 0 | 28/72 | 24 | 0 | 0 |

At 3,072 tokens, six problems gained a mix and four lost it. The 51.6% increase in mixed groups per million tokens uses each budget's full standalone token cost, including unusable responses. This screen measured sampling efficiency. The subsequent pilot changed the reward eligibility rules. Parsing among uncapped draws fell to 84.5% and truncation reached 12.5%, outside the predeclared limits of at least 95% and at most 10%, respectively. No shorter cap qualified for confirmation. The 24 reserved screening cases were separate from the later 64-problem evaluation.

### P1 learning-rate comparison and fixed-budget follow-up

The December 15 run repeated the first `3e-5` seed at `1e-4` through its attempt-24 movement check, preserving the 96-key schedule, sampling seeds, rank 8, four draws per problem, exact reward, shuffled control, KL coefficient 0.04 and 4,096-token decoder. This superseded the earlier proposal to restrict the schedule to 53 keys.

| Learning rate | Attempts | Matched updates | Teacher exact / 64 | Shuffled exact / 64 | Base exact / 64 |
|---|---:|---:|---:|---:|---:|
| `3e-5` | 24 | 7 | 53 | 53 | 52 |
| `1e-4` | 12 | 6 | 46 | 50 | 52 |
| `1e-4` | 24 | 9 | 56 | 48 | 52 |

The higher rate stopped for insufficient policy movement. Mean teacher KL was 0.001102 during reasoning and 0.000323 after reasoning, below the respective 0.002 and 0.001 floors. At attempt 24 the teacher arm led shuffled by 12.5 percentage points (paired case bootstrap 95% interval +1.6 to +23.4) and base by 6.25 points (−7.8 to +20.3). The teacher arm trailed both at attempt 12. These exploratory results use one training seed and the same 32 development cases with two draws each. The 64-case holdout remains sealed.

Of the 15 skipped attempts, ten failed the mix requirement alone, two failed parsing alone and three failed both. In the 12 attempts where the teacher arm itself lacked sufficient variation, 27 of 48 groups had four correct answers, ten had only correct and unusable answers, and eleven had both valid correct and valid incorrect answers. None had four wrong answers.

#### Why the fixed-budget pilot changed reward eligibility

A retrospective count on the 24 screening problems found 18 with a correct and a valid wrong answer. The other six each had a correct answer and an unusable response, with no valid wrong answer. The earlier trainer assigned unusable draws zero reward within eligible groups and gave those six groups zero relative advantage throughout. All 24 would have reward variation if exact answers earned one and every other outcome earned zero with all four draws included.

We replayed all 10,626 unordered four-problem combinations at each budget, keeping each problem's four draws together. The original training checks required two eligible groups, at most eight capped draws and at least 90% parsing among uncapped draws. At 4,096 tokens, 9,300 combinations passed (87.5%). At 3,072, only 3,549 passed (33.4%). Every 3,072 combination passing the decoding checks already met the mix requirement. Broadening group eligibility alone would therefore recover zero additional batches in this replay. The combinations overlap, so their pass rates describe only this frozen sample.

### P1 fixed-budget GRPO pilot at 3,072 tokens

Two independent rank-8 LoRA runs used the same starting model and different orders of the 96 audited problems. Each attempted 24 batches of four problems with four draws each. AdamW used a learning rate of `1e-4`, KL coefficient 0.04 and gradient norm limit 1.0. We reserved the last 256 tokens for answering and masked injected reasoning-close tokens.

An uncapped, parseable exact triple earned one. Every other output earned zero. All four draws contributed to group advantages, including malformed and truncated answers. Updates required at least two mixed groups per batch.

Both checkpoints and the base used identical prompts and sampling seeds on 32 development problems with two draws each. Attempt 12 was a safety check. At attempt 24, both seeds had to beat base after at least 12 updates each, with a mean gain of at least 6.25 percentage points.

Both seeds met the prespecified pilot criteria. Each completed 23 updates in 24 attempts. The mean exact score rose from 34.375% to 62.5%, a gain of 28.125 percentage points (95% paired problem bootstrap interval +13.28 to +42.19 points across 10,000 resamples). Averaging the two seeds, exact accuracy improved on 21 problems, tied on six and declined on five.

| Model | Attempt | Exact / 64 | Usable / 64 | Exact among usable | Capped / 64 |
|---|---:|---:|---:|---:|---:|
| Frozen base | 0 | 22 | 45 | 48.9% | 9 |
| Seed 1 | 12 | 38 | 52 | 73.1% | 6 |
| Seed 2 | 12 | 36 | 56 | 64.3% | 4 |
| Seed 1 | 24 | 39 | 51 | 76.5% | 8 |
| Seed 2 | 24 | 41 | 58 | 70.7% | 4 |

At the final checkpoint, 11 and 13 of the 19 draw positions with unusable base outputs became exact for seeds 1 and 2, respectively. Among 22 exact base draws, seven and eight lost exactness. These comparisons pair the same problems and sampling seeds across policies. The interval reflects variation across the 32 reused development problems with the two training runs fixed. The original holdout remains sealed.

### Fresh P1 evaluation

**The pilot gain did not replicate.** We excluded 6,649 historical leakage groups and sampled 64 fresh problems from the same generator. We paired two sampling seeds per problem across the base and both attempt-24 checkpoints. The sole confirmatory endpoint required positive gains for both checkpoints and a strictly positive lower confidence bound on their mean gain at 3,072 tokens. Neither condition held.

| Token limit | Base exact / 128 | Seed 1 | Seed 2 | Mean gain in points (95% interval) |
|---:|---:|---:|---:|---:|
| 1,024 | 0 | 0 | 0 | 0.0 [0.0, 0.0] |
| 1,536 | 0 | 0 | 0 | 0.0 [0.0, 0.0] |
| 2,048 | 2 | 5 | 7 | +3.1 [0.0, +6.3] |
| 3,072 | 69 | 73 | 68 | +1.2 [−10.9, +12.5] |
| 4,096 | 92 | 100 | 96 | +4.7 [−3.5, +12.9] |

The paired bootstrap resampled problems 10,000 times with both checkpoints fixed. The other four budgets are exploratory. Intervals are pointwise without adjustment for multiple comparisons. All-zero observations give a degenerate bootstrap interval and cannot establish zero population accuracy. Each budget reserved 256 tokens for the answer. For the three shorter limits we reused verified reasoning prefixes from the 4,096-token runs and generated answer tails at each limit.

At 3,072 tokens the base produced 108 usable answers versus 106 and 103. At 4,096 the corresponding counts were 110, 119 and 121, with 13, six and five truncated responses. The accuracy advantage over base remains uncertain.

**Limits.** Base accuracy differed substantially between the reused development panel (34.4%) and the fresh panel (53.9%). Two fixed training seeds and no shuffled control at 3,072 limit what we can infer about seed variability and the contribution of mathematical supervision.

## Reproduction and dependencies

- **Student.** Qwen3-14B at revision `40c069824f4251a91eefaf281ebe4c544efd3e18`, PEFT LoRA on `q_proj`, `k_proj`, `v_proj` and `o_proj`. Each GPU worker used one NVIDIA RTX A6000 (48 GB) with torch 2.9.1+cu128, transformers 4.57.6 and peft 0.18.1.
- **Teachers and judges.** The local Ollama teachers were `gemma4:31b` and `qwen3.8:27b-q4_K_M`. The transport entries are [`judge_ollama_transport.py`](../src/cmt_rl/judge_ollama_transport.py) and [`judge_reserved_transport.py`](../src/cmt_rl/judge_reserved_transport.py).
- **Runners.**

  | Stage | Entry points |
  |---|---|
  | Tasks and keys | [`canonical_tasks.py`](../tools/rlaif/canonical_tasks.py), [`fermionic_tasks.py`](../tools/rlaif/fermionic_tasks.py), [`fermionic_overnight_teacher.py`](../tools/rlaif/fermionic_overnight_teacher.py), [`bosonic_word_keys.py`](../tools/rlaif/bosonic_word_keys.py) |
  | Rewards and student training | [`answer_key_rewards.py`](../tools/rlaif/answer_key_rewards.py), [`answer_key_student.py`](../tools/rlaif/answer_key_student.py), [`fermionic_adapter_run.py`](../tools/rlaif/fermionic_adapter_run.py) |
  | Reserved-thinking GRPO | [`fermionic_reserved_grpo.py`](../tools/rlaif/fermionic_reserved_grpo.py), [`fermionic_reserved_grpo_balanced.py`](../tools/rlaif/fermionic_reserved_grpo_balanced.py), [`fermionic_reserved_grpo_long.py`](../tools/rlaif/fermionic_reserved_grpo_long.py) |
  | Diagnostics | [`fermionic_reserved_tail_diagnostic.py`](../tools/rlaif/fermionic_reserved_tail_diagnostic.py), [`fermionic_reserved_cap_resample.py`](../tools/rlaif/fermionic_reserved_cap_resample.py), [`fermionic_reserved_reasoning_diagnostic.py`](../tools/rlaif/fermionic_reserved_reasoning_diagnostic.py) |
  | ToTTo | [Data](../tools/rlaif/totto_correction_data.py), [screen](../tools/rlaif/totto_correction_screen.py), [pairs](../tools/rlaif/totto_correction_dpo_pairs.py), [train](../tools/rlaif/totto_correction_dpo_train.py), [evaluate](../tools/rlaif/totto_correction_dpo_eval.py) |
  | Linear-system DPO | [Pairs](../tools/rlaif/linear_rlaif_dpo_pairs.py), [train](../tools/rlaif/linear_rlaif_dpo_train.py), [evaluate](../tools/rlaif/linear_rlaif_campaign_eval.py) |
  | P1 online PPO and GRPO | [`p1_online.py`](../tools/rlaif/p1_online.py), [`p1_online_rollout.py`](../tools/rlaif/p1_online_rollout.py), [`p1_online_train.py`](../tools/rlaif/p1_online_train.py), [`p1_online_eval.py`](../tools/rlaif/p1_online_eval.py), [`p1_continue.py`](../tools/rlaif/p1_continue.py) |
  | P1 validation, follow-up and controls | [`p1_replication.py`](../tools/rlaif/p1_replication.py), [`p1_replication_eval.py`](../tools/rlaif/p1_replication_eval.py), [`p1_replication_train.py`](../tools/rlaif/p1_replication_train.py), [`p1_exploratory.py`](../tools/rlaif/p1_exploratory.py), [`p1_controls.py`](../tools/rlaif/p1_controls.py), [`p1_controls_train.py`](../tools/rlaif/p1_controls_train.py), [`p1_controls_audit.py`](../tools/rlaif/p1_controls_audit.py) |

- **Tests.** The [installation guide](../README.md#run-the-cpu-checks) gives the CPU checks and a separate command for the focused P1 tests. Some integration tests need training dependencies and archived inputs.
