# RLAIF studies

**P1 status.** The [3,072-token GRPO gain did not replicate](#fresh-p1-evaluation). The original holdout remains sealed. The [offline value probe](#13-p1-ppo-feasibility) is complete. Online PPO has yet to start.

Earlier studies cover [physics](#2-ai-generated-answer-keys), [ToTTo](#9-totto-factual-correction), [linear systems](#10-linear-system-dpo-closeout) and [P1 DPO](#11-p1-dpo-closeout). The December 4 snapshot predates the completed physics runs. Paths under `artifacts/` refer to private local files.

Held-out results use paired evaluation on problems disjoint from training, scored by the exact verifier. Development screens guide method selection. Within-training diagnostics measure rollout behavior on the training pool.

## 1. Reference-free judge qualification (history)

The first plan used a frozen local judge to score each final answer without a reference. The judge received no reference solution, verifier outcome, or student reasoning. [Project reward protocol](../cmt_rl_project_plan.md#rlaif-reference-free-final-answer-judging)

- **JQ2.** The judge returned 152 valid scores for 260 scheduled observations. The other 108 were truncated because the reasoning never terminated, and all eight tuning gates failed.
- **Capped development screen.** Qwen3.8-27B used 3,584 reasoning tokens within a 4,096-token total. All 30 observations across six groups returned scores. The screen missed the correct-class, equivalence and graded-partial gates.

The acceptance partition was never opened. Reference-free graded judging was then replaced by AI-generated answer keys. The judge code remains in `src/cmt_rl/judge_*.py`.

## 2. AI-generated answer keys

Two local teachers, Gemma4-31B and Qwen3.8-27B, propose exact answers under a frozen agreement and abstention rule. An incorrect admitted key fails the offline audit for the entire release. During GRPO, a parsed student answer earns binary reward by matching the frozen key.

- **Canonical smoke test.** Linear systems of four equations, 22 training and 6 holdout problems, keys cross-checked with Cramer's rule. After 4 verified updates, held-out exact went from 3/12 to 4/12. This is operational evidence only.
- **Bosonic reproduction.**
  - Both teachers solved the 27 unit operator words. Exact composition then gave 96 training keys.
  - Replaying the archived rank-8 and rank-32 RLVR training draws gave 0 reward mismatches in each, with 1,920 draws per rank. Positive rewards were 298 and 394, matching the archive.
  - **[Held-out]** A live rank-8 RLAIF run of 120 updates scored 19/256 exact, against 8/256 for the a56 starting adapter. The difference is +4.30 points, case-bootstrap CI [−0.39, +10.16], sign-flip p = 0.25.
  - The archived RLVR rank-8 adapter scored 21/256. The reproduction minus the archive is −0.78 points, CI [−3.52, +1.17].
  - The recovered rewards matched on every archived draw. The holdout uses operator words already seen in training, which limits the scope of the reproduction.

  Local evidence is in `artifacts/rlaif-rlvr-reproduction-word-v1/`.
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

  Local evidence is in `artifacts/rlaif-fermionic-adapter-24-v1/`.
- **[Development] Supervised warm starts** (24 problems × 4 draws, direct mode). None passed its gate.
  - The base scored 8/96, the two-family SFT adapter scored 3/96, and the CMPhysBench SFT adapter scored 0/96 with 87 zero answers.
  - Targeted SFT used 36 examples, rank 8, and one pass. It scored 3/96, with zero answers down from 48 to 23.

  Local evidence is in `artifacts/rlaif-fermionic-warmstart-12h-v1/`.
- **[Development] Transfer from the bosonic RLVR rank-32 adapter.** Both the adapter and base scored 3/128, with three paired gains and three losses. Local evidence is in `artifacts/rlaif-fermionic-transfer-dev-v1/`.
- **[Development] Reserved thinking.** The decoder used 4,096 total tokens and closed an open reasoning block at token 3,840.
  - The base scored 31/96 exact on the development set, with 27 caps.
  - Forcing a final answer onto the 27 capped draws produced 26 parses and 0 correct answers.
  - On 32 fresh verified problems × 4 draws, base reserved thinking scored **52/128**, against 13/128 direct. It produced 11/32 mixed-correctness groups, capped 43/128 draws, and parsed 84/85 uncapped completions. The two settings generated 492,628 and 149,122 tokens respectively.
  - An occupation-state prompt scored 5/128 and failed every gate.
  - The comparison used the base student with different decoding settings.

  Local evidence is in `artifacts/rlaif-fermionic-warmstart-12h-v1/reasoning-development/`, `artifacts/rlaif-fermionic-final-prefill-diagnostic-v1/` and `artifacts/rlaif-fermionic-method-12h-v1/`.

## 4. Reserved-thinking GRPO at 4,096 tokens

The common settings were rank 8, alpha 16, four groups of four sampled completions per attempt, a 256-token answer reserve, zero reward on capped draws, and a KL ceiling of 0.1.

- **[Held-out, operational] Pilot.** 4/4 updates committed in 83.6 min. On 24 of the original 48 holdout problems × 4 draws, the base scored 35/96 and the adapter scored 34/96, with CI [−15.6, +14.6] points. The base capped 31 draws and the adapter capped 34. Those 24 problems are now development data. Local evidence is in `artifacts/rlaif-fermionic-reserved-grpo-v1/` and `artifacts/rlaif-fermionic-reserved-grpo-eval-v1/`.
- **[Within-training] 18-hour run.** It stopped after 2 attempts with 0 updates. The batches had 9/16 and 12/16 caps, and the frozen rule stopped the run after two consecutive batches over 8/16.
  - The **answer-tail test** used the same 32 cached prefixes. Extending the answer reserve to 512 recovered one correct answer among the 21 original caps. Prefilling `<final>` recovered zero correct answers.
  - In the **fresh-seed resample**, the same eight problems capped 21/32 again. Eight other training problems capped 12/32.

    The repeat suggests that problem mix contributed to the opening cap rate in this small screen.

  Local evidence is in `artifacts/rlaif-fermionic-reserved-grpo-18h-v1/`.
- **[Within-training] Balanced-order run.** 7 updates committed over 12 attempts in 4 h 54 min. It stopped under the rolling-skip rule (at least 5 skips in 7 attempts), with final checkpoint attempt-010. The held-out panel stayed sealed, because 7 is below the minimum of 12 updates.
  - 73/192 draws capped, and four mixed-correctness groups were discarded across three batches that failed only the cap gate.
  - KL after each update was about 8×10⁻⁴.

  Local evidence is in `artifacts/rlaif-fermionic-reserved-grpo-balanced-v1/training/`.

## 5. Longer reasoning budget (inference only, within-training)

The same cached 3,840-token base prefixes on eight training problems were continued to an 8,192-token total, with 256 reserved and a forced close at 7,936. Exact answers rose from 11/32 to 23/32, caps fell from 14/32 to 2/32, and 10 previously capped answers became correct. Six problems improved and two tied. The diagnostic took 39 minutes. Half the problems came from a known high-cap group, so the effect size applies to this sample. Local evidence is in `artifacts/rlaif-fermionic-reserved-grpo-balanced-v1/reasoning-diagnostic/`.

## 6. Completed 8,192-token fermionic GRPO run

The rank-8, alpha-16 run started from the a56 initial policy and allowed up to 20 updates in 28 attempts. The decoder could generate 8,192 tokens and reserved 256 for the final answer. Each attempt sampled four groups of four completions. A group qualified when all its uncapped draws parsed and at least one parsed answer was correct and one was incorrect. An update required at least two qualified groups and used only qualified groups. Training masked the two injected closing tokens in the policy loss and KL. Rolling stops applied above 24 caps in four attempts or at five skips in seven attempts.

The smoke attempt took about 43 minutes and peaked at 46.9 GiB of reserved GPU memory. The adapter, optimizer state, and logits matched on reload. The December 4 interruption saved 10 verified updates and three rollout groups from attempt 11. The resumed run reached its planned cap of 20 updates in 21 attempts and sealed at `training/attempt-021/checkpoint`.

| Training measurement | Attempts 1–10 |
|---|---:|
| Exact answers | 82/160 |
| Capped completions | 16/160 |
| Parsed among uncapped | 144/144 |
| Qualified groups | 32/40 |
| Mean generated tokens per draw | 6,123 |
| Masked KL per update | 6.9×10⁻⁴ to 8.0×10⁻⁴ |

The completed paired evaluation used the same 8,192-token decoder for both policies on 48 problems with four draws each. The adapter scored 94/192 exact and the starting policy scored 103/192, a change of −4.69 percentage points with a 95% case-bootstrap interval of [−14.06, +4.17] points. Eight of the nine fewer correct answers came from the new-operator cohort.

## 7. Bosonic multi-seed campaign and audited-key closeout

Five rank-8 runs completed 120 updates each on the same 96 training problems. A shared single-GPU runner used a matched verifier and audited-key pair at seed A, a matched audited-key and format-only pair at seed B, and an independent audited-key run at seed C. The two exact scorers agreed on all 9,600 saved training draws. The direct-decoding holdout used eight draws per problem with 60 ordinary and 40 structural problems.

| Policy | Ordinary exact | Ordinary parsed | Structural exact |
|---|---:|---:|---:|
| Starting policy | 6/480 | 195/480 | 0/320 |
| RLVR, seed A | 18/480 | 394/480 | 0/320 |
| Audited keys, seed A | 24/480 | 412/480 | 0/320 |
| Audited keys, seed B | 15/480 | 365/480 | 0/320 |
| Format-only, seed B | 12/480 | 452/480 | 0/320 |
| Audited keys, seed C | 20/480 | 388/480 | 0/320 |

Mean ordinary exact accuracy across the three key seeds rose from 1.25% to 4.10%, a gain of 2.85 percentage points with a 95% case-bootstrap interval of [−0.49, +7.29] points. The matched correctness-versus-format gain was 0.625 points with an interval of [−0.42, +2.29]. The structural cohort covers four unseen operator-word types. [Campaign runner](../tools/rlaif/bosonic_seed_campaign.py)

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

In a post-hoc comparison of fixed alternatives, base already favored the correct sentence on 98/100 cases. DPO increased the mean correct-versus-wrong log-probability margin by 0.70 nats (shuffled, 0.04), with 98/100 favored in every arm. Of the 27 base generation misses, 10 copied the draft, 13 failed formatting or preservation, and four substituted another wrong value. Training on actual student errors is the next hypothesis and requires a fresh holdout for confirmation. The 20-hour campaign remained gated.

## 10. Linear-system DPO closeout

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

## 11. P1 DPO closeout

P1 generation used the [reserved-answer policy](p1_reserved_inference.md).

Qwen3.8-27B and Gemma4-31B independently solved each public four-level perturbation problem, exchanged worksheets, and revised once. They admitted a rational triple only on exact agreement. On the fresh 32-problem teacher audit, correct agreements rose from 27 to 29 after revision, with zero wrong admissions. The user accepted 29 as sufficient coverage for the pilot after seeing the audit. The original 31-of-32 threshold and its result remain in the receipt. Model agreement supplied the training keys. The exact verifier scored teacher qualification and final evaluation.

The 12-pair, three-update pilot scored 21/24 exact, versus 18/24 for base and 17/24 for shuffled labels. In a separate 16-pair development check disjoint from that fit and evaluation, the pilot DPO adapter increased the correct-minus-wrong content log-probability margin by 0.242 nats against shuffled, with increases on 10 pairs. All three models ranked the correct answer first on 6/16 pairs.

The scaled study sampled three base responses per problem on 128 new ordinary P1 groups. Fifty-eight groups had distinct parseable answers, and the teachers agreed on 55 keys that all passed the verifier audit. Each matched fit used 64 pairs (53 new and 11 from the pilot), rank 8, one pass, 16 updates, learning rate `5e-6`, and DPO beta 0.1. Training scored canonical final blocks after the native reasoning close. The generation comparison used matched 4,096-token reserved-thinking decoding and an independent exact verifier on 48 untouched groups, with two draws per group.

| Policy | Ordinary full exact | Ordinary exact e₂ | Ordinary parsed | Ordinary capped | Interior full exact | Cancellation full exact |
|---|---:|---:|---:|---:|---:|---:|
| Base | 48/64 | 49/64 | 60/64 | 3/64 | 13/16 | 11/16 |
| DPO, seed 960733 | 45/64 | 46/64 | 57/64 | 6/64 | 14/16 | 14/16 |
| Shuffled, seed 960733 | 47/64 | 47/64 | 57/64 | 5/64 | 10/16 | 11/16 |
| DPO, seed 961211 | 44/64 | 44/64 | 58/64 | 3/64 | 13/16 | 13/16 |
| Shuffled, seed 961211 | 50/64 | 51/64 | 60/64 | 4/64 | 10/16 | 7/16 |

The ordinary full-exact gain from the pilot did not repeat. Pooled DPO minus shuffled was −6.25 percentage points for full exact and exact e₂, with paired case-bootstrap intervals of [−16.4, +3.9] points. Full exact versus base was −5.5 points [−16.4, +5.5]. Both structural panels favored DPO over their shuffled controls. Comparisons against base were uncertain on eight groups per structure. The scaled study closes this offline DPO campaign at the tested settings.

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

## 13. P1 PPO feasibility

The [offline value probe](../tools/rlaif/p1_ppo_value.py) uses 768 logged training draws from both evolving GRPO policies. A ridge regression predicts terminal reward from frozen base hidden states at the prompt and after 704, 1,408, 2,112 and 2,816 reasoning tokens. Six folds keep all eight draws for each problem together. We require both upper 95% bounds on the paired mean squared error differences to fall below zero before recommending a live smoke test.

**The probe met the prespecified average error criteria.** Across 96 held-out problems (402 exact draws out of 768), mean squared error was 0.2427 versus 0.2497 for the training-fold mean (difference −0.0070, 95% interval −0.0107 to −0.0032) and 0.3171 for the other three draws (−0.0745, −0.0963 to −0.0525). Prediction error was lowest late in reasoning. At 704 and 1,408 tokens it exceeded the constant baseline. The reduction relative to the constant was only 2.8%. Averaging just three binary rewards gives a noisy comparison. This off-policy result supports a two-update test per arm. Policy improvement remains untested.

**Question.** Can a learned value baseline improve online training on P1 relative to GRPO? The two completed label pools contain 96 distinct agreed keys. Use exact match to the full rational triple as a binary terminal reward, with zero for a malformed or capped response. A teacher abstention leaves a problem outside the keyed training pool. Keep the exact physics verifier for independent evaluation. Record both teacher key coverage and the proportion of sampled groups with mixed rewards.

1. **Prepare online rollouts.** Capture the exact token IDs and behavior log probabilities after top-k and top-p filtering on fresh smoke rollouts before using them in PPO updates.
2. **Run a two-update smoke per arm.** Compare shared-backbone PPO with reserved-thinking GRPO, starting both from the base model and using the same 3,072-token decoder, prompts, rollout counts, LoRA configuration, and reference KL. Mask the injected reasoning-close tokens in both training objectives. Use a lightweight detached value head for PPO and verify peak memory, finite losses and gradients, clipping and KL telemetry, and checkpoint reload before committing a longer run.
3. **Scale the online comparison if it is viable.** Start with one matched seed and a fixed rollout budget of up to 12 batches per arm. Report update and token counts alongside reward variation, parsing, and truncation. Use fresh groups for the final paired evaluation of exact triples and exact e₂. Keep structural comparisons secondary and start a second matched seed only if the first run merits replication.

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

- **Tests.** Run `python -m pytest tests/rlaif` in the development environment. The transport tests use a mock loopback server. Use an environment with PyTorch for the native optimizer and checkpoint tests.
- **P1 evidence.** The [budget generator](../tools/rlaif/p1_budget_generate.py) and [value probe](../tools/rlaif/p1_ppo_value.py) require private inputs under `artifacts/rlaif-p1-qualification-v1/ensemble-v1/`. The fixed-budget trainer, fresh evaluation and curve scripts remain in `grpo-fixed3072-v1/`, `grpo-fresh-v1/` and `grpo-curve-v1/` there. The local receipts contain the hashes behind the reported scores. The bosonic campaign verifies the exact bytes of its runner before replay.
- **Archived inputs.** Historical runs need the ignored model and private runtime inputs, plus the local evidence at the original paths and hashes recorded in their plans. The 8,192-token evaluation uses [`fermionic_reserved_grpo_long_eval.py`](../tools/rlaif/fermionic_reserved_grpo_long_eval.py) and the same decoder as training. The checksum manifest at `artifacts/releases/rlaif-development-archive-v1/archive-manifest.json` maps the archived exploratory files back to their original paths.
- **ToTTo replay.** The DPO evaluator takes `score artifacts/rlaif-totto-correction-dpo-v1 artifacts/rlaif-totto-correction-v1` in the training environment. Restore old lookup diagnostics and the unused GRPO smoke runner by original path from `artifacts/releases/rlaif-totto-exploratory-archive-v1/archive-manifest.json` if needed.
- **Linear-system replay.** The one-off repair dataset builder and original receipt remain local. Run `python -m tools.rlaif.linear_rlaif_campaign_eval compare` with the absolute paths to `artifacts/rlaif-linear-located-v1` and its `offline-recovery-v1` directory. The local run root retains `run-offline-recovery.py` and `diagnostics/score-heldout-pairs.py`. The archive manifest at `artifacts/releases/rlaif-linear-exploratory-archive-v1/archive-manifest.json` indexes the superseded scripts and scratch logs by original path and hash.
