# RLAIF studies

This page records the RLAIF work on Qwen3-14B with LoRA through the December 4, 2026 snapshot. The [snapshot receipt](../results/reviews/rlaif_closeout_v1.json) records the run counts, checkpoint hashes and local evidence paths.

Paths written as `artifacts/...` point to ignored local archives.

Held-out results use paired evaluation on problems disjoint from training, scored by the exact verifier. Development screens guide method selection. Within-training diagnostics measure rollout behavior on the training pool.

## 1. Reference-free judge qualification (history)

The first plan used a frozen local judge to score each final answer without a reference. The judge received no reference solution, verifier outcome, or student reasoning. [Project reward protocol](../cmt_rl_project_plan.md#rlaif-reference-free-final-answer-judging)

- **JQ2.** The judge returned 152 valid scores for 260 scheduled observations. The other 108 were truncated because the reasoning never terminated, and all eight tuning gates failed. [JQ2 closeout](../results/reviews/judge_quality_tuning_JQ2_operational_acceptance_v1.json)
- **Capped development screen.** Qwen3.8-27B used 3,584 reasoning tokens within a 4,096-token total. All 30 observations across six groups returned scores. The screen missed the correct-class, equivalence and graded-partial gates. [Capped development result](../results/reviews/rlaif_capped_development_v1.json)

The acceptance partition was never opened. Reference-free graded judging was then replaced by AI-generated answer keys. The judge code remains in `src/cmt_rl/judge_*.py`.

## 2. AI-generated answer keys

Two local teachers, Gemma4-31B and Qwen3.8-27B, propose exact answers under a frozen agreement and abstention rule. An incorrect admitted key fails the offline audit for the entire release. During GRPO, a parsed student answer earns binary reward by matching the frozen key.

- **Canonical smoke test.** Linear systems of four equations, 22 training and 6 holdout problems, keys cross-checked with Cramer's rule. After 4 verified updates, held-out exact went from 3/12 to 4/12. This is operational evidence only. [Smoke receipt](../results/reviews/rlaif_answer_key_smoke_v1.json) · [Task search](../results/reviews/rlaif_canonical_task_search_v1.json)
- **Bosonic reproduction.**
  - Both teachers solved the 27 unit operator words. Exact composition then gave 96 training keys.
  - Replaying the archived rank-8 and rank-32 RLVR training draws gave 0 reward mismatches in each, with 1,920 draws per rank. Positive rewards were 298 and 394, matching the archive.
  - **[Held-out]** A live rank-8 RLAIF run of 120 updates scored 19/256 exact, against 8/256 for the a56 starting adapter. The difference is +4.30 points, case-bootstrap CI [−0.39, +10.16], sign-flip p = 0.25.
  - The archived RLVR rank-8 adapter scored 21/256. The reproduction minus the archive is −0.78 points, CI [−3.52, +1.17].
  - The recovered rewards matched on every archived draw. The holdout uses operator words already seen in training, which limits the scope of the reproduction.

  Local evidence is in `artifacts/rlaif-rlvr-reproduction-word-v1/`.
- **Fermionic teacher rules.** The target is a scalar coefficient of a normal-ordered expression on three fermionic modes. Qualification required at least 26/32 correct keys, zero wrong keys, and at least 22/24 sign probes explicitly rejected.

  | Rule | Result | Record |
  |---|---|---|
  | Screen, word lengths 4/6/8 | Agreement only at length 4 (7/8) | [Screen](../results/reviews/rlaif_fermionic_screen_v1.json) |
  | Length-4 confirmation, 32 problems | Gemma 29/32, Qwen 21/32. 22 agreed, 1 shared wrong. Failed coverage | [Confirmation](../results/reviews/rlaif_fermionic_length4_confirmation_v2.json) |
  | Gemma draft + Qwen verifier, 16 checks | 8 correct accepts, 7 wrong rejects, 1 unavailable | [Combined teacher](../results/reviews/rlaif_fermionic_combined_teacher_v1.json) |
  | Rule confirmation, 32 fresh problems | Draft with verifier yielded 25 correct, 0 wrong, and 7 abstentions. The screen rejected 13/16 sign probes and missed its gates | [Rule confirmation](../results/reviews/rlaif_fermionic_teacher_confirmation_v1.json) |
  | Sign regression and accept recheck | Both missed their gates | [Sign regression](../results/reviews/rlaif_fermionic_verifier_sign_regression_v1.json) and the local development archive |
  | Iterative revision | 31 correct, 1 probe falsely accepted. Failed | [Iterative](../results/reviews/rlaif_fermionic_iterative_teacher_v1.json) |
  | **Cascade, fresh validation** | **27/32 correct, 0 wrong, 5 abstain, 24/24 probes rejected. Passed** | [Fresh validation](../results/reviews/rlaif_fermionic_overnight_backstop_v1.json) |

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

## 6. 8,192-token GRPO run (interrupted, unsealed)

The rank-8, alpha-16 run started from the a56 initial policy and allowed up to 20 updates in 28 attempts. The decoder could generate 8,192 tokens and reserved 256 for the final answer. Each attempt sampled four groups of four completions. A group qualified when all its uncapped draws parsed and at least one parsed answer was correct and one was incorrect. An update required at least two qualified groups and used only qualified groups. Training masked the two injected closing tokens in the policy loss and KL. Rolling stops applied above 24 caps in four attempts or at five skips in seven attempts.

The smoke attempt took about 43 minutes and peaked at 46.9 GiB of reserved GPU memory. The adapter, optimizer state, and logits matched on reload. The run stopped on request at 6:36 p.m. ET on December 4 after 7 h 41 min. All **10 completed attempts committed updates**. The verified checkpoint is `training/attempt-010/checkpoint`. Attempt 11 retained three rollout groups before the optimizer claim. The snapshot remains unsealed and contains the evidence needed to resume from that checkpoint.

| Training measurement | Attempts 1–10 |
|---|---:|
| Exact answers | 82/160 |
| Capped completions | 16/160 |
| Parsed among uncapped | 144/144 |
| Qualified groups | 32/40 |
| Mean generated tokens per draw | 6,123 |
| Masked KL per update | 6.9×10⁻⁴ to 8.0×10⁻⁴ |

The 48-problem paired panel remains unopened. The protocol requires at least 12 verified updates before opening it. The local run is in `artifacts/rlaif-fermionic-reserved-grpo-long-v1/`, with `snapshot-stop.json` recording the stop and the hashes of the retained groups. [Snapshot receipt](../results/reviews/rlaif_closeout_v1.json)

## 7. Limits

- **Held-out fermionic results.** The direct and reserved-thinking GRPO comparisons both had confidence intervals spanning zero and used one training seed per run.
- **Decoder effects.** The reserved-thinking and 8,192-token gains are decoder effects. An RL claim requires adapter against base under the same decoder.
- **Problem family.** The two-summand family is nearly exhausted for novel problems. Fresh problems mostly share input-pair families with training.
- **Holdout composition.** The unopened reserved-thinking panel contains 24 archived holdout problems unused in the earlier reserved-thinking pilot and 24 new normalized operator-and-target groups. The new problems use familiar input-pair families.

## Reproduction and dependencies

- **Student.** Qwen3-14B at revision `40c069824f4251a91eefaf281ebe4c544efd3e18`, PEFT LoRA on `q_proj`, `k_proj`, `v_proj` and `o_proj`. Runs used one NVIDIA RTX A6000 (48 GB) with torch 2.9.1+cu128, transformers 4.57.6 and peft 0.18.1.
- **Teachers and judges.** The local Ollama teachers were `gemma4:31b` and `qwen3.8:27b-q4_K_M`. The transport entries are [`judge_ollama_transport.py`](../src/cmt_rl/judge_ollama_transport.py) and [`judge_reserved_transport.py`](../src/cmt_rl/judge_reserved_transport.py).
- **Runners.**

  | Stage | Entry points |
  |---|---|
  | Tasks and keys | [`canonical_tasks.py`](../tools/rlaif/canonical_tasks.py), [`fermionic_tasks.py`](../tools/rlaif/fermionic_tasks.py), [`fermionic_overnight_teacher.py`](../tools/rlaif/fermionic_overnight_teacher.py), [`bosonic_word_keys.py`](../tools/rlaif/bosonic_word_keys.py) |
  | Rewards and student training | [`answer_key_rewards.py`](../tools/rlaif/answer_key_rewards.py), [`answer_key_student.py`](../tools/rlaif/answer_key_student.py), [`fermionic_adapter_run.py`](../tools/rlaif/fermionic_adapter_run.py) |
  | Reserved-thinking GRPO | [`fermionic_reserved_grpo.py`](../tools/rlaif/fermionic_reserved_grpo.py), [`fermionic_reserved_grpo_balanced.py`](../tools/rlaif/fermionic_reserved_grpo_balanced.py), [`fermionic_reserved_grpo_long.py`](../tools/rlaif/fermionic_reserved_grpo_long.py) |
  | Diagnostics | [`fermionic_reserved_tail_diagnostic.py`](../tools/rlaif/fermionic_reserved_tail_diagnostic.py), [`fermionic_reserved_cap_resample.py`](../tools/rlaif/fermionic_reserved_cap_resample.py), [`fermionic_reserved_reasoning_diagnostic.py`](../tools/rlaif/fermionic_reserved_reasoning_diagnostic.py) |

- **Tests.** Run `python -m pytest tests/rlaif` in the development environment. The transport tests use a mock loopback server. Use an environment with PyTorch for the native optimizer and checkpoint tests.
- **Archived inputs.** Historical runs need the ignored model and private runtime inputs, plus the local evidence at the original paths and hashes recorded in their plans. The 8,192-token evaluation uses [`fermionic_reserved_grpo_long_eval.py`](../tools/rlaif/fermionic_reserved_grpo_long_eval.py) and the same decoder as training. The checksum manifest at `artifacts/releases/rlaif-development-archive-v1/archive-manifest.json` maps the archived exploratory files back to their original paths.
