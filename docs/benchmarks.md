# Benchmarks and evidence

How often does a model generate a complete, mathematically correct answer? Each study compares policies on the same problems with paired attempts. Different rows use different problem sets and budgets. The comparisons are meaningful within each row.

## How to read the tables

- **Exact** means the entire final answer passed the verifier. **Usable** means it was parseable and finished before the token limit. We count all attempts in the denominator.
- **Direct** decoding starts in answer mode. **Reserved** decoding lets the model reason first and sets aside space for the answer. Limits include both stages and any inserted tokens.
- **P1** denotes energy perturbation theory. The other tasks are the Schrieffer–Wolff transformation and bosonic normal ordering. See [physics and data](physics.md) for examples.
- Supervised fine-tuning (**SFT**) fits worked solutions. Direct preference optimization (**DPO**) fits preferences.
- Proximal policy optimization (**PPO**) compares a response’s reward with a learned estimate of expected reward. Group relative policy optimization (**GRPO**) compares answers to the same problem.
- In reinforcement learning with verifiable rewards (**RLVR**), a mathematical verifier supplies the reward. A low-rank adapter changes only a small set of weights. Its rank limits the dimension of the change. [Learning objectives](learning.md)

## Benchmark results

| Study | Evaluation and decoding | Base | Trained model |
|---|---|---:|---|
| [Shared SFT pilot](sft_multifamily.md#5-independent-paired-comparison) | Normal ordering, 8 problems × 1, reserved 4,096 | 0/8 | 5/8 |
| [Same SFT adapter](sft_multifamily.md#5-independent-paired-comparison) | Schrieffer–Wolff, 8 × 1, reserved 4,096 | 0/8 | 0/8 |
| [RLVR rank comparison](rlvr_experiments.md#final-rank-comparison) | Normal ordering, 32 × 8, direct 4,096 | 8/256 | Rank 8 scored 21/256, rank 32 scored 31/256 |
| [Scaled DPO](rlaif.md#11-p1-dpo-results-and-limitations) | Ordinary P1, 32 × 2, reserved 4,096 | 48/64 | Two seeds scored 45/64 and 44/64 |
| [Initial online comparison](rlaif.md#online-comparison-at-3072-tokens) | P1, 32 × 2, reserved 3,072 | 31/64 | PPO 28/64, GRPO 47/64 |
| [Prespecified validation](rlaif.md#p0-results) | Fresh P1, 128 × 2, reserved 3,072 | 132/256 | PPO 125/256, GRPO 152/256 |
| [Exploratory controls](rlaif.md#six-policy-evaluation) | Fresh P1, 128 × 2, reserved 3,072 | 133/256 | GRPO 156/256, format only 154/256 |

In the separate [P1 supervised study](sft_experiments.md#2-compare-lora-ranks-on-independently-verified-p1), base, rank 8 and rank 32 scored 0/48, 4/48 and 6/48 on new parameter groups and 0/40, 4/40 and 5/40 on structural groups. These small differences leave the effect of rank uncertain.

**Why the rows differ.** The supervised pilot used one answer per problem, so one answer changes the reported accuracy by 12.5 percentage points. The rank comparison sampled eight answers per problem. We keep repeated attempts together when estimating uncertainty because they share the same underlying calculation.

## Reasoning needs an answer budget

On 64 fresh P1 problems, the base model went from 2/128 exact at 2,048 tokens to 92/128 at 4,096. Each budget set aside 256 tokens for the answer. The shorter runs reused sampled reasoning prefixes. [Budget study](rlaif.md#fresh-p1-evaluation)

![Base exact accuracy at five budgets. Accuracy rose from zero at 1,536 tokens to 71.9 percent at 4,096.](figures/budget.png)

The controls trained with exact rewards, rewards for completing any usable answer (format only), or shuffled rewards. The within-usable shuffle permuted rewards only among parseable, uncapped responses to the same problem. In this study, if reasoning was still open at token 2,816, the decoder inserted a two-token closing sequence. This left up to 254 tokens for the model to write its answer. We then replayed the same prefixes without that intervention at the same 3,072-token cap.

[Reserved and unreserved completion rates](index.md#benchmark-results)

**All 896 unreserved generations reached the cap.** This measures completion at a fixed budget. Performance under longer native decoding remains unknown. The earlier [4,096-token inference study](p1_reserved_inference.md) used a different budget and panel.

## How stable were the gains?

The full shuffle includes every response, even malformed or capped attempts. Each permutation preserves the reward count. [Why this changes the learning signal](learning.md#why-shuffle-rewards)

![Exact accuracy for frozen policies across four distinct panels. GRPO seed 1 led base on all four. The usable shuffle changed direction.](figures/panels.png)

*Each panel contains different problems with two draws per problem. Only evaluated policies appear. The two GRPO seeds shared 29 of 48 training problems.*

GRPO seed 1 led base by 25 points in the initial comparison. On the larger validation panel the gain fell to 7.81 points, with a 95% interval of −0.78 to +16.02. The planned criterion required the lower bound to exceed zero. We conducted the subsequent studies as exploratory analyses on separate panels. When we shuffled rewards only among usable answers to each problem, the resulting policy led base by 24 answers in the follow-up and trailed it by 19 in the controls study. The original test set was kept aside and never scored.

### Online training

Each training batch contained four problems with four responses per problem. Mixed groups contain both zero and one rewards. The reference Kullback–Leibler (KL) penalty measures how far the policy moved from the frozen base on sampled actions.

![Mixed reward groups and reference KL across twelve matched updates. PPO reached a larger peak reference KL.](figures/training.png)

PPO trailed GRPO by 10.55 points on the validation panel. Its online value predictions had mean squared error 0.24915, close to the running constant’s 0.24884. These results describe the tested critic and optimizer settings. [Online comparison](rlaif.md#online-comparison-at-3072-tokens)

## Two paths to similar scores

The exploratory study used 128 fresh energy problems with two draws per policy per problem. All counts below are out of 256. [Error breakdown and paired intervals](index.md#two-paths-to-similar-scores)

| Policy | Exact | Usable | Hit token cap |
|---|---:|---:|---:|
| Frozen base | 133 | 213 | 27 |
| GRPO, seed 1 | 156 | 216 | 24 |
| GRPO, seed 2 | 141 | 211 | 23 |
| Format only | 154 | 227 | 7 |
| Shuffle among usable answers | 114 | 207 | 24 |
| Shuffle all answers | 123 | 212 | 18 |

The two primary exploratory comparisons tested format-only and fully shuffled rewards against base. The format-only run took 11 updates because one scheduled batch contained uniform rewards. The fully shuffled run took 12. [Paired differences and protocol](rlaif.md#format-and-shuffle-controls)

## Verifiable rewards for normal ordering

![Normal ordering exact counts were 8, 21 and 31 of 256 for the starting policy, rank 8 and rank 32.](figures/rank.png)

Each adapter trained for 120 updates. The comparison used eight draws on each of 32 problems and one training run per rank. Rank 32 had the highest observed count. Its Holm-adjusted paired p-value versus the starting policy was 0.094. [RLVR study](rlvr_experiments.md)

## What did not generalize

- **A large early gain shrank on fresh problems.** In a separate [fixed-budget GRPO pilot](rlaif.md#p1-fixed-budget-grpo-pilot-at-3072-tokens), two seeds averaged a 28.1-point gain on development problems. The fresh-panel gain was 1.2 points (95% interval −10.9 to +12.5). These were different fits from the later online study.
- **Lower orders improved more than complete matrices.** In a [fresh supervised diagnostic](sft_multifamily.md#6-frozen-adapter-diagnostic-with-thinking-disabled), correct zeroth- and first-order Schrieffer–Wolff matrices rose from 2 and 0 out of 16 to 12 and 14. Neither model produced a correct second-order matrix.
- **Learning preferences did not ensure correct generation.** Three [longer DPO fits](rlaif.md#final-answer-dpo-convergence-follow-up) ranked every training pair correctly. Their generated answers scored 75, 70 and 80 out of 96 against 73 for base. The intervals for all three comparisons with shuffled preferences included zero.
- **Operator transfer remained difficult.** The [fermionic adapter](rlaif.md#6-completed-8192-token-fermionic-grpo-run) scored 94/192 versus 103/192 at 8,192 tokens. On a separate [bosonic structural test](rlaif.md#7-bosonic-training-across-multiple-seeds), all policies scored 0/320.
- **Scoring rules mattered outside physics too.** On [table correction](rlaif.md#9-totto-factual-correction), DPO scored 172/200 versus 173/200 for base. On [linear systems](rlaif.md#10-linear-system-dpo-results-and-limitations) both DPO seeds scored 0/768 under strict short-answer scoring. Longer generations often ended in a correct vector, but the original strict score remained zero.

These experiments cover one base model and a small number of training seeds. Paired intervals quantify variation across sampled problems for fixed checkpoints. They do not measure how much a fresh training run would vary. The public aggregates support figure regeneration. Some training data and historical runners remain private.

## Research adapters

Both low-rank (LoRA) adapters require [Qwen3-14B](https://huggingface.co/Qwen/Qwen3-14B/tree/40c069824f4251a91eefaf281ebe4c544efd3e18). Each model card includes a standalone inference example. The examples pin the original weight revisions shown below.

- [RLVR](https://huggingface.co/RenormalizationTech/Qwen3-14B-CMT-RLVR) · Rank 32 trained for 120 updates on bosonic normal ordering with verifier rewards.
  [`3a1692bfbd5ecf4096ff17db498d6f7304dda814`](https://huggingface.co/RenormalizationTech/Qwen3-14B-CMT-RLVR/tree/3a1692bfbd5ecf4096ff17db498d6f7304dda814)
- [AI feedback (RLAIF)](https://huggingface.co/RenormalizationTech/Qwen3-14B-CMT-RLAIF) · Rank 8 trained for 12 GRPO updates on perturbation problems selected by teacher agreement and checked against exact references (seed 1). Use reserved decoding for the reported setting.
  [`bbb78bc8a167dec51cf1d9d6144c336babc9809a`](https://huggingface.co/RenormalizationTech/Qwen3-14B-CMT-RLAIF/tree/bbb78bc8a167dec51cf1d9d6144c336babc9809a)

## Reproduce the figures

Download the [exact counts](figures/results.csv), [paired comparisons](figures/contrasts.csv) and [training statistics](figures/training.csv). Each row includes a SHA-256 reference to its source record. The rank and token-budget plots use published historical tables. The transition plot reads the [paired counts](rlaif.md#paired-response-transitions). Run these commands from the repository root in a Python 3.13 environment.

```bash
python -m pip install matplotlib==3.10.8
python tools/report/figures.py
```

The [repository guide](../README.md) covers installation and CPU checks. The [figure data exporter](../tools/report/export.py) requires private experiment receipts. Historical GPU replays also depend on local prompts, checkpoints and archived runtime code. The public plots regenerate from aggregate data alone.
