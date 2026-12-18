# Reinforcement learning for condensed-matter physics

How can we tell whether reinforcement learning helps a language model apply physics to a new problem? We study calculations whose answers can be checked exactly, from virtual energy shifts to the operator algebra of a single bosonic mode.

Reinforcement learning changes which solutions a model is likely to produce by rewarding the outcomes of its own attempts. For Qwen3-14B, a successful attempt requires both a correct calculation and a complete answer. We vary what earns a reward to separate these contributions. The [theoretical overview](theory.md) develops this idea through a statistical ensemble of possible solutions.

## One virtual transition

Consider two unperturbed levels at 0 and 2 with a weak coupling λ between them. How does the lower energy change? The perturbation has no diagonal term, so the linear shift vanishes. A virtual transition to the upper level and back lowers the energy at second order.

$$
H=\begin{pmatrix}0&\lambda\\\lambda&2\end{pmatrix},\qquad E_-(\lambda)=-\frac{\lambda^2}{2}+O(\lambda^4)
$$

The model must return **(0, 0, −½)**. A sign error loses the point. So does reaching the token limit before writing the final answer. This two-level example comes from the prompt bundled with the released RLAIF adapter. The main evaluations used four levels and complex couplings.

> **Main finding.** On 128 fresh perturbation problems with two attempts each, training on exact answers gave 156 correct responses, rewarding any usable answer gave 154, and the frozen model gave 133. The two trained models improved on different kinds of errors. The data leave the additional benefit of rewarding mathematical correctness uncertain.

## What we trained on

Both released adapters started directly from Qwen3-14B and trained on **project-generated physics problems**. We sampled rational parameters or operator words with fixed random seeds and checked the answers independently. CMPhysBench supplied a small supervised training check. The 50 corrected CMT-Benchmark questions stayed outside training and tuning.

| Physics task | What the model had to calculate |
|---|---|
| [Energy perturbation theory (P1)](physics.md#energy-perturbation-theory) | Three exact coefficients for a single level, including the sum over virtual transitions |
| [Schrieffer–Wolff transformation](physics.md#schriefferwolff-transformation) | Three matrices for a two-state effective Hamiltonian through second order |
| [Bosonic normal ordering](physics.md#bosonic-normal-ordering) | A complete polynomial including every commutator contribution |

[Physics and data](physics.md) gives worked examples, the sampling rules and independent checks. [Learning and rewards](learning.md) derives the training objectives and shows how an answer changes the probability of future responses.

We compared supervised fine-tuning (SFT) on worked solutions, direct preference optimization (DPO) on pairs of answers, and reinforcement learning on newly sampled solutions. Proximal policy optimization (PPO) learned to predict success from a partial response. Group relative policy optimization (GRPO) compared four answers to the same problem.

**Where feedback came from.** In reinforcement learning with verifiable rewards (RLVR), an exact calculation graded normal ordering. In the later perturbation study with AI feedback (RLAIF), teacher agreement selected 96 eligible problems from 106 candidates. All 96 keys matched independently computed references. The released GRPO run trained on 48 of them with exact binary rewards. [Teacher protocol](learning.md#how-the-reward-was-constructed)

## Benchmark results

Read each row as a paired comparison on its own problems. **Exact** counts correct responses out of all attempts. A **usable** response finished within the allowed budget and parsed successfully, even if the mathematics was wrong. The token limit includes reasoning and the final answer. Reserved decoding sets aside space for the answer.

| Study | Evaluation and decoding | Base | Trained model |
|---|---|---:|---|
| [Shared SFT pilot](sft_multifamily.md#5-independent-paired-comparison) | Normal ordering, 8 problems × 1, reserved 4,096 | 0/8 | 5/8 |
| [Same SFT adapter](sft_multifamily.md#5-independent-paired-comparison) | Schrieffer–Wolff, 8 × 1, reserved 4,096 | 0/8 | 0/8 |
| [RLVR rank comparison](rlvr_experiments.md#final-rank-comparison) | Normal ordering, 32 × 8, direct 4,096 | 8/256 | Rank 8 scored 21/256, rank 32 scored 31/256 |
| [Scaled DPO](rlaif.md#11-p1-dpo-closeout) | Ordinary P1, 32 × 2, reserved 4,096 | 48/64 | Two seeds scored 45/64 and 44/64 |
| [Initial online comparison](rlaif.md#online-comparison-at-3072-tokens) | P1, 32 × 2, reserved 3,072 | 31/64 | PPO 28/64, GRPO 47/64 |
| [Prespecified validation](rlaif.md#p0-results) | Fresh P1, 128 × 2, reserved 3,072 | 132/256 | PPO 125/256, GRPO 152/256 |
| [Exploratory controls](rlaif.md#six-policy-evaluation) | Fresh P1, 128 × 2, reserved 3,072 | 133/256 | GRPO 156/256, format only 154/256 |

In the separate [P1 supervised study](sft_experiments.md#2-compare-lora-ranks-on-independently-verified-p1), base, rank 8 and rank 32 scored 0/48, 4/48 and 6/48 on new parameter groups and 0/40, 4/40 and 5/40 on structural groups. These small differences leave the effect of rank uncertain.

**Why the rows differ.** The supervised pilot used one answer per problem, so one answer changes the reported accuracy by 12.5 percentage points. The rank comparison sampled eight answers per problem. We keep repeated attempts together when estimating uncertainty because they share the same underlying calculation.

## Reasoning needs an answer budget

On 64 fresh P1 problems, the base model went from 2/128 exact at 2,048 tokens to 92/128 at 4,096. Each budget set aside 256 tokens for the answer. The shorter runs reused sampled reasoning prefixes. [Budget study](rlaif.md#fresh-p1-evaluation)

![Base exact accuracy at five budgets. Accuracy rose from zero at 1,536 tokens to 71.9 percent at 4,096.](figures/budget.png)

In the later controls study, if reasoning was still open at token 2,816, the decoder inserted a two-token closing sequence. This left up to 254 tokens for the model to write its answer. We then replayed the same prefixes without that intervention at the same 3,072-token cap.

![All unreserved responses hit the cap. Reserved generation produced usable answers for more than 80 percent of draws for each policy.](figures/reservation.png)

*Base, GRPO seed 1 and the within-usable shuffle each had 256 paired draws. The format-only check used the first 64 problems, 128 draws.*

**All 896 unreserved generations reached the cap.** This measures completion at a fixed budget. Performance under longer native decoding remains unknown. The earlier [4,096-token inference study](p1_reserved_inference.md) used a different budget and panel.

## How stable were the gains?

![Exact accuracy for frozen policies across four distinct panels. GRPO seed 1 led base on all four. The usable shuffle changed direction.](figures/panels.png)

*Each panel contains different problems with two draws per problem. Only evaluated policies appear. The two GRPO seeds shared 29 of 48 training problems.*

GRPO seed 1 led base by 25 points in the initial comparison. On the larger validation panel the gain fell to 7.81 points, with a 95% interval of −0.78 to +16.02. The planned criterion required the lower bound to exceed zero. We conducted the subsequent studies as exploratory analyses on separate panels. When we shuffled rewards only among usable answers to each problem, the resulting policy led base by 24 answers in the follow-up and trailed it by 19 in the controls study. The original test set was kept aside and never scored.

### Online training

Each arm sampled four responses for each of four problems per batch. Mixed groups contain both zero and one rewards. Reference KL measures how far the policy moved from the frozen base on sampled actions.

![Mixed reward groups and reference KL across twelve matched updates. PPO reached a larger peak reference KL.](figures/training.png)

PPO trailed GRPO by 10.55 points on the validation panel. Its online value predictions had mean squared error 0.24915, close to the running constant’s 0.24884. These results describe the tested critic and optimizer settings. [Online comparison](rlaif.md#online-comparison-at-3072-tokens)

## Two paths to similar scores

On 128 fresh energy perturbation problems, GRPO trained on exact answers solved **156 of 256 draws**. Rewarding any complete, parseable answer yielded **154**. The base model solved **133**. Those totals hide a difference in how the models improved.

| Policy | Exact | Usable | Hit token cap |
|---|---:|---:|---:|
| Frozen base | 133 | 213 | 27 |
| GRPO, seed 1 | 156 | 216 | 24 |
| GRPO, seed 2 | 141 | 211 | 23 |
| Format only | 154 | 227 | 7 |
| Shuffle among usable answers | 114 | 207 | 24 |
| Shuffle all answers | 123 | 212 | 18 |

![Net changes in exact answers versus base by failure type. GRPO seed 1 gained 18 from usable wrong answers and format only gained 5.](figures/transitions.png)

For each paired draw, we counted gains from a base error to an exact answer and subtracted losses in the reverse direction. **16 of the 21 net gains** for format-only training involved a capped or malformed answer. For GRPO seed 1, **18 of 23 net gains** occurred where both answers were usable. This descriptive breakdown suggests different routes to the same score. It cannot isolate the cause of improvement.

![Eight paired differences in exact accuracy. Format only gained 8.20 points over base, while GRPO seed 1 led format only by 0.78 points.](figures/effects.png)

*The two primary exploratory contrasts compare format only and full shuffle with base. Horizontal lines show pointwise 95% intervals from 10,000 whole-problem bootstrap samples. Usable shuffle permutes rewards among parsed, uncapped responses within a problem.*

The matched GRPO advantage over format only ranged from −7.42 to +8.98 percentage points in the paired interval. That leaves the additional value of mathematical supervision uncertain. Format only made 11 updates because one entire batch had uniform rewards. Full shuffle made 12. [Reward controls and evaluation](rlaif.md#format-and-shuffle-controls)

## Verifiable rewards for normal ordering

![Normal ordering exact counts were 8, 21 and 31 of 256 for the starting policy, rank 8 and rank 32.](figures/rank.png)

Each adapter trained for 120 updates. The comparison used eight draws on each of 32 problems and one training run per rank. Rank 32 had the highest observed count. Its Holm-adjusted paired p-value versus the starting policy was 0.094. [RLVR study](rlvr_experiments.md)

## What did not generalize

- **A large early gain shrank on fresh problems.** In a separate [fixed-budget GRPO pilot](rlaif.md#p1-fixed-budget-grpo-pilot-at-3072-tokens), two seeds averaged a 28.1-point gain on development problems. The fresh-panel gain was 1.2 points (95% interval −10.9 to +12.5). These were different fits from the later online study.
- **Lower orders improved more than complete matrices.** In a [fresh supervised diagnostic](sft_multifamily.md#6-frozen-adapter-diagnostic-with-thinking-disabled), correct zeroth- and first-order Schrieffer–Wolff matrices rose from 2 and 0 out of 16 to 12 and 14. Neither model produced a correct second-order matrix.
- **Learning preferences did not ensure correct generation.** Three [longer DPO fits](rlaif.md#final-answer-dpo-convergence-follow-up) ranked every training pair correctly. Their generated answers scored 75, 70 and 80 out of 96 against 73 for base. The intervals for all three comparisons with shuffled preferences included zero.
- **Operator transfer remained difficult.** The [fermionic adapter](rlaif.md#6-completed-8192-token-fermionic-grpo-run) scored 94/192 versus 103/192 at 8,192 tokens. On a separate [bosonic structural test](rlaif.md#7-bosonic-multi-seed-campaign-and-audited-key-closeout), all policies scored 0/320.
- **Scoring rules mattered outside physics too.** On [table correction](rlaif.md#9-totto-factual-correction), DPO scored 172/200 versus 173/200 for base. On [linear systems](rlaif.md#10-linear-system-dpo-closeout) both DPO seeds scored 0/768 under strict short-answer scoring. Longer generations often ended in a correct vector, but the original strict score remained zero.

These experiments cover one base model and a small number of training seeds. Paired intervals quantify variation across sampled problems for fixed checkpoints. They do not measure how much a fresh training run would vary. The public aggregates support figure regeneration. Some training data and historical runners remain private.

## Research adapters

Both LoRA adapters require [Qwen3-14B](https://huggingface.co/Qwen/Qwen3-14B/tree/40c069824f4251a91eefaf281ebe4c544efd3e18). Each model card includes a standalone inference example. The examples pin the original weight revisions shown below.

- [RLVR](https://huggingface.co/RenormalizationTech/Qwen3-14B-CMT-RLVR) · Rank 32 trained for 120 updates on bosonic normal ordering with verifier rewards.
  [`3a1692bfbd5ecf4096ff17db498d6f7304dda814`](https://huggingface.co/RenormalizationTech/Qwen3-14B-CMT-RLVR/tree/3a1692bfbd5ecf4096ff17db498d6f7304dda814)
- [RLAIF](https://huggingface.co/RenormalizationTech/Qwen3-14B-CMT-RLAIF) · Rank 8 trained for 12 GRPO updates on perturbation problems selected by teacher agreement and checked against exact references (seed 1). Use reserved decoding for the reported setting.
  [`bbb78bc8a167dec51cf1d9d6144c336babc9809a`](https://huggingface.co/RenormalizationTech/Qwen3-14B-CMT-RLAIF/tree/bbb78bc8a167dec51cf1d9d6144c336babc9809a)

## Reproduce the figures

Download the [exact counts](figures/results.csv), [paired comparisons](figures/contrasts.csv) and [training statistics](figures/training.csv). Each row includes a SHA-256 reference to its source receipt. The rank and token-budget plots use published historical tables. The transition plot reads the [paired counts](rlaif.md#paired-response-transitions). Run these commands from the repository root in a Python 3.13 environment.

```bash
python -m pip install matplotlib==3.10.8
python tools/report/figures.py
```

The [repository guide](../README.md) covers installation and CPU checks. The [figure data exporter](../tools/report/export.py) requires private experiment receipts. Historical GPU replays also depend on local prompts, checkpoints and archived runtime code. The public plots regenerate from aggregate data alone.
