# Reinforcement learning for condensed-matter physics

How much of a language model’s gain in exact answers comes from learning the mathematics, and how much comes from finishing a usable answer? We studied Qwen3-14B on three physics tasks with low-rank adapters and an independent mathematical verifier.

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

## How the study works

1. **Generate problems.** We vary finite Hamiltonians and operator expressions, keeping related problems together when splitting the data.
2. **Sample solutions.** A frozen Qwen3-14B model or a LoRA adapter produces several candidate answers per problem.
3. **Assign rewards.** Depending on the study, an exact verifier checks the answer, or the response is compared with a key agreed on by two independent AI teachers. The controls modify this assignment.
4. **Update the adapter.** GRPO compares returns within each problem. Our PPO implementation subtracts a learned value estimate. Both online arms used the same clipped actor objective.
5. **Evaluate independently.** An exact verifier grades final mathematical content. Unparseable and truncated responses count as failures. Pairing retains the problem and draw seeds across models.

| Task | Required answer | Main challenge |
|---|---|---|
| Energy perturbation theory (P1) | Exact coefficients through second order | Rational arithmetic and timely completion |
| Schrieffer–Wolff transformation | Matrices through second order | Second-order matrix entries |
| Bosonic normal ordering | Complete operator polynomial | Commutators and coefficient collection |

Supervised fine-tuning improved normal ordering in small paired evaluations. On Schrieffer–Wolff problems, the adapter improved lower orders while the full answer remained incorrect on all 16 fresh non-thinking cases. [Supervised studies](sft_experiments.md) · [Two-family pilot](sft_multifamily.md)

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

GRPO seed 1 led base by 25 points in the initial comparison. On the larger validation panel the gain fell to 7.81 points, with a 95% interval of −0.78 to +16.02. This missed the planned advancement criterion. We conducted the subsequent studies as exploratory analyses on separate panels. The within-usable shuffle led base by 24 answers in the follow-up and trailed it by 19 in the controls study. The original holdout remains sealed.

### Online training

Each arm sampled four responses for each of four problems per batch. Mixed groups contain both zero and one rewards. Reference KL measures how far the policy moved from the frozen base on sampled actions.

![Mixed reward groups and reference KL across twelve matched updates. PPO reached a larger peak reference KL.](figures/training.png)

PPO trailed GRPO by 10.55 points on the validation panel. Its online value predictions had mean squared error 0.24915, close to the running constant’s 0.24884. These results describe the tested critic and optimizer settings. [Online comparison](rlaif.md#online-comparison-at-3072-tokens)

## Verifiable rewards for normal ordering

![Normal ordering exact counts were 8, 21 and 31 of 256 for the starting policy, rank 8 and rank 32.](figures/rank.png)

Each adapter trained for 120 updates. The comparison used eight draws on each of 32 problems and one training run per rank. Rank 32 had the highest observed count. Its Holm-adjusted paired p-value versus the starting policy was 0.094. [RLVR study](rlvr_experiments.md)

## Research adapters

Both LoRA adapters require [Qwen3-14B](https://huggingface.co/Qwen/Qwen3-14B/tree/40c069824f4251a91eefaf281ebe4c544efd3e18). Each model card includes a standalone inference example. Set `ADAPTER_REVISION` to the full commit below.

- [RLVR](https://huggingface.co/RenormalizationTech/Qwen3-14B-CMT-RLVR) · Rank 32 trained for 120 updates on bosonic normal ordering with verifier rewards.
  [`3a1692bfbd5ecf4096ff17db498d6f7304dda814`](https://huggingface.co/RenormalizationTech/Qwen3-14B-CMT-RLVR/tree/3a1692bfbd5ecf4096ff17db498d6f7304dda814)
- [RLAIF](https://huggingface.co/RenormalizationTech/Qwen3-14B-CMT-RLAIF) · Rank 8 trained for 12 GRPO updates on perturbation problems with teacher-agreed keys (seed 1). Use reserved decoding for the reported setting.
  [`bbb78bc8a167dec51cf1d9d6144c336babc9809a`](https://huggingface.co/RenormalizationTech/Qwen3-14B-CMT-RLAIF/tree/bbb78bc8a167dec51cf1d9d6144c336babc9809a)

## Reproduce the figures

Download the [exact counts](figures/results.csv), [paired comparisons](figures/contrasts.csv) and [training statistics](figures/training.csv). Each row includes a SHA-256 reference to its source receipt. The rank and token-budget plots use published historical tables. The transition plot reads the [paired counts](rlaif.md#paired-response-transitions). Run these commands from the repository root in a Python 3.13 environment.

```bash
python -m pip install matplotlib==3.10.8
python tools/report/figures.py
```

The [repository guide](../README.md) covers installation and CPU checks. The [figure data exporter](../tools/report/export.py) requires private experiment receipts. Historical GPU replays also depend on local prompts, checkpoints and archived runtime code. The public plots regenerate from aggregate data alone.
