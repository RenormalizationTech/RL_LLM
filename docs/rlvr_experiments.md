# Verifiable rewards for normal ordering

Can the commutation relation of a single bosonic mode supply a training signal? We used reinforcement learning with verifiable rewards (RLVR) to train two Qwen3-14B adapters. The rank-32 adapter produced 31 exact polynomials in 256 attempts versus eight for the starting policy. With one run per rank, the effect of adapter rank remains uncertain.

The [independent ladder-operator check](physics.md#why-five-number-states-suffice) establishes the reference polynomial. The [reward examples](learning.md#how-the-reward-was-constructed) show how a missing contraction changes the score.

## Final rank comparison

Ranks 8 and 32 each ran 120 optimizer updates over five passes through the same 96 ordinary normal-ordering problems. Each update used four problems and four rollouts per problem. Both runs started with a zero LoRA contribution, targeted the same attention projections, used LoRA alpha divided by rank equal to 2, and shared the problem schedule and rollout seeds. The rank-32 initialization used its own fixed seed. The sampler used temperature 0.6, top-k 20 and top-p 0.95. The optimizer standardized binary verifier rewards within each problem and used a KL penalty. Its clipped likelihood ratio used temperature-scaled full-vocabulary probabilities without correcting for top-k and top-p filtering. [Reward examples and update equations](learning.md#the-shared-policy-update)

The zero-update baseline and both final adapters answered the same 32 fresh internal holdout problems, with eight paired draws per problem. All three arms used direct answering and a 4,096-token ceiling. A response earned one point when its final JSON gave the complete exact normal-ordered polynomial. The comparisons use problems as groups for inference.

| Adapter | Exact answers | Parsed finals |
|---|---:|---:|
| Zero-update baseline | 8/256 (3.1%) | 105/256 |
| Rank 8 | 21/256 (8.2%) | 202/256 |
| Rank 32 | 31/256 (12.1%) | 214/256 |

Rank 32 gained 10 exact answers over rank 8 across four problems. In the three paired group sign-flip tests, the Holm-adjusted p-values were 0.25 for rank 8 versus the baseline, 0.094 for rank 32 versus the baseline, and 0.25 for rank 32 versus rank 8. The results describe one training run at each rank, and the exact and parse counts leave the mechanisms behind the gains unresolved. Training and evaluation took 7 hours 11 minutes on two RTX A6000 GPUs.

## Earlier results

| Experiment | Outcome |
|---|---|
| Four-update native RLVR | 7/32 exact before and after. |
| Sixteen-update native RLVR | Completed in segments of ten and six updates. Exact accuracy moved from 7/32 to 5/32 on the same development set. Two P1 losses hit the generation cap. |
| Reserved-answer rollout screens | Reserving final-answer space raised exact correctness from 9/24 to 12/24 and eliminated truncation in the paired screen. In the P1 difficulty screen all four sampled 4×4 groups had mixed verifier rewards. |
| Sixteen-update reserved-rollout pilot | 15/32 to 16/32 exact. Normal ordering gained four answers and P1 lost three. The prespecified decision was inconclusive. |
| Larger reserved-answer holdout | The trained adapter trailed by two exact answers per family at the 4,096-token cap. At 8,192 tokens both adapters scored 9/16 on the same eight P1 problems. |
| Direct-answer check of the thinking-trained adapter | Mean sampled length fell from 3,043 to 392 tokens. P1 scored 0/32 for both adapters, and normal ordering scored 4/32 and 5/32. |

## Source and evidence

- The shared LoRA runtime, optimizer, and checkpoint code lives in `tools/student_rl14b/`. The exact rewards come from the verifier in `src/cmt_verifier/`. [Runtime](../tools/student_rl14b/) · [Verifier](../src/cmt_verifier/)
- The native 16-update and reserved-rollout pilots, holdout and mode comparison, and rank study each have their own entry point. Their focused CPU tests live alongside the other project tests. [Native pilot](../tools/student_rlvr16/train.py) · [Reserved pilot](../tools/student_rlvr_reserved/runner.py) · [Holdout](../tools/student_rlvr_holdout/runner.py) · [Direct answer](../tools/student_rlvr_direct/runner.py) · [Rank study](../tools/student_rlvr_rank/runner.py) · [Rank tests](../tests/test_student_rlvr_rank.py)
- [Released rank-32 adapter and example](https://huggingface.co/RenormalizationTech/Qwen3-14B-CMT-RLVR) · [Checkpoint lineage and base hashes](https://huggingface.co/RenormalizationTech/Qwen3-14B-CMT-RLVR/blob/3a1692bfbd5ecf4096ff17db498d6f7304dda814/provenance.json). The public model can be loaded for inference. Repeating the historical training and scoring requires private run records and the original evaluation prompts.

## CPU tests

Use a Python environment with the training dependencies and pytest. Run the rank-study tests from the repository root.

```sh
CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PWD/src:$PWD" python -m pytest -q tests/test_student_rlvr_rank.py
```

The [pinned development environment](../requirements/LOCKS.md) supports the public CPU checks. Historical recovery and judge tests also used private fixtures.
