# RLVR experiments

The Qwen3-14B RLVR study is complete. The final experiment compared two longer LoRA training runs on direct-answer normal ordering. The earlier screens establish how the decoding mode, available thinking budget, and task mix affected the results.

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
- The repository includes code, tests and study summaries. Restore historical receipts to `results/reviews/` and private run bundles to `artifacts/` for replay. Preserve both internal holdout exclusions in future training.
- To reproduce a frozen GPU run, restore the private run bundle, the pinned runtime receipts, and the model cache. Then use the handoff with the corresponding training environment. The final rank handoff is `artifacts/student14b-rlvr16/rank-cpu.PVkAbjIQ/HANDOFF.md`. The original runtime receipts for this release are archived at `artifacts/releases/rlvr-private-runtime-inputs-v1/`, with hashes and paths for restoration.

## CPU tests

Use a Python environment with the training dependencies and pytest. Run the rank-study tests from the repository root.

```sh
CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PWD/src:$PWD" python -m pytest -q tests/test_student_rlvr_rank.py
```

The archived judge supervisor and CPU recovery suites are private. They use the [pinned development environment](../requirements/LOCKS.md) and archived fixtures under `artifacts/judge-fixtures/s2d/` and `artifacts/t9-cpu-recovery/`. Restore the archived tools and tests alongside those bundles before replay.
