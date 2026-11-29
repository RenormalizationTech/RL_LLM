# RLVR experiments

The Qwen3-14B RLVR study is complete. The final experiment compared two longer LoRA training runs on direct-answer normal ordering. The earlier screens establish how the decoding mode, available thinking budget, and task mix affected the results.

## Final rank comparison

Ranks 8 and 32 each ran 120 optimizer updates over five passes through the same 96 ordinary normal-ordering problems. Each update used four problems and four rollouts per problem. Both runs started with a zero LoRA contribution, targeted the same attention projections, used LoRA alpha divided by rank equal to 2, and shared the problem schedule and rollout seeds. The rank-32 initialization used its own fixed seed. The training sampler used the T14 top-k and top-p settings common to the earlier experiments. The optimizer used group-normalized binary verifier rewards, a KL term, and the temperature-scaled full-vocabulary likelihood surrogate without importance correction.

The zero-update baseline and both final adapters answered the same 32 fresh internal holdout problems, with eight paired draws per problem. All three arms used direct answering and a 4,096-token ceiling. A response earned one point when its final JSON gave the complete exact normal-ordered polynomial. The comparisons use problems as groups for inference.

| Adapter | Exact answers | Parsed finals |
|---|---:|---:|
| Zero-update baseline | 8/256 (3.1%) | 105/256 |
| Rank 8 | 21/256 (8.2%) | 202/256 |
| Rank 32 | 31/256 (12.1%) | 214/256 |

Rank 32 gained 10 exact answers over rank 8 across four problems. In the three paired group sign-flip tests, the Holm-adjusted p-values were 0.25 for rank 8 versus the baseline, 0.094 for rank 32 versus the baseline, and 0.25 for rank 32 versus rank 8. The results describe one training run at each rank, and the exact and parse counts leave the mechanisms behind the gains unresolved. Training and evaluation took 7 hours 11 minutes on two RTX A6000 GPUs. [Audited rank result](../results/reviews/student14b_RLVR_direct_normal_rank_result_v1.json)

## Earlier results

| Experiment | Outcome |
|---|---|
| Four-update native RLVR | 7/32 exact before and after. [Result](../results/reviews/student14b_RL_RLVR_dev8_eval_operational_acceptance_v1.json) |
| Sixteen-update native RLVR | Completed in segments of ten and six updates. Exact accuracy moved from 7/32 to 5/32 on the same development set. Two P1 losses hit the generation cap. [Training receipt](../results/reviews/student14b_RLVR16_continuation_training_acceptance_v1.json) · [Evaluation](../results/reviews/student14b_RLVR16_continuation_final16_eval_acceptance_v1.json) |
| Reserved-answer rollout screens | Reserving final-answer space raised exact correctness from 9/24 to 12/24 and eliminated truncation in the paired screen. In the P1 difficulty screen all four sampled 4×4 groups had mixed verifier rewards. [Paired screen](../results/reviews/student14b_RLVR_reserved_rollout_screen_result_v1.json) · [P1 difficulty](../results/reviews/student14b_RLVR_P1_reserved_difficulty_screen_result_v1.json) |
| Sixteen-update reserved-rollout pilot | 15/32 to 16/32 exact. Normal ordering gained four answers and P1 lost three. The prespecified decision was inconclusive. [Result](../results/reviews/student14b_RLVR16_reserved_pilot_result_v1.json) |
| Larger reserved-answer holdout | The trained adapter trailed by two exact answers per family at the 4,096-token cap. At 8,192 tokens both adapters scored 9/16 on the same eight P1 problems. [Result](../results/reviews/student14b_RLVR16_internal_holdout_result_v1.json) |
| Direct-answer check of the thinking-trained adapter | Mean sampled length fell from 3,043 to 392 tokens. P1 scored 0/32 for both adapters, and normal ordering scored 4/32 and 5/32. [Result](../results/reviews/student14b_RLVR16_direct_answer_result_v1.json) |

## Source and evidence

- The shared LoRA runtime, optimizer, and checkpoint code lives in `tools/student_rl14b/`. The exact rewards come from the verifier in `src/cmt_verifier/`. [Runtime](../tools/student_rl14b/) · [Verifier](../src/cmt_verifier/)
- The native 16-update and reserved-rollout pilots, holdout and mode comparison, and rank study each have their own entry point. Their focused CPU tests live alongside the other project tests. [Native pilot](../tools/student_rlvr16/train.py) · [Reserved pilot](../tools/student_rlvr_reserved/runner.py) · [Holdout](../tools/student_rlvr_holdout/runner.py) · [Direct answer](../tools/student_rlvr_direct/runner.py) · [Rank study](../tools/student_rlvr_rank/runner.py) · [Rank tests](../tests/test_student_rlvr_rank.py)
- Git carries code, tests, and shareable source and result receipts. The ignored `artifacts/` directory holds run bundles, packet and group inventories, checkpoints, and raw outputs. The private runtime inputs archive preserves the original grant, selection, tokenizer, and model-cache receipts with their machine-specific metadata. The rank result receipt lists the evidence paths and hashes. Preserve both internal holdout exclusions in future training and restore accepted files to their original relative paths.
- To reproduce a frozen GPU run, restore the private run bundle, the pinned runtime receipts, and the model cache. Then use the handoff with the corresponding training environment. The final rank handoff is `artifacts/student14b-rlvr16/rank-cpu.PVkAbjIQ/HANDOFF.md`. The original runtime receipts for this release are archived at `artifacts/releases/rlvr-private-runtime-inputs-v1/`, with hashes and paths for restoration.

## CPU tests

Use a Python environment with the training dependencies and pytest. Run the rank-study tests from the repository root.

```sh
CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PWD/src:$PWD" python -m pytest -q tests/test_student_rlvr_rank.py
```

The historical judge-fixture and CPU recovery tests use the [pinned development environment](../requirements/LOCKS.md) and archived fixtures under `artifacts/judge-fixtures/s2d/` and `artifacts/t9-cpu-recovery/`. Restore those bundles before running the historical suites.
