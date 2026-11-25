# Supervised fine-tuning experiments

[Project overview](../README.md) · [Scientific plan](../cmt_rl_project_plan.md#12-current-plan) · [P1 inference policy](p1_reserved_inference.md)

## SFT handoff

| Question | Recorded outcome |
|---|---|
| Did we train on public data? | CMPhysBench supplied the 16-update pipeline smoke. Its 25 held-out cases and all 50 corrected CMT-Benchmark cases were reserved. |
| How was rank selected? | Ranks 8 and 32 were compared on P1. The exact-accuracy difference was inconclusive. Rank 8 was fixed for the mixed pilot. |
| What is the P1 inference policy? | Use the unadapted base with thinking enabled and reserve final-answer space within the 4,096-token cap. |
| What does the shared adapter train on? | One pass over 32 SW and 32 normal-ordering worked solutions. The base and frozen adapter were evaluated in both thinking modes, with separate fresh groups per study. |

The final two-family results, reproduction commands and hashed receipts are in the [mixed-study record](sft_multifamily.md). The [current plan](../cmt_rl_project_plan.md#12-current-plan) records the separate RLVR decision for a future conversation.

## 1. Audit public data and qualify the training pipeline

The CMPhysBench audit screened all 520 prompts for related groups and identified 100 single-expression examples with worked solutions. A grouped split assigned 60 to training, 15 to validation, and 25 to test. Keep that test split and the 50 corrected CMT-Benchmark examples outside training and tuning. The lexical overlap check does not establish semantic independence. [Public audit tool](../tools/audit_sft_public.py) · [Split implementation](../src/cmt_rl/sft_split.py)

One synthetic CPU LoRA update verified assistant-only masking, the loss calculation, and exact adapter and logit reload. The subsequent Qwen3-14B rank-8 smoke took 16 updates on audited CMPhysBench training-only examples and reproduced adapter output on fresh reload. The public reference scorer's coverage led to project-generated examples for exact evaluation. [CPU preflight](../tools/sft_cpu_preflight.py) · [Real-model smoke](../results/reviews/student14b_SFT_smoke_acceptance_v1.json) · [Public scoring audit](../results/reviews/student14b_SFT_rank_evaluation_feasibility_v1.json)

The closeout reran the source audit and seed-0 split from the pinned local files. Both matched their frozen reports byte-for-byte. To reproduce them, set `SFT_SOURCE` to the retained private directory with the publisher files and split metadata, and set `SFT_CHECK` to a fresh output directory.

```bash
export PYTHONPATH=src
SFT_METADATA_SHA=$(sha256sum "$SFT_SOURCE/split-metadata-v1.json" | cut -d ' ' -f 1)
.venv/bin/python -B -m tools.audit_sft_public \
  --source-dir "$SFT_SOURCE" --output "$SFT_CHECK/inventory.json"
.venv/bin/python -B -m cmt_rl.sft_split \
  --input "$SFT_SOURCE/split-metadata-v1.json" --input-sha256 "$SFT_METADATA_SHA" \
  --seed 0 --output "$SFT_CHECK/split.json"
cmp "$SFT_CHECK/inventory.json" "$SFT_SOURCE/inventory-v4.json"
cmp "$SFT_CHECK/split.json" "$SFT_SOURCE/split-v1.json"
```

## 2. Compare LoRA ranks on independently verified P1

P1 tests nondegenerate second-order energy perturbation for finite matrices. Use exact input and separately certified coefficients, reserve earlier project partitions, and report whether generated final answers match those coefficients. The rank pilot held training examples and settings fixed and used fresh parameter and structural test groups. On its primary endpoint, rank 32 lowered mean per-item supervised negative log likelihood by 0.00284 per supervised token relative to rank 8 on the parameter groups. The descriptive bootstrap interval for the rank-32 minus rank-8 difference was −0.00489 to −0.00079. Exact generated correctness was secondary.

| Evaluation | Base | Rank 8 | Rank 32 |
| --- | ---: | ---: | ---: |
| Parameter groups | 0/48 | 4/48 | 6/48 |
| Structural groups | 0/40 | 4/40 | 5/40 |

The small difference leaves the rank effect uncertain. The independently checked Schrieffer–Wolff and normal-ordering renderers passed CPU preflight and step audits. Those checks qualified the worked solutions used in the two-family study in section 6. [Rank pilot](../results/reviews/student14b_SFT_P1_rank_pilot_result_v1.json) · [Renderer preflight](../results/reviews/student14b_SFT_multifamily_renderers_preflight_v1.json)

## 3. Test arithmetic supervision and data exposure

| Change | Exact unassisted second-order coefficient | Evidence |
| --- | --- | --- |
| Replace the original worked solution with an explicit arithmetic trace using 38% fewer supervised tokens | 2/32 original, 0/32 structured | [Arithmetic pilot](../results/reviews/student14b_SFT_P1_arithmetic_pilot_result_v1.json) |
| Repeat the original 64 examples | 8/48 after one pass, 11/48 after three | [Exposure pilot](../results/reviews/student14b_SFT_P1_exposure_pilot_result_v1.json) |
| Replace repetitions with new examples at 192 updates | 11/64 repeated, 12/64 distinct | [Diversity pilot](../results/reviews/student14b_SFT_P1_diversity_pilot_result_v1.json) |

Each comparison used its own paired test problems. Post hoc exact recomputation from the model's printed operands yielded 25/32 exact answers for the arithmetic pilot's original format and 30/32 for the explicit trace. The tested changes yielded limited gains in generated exact answers at these training budgets. The arithmetic and exposure receipts pin source copies under the historical directories recorded in the [plan](../cmt_rl_project_plan.md#13-evidence-and-history).

## 4. Evaluate thinking mode and reserve room for the final

With a shared 2,048-token cap, the same adapter scored 1/16 with thinking disabled and 5/16 with thinking enabled. Eleven thinking responses hit the cap. At 4,096 tokens with sampled thinking, a fresh base-versus-adapter comparison scored 5/16 and 6/16. All completed responses were correct, and completions came from two- and three-level problems. All eight four-level responses hit the cap. The two screens used different decoding settings and test groups, so they cannot isolate the effect of increasing the cap. [2,048-token screen](../results/reviews/student14b_SFT_P1_thinking_screen_result_v1.json) · [4,096-token screen](../results/reviews/student14b_SFT_P1_thinking_4096_result_v1.json)

A post hoc continuation from re-encoded saved text recovered 10/11 capped base responses and 6/10 capped adapter responses after inserting a thinking-close marker. A prospective paired test with exact shared prefixes and one draw per group improved from 2/8 to 6/8, with four gains and zero losses. The project adopted answer reservation for inference with the frozen base and a 4,096-token cap. [Prospective result](../results/reviews/student14b_SFT_P1_reserved_policy_result_v1.json) · [Policy and reproduction](p1_reserved_inference.md)

## 5. Check repeatability across draws

The protocol froze eight fresh P1 groups with two per difficulty stratum and two seeded draws per group. For each draw, native and reserved decoding share exact generated token IDs through token 3,840. Both branches re-prefill the shared token IDs at the split. The reporting includes all 16 draws per arm, grouped variation, truncation, and completed invalid finals. Resampling groups within strata gives a descriptive interval that can understate uncertainty with two groups per stratum.

The evaluation scope is the inference policy under a fixed 4,096-token cap on project-generated P1. Two draws on each of eight groups provide a small repeatability check. This evaluation leaves SFT training and RLVR rollout qualification outside its scope.

| Metric | Native | Reserved |
| --- | ---: | ---: |
| Exact second-order coefficient | 3/16 | 13/16 |
| Truncated | 11/16 | 0/16 |
| Completed with an invalid final | 1/16 | 1/16 |
| Groups with 2/2 exact | 1/8 | 5/8 |
| Groups with 1/2 exact | 1/8 | 3/8 |
| Groups with 0/2 exact | 6/8 | 0/8 |

Reservation added ten exact draws with zero paired losses. Six problem groups improved and two tied. The paired change was +62.5 percentage points, with a descriptive stratified group-bootstrap interval of +50 to +75 points. A post hoc exact sign test over the six non-tied problem groups gave a two-sided p-value of 0.03125. This result is separate from the earlier one-draw adoption test.

| Stratum | Native exact | Reserved exact |
| --- | ---: | ---: |
| Two levels | 3/4 | 3/4 |
| Three levels, extreme target | 0/4 | 4/4 |
| Three levels, interior target | 0/4 | 3/4 |
| Four levels, extreme target | 0/4 | 3/4 |

Stratum counts are descriptive. Exact shared prefixes, injected control tokens, termination markers, and the full token budget were independently checked against the saved token sequences. [Grouped result and evidence hashes](../results/reviews/student14b_SFT_P1_inference_reliability_v1.json)

### Reproduce the repeatability check

Run from the repository root with the pinned local snapshot and training environment described in the [policy guide](p1_reserved_inference.md). The runner uses the earlier private P1 manifests to exclude every previous group. Choose a fresh output directory for a new run. The commands below show the original local output path.

```bash
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
export CUDA_VISIBLE_DEVICES="$P1_GPU"
P1_OUTPUT=artifacts/sft-p1-inference-reliability-v1
P1_PROTOCOL_SHA=982ad91d57ab0c4aa96eef63f74f32c4d835d443afbbba8e808a27ee875e70c2

.venv-train/bin/python -B -m tools.sft_p1_inference_reliability freeze \
  --root "$P1_OUTPUT" --snapshot "$P1_SNAPSHOT"

for draw in 0 1; do
  .venv-train/bin/python -B -u -m tools.sft_p1_inference_reliability run \
    --root "$P1_OUTPUT" --snapshot "$P1_SNAPSHOT" --draw "$draw" \
    --protocol-sha256 "$P1_PROTOCOL_SHA" --gpu "$P1_GPU"
done

.venv-train/bin/python -B -m tools.sft_p1_inference_reliability reduce \
  --root "$P1_OUTPUT" --snapshot "$P1_SNAPSHOT" \
  --protocol-sha256 "$P1_PROTOCOL_SHA"
```

The raw prompts, exact references, and continuations remain in the ignored artifact directory. The result receipt carries their hashes so that the local experiment can be verified after a restore.

## 6. Extend the shared recipe to two more families

One rank-8 adapter trained on both families. In the thinking-mode test, normal ordering improved from 0/8 to 5/8 exact and SW stayed at 0/8. On 16 fresh groups per family with thinking disabled, normal ordering improved from 0/16 to 3/16. SW stayed at 0/16, despite clear gains in the zeroth- and first-order matrices. This final diagnostic closes the scoped SFT work. [Paired tests and reproduction](sft_multifamily.md)
