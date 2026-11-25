# P1 reserved-answer inference

Use the frozen Qwen3-14B base in thinking mode for this fixed-budget inference policy. The generated region is capped at **4,096 tokens**, including any injected tokens.

1. Generate with the pinned Qwen3 thinking template and the sampled profile used in the P1 test. Temperature is 0.6, top-p is 0.95 and top-k is 20.
2. At 3,840 generated tokens, check the exact thinking and EOS token IDs. Preserve a completed response. If the thinking block has closed or has no opening marker, continue normally within the cap.
3. If thinking is still open, insert the native two-token closing sequence for `</think>` and its following blank line. Allow the model up to 254 more tokens to produce its final answer.
4. Grade the generated final with the existing exact P1 verifier. Count a malformed or capped response as incorrect in the evaluation.

## Evidence and scope

In one sampled draw per fresh group, reservation improved exact second-order accuracy from 2/8 to 6/8, with four paired gains and zero losses. Truncation fell from 6/8 to 1/8. Both arms used the same exact sampled prefixes and re-prefilled them at the split, so the native control approximates uninterrupted native decoding. The experiment used the base model and eight ordinary P1 groups, with two per stratum. The subsequent two-draw check is summarized below. [Prospective result](../results/reviews/student14b_SFT_P1_reserved_policy_result_v1.json)

An earlier 4,096-token screen scored 5/16 for the base and 6/16 for the SFT adapter. On the saved capped traces, the diagnostic reservation recovered 10/11 base answers and 6/10 adapter answers. That diagnostic used re-tokenized text and is separate from the prospective test. [Earlier screen and diagnostic](../results/reviews/student14b_SFT_P1_thinking_4096_result_v1.json)

The project adopted reservation for **P1 inference**. A separate check on eight new groups with two draws each found 13/16 exact answers with reservation and 3/16 with native decoding. Truncation was 0/16 and 11/16, respectively. Six groups improved and two tied. [Repeatability check](sft_experiments.md#5-check-repeatability-across-draws) · [Grouped result](../results/reviews/student14b_SFT_P1_inference_reliability_v1.json)

Existing RLVR rollout and replay protocols are outside this adoption.

## Reproduce the prospective comparison

The [runner](../tools/sft_p1_reserved_policy.py) has `freeze`, `run` and `compare` stages. It requires the local pinned Qwen3-14B snapshot, the project training environment, and the earlier pinned P1 manifests and checkpoint receipts. Obtain those private artifacts from the experiment workspace. The tracked result lists their evidence hashes and the exact protocol hash. Raw prompts, token IDs, continuations, model weights and adapter weights stay in the local experiment directories.

From the project root, use the following after setting `P1_SNAPSHOT` to the local snapshot, `P1_GPU` to the idle project GPU UUID and `P1_OUTPUT` to a fresh artifact directory. The pinned snapshot revision is `40c069824f4251a91eefaf281ebe4c544efd3e18`.

```bash
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
export CUDA_VISIBLE_DEVICES="$P1_GPU"

.venv-train/bin/python -B -m tools.sft_p1_reserved_policy freeze \
  --root "$P1_OUTPUT" --snapshot "$P1_SNAPSHOT"

P1_PROTOCOL_SHA=$(sha256sum "$P1_OUTPUT/protocol.json" | cut -d ' ' -f 1)
for stage in run compare; do
  .venv-train/bin/python -B -u -m tools.sft_p1_reserved_policy "$stage" \
    --root "$P1_OUTPUT" --snapshot "$P1_SNAPSHOT" \
    --protocol-sha256 "$P1_PROTOCOL_SHA" --gpu "$P1_GPU"
done
```
