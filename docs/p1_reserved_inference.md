# Reserving space for the answer

Under a fixed token budget, a model can spend all its time reasoning and never report the energy shift. We reserved the last 256 of 4,096 tokens for answering. In a repeatability check, the unadapted Qwen3-14B model returned the exact second-order coefficient in **13 of 16 attempts**, up from 3 of 16 without the reserve.

This study used nondegenerate [energy perturbation theory (P1)](physics.md#energy-perturbation-theory). The [later online training comparison](rlaif.md#online-comparison-at-3072-tokens) used a shorter 3,072-token budget.

## Decoding procedure

Thinking mode allows the model to reason inside a `<think>...</think>` block. Any closing tokens inserted by the decoder count toward the budget.

1. Generate with the pinned Qwen3 thinking template and the sampled profile used in the P1 test. Temperature is 0.6, top-p is 0.95 and top-k is 20.
2. At 3,840 generated tokens, check the exact thinking and end-of-sequence (`EOS`) stop token IDs. Preserve a completed response. If the thinking block has closed or has no opening marker, continue normally within the cap.
3. If thinking is still open, insert the native two-token closing sequence for `</think>` and its following blank line, then `re-prefill` (re-evaluate the model state on the shared prefix plus closing marker). Allow the model up to 254 more tokens to produce its final answer.
4. Grade the generated final with the existing exact P1 verifier. Count a malformed or `capped`/`truncated` response (one that hits the 4,096-token budget before completing the final answer) as incorrect in the evaluation.

## Evidence and scope

In one sampled draw per fresh group, reservation improved exact second-order accuracy from 2/8 to 6/8, with four paired gains and zero losses. Truncation fell from 6/8 to 1/8. Both arms used the same exact sampled prefixes and re-prefilled them at the split, so the native control approximates uninterrupted native decoding. The experiment used the base model and eight ordinary P1 groups, with two per stratum. The subsequent two-draw check is summarized below.

An earlier 4,096-token screen scored 5/16 for the base and 6/16 for the SFT adapter. On the saved capped traces, the diagnostic reservation recovered 10/11 base answers and 6/10 adapter answers. That diagnostic used re-tokenized text and is separate from the prospective test.

The project adopted reservation for **P1 inference**. A separate check on eight new groups with two draws each found 13/16 exact answers with reservation and 3/16 with native decoding. Truncation was 0/16 and 11/16, respectively. Six groups improved and two tied. [Repeatability check](sft_experiments.md#5-check-repeatability-across-draws)

For sensitivity under a tighter 3,072-token cap where native decoding saturated at 100% truncation, see [native decoding sensitivity](rlaif.md#native-decoding-sensitivity). RLVR rollout policies require their own qualification.

## Reproduce the prospective comparison

The [runner](../tools/sft_p1_reserved_policy.py) implements the `freeze`, `run` and `compare` stages, but reproducing the archived comparison requires the pinned local Qwen3-14B snapshot (revision `40c069824f4251a91eefaf281ebe4c544efd3e18`), the project GPU environment, and the earlier local P1 manifests and checkpoint receipts. The machine-specific commands are preserved in the [archival replay appendix](../tools/report/historical-replay.md#p1-reserved-answer-prospective-comparison).
