# Schrieffer–Wolff and normal-ordering SFT pilot

This study asks whether one Qwen3-14B LoRA adapter can improve unassisted exact answers across two additional physics problem families. The earlier P1 experiments established the training pipeline and the fixed-budget inference policy. This study starts from the original Qwen3-14B weights. Its training mixture contains SW and normal ordering.

## 1. Freeze the questions and decision rule

The builder generated 104 distinct leakage groups and excluded 5,265 groups from the previous production assignments and exclusion registry. SW examples require a canonical second-order effective Hamiltonian in the specified retained basis. They have either three or four basis states with distinct eliminated-state energies. Normal-ordering examples use weighted single-mode bosonic words. The maximum inversion count among active words is either one or two, so each problem requires a commutation. Each split is balanced across these four strata. The study covers ordinary generated problems within these bounds. [Dataset builder](../tools/build_sft_multifamily.py)

| Split | SW groups | Normal-ordering groups | Purpose |
|---|---:|---:|---|
| Screen | 8 | 8 | Decide whether to train |
| Training | 32 | 32 | Fit one shared adapter |
| Validation | 4 | 4 | Measure loss before and after training |
| Independent test | 8 | 8 | Compare fixed base and adapter |

Before any model generations, the protocol fixed a decision rule. If either family scored at most 6/8 on the base screen, train once on all 64 mixed examples. The independent test uses fresh groups so errors that trigger training do not double as evidence for improvement.

## 2. Check the worked solutions

Each SW example passed the BCH oracle and a check of every printed gap and second-order contribution. Each normal-ordering example passed the ladder-operator oracle and an independent rewrite of each printed prefix. Tokenization preserved the worked answers, masked the user prompt and supervised the answer and its end token. The 64 training examples contain 40,006 supervised tokens. The longest training sequence has 1,674 tokens.

The independent manifest audit recomputed all 104 leakage keys and reproduced the split hashes. Gold final blocks including EOS ranged from 53 to 117 tokens, within the reserved 254-token tail. The earlier CPU-only renderer preflight preserved counts and source hashes without individual group IDs. Its examples were never exposed to a model.

## 3. Compare the models

The primary measure is full-answer exact correctness per family, one sample per group. Both models use the same public prompts, sampling seeds, thinking template and 4,096-token limit. If thinking is still open after 3,840 generated tokens, the policy inserts the two-token closing sequence and leaves up to 254 tokens for the final answer. Capped or invalid answers score zero. The secondary measure is the paired change in teacher-forced worked-answer negative log likelihood, averaged over groups within family. Smaller values indicate better prediction of the reference solution.

The training recipe fixes rank 8, alpha 16, attention Q/K/V/O projections, AdamW at 0.0001, batch size one, one mixed pass and the final checkpoint. The evaluation uses the same recipe across both families. A change of one correct answer moves a family's test score by 12.5 percentage points.

## 4. Base-model screen

The base scored 0/8 exact on SW and 2/8 on normal ordering. The verifier parsed all eight SW finals and found coefficient mismatches. On normal ordering, three outputs failed final-tag validation and three failed JSON parsing. Neither family had a capped response. Both met the predeclared training criterion.

## 5. Independent paired comparison

The shared adapter completed all 64 updates, with 10,485,760 trainable parameters. Training checked the frozen base weights byte for byte. Both model arms used the same independent groups and generation settings. Every recorded grade was replayed from the saved tokens.

| Family | Base exact | SFT exact | Base → SFT parseable finals | Base → SFT capped | Mean paired worked-answer NLL change |
|---|---:|---:|---:|---:|---:|
| Schrieffer–Wolff | 0/8 | 0/8 | 5 → 5 | 2 → 3 | −0.888 |
| Normal ordering | 0/8 | 5/8 | 0 → 7 | 0 → 0 | −0.796 |

**Normal ordering.** Five paired problems changed from invalid to exact, two from invalid to parseable with incorrect coefficients, and one stayed invalid. These are genuine gains in full-answer correctness on this sample. Since every base answer failed the output contract, the comparison cannot isolate how much of the gain came from the underlying algebra. The adapter needed zero forced closures versus one for the base.

**Schrieffer–Wolff.** Five finals parsed in each arm. Across all eight groups, the base got 3 zeroth-order, 2 first-order and 0 second-order matrices exactly correct. The adapter got 4, 1 and 0 respectively. The base was still thinking at the reservation point on 8/8 groups and the adapter on 7/8. The adapter assigned higher probability to reference worked solutions in both families, while SW full-answer correctness stayed at zero.

Each count comes from one sampled draw on each of eight ordinary problems per family. The fixed mixed recipe improved normal-ordering output in this pilot. SW second-order computation remains the open SFT question.

## 6. Frozen-adapter diagnostic with thinking disabled

The final diagnostic used 32 fresh groups, eight for each of the four ordinary strata. It excluded all 5,265 legacy groups and 104 groups from the mixed-adapter pilot. The base and the same 64-update adapter each sampled one answer per group with the native non-thinking template, temperature 0.6, top-p 0.95, top-k 20 and the same batch seeds. Each answer had a 4,096-token allowance. The exact grader read the generated final directly. The earlier thinking-mode comparison used different problems, so the two studies cannot isolate the causal effect of switching modes.

| Family | Base exact | Adapter exact | Parseable finals, base → adapter | Capped, base → adapter |
|---|---:|---:|---:|---:|
| Schrieffer–Wolff | 0/16 | 0/16 | 12 → 16 | 1 → 0 |
| Normal ordering | 0/16 | 3/16 | 0 → 12 | 0 → 0 |

**SW.** Across all 16 groups, exact zeroth-order matrices rose from 2 to 12 and exact first-order matrices from 0 to 14. These two matrices require reading the input and preserving the requested basis order. The second-order matrix requires computing the correction. Both models scored 0/16 on that matrix, even though every adapter final parsed and finished within budget.

**Normal ordering.** Of the 16 invalid base responses, the adapter converted three to exact and nine to parseable answers with incorrect coefficients. Four stayed invalid. The base supplied no parseable algebra baseline. With one sampled answer per group, the accuracy counts describe this diagnostic.

**SFT disposition.** The shared rank-8 recipe improved answer formatting and lower-order SW matrices. Exact second-order SW remains unsolved in both evaluated modes. This completes the scoped SFT studies. The adopted P1 reserved-answer inference policy and separate RLVR decision are recorded in the project plan. [Current plan](../cmt_rl_project_plan.md#12-current-plan)

## Reproduce locally

These commands document the original workflow for readers with access to the private manifests and checkpoints. The local directories below are working paths. The public repository includes the dataset builder and evaluation code.

Use the pinned local snapshot at revision `40c069824f4251a91eefaf281ebe4c544efd3e18`, the project training environment and the legacy production content manifest. Set `SNAPSHOT` to the snapshot directory and `GPU` to the idle project GPU UUID. Choose a fresh private artifact directory. The builder writes a SHA-256 manifest before inference. The evaluator saves token evidence locally for exact grading replay.

```bash
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES="$GPU"
root=artifacts/sft-multifamily-reproduction
py=.venv-train/bin/python
sha() { sha256sum "$1" | cut -d ' ' -f 1; }

"$py" -m tools.build_sft_multifamily --root "$root" --snapshot "$SNAPSHOT"
protocol=$(sha "$root/protocol.json")
evaluate() {
  split=$1
  run=$2
  shift 2
  "$py" -m tools.sft_multifamily_eval --snapshot "$SNAPSHOT" --gpu "$GPU" \
    --manifest "$root/$split.json" --manifest-sha256 "$(sha "$root/$split.json")" \
    --output "$root/$run" "$@"
}
evaluate screen screen-base
```

When the screen opens the training gate, run the fixed recipe and the independent comparison.

```bash
common=(--root "$root" --snapshot "$SNAPSHOT" --gpu "$GPU"
        --protocol-sha256 "$protocol" --screen-sha256 "$(sha "$root/screen-base/rows.json")")
"$py" -m tools.sft_multifamily_comparison train "${common[@]}"
evaluate test test-base
evaluate test test-sft --adapter "$root/training/adapter"
"$py" -m tools.sft_multifamily_comparison loss "${common[@]}" \
  --training-sha256 "$(sha "$root/training/report.json")"
```

Replay grades from saved token IDs and write the shareable aggregate receipt.

```bash
"$py" -m tools.report_sft_multifamily --root "$root" --snapshot "$SNAPSHOT" \
  --protocol-sha256 "$protocol" --output "$root/aggregate.json"
```

### Reproduce the non-thinking diagnostic

Restore the earlier private mixed-study manifests and the pinned adapter under `artifacts/sft-multifamily-v1/`. With the environment, GPU and snapshot configured as above, use a fresh directory. The original protocol digest was `d942fbcbfb9b6c07fb2027af03b4e8b28879699dafa9273dc3f0939cbeabc83f`. The report rebuilds the prompt tokens, checks evidence hashes and regrades both arms from their saved continuations. [Diagnostic runner](../tools/sft_multifamily_nonthinking.py)

```bash
root=artifacts/sft-nonthinking-reproduction
"$py" -m tools.sft_multifamily_nonthinking freeze --root "$root"
common=(--root "$root" --snapshot "$SNAPSHOT" --protocol-sha256 "$(sha "$root/protocol.json")")
for arm in base sft; do
  "$py" -m tools.sft_multifamily_nonthinking "$arm" "${common[@]}" --gpu "$GPU"
done
"$py" -m tools.sft_multifamily_nonthinking report "${common[@]}" --output "$root/aggregate.json"
```
