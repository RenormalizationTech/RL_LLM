# Historical local replay commands

Archival local-machine replay commands preserved from the supervised fine-tuning and reserved-answer inference notes. Re-running these workflows requires private experiment manifests, checkpoints, the `.venv` or `.venv-train` project environments, and the pinned local Qwen3-14B snapshot at revision `40c069824f4251a91eefaf281ebe4c544efd3e18`.

## Public SFT data audit and split verification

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

## P1 reserved-answer prospective comparison

The [runner](../sft_p1_reserved_policy.py) has `freeze`, `run` and `compare` stages. It requires the local pinned Qwen3-14B snapshot, the project training environment, and the earlier pinned P1 manifests and checkpoint receipts. Obtain those private artifacts from the experiment workspace. The archived result lists their evidence hashes and the exact protocol hash. Raw prompts, token IDs, continuations, model weights and adapter weights stay in the local experiment directories.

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

## P1 reserved-answer repeatability check

Run from the repository root with the pinned local snapshot and training environment described in the [policy guide](../../docs/p1_reserved_inference.md). The runner uses the earlier private P1 manifests to exclude every previous group. Choose a fresh output directory for a new run. The commands below show the original local output path.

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

## Shared-adapter two-family SFT pilot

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

## Shared-adapter non-thinking diagnostic

Restore the earlier private mixed-study manifests and the pinned adapter under `artifacts/sft-multifamily-v1/`. With the environment, GPU and snapshot configured as above, use a fresh directory. The original protocol digest was `d942fbcbfb9b6c07fb2027af03b4e8b28879699dafa9273dc3f0939cbeabc83f`. The report rebuilds the prompt tokens, checks evidence hashes and regrades both arms from their saved continuations. [Diagnostic runner](../sft_multifamily_nonthinking.py)

```bash
root=artifacts/sft-nonthinking-reproduction
"$py" -m tools.sft_multifamily_nonthinking freeze --root "$root"
common=(--root "$root" --snapshot "$SNAPSHOT" --protocol-sha256 "$(sha "$root/protocol.json")")
for arm in base sft; do
  "$py" -m tools.sft_multifamily_nonthinking "$arm" "${common[@]}" --gpu "$GPU"
done
"$py" -m tools.sft_multifamily_nonthinking report "${common[@]}" --output "$root/aggregate.json"
```
