# T13 local release and operator commands

Use the repository root as your working directory. The two reviewed folders and their **external** upload allowlists are under `artifacts/releases/t13/`. Each folder contains only a standard PEFT adapter, Apache 2.0 license, model card, pinned runtime requirements, provenance, public fixture and standalone inference script. The full Qwen3 model and tokenizer are pinned dependencies. Logs, training state, manifests and verification receipts stay outside the upload payload.

The scripts below take an explicit manifest hash. The clean reloader independently checks every downloaded adapter and upstream base file and requires exact GPU fixture replay on the tested environment (CPython 3.13.3, RTX A6000, CUDA 12.8, BF16 SDPA base and FP32 LoRA). Each anonymous clean replay needs space for a fresh copy of the 14B snapshot.

## Offline replay against the staged artifacts

Select one GPU with `CUDA_VISIBLE_DEVICES` if needed. Each invocation takes a new output directory.

```bash
t13=artifacts/releases/t13
python=.venv-train/bin/python
snapshot=.hf/hub/models--Qwen--Qwen3-14B/snapshots/40c069824f4251a91eefaf281ebe4c544efd3e18
rlvr_pin=7356c339bf420f61b98e29197f785151df1b7dbe815cbead9ce772f72fc2e9a6
rlaif_pin=4a3416b406982bdfdcb0e70af56d660acd012a05f980283b380a5d593dd6bd37

for kind in rlvr rlaif; do
  if [ "$kind" = rlvr ]; then pin=$rlvr_pin; else pin=$rlaif_pin; fi
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$python" -B tools/release/release.py verify-local \
    --manifest "$t13/$kind.manifest.json" --manifest-sha256 "$pin" \
    --bundle "$t13/Qwen3-14B-CMT-${kind^^}" --base-snapshot "$snapshot" \
    --clean-dir "$t13/$kind.operator-local-copy" \
    --expected "$t13/$kind.local-replay.json" --output "$t13/$kind.operator-local.json" || break
done
```

## Publish the reviewed manifests

Run these commands only when ready to publish. Authenticate using your local Hugging Face credential store or `HF_TOKEN`. The uploader refuses a populated repository and uses one commit per adapter with exactly the checksummed allowlist files. The `--resume-empty` option is for a previously created, empty, public repository.

```bash
for kind in rlvr rlaif; do
  if [ "$kind" = rlvr ]; then pin=$rlvr_pin; else pin=$rlaif_pin; fi
  "$python" -B tools/release/release.py publish \
    --manifest "$t13/$kind.manifest.json" --manifest-sha256 "$pin" \
    --bundle "$t13/Qwen3-14B-CMT-${kind^^}" \
    --local-receipt "$t13/$kind.local-replay.json" \
    --output "$t13/$kind.publication.json" || break
done
```

## Verify the public commits

To reuse a local Qwen snapshot, pass `--base-snapshot "$snapshot"` to `verify-public`. This still verifies all base file hashes and downloads the adapter anonymously into an empty cache.

These commands extract the full adapter commit from the upload receipt. They query the public revision, allow only the reviewed files and Hub-managed `.gitattributes`, download the adapter and pinned Qwen base into new caches with authentication explicitly disabled, verify every downloaded byte against its SHA-256 and run both decoder fixtures with exact token-hash replay.

```bash
for kind in rlvr rlaif; do
  if [ "$kind" = rlvr ]; then pin=$rlvr_pin; else pin=$rlaif_pin; fi
  revision=$("$python" -c 'import json, sys; print(json.load(open(sys.argv[1]))["revision"])' \
    "$t13/$kind.publication.json") || break
  env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN -u HF_HUB_OFFLINE -u TRANSFORMERS_OFFLINE \
    "$python" -B tools/release/release.py verify-public \
    --manifest "$t13/$kind.manifest.json" --manifest-sha256 "$pin" --revision "$revision" \
    --clean-dir "$t13/$kind.anonymous-cache" --expected "$t13/$kind.local-replay.json" \
    --output "$t13/$kind.public-verification.json" || break
done
```

The returned public-verification JSON files contain the immutable Hub URLs, file hashes and GPU runtime evidence. Local evidence alone does not establish public availability. See the [project site](https://renormalizationtech.github.io/RL_LLM/).
