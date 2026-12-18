---
license: apache-2.0
base_model: Qwen/Qwen3-14B
base_model_relation: adapter
library_name: peft
pipeline_tag: text-generation
tags:
- lora
- rlaif
- grpo
- perturbation-theory
---

# Qwen3-14B-CMT-RLAIF

An FP32 PEFT LoRA adapter for nondegenerate energy perturbation series. This is the archived online matched teacher-key GRPO seed-1 checkpoint at batch 12. It uses rank 8, alpha 16, dropout 0 and q/k/v/o attention projections.

Teachers agreed on 96 of 106 candidate keys. This arm trained on 48 problems with four on-policy draws each. A parsed uncapped answer earned one if all three rational coefficients exactly matched the agreed key. GRPO standardized rewards within each problem. The clipped actor used the rollout's filtered probabilities and masked injected thinking-close tokens from its objective. The fit used 12 updates and a 3,072-token cap with a 256-token answer reserve.

## Existing evaluation

The reserved-decoder results are from distinct panels. Their uncertainty intervals condition on fixed checkpoints.

| Panel | GRPO seed 1 exact | Frozen base exact | Paired difference, percentage points (95% interval) |
|---|---:|---:|---:|
| Online matched comparison | 47/64 | 31/64 | +25.00 (+10.94 to +39.06) |
| P0 replication | 152/256 | 132/256 | +7.81 (−0.78 to +16.02) |
| Exploratory continuation | 159/256 | 124/256 | +13.67 (+5.47 to +21.88) |
| Six-policy controls | 156/256 | 133/256 | +8.98 (+0.39 to +17.58) |

P0 failed its prespecified gate. In the subsequent controls, format-only scored 154/256. GRPO seed 1 minus format-only was +0.78 points (−7.42 to +8.98), leaving the additional contribution of exact labels unresolved. In a post-hoc diagnostic, all 256 native unreserved thinking draws for this checkpoint reached the 3,072-token cap. The reserved decoder is the relevant inference path for the table. The direct-answer command below is a loading example. The original holdout remains sealed.

## Run the examples

Use CPython 3.13 and a CUDA GPU that can hold the 14B base in BF16. The fixture was verified with one RTX A6000 and CUDA 12.8. The base, tokenizer and chat template come from the same pinned upstream revision. See [the exact local runtime pins](requirements.txt), [the base file hashes and checkpoint lineage](provenance.json) and [the public test prompt and seeds](fixture.json).

With Python and the Hugging Face Hub client installed, set `ADAPTER_REVISION` to the **full reviewed Hub commit SHA** from the publication receipt. The following downloads the bundle into the Hub cache and runs both examples without project code.

```bash
export ADAPTER_REPO=RenormalizationTech/Qwen3-14B-CMT-RLAIF
export ADAPTER_REVISION='<full adapter commit SHA>'
BUNDLE="$(python - <<'PYCODE'
import os
import re
from huggingface_hub import snapshot_download

revision = os.environ["ADAPTER_REVISION"]
if not re.fullmatch(r"[0-9a-f]{40}", revision):
    raise ValueError("Set ADAPTER_REVISION to a full commit SHA")
print(snapshot_download(
    os.environ["ADAPTER_REPO"], revision=revision, token=False,
    allow_patterns=[
        "adapter_model.safetensors", "adapter_config.json", "inference.py",
        "fixture.json", "requirements.txt",
    ],
))
PYCODE
)"
python -m pip install 'torch==2.9.1+cu128' --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r "$BUNDLE/requirements.txt"
python "$BUNDLE/inference.py" --mode direct
python "$BUNDLE/inference.py" --mode reserved
```

Direct uses the base chat template with thinking disabled and a 128-token limit. Reserved enables thinking and samples up to 2,816 tokens. At that boundary it inserts the two-token thinking close only if the last thinking marker is an opening tag. It then re-prefills and samples the remainder with a separate seed. The injected tokens count toward the 3,072-token cap. A natural EOS ends the sample early. Both commands report whether the budget was exhausted. Pass `--prompt` to use your own prompt.

For offline use, add `--base-snapshot /path/to/40c069824f4251a91eefaf281ebe4c544efd3e18` with the matching Qwen snapshot. The public examples are single-draw fixtures. Batched sampling and alternate devices can change the sampled tokens.

## License and project

Apache License 2.0. The included license carries the upstream Alibaba Cloud attribution. The upstream model and tokenizer are fetched separately at the pinned revision. [Upstream license](https://huggingface.co/Qwen/Qwen3-14B/blob/40c069824f4251a91eefaf281ebe4c544efd3e18/LICENSE)

[Project and methods](https://renormalizationtech.github.io/RL_LLM/) · [Source repository](https://github.com/RenormalizationTech/RL_LLM)
