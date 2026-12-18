---
license: apache-2.0
base_model: Qwen/Qwen3-14B
base_model_relation: adapter
library_name: peft
pipeline_tag: text-generation
tags:
- lora
- rlvr
- normal-ordering
---

# Qwen3-14B-CMT-RLVR

An FP32 PEFT LoRA adapter for bosonic operator-polynomial normal ordering. This is the rank-32, alpha-64 q/k/v/o checkpoint after 120 online verifier-reward updates. The training verifier used an exact binary correctness reward. The study used T14 sampling with the direct-answer chat template, a 4,096-token cap and a conditional 256-token answer reserve. The 3,072-token thinking example below uses a different decoding condition.

## Existing evaluation

On 32 matched normal-ordering problems with eight draws per policy, exact counts were 31/256 for this rank-32 checkpoint, 21/256 for rank 8 and 8/256 for the zero-effect baseline. The two-sided problem-level sign-flip p-values after Holm adjustment were 0.09375 for rank 32 versus baseline and 0.25000 for rank 32 versus rank 8. Each rank uses one training seed. These results do not establish a rank effect across seeds or generalization to other operator tasks.

## Run the examples

Use CPython 3.13 and a CUDA GPU that can hold the 14B base in BF16. The fixture was verified with one RTX A6000 and CUDA 12.8. The base, tokenizer and chat template come from the same pinned upstream revision. See [the exact local runtime pins](requirements.txt), [the base file hashes and checkpoint lineage](provenance.json) and [the public test prompt and seeds](fixture.json).

With Python and the Hugging Face Hub client installed, set `ADAPTER_REVISION` to the **full reviewed Hub commit SHA** from the publication receipt. The following downloads the bundle into the Hub cache and runs both examples without project code.

```bash
export ADAPTER_REPO=RenormalizationTech/Qwen3-14B-CMT-RLVR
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
