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

This adapter learns to put bosonic operators in normal order using reinforcement learning with verifiable rewards (RLVR). On an internal holdout it produced **31/256 exact polynomials (12.1%)**, compared with **8/256 (3.1%)** for the base with a zero-initialized LoRA contribution.

**Base model, tokenizer and chat template** · [Qwen/Qwen3-14B](https://huggingface.co/Qwen/Qwen3-14B/tree/40c069824f4251a91eefaf281ebe4c544efd3e18) at `40c069824f4251a91eefaf281ebe4c544efd3e18`. The download contains a PEFT LoRA adapter. The inference script loads the frozen BF16 base separately and applies FP32 LoRA weights to the attention query, key, value and output projections (rank 32, alpha 64, dropout 0).

## Run the adapter

**Use direct answering for normal ordering.** The bundled example is a 128-token loading check. It reached the limit in our test. The benchmark used a 4,096-token ceiling and required structured JSON. Neither bundled mode reproduces that benchmark.

Use Bash and Python 3.13 with a CUDA GPU large enough for the 14B base. We tested on one 48 GB RTX A6000. These commands pin the [original weight release](https://huggingface.co/RenormalizationTech/Qwen3-14B-CMT-RLVR/tree/3a1692bfbd5ecf4096ff17db498d6f7304dda814) and download the base automatically on first use. No project checkout is needed.

```bash
python3.13 -m venv .venv-rlvr
source .venv-rlvr/bin/activate
python -m pip install huggingface_hub==0.36.2
BUNDLE="$(hf download RenormalizationTech/Qwen3-14B-CMT-RLVR \
  --revision 3a1692bfbd5ecf4096ff17db498d6f7304dda814 --quiet)"
python -m pip install 'torch==2.9.1+cu128' --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r "$BUNDLE/requirements.txt"
python "$BUNDLE/inference.py" --mode direct
```

The example asks the model to rewrite `a a†` using `[a, a†] = 1`. The mathematical target is `a† a + 1`. Replace the prompt with `--prompt 'For [a, a†] = 1, normal order a a a†.'`. The 128-token limit still applies.

For a longer direct answer, run this in the same shell. It uses the bundled PEFT loader and samples up to 4,096 tokens in one pass. This example uses a plain-language prompt and omits the study’s two-stage sampling and grading.

```bash
(
  cd "$BUNDLE" || exit 1
  python - <<'PYTHON'
from pathlib import Path
from inference import runtime, render, sample

model, tokenizer = runtime(Path.cwd())
prompt = "For [a, a†] = 1, normal order a a a†. Show the commutator steps."
context = render(tokenizer, prompt, thinking=False)
tokens = sample(model, context, budget=4096, seed=42)
print(tokenizer.decode(tokens, skip_special_tokens=True))
PYTHON
)
```

The short CLI example prints the generated text followed by JSON diagnostics. `"capped": true` means generation reached its token limit before an end token. For a local copy of the pinned base, add `--base-snapshot /path/to/snapshot`. See the [example prompt and seeds](https://huggingface.co/RenormalizationTech/Qwen3-14B-CMT-RLVR/blob/3a1692bfbd5ecf4096ff17db498d6f7304dda814/fixture.json), [inference code](https://huggingface.co/RenormalizationTech/Qwen3-14B-CMT-RLVR/blob/3a1692bfbd5ecf4096ff17db498d6f7304dda814/inference.py) and [runtime versions](https://huggingface.co/RenormalizationTech/Qwen3-14B-CMT-RLVR/blob/3a1692bfbd5ecf4096ff17db498d6f7304dda814/requirements.txt).

## Internal benchmark · bosonic normal ordering

Each policy answered the same 32 unseen problems with eight paired draws per problem. We used direct answering with a 4,096-token cap. A parseable final JSON block earned credit only when the complete normal-ordered polynomial was exact.

| Policy | Exact answers | Parseable finals |
|---|---:|---:|
| Zero-update baseline (base behavior) | 8/256 (3.1%) | 105/256 |
| Rank 8 | 21/256 (8.2%) | 202/256 |
| **Rank 32 (this release)** | **31/256 (12.1%)** | **214/256** |

Rank 32 gained ten exact answers over rank 8 across four problems. Two-sided paired sign-flip tests grouped draws by problem. Holm-adjusted p-values were 0.09375 for rank 32 versus baseline and 0.25 for each of the other two comparisons. Neither gain over baseline reached the 5% significance threshold. With one training run per rank, the evidence leaves the effect of rank uncertain.

## How the adapter was trained

We trained on 96 problems for five passes (120 AdamW updates at learning rate 0.00001). Each update sampled four answers for each of four problems. An exact verifier assigned 1 for a correct polynomial and 0 otherwise. We normalized rewards within each problem and used a KL penalty against the frozen base. Sampling used temperature 0.6, top-k 20 and top-p 0.95. The loss used temperature-scaled probabilities over the full vocabulary without importance correction.

[Study and limitations](https://renormalizationtech.github.io/RL_LLM/rlvr_experiments.html#final-rank-comparison) · [Illustrated report](https://renormalizationtech.github.io/RL_LLM/) · [Source code](https://github.com/RenormalizationTech/RL_LLM) · [Checkpoint lineage and file hashes](https://huggingface.co/RenormalizationTech/Qwen3-14B-CMT-RLVR/blob/3a1692bfbd5ecf4096ff17db498d6f7304dda814/provenance.json)

Released under [Apache 2.0](https://huggingface.co/RenormalizationTech/Qwen3-14B-CMT-RLVR/blob/3a1692bfbd5ecf4096ff17db498d6f7304dda814/LICENSE). The [upstream Qwen license](https://huggingface.co/Qwen/Qwen3-14B/blob/40c069824f4251a91eefaf281ebe4c544efd3e18/LICENSE) includes Alibaba Cloud attribution.
