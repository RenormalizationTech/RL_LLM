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

This adapter predicts exact energy coefficients through second order in nondegenerate perturbation theory. In this reinforcement learning from AI feedback (RLAIF) study, two AI teachers selected eligible problems by agreeing on the answers. All 96 agreed keys matched the exact references, so GRPO training used the same rewards as exact verification. On the prespecified validation panel it scored **152/256 exact (59.4%)** versus **132/256 (51.6%)** for the base. The paired 95% interval for the gain included zero.

**Base model, tokenizer and chat template** · [Qwen/Qwen3-14B](https://huggingface.co/Qwen/Qwen3-14B/tree/40c069824f4251a91eefaf281ebe4c544efd3e18) at `40c069824f4251a91eefaf281ebe4c544efd3e18`. The download contains a PEFT LoRA adapter. The inference script loads the frozen BF16 base separately and applies FP32 LoRA weights to the attention query, key, value and output projections (rank 8, alpha 16, dropout 0).

## Run the adapter

**Use `--mode reserved` for the reported decoding setting.** In a separate check without the answer reserve, all 256 responses from this adapter and all 256 from the frozen base hit the 3,072-token limit. The bundled `direct` mode is a short loading check.

Use Bash and Python 3.13 with a CUDA GPU large enough for the 14B base. We tested on one 48 GB RTX A6000. These commands pin the [original weight release](https://huggingface.co/RenormalizationTech/Qwen3-14B-CMT-RLAIF/tree/bbb78bc8a167dec51cf1d9d6144c336babc9809a) and download the base automatically on first use. No project checkout is needed.

```bash
python3.13 -m venv .venv-rlaif
source .venv-rlaif/bin/activate
python -m pip install huggingface_hub==0.36.2
BUNDLE="$(hf download RenormalizationTech/Qwen3-14B-CMT-RLAIF \
  --revision bbb78bc8a167dec51cf1d9d6144c336babc9809a --quiet)"
python -m pip install 'torch==2.9.1+cu128' --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r "$BUNDLE/requirements.txt"
python "$BUNDLE/inference.py" --mode reserved
```

The example uses a two-level Hamiltonian. Its reference answer is `<final>{"kind":"series","coefficients":["0","0","-1/2"]}</final>`. To use your own problem, append `--prompt '...'` with the unperturbed energies, perturbation matrix, target index and requested answer format. The benchmark used structured JSON problems and strict `<final>` formatting. Results on free-form prompts may differ.

Reserved decoding allows 2,816 initial tokens. If thinking remains open at that boundary, the decoder inserts two closing tokens and leaves up to 254 for the answer. The total budget is 3,072 tokens. A natural end token stops generation early.

The script prints the generated text followed by JSON diagnostics. `"capped": true` means generation reached its token limit before an end token. For a local copy of the pinned base, add `--base-snapshot /path/to/snapshot`. See the [example prompt and seeds](https://huggingface.co/RenormalizationTech/Qwen3-14B-CMT-RLAIF/blob/bbb78bc8a167dec51cf1d9d6144c336babc9809a/fixture.json), [inference code](https://huggingface.co/RenormalizationTech/Qwen3-14B-CMT-RLAIF/blob/bbb78bc8a167dec51cf1d9d6144c336babc9809a/inference.py) and [runtime versions](https://huggingface.co/RenormalizationTech/Qwen3-14B-CMT-RLAIF/blob/bbb78bc8a167dec51cf1d9d6144c336babc9809a/requirements.txt).

## Internal benchmark · energy perturbation theory

An independent mathematical verifier checked all three rational coefficients. Malformed and capped responses scored zero. Each row uses fresh problems, two paired draws per problem and reserved decoding. The last column gives the difference in percentage points with a paired 95% bootstrap interval over problems, conditional on the fixed checkpoints.

| Panel | This adapter (GRPO seed 1) | Frozen base | Difference [95% interval] |
|---|---:|---:|---:|
| Initial comparison | 47/64 (73.4%) | 31/64 (48.4%) | +25.00 [+10.94, +39.06] |
| Prespecified validation | 152/256 (59.4%) | 132/256 (51.6%) | +7.81 [−0.78, +16.02] |
| Exploratory follow-up | 159/256 (62.1%) | 124/256 (48.4%) | +13.67 [+5.47, +21.88] |
| Six-policy controls | 156/256 (60.9%) | 133/256 (52.0%) | +8.98 [+0.39, +17.58] |

Validation of the same checkpoint on fresh problems missed the requirement that the lower bound exceed zero. Both later panels were exploratory. On the controls panel, rewarding format alone gave 154/256. This adapter led by 0.78 points (95% interval −7.42 to +8.98), so the added benefit of correct labels remains uncertain. A second GRPO seed scored 148/256 on the follow-up and 141/256 on the controls panel. The [full controls](https://renormalizationtech.github.io/RL_LLM/rlaif.html#format-and-shuffle-controls) also compare shuffled rewards.

## How the adapter was trained

The local Ollama teachers `gemma4:31b` and `qwen3.8:27b-q4_K_M` agreed on 96 of 106 candidate answer keys. The training pipeline independently computed the exact coefficients and required every agreed key to match. The [training code](https://github.com/RenormalizationTech/RL_LLM/blob/ba07689246a51ea23f76156b790b1bf2283e0160/tools/rlaif/p1_online.py) scored responses against those exact references.

We used 48 problems for 12 updates with group relative policy optimization (GRPO), sampling four answers per problem (temperature 0.6, top-k 20, top-p 0.95). A response earned 1 only if it ended with a valid final block containing all three correct coefficients before the token cap. Every other response earned 0.

We standardized rewards within each group of four. The clipped objective used probabilities renormalized after top-k and top-p filtering and excluded forced closing tokens. Training used AdamW with learning rate 0.0001, policy ratio clipping at 0.2 and a KL penalty coefficient of 0.04. The released checkpoint is seed 1 after update 12.

[Study and limitations](https://renormalizationtech.github.io/RL_LLM/rlaif.html#online-comparison-at-3072-tokens) · [Illustrated report](https://renormalizationtech.github.io/RL_LLM/) · [Source code](https://github.com/RenormalizationTech/RL_LLM) · [Checkpoint lineage and file hashes](https://huggingface.co/RenormalizationTech/Qwen3-14B-CMT-RLAIF/blob/bbb78bc8a167dec51cf1d9d6144c336babc9809a/provenance.json)

Released under [Apache 2.0](https://huggingface.co/RenormalizationTech/Qwen3-14B-CMT-RLAIF/blob/bbb78bc8a167dec51cf1d9d6144c336babc9809a/LICENSE). The [upstream Qwen license](https://huggingface.co/Qwen/Qwen3-14B/blob/40c069824f4251a91eefaf281ebe4c544efd3e18/LICENSE) includes Alibaba Cloud attribution.
