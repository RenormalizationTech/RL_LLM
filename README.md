# Verifiable reasoning in condensed-matter physics

How do reasoning budgets and reinforcement learning affect a language model’s ability to solve physics problems exactly? This project studies Qwen3-14B with LoRA on energy perturbation theory (P1), Schrieffer–Wolff transformations, and bosonic normal ordering. An independent verifier checks the final mathematical answers.

[Read the illustrated report](https://renormalizationtech.github.io/RL_LLM/) · [View the Markdown and figures](docs/index.md)

On 128 fresh perturbation problems with two draws each, **GRPO seed 1 solved 156/256, format-only training solved 154/256, and the frozen model solved 133/256**. The difference between GRPO and format-only training was +0.78 percentage points (paired 95% interval −7.42 to +8.98). Whether rewarding mathematical correctness added a benefit remains unresolved. These [controls](docs/rlaif.md#format-and-shuffle-controls) were exploratory after the [prespecified replication](docs/rlaif.md#p0-results) missed its threshold.

![Paired differences in exact accuracy on the six-policy control panel](docs/figures/effects.png)

## Selected findings

| Study | Result |
|---|---|
| [Online comparison](docs/rlaif.md#online-comparison-at-3072-tokens) | GRPO, PPO and base scored 47, 28 and 31 exact answers out of 64. On the larger replication panel they scored 152, 125 and 132 out of 256. |
| [Reasoning budget](docs/rlaif.md#fresh-p1-evaluation) | On 64 fresh P1 problems with two draws each, base accuracy rose from 2/128 at 2,048 tokens to 69/128 at 3,072 and 92/128 at 4,096. |
| [Fixed-budget GRPO](docs/rlaif.md#p1-fixed-budget-grpo-pilot-at-3072-tokens) | The 28.1 percentage point development gain did not replicate. At 3,072 tokens the mean gain on fresh problems was 1.2 points (95% interval −10.9 to +12.5). |
| [Final-answer reservation](docs/p1_reserved_inference.md) | Reserving 256 of 4,096 tokens for the final answer raised exact accuracy from 3/16 to 13/16 in a small P1 repeatability check. |
| [Verifiable rewards](docs/rlvr_experiments.md#final-rank-comparison) | On normal ordering, the starting adapter scored 8/256 exact. Rank 8 scored 21/256 and rank 32 scored 31/256. One run per rank limits the comparison. |

## Research adapters

Both LoRA adapters require [Qwen3-14B](https://huggingface.co/Qwen/Qwen3-14B/tree/40c069824f4251a91eefaf281ebe4c544efd3e18). Each model card includes a standalone inference example. The examples pin the original weight revisions shown below.

- [RLVR](https://huggingface.co/RenormalizationTech/Qwen3-14B-CMT-RLVR) · Rank 32 trained for 120 updates on bosonic normal ordering with verifier rewards.
  [`3a1692bfbd5ecf4096ff17db498d6f7304dda814`](https://huggingface.co/RenormalizationTech/Qwen3-14B-CMT-RLVR/tree/3a1692bfbd5ecf4096ff17db498d6f7304dda814)
- [RLAIF](https://huggingface.co/RenormalizationTech/Qwen3-14B-CMT-RLAIF) · Rank 8 trained for 12 GRPO updates on perturbation problems selected by teacher agreement and checked against exact references (seed 1). Use reserved decoding for the reported setting.
  [`bbb78bc8a167dec51cf1d9d6144c336babc9809a`](https://huggingface.co/RenormalizationTech/Qwen3-14B-CMT-RLAIF/tree/bbb78bc8a167dec51cf1d9d6144c336babc9809a)

## Run the CPU checks

From the repository root on Linux x86-64 with Python 3.13, install the [locked development environment](requirements/LOCKS.md). These checks use the included fixtures and require no model downloads or GPU.

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install --require-hashes --only-binary=:all: -r requirements/dev.lock
.venv/bin/python -m pip install --no-index --no-deps --no-build-isolation -e .
.venv/bin/python -m pytest -q \
  tests/test_p1.py tests/test_sw.py tests/test_operators.py \
  tests/test_rational.py tests/test_verifier.py \
  tests/rlaif/test_answer_key_rewards.py tests/rlaif/test_fermionic_tasks.py
```

## Reproduction scope

The public tree includes the [verifier](src/cmt_verifier/), [reward and data code](src/cmt_rl/), [experiment tools](tools/), [test fixtures](data/fixtures/) and [manifests](data/manifests/). The study pages report aggregate outcomes and limitations.

Some integration tests and historical runs require private files under `artifacts/` and `results/`. In particular, the P1 fixed-budget trainer, fresh evaluation and budget-curve scripts remain in the local archive. The public checkout alone cannot regenerate those experiments.

The online P1 runners also depend on archived training modules and receipts. In a development environment with PyTorch and safetensors installed, run the focused fixture checks with `PYTHONPATH=src:. python -m pytest -q tests/rlaif/test_p1*.py`.

## Build the research site

From the repository root in a separate Python 3.13 environment, run the following commands and open `build/pages/index.html`. The build checks internal links. [Figure regeneration](docs/benchmarks.md#reproduce-the-figures) uses the public aggregate data.

```bash
python -m pip install Markdown==3.10 latex2mathml==3.78.1
python tools/report/build.py
```

## Research guide

[Benchmark comparisons](docs/benchmarks.md) · [Project contributions and suggested citation](docs/references.md)

- [Physics problems and data sources](docs/physics.md) · [Theoretical overview](docs/theory.md) · [Learning objectives and reward construction](docs/learning.md)
- [Research design and benchmarks](cmt_rl_project_plan.md)
- [Supervised fine-tuning](docs/sft_experiments.md) and [two-family comparison](docs/sft_multifamily.md)
- [Reinforcement learning with verifiable rewards](docs/rlvr_experiments.md)
- [AI feedback and teacher-generated keys](docs/rlaif.md) and [PPO feasibility](docs/rlaif.md#13-p1-ppo-feasibility)

[Apache License 2.0](LICENSE)
