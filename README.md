# Reinforcement learning for condensed-matter physics

How much of a model’s gain in physics accuracy comes from finishing more answers? We tested Qwen3-14B on generated problems in energy perturbation theory, Schrieffer–Wolff transformations and bosonic normal ordering.

**[Read the illustrated report](https://renormalizationtech.github.io/RL_LLM/)** · [Theory](https://renormalizationtech.github.io/RL_LLM/theory.html) · [Physics and verifiers](https://renormalizationtech.github.io/RL_LLM/physics.html#how-we-verify-the-reference-answers) · [Benchmarks](https://renormalizationtech.github.io/RL_LLM/benchmarks.html)

We independently check reference answers using characteristic polynomials and block diagonalization in SymPy. For bosons, we verify commutator algebra by applying operators to number states with exact rational arithmetic.

## Main findings

- **Accuracy.** On 128 new perturbation problems with two attempts each, group relative policy optimization (GRPO, seed 1) gained 7.81 percentage points over the base model. The paired 95% interval (−0.78 to +16.02) included zero, missing our prespecified validation criterion.
- **Correctness versus completion.** In a separate [exploratory comparison](https://renormalizationtech.github.io/RL_LLM/#two-paths-to-similar-scores), exact rewards (seed 1) and format-only rewards gave similar scores. Correcting complete but wrong answers accounted for 18 of 23 net gains under exact rewards. Format training mainly reduced incomplete or malformed answers.
- **Answer budget.** Without space reserved for the final answer, all 896 responses in a [3,072-token replay](https://renormalizationtech.github.io/RL_LLM/benchmarks.html#reasoning-needs-an-answer-budget) hit the limit.

![Exploratory accuracy differences with paired 95% intervals. GRPO seed 1 led format-only training by 0.78 percentage points, with an interval from −7.42 to +8.98.](docs/figures/effects.png)

*GRPO 1 and 2 use different training seeds. Format-only rewards any complete, parseable answer. Usable shuffle permutes rewards among those answers within each problem. Full shuffle includes every response.*

## Released adapters

Both low-rank adapters (LoRA) require [Qwen3-14B](https://huggingface.co/Qwen/Qwen3-14B/tree/40c069824f4251a91eefaf281ebe4c544efd3e18). The model cards include GPU examples. Each task has 256 attempts per model. Neither comparison established a statistically significant improvement at the 5% level.

| Task | Hugging Face adapter · weights | Base → adapter | Benchmark decoding |
|---|---|---|---|
| Energy shifts (validation) | [RLAIF](https://huggingface.co/RenormalizationTech/Qwen3-14B-CMT-RLAIF) · [`bbb78bc`](https://huggingface.co/RenormalizationTech/Qwen3-14B-CMT-RLAIF/tree/bbb78bc8a167dec51cf1d9d6144c336babc9809a) | 51.6% → 59.4% | 256 tokens reserved within 3,072 |
| Bosonic normal ordering | [RLVR](https://huggingface.co/RenormalizationTech/Qwen3-14B-CMT-RLVR) · [`3a1692b`](https://huggingface.co/RenormalizationTech/Qwen3-14B-CMT-RLVR/tree/3a1692bfbd5ecf4096ff17db498d6f7304dda814) | 3.1% → 12.1% | Direct, up to 4,096 tokens |

For [AI feedback (RLAIF)](https://renormalizationtech.github.io/RL_LLM/rlaif.html), two teachers selected problems by agreeing on answers that we checked against exact references. For [verifiable rewards (RLVR)](https://renormalizationtech.github.io/RL_LLM/rlvr_experiments.html), the verifier compared the parsed polynomial with the checked reference.

On a [separate test of unfamiliar bosonic structures](https://renormalizationtech.github.io/RL_LLM/rlaif.html#7-bosonic-training-across-multiple-seeds), every policy tested scored 0/320.

## Run the physics and verifier tests

Test reference calculations, independent symbolic checks, answer parsing and rewards on CPU without downloading models. Run from the repository root on Linux x86-64 with Python 3.13 and [locked dependencies](requirements/LOCKS.md).

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install --require-hashes --only-binary=:all: -r requirements/dev.lock
.venv/bin/python -m pip install --no-index --no-deps --no-build-isolation -e .
.venv/bin/python -m pytest -q \
  tests/test_p1.py tests/test_sw.py tests/test_operators.py \
  tests/test_rational.py tests/test_verifier.py \
  tests/rlaif/test_answer_key_rewards.py tests/rlaif/test_fermionic_tasks.py
```

## Code and reproducibility

[Verifiers](src/cmt_verifier/) · [Data and rewards](src/cmt_rl/) · [Experiment tools](tools/) · [Fixtures](data/fixtures/) · [Manifests](data/manifests/) · [Report source](docs/index.md)

The [public aggregate data](docs/figures/) reproduce the [figures](https://renormalizationtech.github.io/RL_LLM/benchmarks.html#reproduce-the-figures). Some integration tests and historical training runs require [unpublished modules and run records](https://renormalizationtech.github.io/RL_LLM/rlaif.html#public-evidence).

<details>
<summary>Build the research site locally</summary>

From the repository root in a separate Python 3.13 environment, run

```bash
python -m pip install Markdown==3.10 latex2mathml==3.78.1
python tools/report/build.py
```

The build checks internal links. Open `build/pages/index.html` to read the report.

</details>

[Apache License 2.0](LICENSE)
