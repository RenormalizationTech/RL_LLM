# Verifiable reasoning in condensed-matter physics

How do reasoning budgets and reinforcement learning affect a language model’s ability to solve physics problems exactly? This project studies Qwen3-14B with LoRA on energy perturbation theory (P1), Schrieffer–Wolff transformations, and bosonic normal ordering. An independent verifier checks the final mathematical answers.

**Work in progress.** The P1 GRPO study is complete. A preliminary offline probe found that partial answers carry some information about eventual correctness. The next experiment compares online PPO and GRPO at a fixed 3,072-token budget. Online PPO training has yet to start.

## Selected findings

| Study | Result |
|---|---|
| [Reasoning budget](docs/rlaif.md#fresh-p1-evaluation) | On 64 fresh P1 problems with two draws each, base accuracy rose from 2/128 at 2,048 tokens to 69/128 at 3,072 and 92/128 at 4,096. |
| [Fixed-budget GRPO](docs/rlaif.md#p1-fixed-budget-grpo-pilot-at-3072-tokens) | The 28.1 percentage point development gain did not replicate. At 3,072 tokens the mean gain on fresh problems was 1.2 points (95% interval −10.9 to +12.5). |
| [Final-answer reservation](docs/p1_reserved_inference.md) | Reserving 256 of 4,096 tokens for the final answer raised exact accuracy from 3/16 to 13/16 in a small P1 repeatability check. |
| [Verifiable rewards](docs/rlvr_experiments.md#final-rank-comparison) | On normal ordering, the starting adapter scored 8/256 exact. Rank 8 scored 21/256 and rank 32 scored 31/256. One run per rank limits the comparison. |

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

## Research guide

- [Research design and benchmarks](cmt_rl_project_plan.md)
- [Supervised fine-tuning](docs/sft_experiments.md) and [two-family comparison](docs/sft_multifamily.md)
- [Reinforcement learning with verifiable rewards](docs/rlvr_experiments.md)
- [AI feedback and teacher-generated keys](docs/rlaif.md) and [PPO feasibility](docs/rlaif.md#13-p1-ppo-feasibility)

[Apache License 2.0](LICENSE)
