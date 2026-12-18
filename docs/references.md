# Citations and sources

Use the repository citation for the software and reported results. For work based on a released adapter, also identify the exact weights and the decoding settings you used.

## Cite this project

> *Reinforcement learning for condensed-matter physics*. Research software, evaluation data and documentation (2026). [RenormalizationTech/RL_LLM, revision ba07689](https://github.com/RenormalizationTech/RL_LLM/tree/ba07689246a51ea23f76156b790b1bf2283e0160).

The citation above identifies the original public release of the study code and aggregate data. Substitute your checkout’s commit if you use another version.

```bibtex
@misc{rl_llm_cmt_2026,
  title = {Reinforcement learning for condensed-matter physics},
  year = {2026},
  howpublished = {GitHub repository, RenormalizationTech/RL\_LLM},
  url = {https://github.com/RenormalizationTech/RL_LLM/tree/ba07689246a51ea23f76156b790b1bf2283e0160}
}
```

## Project contributions

- **Physics evaluation.** The [problem generators](../src/cmt_rl/dataset_pool.py) and [verifiers](../src/cmt_verifier/) combine controlled variations of Hamiltonians and operator words with independent checks of the exact answers.
- **Controlled comparisons.** The [online training code](../tools/rlaif/p1_online.py) and [reward controls](../tools/rlaif/p1_controls.py) compare different ways to estimate success and separate mathematical correctness from completion.
- **Research artifacts.** The [two adapter releases](benchmarks.md#research-adapters) include inference examples and checkpoint provenance. The [public data and plotting scripts](benchmarks.md#reproduce-the-figures) reproduce the figures. The [evidence guide](rlaif.md#public-evidence) describes which analyses require private records.

## Physics background

- B. Zwiebach, [Perturbation theory](https://ocw.mit.edu/courses/8-06-quantum-physics-iii-spring-2018/a0889c5ca8a479c3e56c544d646fb770_MIT8_06S18ch1.pdf#page=9), MIT Quantum Physics III. The sign of each second-order contribution follows from the energy denominator.
- S. Bravyi, D. P. DiVincenzo and D. Loss, [Schrieffer–Wolff transformation for quantum many-body systems](https://arxiv.org/abs/1105.0675). Our study uses the second-order effective Hamiltonian in a fixed retained basis.
- P. Blasiak, [Combinatorics of boson normal ordering and some applications](https://arxiv.org/abs/quant-ph/0507206). We study finite sums of short, single-mode operator words.

## Methods and models

| Topic | Primary source |
|---|---|
| Base language model | [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388) and the [exact Qwen3-14B snapshot](https://huggingface.co/Qwen/Qwen3-14B/tree/40c069824f4251a91eefaf281ebe4c544efd3e18) |
| Parameter-efficient training | [LoRA](https://arxiv.org/abs/2106.09685) |
| Demonstrations and preference training | [Supervised instruction tuning](https://arxiv.org/abs/2203.02155) and [direct preference optimization](https://arxiv.org/abs/2305.18290) |
| Policy updates | [Proximal policy optimization](https://arxiv.org/abs/1707.06347) and [DeepSeekMath, which introduced GRPO](https://arxiv.org/abs/2402.03300) |
| Feedback | [Reinforcement learning from AI feedback](https://arxiv.org/abs/2309.00267) and [rule-based reasoning rewards in DeepSeek-R1](https://arxiv.org/abs/2501.12948) |

The [implementation guide](learning.md) specifies the objectives we used. In particular, the two AI teachers selected eligible energy problems by agreement, and the training pipeline checked every admitted key against an exact reference.

## Datasets

- [CMPhysBench paper](https://arxiv.org/abs/2508.18124) and [dataset snapshot](https://huggingface.co/datasets/weidawang/CMPhysBench/tree/43d185851f731e23aa5737c3667b3a9e87bf8cd1). We used training examples for a short supervised pipeline check.
- [CMT-Benchmark paper](https://arxiv.org/abs/2510.05228) and [corrected dataset snapshot](https://huggingface.co/datasets/CMTBenchmark/cmt_benchmark/tree/35e1697c9ae50f7eba63762113aeb6d98964f245). We reserved all 50 examples. The reported physics scores use [project-generated problems](physics.md#where-the-data-came-from).
- [ToTTo](https://arxiv.org/abs/2004.14373) supplied tables for an [auxiliary factual correction study](rlaif.md#9-totto-factual-correction).
