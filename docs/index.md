# Reinforcement learning for condensed-matter physics

How much of a language model’s gain in physics accuracy comes from finishing more answers? On fresh perturbation problems, Qwen3-14B trained with group relative policy optimization (GRPO, seed 1) gained 7.81 percentage points over the base model. The 95% interval (−0.78 to +16.02) missed our requirement for a positive lower bound. In a separate exploratory comparison, rewarding correctness and rewarding format alone produced similar scores. The two approaches differed most in which errors disappeared.

[Code](https://github.com/RenormalizationTech/RL_LLM) · [Models](#research-adapters) · [Data](#reproduce-the-figures) · [References](references.md)

## One virtual transition

Consider two levels at energies 0 and 2 coupled by a weak perturbation λ. A virtual transition to the upper level and back lowers the ground-state energy. The absence of a diagonal perturbation makes the linear shift vanish.

$$
H=\begin{pmatrix}0&\lambda\\\lambda&2\end{pmatrix},\qquad E_-(\lambda)=-\frac{\lambda^2}{2}+O(\lambda^4)
$$

We ask for the three coefficients **(0, 0, −½)**. A sign error and an unfinished response both score zero. To distinguish them, we call a response **usable** if it finishes within the token budget and the verifier can read its final answer. A usable answer can still be wrong.

Our [physics problems](physics.md) use generated Hamiltonians and operator expressions with [independently checked solutions](physics.md#how-we-verify-the-reference-answers). For the two levels above, substituting the predicted energy into the characteristic polynomial cancels every term through second order. The main energy tests used four levels and complex couplings. We held the base model fixed and trained small sets of extra weights called adapters.

## Two paths to similar scores

In reinforcement learning, rewards guide the model toward responses that earn higher scores. GRPO compares four sampled solutions to the same problem. We varied which responses earned a reward. The **exact** rule required all three coefficients to be correct. The **format-only** rule rewarded any usable answer. Two controls shuffled rewards within each problem, either among usable responses or among all four.

On a fresh exploratory panel of 128 problems, each model made two attempts per problem. The base gave **133/256** exact answers, format-only training gave **154/256**, and exact-reward GRPO with the first training seed gave **156/256**.

![Net gains by error type. Format training gained 16 from capped or malformed responses. GRPO seed 1 gained 18 from usable wrong answers.](figures/transitions.png)

*Each cell counts errors corrected relative to the base minus correct answers lost to that error type. A capped answer ran out of tokens. The last column sums the three changes.*

Format training gained 16 of its 21 net correct answers from fewer incomplete or malformed responses. For GRPO, 18 of 23 net gains came from pairs where both responses were usable. These counts describe the error patterns. They cannot identify the cause of improvement.

![Paired accuracy differences on the controls panel. The comparison with format-only training spans zero.](figures/effects.png)

*Points show differences in exact accuracy. The 95% intervals resample whole problems, keeping paired attempts together. GRPO led format-only training by 0.78 percentage points (−7.42 to +8.98).*

## Benchmark results

The [prespecified validation](rlaif.md#p0-results) used a separate set of 128 problems. Exact-reward GRPO scored **152/256** against **132/256** for the base model. Because the interval for this gain included zero, we report the subsequent reward controls as exploratory.

The answer budget also mattered. We reserved 256 tokens for the final answer within a 3,072-token limit. Replaying the same prefixes without that intervention, all 896 responses across the tested policies ran out of space.

![Usable answers with and without reserved space at 3,072 tokens.](figures/reservation.png)

*Base, GRPO and the usable-shuffle control each had 256 attempts. Format-only used a subset of 128 attempts.*

Other tests revealed limits. Preference training improved the ranking of supplied answers without establishing a gain in generated answers. On a separate test of unfamiliar bosonic operator structures, every policy scored 0/320. [Benchmark tables, uncertainty and negative results](benchmarks.md)

## Conclusions

Getting a complete answer is part of measured physics performance. Our experiments leave open how much exact rewards add beyond that benefit and how well any gain transfers to new structures. The [theory](theory.md) explains why a format reward alone can raise accuracy.

## Project contributions

- [Independent checks of exact solutions](physics.md#how-we-verify-the-reference-answers) using characteristic polynomials, block diagonalization and bosonic ladder operators.
- [Matched training and reward controls](learning.md) for studying completion and mathematical correctness separately.
- Two public adapters and [reproducible figures](benchmarks.md#reproduce-the-figures) built from aggregate data.

### Research adapters

[Normal ordering](https://huggingface.co/RenormalizationTech/Qwen3-14B-CMT-RLVR) · [Energy perturbation theory](https://huggingface.co/RenormalizationTech/Qwen3-14B-CMT-RLAIF)

### Reproduce the figures

[Counts](figures/results.csv) · [Paired comparisons](figures/contrasts.csv) · [Training statistics](figures/training.csv) · [Plotting instructions](benchmarks.md#reproduce-the-figures)
