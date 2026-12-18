# Learning and rewards

Suppose a model computes the right denominator but loses a minus sign. A worked solution shows it every step. A preference pair indicates which of two answers is better. An exact reward tells it only whether the final answer passed. These signals support different training experiments.

The [theoretical overview](theory.md) asks how a reward redistributes probability among solutions. Here we describe the practical updates used to change a finite set of model parameters.

## What changes during training

We start with [Qwen3-14B](https://huggingface.co/Qwen/Qwen3-14B/tree/40c069824f4251a91eefaf281ebe4c544efd3e18). Given a problem x and the tokens already written, the model assigns a probability to the next token. We call this distribution the **policy**. Multiplying the conditional probabilities gives the probability of an entire response y.

$$
\pi_\theta(y\mid x)=\prod_{t=1}^{T}\pi_\theta(y_t\mid x,y_{<t})
$$

We keep the base weights fixed. [Low-rank adaptation (LoRA)](https://arxiv.org/abs/2106.09685) changes the action of a weight matrix by fitting two smaller matrices. For an input vector h, the modified layer computes

$$
Wh+\frac{\alpha}{r}BAh
$$

The inner dimension r limits the rank of the change. The released adapters target the attention query, key, value and output projections with α/r = 2. Each started from the original base with zero adapter contribution. The supervised checkpoints were separate experiments.

| Training method | Signal for one problem | What the optimizer tries to improve |
|---|---|---|
| Supervised fine-tuning (SFT) | A worked solution | Probability of its tokens |
| Direct preference optimization (DPO) | A preferred and a rejected response | Relative preference beyond the frozen model’s own preference |
| Proximal policy optimization (PPO) | A sampled solution, its score and a learned success estimate | Probability of actions that beat the estimate |
| Group relative policy optimization (GRPO) | Several sampled solutions and their scores | Probability of actions in above-average solutions for that problem |

The last two methods sample new answers from the current model. **RLVR and RLAIF describe how feedback is obtained.** Either kind of feedback can supply the scores for a policy update.

## How the reward was constructed

### RLVR · reinforcement learning with verifiable rewards

For [bosonic normal ordering](physics.md#bosonic-normal-ordering), the input specifies the weighted operator words. The model must place the polynomial in a final JSON block. The verifier parses that block into powers of the creation and annihilation operators and exact rational coefficients. It compares the entire polynomial with the reference obtained from the commutation relation. During dataset construction we [check the reference independently by acting on five number states](physics.md#why-five-number-states-suffice).

For example, normal ordering the word below produces two terms.

$$
a^2a^\dagger = a^\dagger a^2 + 2a
$$

| Candidate answer | What the verifier sees | Reward |
|---|---|---:|
| Both monomials, coefficients 1 and 2 | Complete exact polynomial | 1 |
| Both monomials, coefficients 1 and 1 | Valid polynomial, wrong coefficient | 0 |
| Only the first monomial | Missing contraction | 0 |
| Invalid final block | No usable answer | 0 |

The [reward function](../src/cmt_rl/rewards.py) scores the final answer alone. A verifier failure leaves the reward unavailable. Intermediate prose receives no partial credit. A valid answer can therefore reflect better formatting, better algebra or both. We report parse rates alongside exact counts in the [rank comparison](rlvr_experiments.md#final-rank-comparison).

### RLAIF · reinforcement learning from AI feedback

In [reinforcement learning from AI feedback](https://arxiv.org/abs/2309.00267), a model supplies feedback for training another model. We first tested a frozen model as a judge with no reference solution. It returned only 152 valid scores in 260 scheduled observations. Even after reserving answer space, the judge missed qualification criteria. We changed its role from grading each response to preparing answer keys before training. [Judge qualification](rlaif.md#1-reference-free-judge-qualification-history)

For the later energy-perturbation study we used two existing frozen models locally through Ollama, Gemma 4 31B (gemma4:31b) and Qwen3.8 27B (qwen3.8:27b-q4_K_M). We designed a worksheet and agreement procedure for them.

1. **Solve separately.** Each teacher sees the problem and computes the coefficients and intermediate contributions without seeing a reference answer.
2. **Exchange and revise.** Each teacher can inspect its own and its peer’s worksheet and revise once. The final votes share information. On a separate 32-problem teacher audit, correct agreements increased from 27 to 29. The original target was 31. [Teacher pilot](rlaif.md#11-p1-dpo-results-and-limitations)
3. **Require agreement.** Only matching rational triples enter the candidate key set. Agreement admitted 96 of 106 candidates for the online study.
4. **Check every admitted key.** A separate calculation produced the exact coefficients for all 96. Every key matched. The released seed-1 run used 48 of these problems.
5. **Score sampled responses.** The training code compared each parsed triple to the exact reference. A complete match before the cap earned 1. Wrong, malformed and capped answers earned 0.

**What the RLAIF label means here.** AI agreement selected which problems qualified. On the admitted set, matching the teachers and matching the verifier produced the same binary reward. This experiment cannot tell us how well training would tolerate incorrect AI labels. No teacher judged the student’s reasoning during the online run. [Training and grading code](../tools/rlaif/p1_online.py) · [Earlier key-generation studies](rlaif.md#2-ai-generated-answer-keys)

## SFT learns a worked solution

With the correct preceding tokens supplied at each step, [supervised fine-tuning](https://arxiv.org/abs/2203.02155) minimizes the average negative log probability of the demonstrated assistant tokens. Let M be their positions. Prompt tokens are excluded from the loss.

$$
L_{\mathrm{SFT}}=-\frac{1}{|M|}\sum_{t\in M}\log\pi_\theta(y_t^*\mid x,y^*_{<t})
$$

For a perturbation problem the demonstration can show each energy gap and rational contribution. During generation the model must condition on its own previous steps. An improvement in predicting a supplied solution need not survive an early arithmetic error. We measured both [prediction loss and generated accuracy](sft_experiments.md#2-compare-lora-ranks-on-independently-verified-p1).

## DPO learns a preference

[Direct preference optimization](https://arxiv.org/abs/2305.18290) uses a fixed pair of responses to the same prompt. Write y⁺ for the preferred response and y⁻ for the rejected one. First measure how much the trainable policy’s log probability has changed relative to the frozen reference.

$$
s_\theta(y)=\log\pi_\theta(y\mid x)-\log\pi_{\mathrm{ref}}(y\mid x)
$$

$$
L_{\mathrm{DPO}}=-\log\sigma\left(\beta\left[s_\theta(y^+)-s_\theta(y^-)\right]\right)
$$

The connection to the [Gibbs distribution](theory.md#a-variational-principle) is direct. At the ideal optimum the log probability ratio equals the reward divided by τ minus the log partition function. Taking a difference for two responses to the same problem cancels the partition function. Under a logistic preference model, fitting that difference gives the DPO loss above.

Here σ is the logistic function. Raising the preferred answer’s relative score reduces the loss. In the scaled P1 experiment we used β = 0.1 and 64 pairs. We scored standardized final blocks after the reasoning close. The loss compares supplied answers, so it can improve even when the probability of independently generating a complete correct answer stays low. In the [longer follow-up](rlaif.md#final-answer-dpo-convergence-follow-up), all three fits ranked all 64 training pairs correctly while generation gains remained uncertain.

## PPO and GRPO learn from sampled answers

The [online comparison](rlaif.md#online-comparison-at-3072-tokens) held the actor update and the 3,072-token budget fixed. Each of 12 batches contained four problems and four sampled responses per problem, for 192 responses per training arm. We took one AdamW step per batch. Both methods use a terminal reward R and an **advantage** A, which measures how much better a response was than a baseline.

### Why a final score can train every token

For a fixed problem, the goal is to increase expected reward. In the idealized case of sampling directly from a differentiable policy with fixed support, differentiating the sum over possible responses gives the policy gradient.

$$
\nabla_\theta \mathbb{E}_{y\sim\pi_\theta}[R(y)]
=\mathbb{E}_{y\sim\pi_\theta}\left[R(y)\sum_t\nabla_\theta\log\pi_\theta(y_t\mid s_t)\right]
$$

The state s at step t contains the problem and all tokens written so far. A positive reward pushes up the probability of the sampled path, without identifying which intermediate step was decisive. This matters for physics. The same reward can reinforce a correct energy denominator and the decision to stop reasoning in time.

A baseline depending only on the prefix can be subtracted without changing this ideal expectation, because the conditional probabilities sum to one and their derivatives sum to zero. The practical methods below use different baselines, normalization and clipping.

### PPO uses a learned baseline

Our [PPO](https://arxiv.org/abs/1707.06347) variant estimates the chance of success before each sampled token. A linear head followed by a sigmoid reads the model’s hidden state.

$$
A_t=R-V_\phi(s_t),\qquad L_V=\frac{1}{T}\sum_{t=1}^{T}(V_\phi(s_t)-R)^2
$$

A correct answer at a prefix with estimated success 0.8 gives an advantage of +0.2. Failure gives −0.8. We used the undiscounted final outcome at each active position, with no bootstrapped intermediate returns. The value loss updates only the head. We held the predicted baseline fixed when computing the policy gradient.

### GRPO compares draws from the same problem

[GRPO](https://arxiv.org/abs/2402.03300) replaces the learned head with the mean and sample standard deviation of the four rewards, including the current response. Each active token in response i receives the same advantage.

$$
A_i=\frac{R_i-\bar R}{s_R+10^{-4}},\qquad
s_R^2=\frac{1}{3}\sum_{j=1}^4(R_j-\bar R)^2
$$

For rewards (1, 0, 0, 0), the mean is ¼ and the sample standard deviation is ½. The successful response gets about +1.5 and each other response about −0.5. If all four rewards agree, every advantage is zero. This explains why the report tracks **mixed groups**, problems with both successful and unsuccessful responses.

### The shared policy update

Let q denote the distribution after temperature scaling and top-k and top-p filtering. The ratio compares the probability of a sampled token now with its probability under the policy that generated it.

$$
\rho_t=\frac{q_\theta(y_t\mid s_t)}{q_{\mathrm{old}}(y_t\mid s_t)}
$$

$$
J_t=\min\left(\rho_t A_t,\ \mathrm{clip}(\rho_t,0.8,1.2)A_t\right)
$$

Clipping limits the incentive to move the ratio farther in a favorable direction. With a single update per on-policy batch the ratio starts near one. This comparison mainly tests the choice of baseline.

We minimized the negative objective plus a sampled penalty for moving away from the frozen base. The penalty uses the temperature-scaled **full vocabulary** probabilities p, before filtering.

$$
d_t=\log p_{\mathrm{ref}}(y_t\mid s_t)-\log p_\theta(y_t\mid s_t)
$$

$$
L_t=-J_t+0.04\left(\exp(d_t)-1-d_t\right)
$$

This penalty estimates a Kullback–Leibler (KL) divergence, a measure of how much the token distribution changes relative to the frozen model. Sampling from the filtered distribution makes it a proxy for the full-distribution divergence. We averaged over active tokens within each response and then over responses. Forced closing tokens carried no gradient. The actor learning rate was 0.0001 and the PPO value head used 0.00005. [Implementation](../tools/rlaif/p1_online_train.py)

**The normal-ordering RLVR study used a different ratio.** It also standardized group rewards and used a clipped objective, but computed the likelihood ratio with full-vocabulary probabilities. It did not correct for top-k and top-p sampling. The [earlier optimizer](../tools/student_rlvr_reserved/optimizer.py) and [loss kernel](../tools/student_feasibility/gpu_kernel_14b.py) document the difference.

## Why shuffle rewards?

Permuting rewards within a group preserves the number of successes while changing which sampled trajectories get reinforced. A particular permutation can leave some labels in place. Even when the mean directional signal cancels over permutations, a finite run can move away from the initial weights. Later batches then sample from the changed policy.

The **within-usable shuffle** permuted labels only among parseable, uncapped responses. It preserved the disadvantage of failing to finish. The **full shuffle** included invalid responses and moved 72 labels. The **format-only** control rewarded every usable answer, including wrong ones. Each asks a different question about completion and mathematical content. [Control definitions and scores](rlaif.md#format-and-shuffle-controls)

[Return to benchmark results](index.md#benchmark-results) · [Physics and data](physics.md)
