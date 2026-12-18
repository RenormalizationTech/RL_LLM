# Can reinforcement learning improve physics reasoning?

Every virtual excitation out of a nondegenerate ground state contributes a nonpositive second-order energy shift. A language model can state this rule and still predict a positive shift. Can reinforcement learning make its calculations more reliable when the Hamiltonian changes?

We use small condensed-matter problems to study how a model applies domain knowledge. The spectrum and couplings vary while the governing law stays fixed. Exact arithmetic lets us test each result without judging the argument by its fluency.

To earn credit, the model must also stop reasoning and report its answer. We can exploit this distinction experimentally. What happens if we reward a complete answer even when its sign is wrong?

## An ensemble of possible solutions

Fix a Hamiltonian and a target level. Repeatedly sampling a language model produces an ensemble of responses. Two paths can arrive at the same energy shift by different arguments. Another path may reach the token limit before giving a value. We label the problem x and the entire response y, including its stopping point.

The model and its decoding rule define a **policy**, the probability distribution over these paths. Let q₀ be the distribution before adaptation and q the distribution we would like to learn. A reward R assigns a number to the outcome of each path. For an exact-answer task it is one for a complete, correct result and zero otherwise.

**Reinforcement learning** uses responses sampled from the current policy and their rewards to change the probabilities of future responses. One final score suffices for an update, but it cannot identify which step in a derivation made the difference.

## A variational principle

For a fixed problem, consider maximizing the mean reward while assigning a cost to moving probability away from the reference ensemble. A natural measure of that change is the relative entropy, also called the Kullback–Leibler divergence.

$$
\mathcal{J}[q]=\sum_y q(y)R(y)-\tau\sum_y q(y)\log\frac{q(y)}{q_0(y)}
$$

We suppress x and take τ positive. With energy identified as −R, maximizing this functional is equivalent to minimizing a free energy relative to the reference measure q₀. Varying q over normalized distributions supported by q₀ gives a Gibbs distribution.

$$
q_*(y)=\frac{q_0(y)e^{R(y)/\tau}}{Z},\qquad
Z=\sum_y q_0(y)e^{R(y)/\tau}
$$

For a binary reward, each successful path gains the same factor exp(1/τ) in statistical weight relative to any unsuccessful path. The reference weights still matter. A path with zero reference probability stays absent in this idealization. A finite sample cannot establish that a path has zero probability.

In this [variational model](https://arxiv.org/abs/2305.18290), τ sets the cost of changing the distribution. The decoding temperature instead controls how tokens are sampled. The key prediction concerns the odds of a correct answer among completed, parseable responses to a fixed problem.

## What a reward can distinguish

Partition the ensemble into three classes. A response can be exact, usable but wrong, or unusable because it ran out of space or failed to parse. A usable answer has a well-defined mathematical result that we can check.

| Outcome for a given problem | Exact reward | Format reward |
|---|---:|---:|
| Correct final coefficients | 1 | 1 |
| Valid coefficients with a sign error | 0 | 1 |
| Incomplete or malformed answer | 0 | 0 |

For the format reward, the Gibbs factor is identical for every usable response. It cancels when we take the ratio of correct to wrong usable answers **for that problem**. A format reward can therefore raise total accuracy even if the conditional accuracy stays fixed. When both outcomes have positive probability, the exact reward multiplies the odds of a correct answer by exp(1/τ).

The following identity holds for any policy, independent of the variational model, whenever usable answers have positive probability.

$$
P(\mathrm{exact})=P(\mathrm{usable})\,P(\mathrm{exact}\mid\mathrm{usable})
$$

We can read both factors from the [six-policy comparison](rlaif.md#six-policy-evaluation). The table shows three policies on the same 128 new problems with two draws each.

| Policy | Usable / all | Exact / usable | Exact / all |
|---|---:|---:|---:|
| Frozen base | 213/256 (83.2%) | 133/213 (62.4%) | 133/256 (52.0%) |
| Format reward | 227/256 (88.7%) | 154/227 (67.8%) | 154/256 (60.2%) |
| Exact reward, GRPO seed 1 | 216/256 (84.4%) | 156/216 (72.2%) | 156/256 (60.9%) |

The format-trained model produced 14 more usable responses and 21 more exact answers than the base. The exact-reward model produced only three more usable responses but gained 23 exact answers. The [paired transitions](rlaif.md#paired-response-transitions) show which errors changed.

Restricting each comparison to attempts where both policies returned usable answers, the gain over base was 2.63 percentage points for format training (190 paired attempts) and 10.06 points for exact rewards (179). Even this restriction selects different subsets.

The pooled conditional accuracy rose from 62.4% to 67.8% under format training. Different problems can enter each policy’s usable subset. These averages cannot test the fixed-problem prediction or establish a gain in mathematical ability.

## From the ideal ensemble to a trained model

There are far too many paths to calculate Z by enumeration. Instead we sample a few responses, compare each reward to a baseline and adjust a small set of weights. A response that beats the baseline contributes a gradient favoring its sampled tokens. A response below the baseline contributes the opposite sign.

In the online comparison, **proximal policy optimization (PPO)** learned to predict success from the partial solution. **Group relative policy optimization (GRPO)** compared each attempt with the mean and spread of all four rewards for that problem. If all four attempts received the same score, the group supplied no relative reward signal to GRPO. A model that rarely completes an answer can therefore be hard to train at a short token budget.

The matched online runs took 12 updates with low-rank adapters, a clipped objective and a sampled token-level penalty. The weights are shared across prompts, so an update on one problem can affect many others. The Gibbs solution provides a reference for interpreting these finite updates. The [learning and rewards guide](learning.md) gives the gradient, the two baselines, the actual loss and the distinction between training from examples, preferences and sampled outcomes.

## What would establish transfer?

If training improves a transferable rule, gains should persist when we change the structure of the problem and compare under the same decoding conditions. Changing numerical parameters tests one level of generalization. Requiring a different pattern of virtual transitions or an unfamiliar operator word is a stronger test.

The perturbation controls were exploratory. The exact-reward model led format-only training by 0.78 percentage points with a paired 95% interval from −7.42 to +8.98. A separate [bosonic structural test](rlaif.md#7-bosonic-multi-seed-campaign-and-audited-key-closeout) yielded zero exact answers in 320 attempts for every policy. These results leave open how much training improved transferable physics knowledge.

[Explore the physics problems](physics.md) · [Inspect the optimization methods](learning.md) · [Read the experimental results](index.md#benchmark-results)
