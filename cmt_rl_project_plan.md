# Condensed-Matter Reinforcement Learning for LLM Reasoning

## 1. Project objective

Build an end-to-end reinforcement-learning project in which a relatively small open-source LLM is improved on condensed-matter physics problems using two reward mechanisms:

1. **RLVR — Reinforcement Learning with Verifiable Rewards**
   - Reward comes from deterministic physics/symbolic verification.

2. **RLAIF — Reinforcement Learning from AI Feedback**
   - Reward comes from a stronger cloud LLM acting as a physics judge.

The emphasis is **practical ML/RL engineering and a strong public portfolio project**, rather than maximizing research novelty.

The core comparison is:

\[
\boxed{
M_{\mathrm{base}},
\qquad
M_{\mathrm{RLVR}},
\qquad
M_{\mathrm{RLAIF}},
\qquad
M_{\mathrm{judge}}
}
\]

Optional only if trivially easy:

\[
M_{\mathrm{SFT}}.
\]

Do not add DPO, PPO baselines, hybrid rewards, multiple base models, or extensive ablation studies in the first version.

---

## 2. Desired portfolio outcome

At the end of the project, the public repository should demonstrate experience with:

- open-source LLM inference;
- LoRA/QLoRA;
- reinforcement-learning post-training;
- GRPO;
- RLVR;
- RLAIF;
- symbolic verification;
- reward engineering;
- structured generation;
- evaluation and benchmarking;
- Hugging Face model publication;
- scientific LLM applications.

The ideal GitHub README tells a very simple story:

> We take a small open-source language model and train the same frozen base model using either deterministic condensed-matter physics rewards or feedback from a much stronger cloud LLM. We then compare the resulting LoRA adapters on held-out condensed-matter problems.

---

## 3. Scope

The one-week version should NOT attempt a general condensed-matter verifier.

Restrict training to physics where deterministic verification is straightforward.

### Tier 1 — implement first

#### Perturbation expansions

Examples:

\[
H=H_0+\lambda V
\]

and ordinary perturbative expansions such as

\[
E_n
=
E_n^{(0)}
+\lambda E_n^{(1)}
+\lambda^2 E_n^{(2)}
+\cdots.
\]

Verification:

- symbolic equivalence;
- expansion order;
- coefficients.

#### Schrieffer–Wolff transformations

Use

\[
H_{\rm eff}
=
Pe^SHe^{-S}P
\]

with

\[
e^SHe^{-S}
=
H+[S,H]
+\frac12[S,[S,H]]
+\cdots.
\]

Verification:

- commutators;
- expansion order;
- effective Hamiltonian coefficients;
- Hermiticity;
- block structure.

#### Simple operator/bosonic expansions

For example,

\[
[a,a^\dagger]=1
\]

and basic Holstein–Primakoff expansion:

\[
S^z=S-a^\dagger a,
\]

\[
S^+
=
\sqrt{2S}
\left(
a-\frac{a^\dagger aa}{4S}+\cdots
\right).
\]

Verification:

- operator identities;
- normal ordering;
- perturbative order;
- symbolic coefficients.

These three are sufficient for v1.

---

## 4. Topics deferred to version 2

Do NOT spend the first week implementing sophisticated verification for:

- Kubo response theory;
- optical conductivity;
- complicated Feynman diagrams;
- interacting Green's functions;
- multi-magnon self-energy diagrams;
- parton gauge theories;
- Berry phases;
- Chern numbers;
- Wilson loops.

These should appear in the README as future extensions.

If the basic framework is working early, one simple Kubo or diagram family can be added as a demonstration, but it should not block release.

---

## 5. Existing condensed-matter benchmarks

Use established public CMT benchmarks primarily for **evaluation**, not RL training.

### CMPhysBench

Reference:

**CMPhysBench: A Benchmark for Evaluating Large Language Models in Condensed Matter Physics**, ICLR 2026.

Approximately 520 graduate-level condensed-matter calculation problems.

Relevant areas include:

- magnetism;
- strongly correlated systems;
- superconductivity;
- semiconductors;
- theoretical foundations.

Also provides the SEED mathematical-expression evaluation methodology.

#### Role

Use a manageable subset of relevant questions as an external evaluation:

\[
\boxed{\text{RL training data} \ne \text{CMPhysBench evaluation data}}
\]

This makes improvement much more convincing.

### CMT-Benchmark

Reference:

**CMT-Benchmark: A Benchmark for Condensed Matter Theory Built by Expert Researchers**, ICLR 2026.

Contains research-level problems written by condensed-matter theorists and includes programmatic evaluation infrastructure, including handling of symbolic noncommuting operators.

#### Role

Use a small selected subset as a difficult external evaluation.

Do not attempt to optimize specifically for this benchmark during week one.

---

## 6. Training data

Do not use benchmark questions as the primary RL training set.

Generate a compact parameterized training dataset.

For example, create templates for

\[
H=H_0+\lambda V
\]

with randomized parameters.

A template can produce many problems:

\[
x_i=f(\theta_i)
\]

with automatically computed answer

\[
y_i^*=g(\theta_i).
\]

Start with perhaps:

\[
10-30
\]

physics templates producing

\[
1,000-5,000
\]

training prompts.

That is sufficient to demonstrate the RL pipeline.

The goal is NOT to build a huge dataset.

The goal is:

\[
\boxed{\text{verified problem generator + RL environment}}
\]

---

## 7. Verifier

Build a small reusable package:

```text
cmt_verifier/
```

with something approximately like:

```text
symbolic.py
perturbation.py
operators.py
reward.py
```

The initial verifier should use existing symbolic tools rather than building a CAS.

Primary engine:

\[
\boxed{\text{SymPy}}
\]

Adapt ideas from:

1. **CMT-Benchmark**
   - symbolic grading;
   - noncommuting operators;
   - normal ordering.

2. **CMPhysBench / SEED**
   - mathematical-expression comparison;
   - partial-credit philosophy.

3. Existing RLVR/QFT projects
   - structured outputs;
   - executable tests;
   - deterministic rewards.

We borrow their verification architecture rather than building a high-energy-physics verifier.

---

## 8. Minimal verifier API

The first implementation only needs a handful of operations:

```python
verify_expression(...)
verify_series(...)
verify_matrix(...)
verify_commutator(...)
verify_perturbative_order(...)
```

Potential output:

```python
{
    "final_correct": 1.0,
    "order_correct": 1.0,
    "algebra_correct": 0.8,
    "reward": 0.92
}
```

This is already enough for GRPO.

---

## 9. Structured target output

The model should not be forced to make arbitrary natural language machine-readable.

Request something like:

```text
<reasoning>
...
</reasoning>

<final>
...
</final>
```

The verifier parses only:

```text
<final>
```

initially.

This is intentional.

Version 1 evaluates whether the final physics result is correct, not whether every chain-of-thought step is formally verified.

That makes the project dramatically easier.

---

## 10. RLVR reward

A minimal reward can simply be:

\[
R_{\rm VR}
=
R_{\rm symbolic}
+
R_{\rm format}.
\]

For example:

\[
R_{\rm symbolic}\in[0,1]
\]

and a small formatting reward ensures the model produces parsable output.

Avoid an elaborate reward function initially.

A perfectly reasonable first version is:

\[
R=
\begin{cases}
1,&\text{symbolically correct}\\
0,&\text{incorrect}
\end{cases}
\]

plus perhaps partial credit where appropriate.

Only improve the reward once the basic RL run works.

---

## 11. RL algorithm: GRPO only

Use:

\[
\boxed{\text{GRPO}}
\]

for both RLVR and RLAIF.

Canonical reference:

**Shao et al., DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models**, 2024.

GRPO is attractive because one prompt generates a group:

\[
y_1,y_2,\ldots,y_G
\]

with rewards

\[
r_1,r_2,\ldots,r_G.
\]

The relative advantage is approximately

\[
A_i
=
\frac{r_i-\bar r}
{\sigma_r+\epsilon}.
\]

This avoids maintaining the critic/value model used by PPO.

For a portfolio project, being able to explain and implement

\[
\boxed{\text{LoRA + GRPO + custom reward}}
\]

is considerably more valuable than implementing many RL algorithms.

---

## 12. Base LLM and adapter training

Use one small open-weight model.

Ideal range:

\[
\boxed{3\text{B}-8\text{B initially}}
\]

rather than 20B+.

Why?

GRPO requires generating multiple responses per prompt, so rollout inference is often more costly than ordinary SFT.

Use:

\[
\boxed{\text{frozen base + LoRA}}
\]

or, if necessary,

\[
\boxed{\text{4-bit base + QLoRA}}.
\]

The policy is

\[
W=W_0+BA
\]

where only

\[
A,B
\]

are updated.

This itself is an important CV skill:

> Parameter-efficient reinforcement learning of open-source LLMs using LoRA/QLoRA and GRPO.

---

## 13. RLVR model

Training loop:

\[
x
\rightarrow
M_{\rm base+LoRA}
\rightarrow
\{y_1,\ldots,y_G\}
\]

then

\[
y_i
\rightarrow
V_{\rm physics}
\rightarrow
r_i
\]

then

\[
r_i
\rightarrow
\text{GRPO}
\rightarrow
\Delta\theta_{\rm LoRA}.
\]

Output:

\[
\boxed{M_{\rm RLVR}}
\]

published as a Hugging Face LoRA adapter.

---

## 14. RLAIF model

Make the second branch almost identical.

Same:

- base model;
- LoRA configuration;
- prompts;
- GRPO code;
- rollout count.

Change only the reward:

\[
r_i
=
J_{\rm cloud}(x,y_i).
\]

The judge gets a fixed rubric such as:

```text
Evaluate whether the proposed condensed-matter physics
answer is correct.

Return a score between 0 and 1.

Consider:
1. mathematical correctness
2. physical correctness
3. perturbative consistency
4. final answer correctness
```

Output:

\[
\boxed{M_{\rm RLAIF}}.
\]

This controlled comparison makes the repository much easier to understand.

---

## 15. Cloud judge

Choose one strong cloud model.

Do not compare several judges in v1.

Its roles:

### RLAIF training

\[
J(x,y)\rightarrow R.
\]

### Evaluation

Ideally use deterministic physics grading wherever possible.

For qualitative reasoning questions, the judge can evaluate explanations.

Be transparent that judge-based evaluation is not independent from RLAIF training.

---

## 16. Model comparison

The core result is only four models:

\[
\boxed{
\begin{array}{ll}
1.&M_{\rm base}\\
2.&M_{\rm RLVR}\\
3.&M_{\rm RLAIF}\\
4.&M_{\rm judge}
\end{array}}
\]

Optional fifth model:

\[
M_{\rm SFT}
\]

only if producing an SFT baseline takes very little extra work.

Do not delay release for it.

---

## 17. Evaluation

Use three simple evaluation sets.

### A. Generated held-out set

Same task families as training but unseen parameters.

Perhaps:

\[
200-500
\]

examples.

This tells us whether training actually worked.

### B. Out-of-template hand-written set

Prepare perhaps:

\[
20-50
\]

questions manually.

These should resemble actual condensed-matter problems rather than generator templates.

Use topics such as:

- perturbation theory;
- Schrieffer–Wolff;
- spin-wave expansion;
- simple response theory.

This is a much stronger generalization test.

### C. Public CMT benchmark subset

Select relevant problems from:

- CMPhysBench;
- CMT-Benchmark.

The purpose is not achieving SOTA.

The question is simply:

\[
\text{Does RL training improve external CMT performance?}
\]

Even a small positive effect is useful.

---

## 18. Metrics

Keep them simple.

Report:

\[
\text{Physics verifier accuracy}
\]

and

\[
\text{Judge score}.
\]

Perhaps:

| Model | Generated | Hand-written | Public benchmark |
|---|---:|---:|---:|
| Base | ... | ... | ... |
| RLVR | ... | ... | ... |
| RLAIF | ... | ... | ... |
| Judge | ... | ... | ... |

That table should be prominently displayed in the README.

---

## 19. One-week execution plan

### Day 1 — Environment + baseline

Set up:

- Hugging Face Transformers;
- PEFT;
- TRL or equivalent GRPO implementation;
- chosen small base model;
- inference;
- LoRA.

Run baseline model on a small CMT question set.

Deliverable:

```text
baseline.py
```

### Day 2 — Problem generator + verifier

Implement:

```text
cmt_verifier/
problem_generator/
```

Support:

- symbolic expressions;
- perturbative expansions;
- simple Schrieffer–Wolff;
- basic operator problems.

Generate approximately:

\[
1,000+
\]

verified examples.

Unit-test verifier extensively.

Deliverable:

```text
data/train.jsonl
data/test.jsonl
```

### Day 3 — RLVR

Connect verifier reward to GRPO.

Perform a small smoke test:

\[
50-100
\]

training steps.

Verify reward actually improves.

Then launch the main LoRA run.

Deliverable:

```text
train_rlvr.py
```

and LoRA checkpoint.

### Day 4 — RLAIF

Implement cloud-judge API.

Require strict structured reward:

```json
{"score": 0.83}
```

Cache all judge responses so repeated experiments do not repeatedly incur API cost.

Train identical LoRA configuration using judge reward.

Deliverable:

```text
train_rlaif.py
```

and second LoRA checkpoint.

### Day 5 — Evaluation

Evaluate:

\[
M_{\rm base},
M_{\rm RLVR},
M_{\rm RLAIF},
M_{\rm judge}.
\]

On:

- generated held-out examples;
- manual CMT examples;
- selected public benchmark questions.

Create plots and tables.

### Day 6 — Repository cleanup

Turn experimental code into something another person can actually run.

Repository:

```text
cmt-rl/
├── README.md
├── requirements.txt
├── configs/
├── cmt_verifier/
│   ├── symbolic.py
│   ├── operators.py
│   ├── perturbation.py
│   └── reward.py
├── data/
├── scripts/
│   ├── generate_data.py
│   ├── evaluate.py
│   ├── train_rlvr.py
│   └── train_rlaif.py
├── examples/
└── results/
```

Add reproducible commands.

### Day 7 — Public release

Publish:

#### GitHub

Code, documentation, verifier, and evaluation.

#### Hugging Face

Two adapter repos:

```text
<base>-cmt-rlvr
```

and

```text
<base>-cmt-rlaif
```

Potentially publish the generated CMT dataset too.

Add plots and example generations to the README.

---

## 20. README should emphasize the engineering story

Opening description could say:

> This project explores reinforcement-learning post-training of a small open-source LLM for condensed-matter physics. Using the same frozen base model and LoRA adapters, we compare GRPO training with deterministic symbolic physics rewards (RLVR) against rewards generated by a frontier LLM judge (RLAIF).

Then immediately show:

```text
Base model
   │
   ├── Physics verifier ── GRPO ── RLVR LoRA
   │
   └── Cloud LLM judge ── GRPO ── RLAIF LoRA
```

Then results.

A recruiter should understand the project in approximately 30 seconds.

---

## 21. CV framing

The finished project could support a bullet approximately like:

> **Built an RL post-training pipeline for open-source LLMs using GRPO and LoRA/QLoRA, developing symbolic condensed-matter physics verifiers for RLVR and comparing physics-grounded rewards against frontier-LLM feedback (RLAIF); released training code and adapters on GitHub/Hugging Face.**

If there are measurable improvements:

> **Improved held-out condensed-matter reasoning accuracy from X% to Y% using verifier-guided RL.**

That second quantitative bullet is much stronger if the result supports it.

---

## 22. Success criteria

For this project, success does NOT mean publishing a paper.

### Minimum success

- GRPO works;
- LoRA trains;
- custom symbolic reward works;
- RLAIF judge reward works;
- both adapters are released;
- reproducible GitHub repo exists.

That's already a successful portfolio project.

### Strong success

RLVR or RLAIF improves held-out physics performance.

### Excellent success

Improvement transfers to CMPhysBench/CMT-Benchmark.

At that point it may be worth developing into a paper.

---

## 23. Explicitly defer these

To preserve the one-week target:

\[
\boxed{\text{No multiple base models}}
\]

\[
\boxed{\text{No multiple judge models}}
\]

\[
\boxed{\text{No full general CMT verifier}}
\]

\[
\boxed{\text{No complicated diagram parser initially}}
\]

\[
\boxed{\text{No exhaustive hyperparameter search}}
\]

\[
\boxed{\text{No publication-quality ablations initially}}
\]

The architecture should leave room for all of them later.

---

## 24. Final project structure

The project can be summarized as:

\[
\boxed{
\text{CMT problems}
\rightarrow
\begin{cases}
\text{symbolic physics verifier}\\
\text{frontier LLM judge}
\end{cases}
\rightarrow
\text{GRPO}
\rightarrow
\text{LoRA}
}
\]

producing

\[
\boxed{
M_{\rm RLVR}
\quad\text{vs}\quad
M_{\rm RLAIF}
}
\]

and comparing both against

\[
\boxed{
M_{\rm base}
\quad\text{and}\quad
M_{\rm judge}.
}
\]

This is intentionally small enough to finish, but it demonstrates the main pieces of a modern LLM RL post-training workflow.
