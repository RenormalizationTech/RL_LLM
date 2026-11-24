# Condensed-matter reinforcement learning for LLM reasoning

Status: T1–T6 accepted, including the certified production dataset; offline T8a format work in progress and T7 GPU/model feasibility pending. Work advances by dependencies and acceptance gates, without calendar deadlines. No training or model evaluation results exist yet.

## 1. Objective and scope

Improve one small open-weight LLM on bounded condensed-matter calculation problems using GRPO and LoRA. Train two branches independently from the same frozen base and identical initial adapter state:

- **RLVR:** deterministic final-answer verification.
- **RLAIF:** reference-free final-answer judgment by a separate frozen local open-weight model.

Evaluate the base and both adapters under the same independent correctness protocol. An optional separate-model solver is a contextual reference with different capacity and compute requirements, not a matched baseline or an oracle. No cloud API or paid service is required. The engineering goal is reproducible training, trustworthy rewards, and defensible evaluation. Improvement is an empirical outcome, not a requirement for declaring the pipeline functional.

Required release outcome: upload both selected trained LoRA adapters to Hugging Face, following tuneLLM's staged, manifest-verified publication and remote reload workflow. Local adapter packages alone do not satisfy this goal.

Initial families: finite-matrix perturbation theory, finite-dimensional Schrieffer–Wolff (SW), and restricted single-mode bosonic algebra. Establish them separately before mixing. Defer general condensed-matter verification, Kubo/response/diagram/topology extensions, PPO/DPO, hybrid rewards, multiple base/judge models, and exhaustive searches by scope rather than schedule. SFT is optional; if format bootstrapping becomes necessary, apply the identical bootstrap to both branches and evaluate that shared starting model explicitly.

## 2. Responsibilities and review

- Project manager: scope, decisions, task ownership, integration, and reporting.
- Scientific advisor (`rl-science`, Codex): physics, oracle independence, leakage, experimental design, and interpretation; audits worker outputs.
- Code worker (`rl-worker`, Codex): assigned implementation, meaningful tests, reproducible artifacts, and audit fixes.

The Codex advisor and worker reviewed this roadmap and its corrections. One agent owns each file during edits. Passing a plan review does not imply passing implementation gates.

The user authorized continued work until their response is genuinely needed and standing approval for routine project-local dependency installations. Use isolated environments and recorded locks; the PM may approve those worker dialogs without repeatedly asking the user.

## 3. Physics specifications

Every template declares domains, units/dimensionless conventions, symbols, basis ordering, expansion parameter/order, requested observable, and answer equivalence. Reject ill-defined instances during generation. Keep grading references separate from public prompts.

### P1: nondegenerate finite-matrix energy expansions

Start with dimensions 2–4, diagonal H0 with rational eigenvalues, Hermitian V, dimensionless lambda, and a specified isolated target state n. Declare a positive minimum target gap. For H = H0 + lambda V, request coefficients through second order:

    E_n = epsilon_n + lambda V_nn
          + lambda**2 sum_{m != n} V_nm V_mn / (epsilon_n - epsilon_m)
          + O(lambda**3).

For complex Hermitian V the numerator is V_nm V_mn, not V_nm squared. Exclude degenerate/near-degenerate targets and defer eigenvectors with their phase/normalization equivalences.

Initial executable P1 subset: numerically instantiated exact rational H0 and rational real/imaginary parts of V. Allow non-target degeneracy; only the requested target must be isolated. Generator defaults: H0 entries in [-8,8], V real/imaginary components in [-3,3], reduced denominators at most 4, and target gap at least 1/2. Declare one common energy unit and dimensionless lambda. Symbolic-parameter answers remain a later versioned extension of the bounded verifier, not a claim about the initial rational grammar.

Reference route: perturbative formula. Independent checks: characteristic-polynomial series residual through the required order, exact solvable anchors, and high-precision eigenvalue continuation at decreasing nonzero lambda. Track the branch from epsilon_n; arbitrary sorting at finite lambda can select the wrong state. Choose perturbations small relative to the gap, and distinguish formal coefficients from finite-lambda accuracy claims.

Explicitly set p(E,lambda)=det(EI-H0-lambda V) and E_app=epsilon_n+lambda e1+lambda**2 e2. Require its lambda**0, lambda**1 and lambda**2 residual coefficients to vanish, with partial_E p(epsilon_n,0)=product_{m!=n}(epsilon_n-epsilon_m) nonzero. Do not require the cubic coefficient to vanish. Numerical remainder checks require behavior consistent with an O(lambda**3) bound over a documented precision window; faster decay or exact agreement passes. Demand a specific slope only for fixtures known to have a nonzero leading omitted coefficient. Exact coefficient checks remain decisive.

### P2: second-order finite-matrix SW

Specify complementary P,Q, [H0,P]=0, ordered P basis, and a nonzero cross-block spectral gap. Internal P degeneracy is permitted; cross-block degeneracy is excluded. Fix the convention and gauge:

For this implementation H0 is diagonal, P/Q are coordinate projectors, and both ordered block eigenbases are declared. General block bases would require an explicitly specified change of basis or Sylvester solver and are deferred.

    H_tilde = exp(S) H exp(-S),  S dagger = -S,
    PSP = QSQ = 0,  S = lambda S1 + lambda**2 S2 + ...
    V_d = PVP + QVQ,  V_od = PVQ + QVP
    [S1,H0] = -V_od,  (S1)_pq = V_pq / (epsilon_p - epsilon_q)
    H_eff = PH0P + lambda PVP
            + lambda**2 P[S1,V_od]P/2 + O(lambda**3).

Initially request the effective matrix through second order in the fixed P basis. Generate references from the symmetric denominator formula; independently check explicit BCH coefficients, Hermiticity, and spectra/remainder scaling. Equal spectra alone do not establish matrix equality. Gauge/basis changes require an explicit equivalence rule. See [Bravyi, DiVincenzo and Loss](https://arxiv.org/abs/1105.0675).

Distinguish projected second-order accuracy from full block cancellation: with general V_d, S1 alone need not cancel second-order off-block terms. A claim of cancellation through that order requires the appropriate S2. Anchor: H0=diag(0,Delta), Delta>0, real off-diagonal t gives low-state correction -lambda**2 t**2/Delta.

For full cancellation use [S2,H0]=-[S1,V_d]. T4 must include a fixture where the S1-only projected answer is correct but its unprojected transform retains an O(lambda**2) off-block residual, plus the S2-corrected cancellation check. Spectral remainder checks follow the precision/upper-bound policy in P1.

First executable SW subset: dimension 3 or 4, real symmetric rational V, exactly two ordered retained basis indices, and a lower-energy P block separated from Q by at least 1/2. Internal degeneracy in either block is allowed. Return all three 2×2 coefficient matrices in a `matrix_series` final payload: `coefficients` is a length-three array of 2×2 arrays containing 12 rational strings under the same scalar grammar. Complex SW outputs and larger retained blocks are deferred extensions; P1 already covers complex Hermitian coupling inputs.

The reference route uses the symmetric denominator formula. The independent oracle solves the off-block linear equations for S1/S2 and constructs BCH matrices explicitly, comparing every projected coefficient and both off-block cancellation orders. Numerical checks compare the isolated two-state low-energy cluster with the truncated effective matrix spectrum; they do not certify fixed-basis matrix equality. Include degenerate P, unequal P energies, two eliminated levels and degenerate Q anchors, plus nontrivial sign/half-factor/denominator/omitted-level/asymmetric-cell mutations.

T4 also extends the isolated parser/result protocol for exactly 12 cells. Preserve all T2 failure semantics. Before retaining wait-before-read IPC, prove and test the worst-case serialized response using maximum legal identities, rational pairs, checks and metadata; payload plus four-byte frame must fit the measured/guaranteed pipe capacity (at most 4092 payload bytes for a 4096-byte guarantee). Exclude prompts/raw completions/BCH matrices from responses, check size before sending, and emit a compact unavailable result on overflow. If the bound cannot be met, implement deadline-aware concurrent draining rather than simply enlarging the buffer. Test maximal legal results, stalled/oversized/partial frames and immediate recovery.

### P3: bosonic normal ordering, then bounded Holstein–Primakoff

Start with finite single-mode polynomials under [a,a_dagger]=1, represented as exact coefficients of (a_dagger)**p a**q. Bound word length and degree. Defer multimode/fermionic/general noncommutative algebra. Never use commuting simplification for operator words.

Reference route: rewriting aa_dagger = a_dagger a + 1. Independent check: direct number-state ladder action. A cutoff N obeys [a_N,a_N_dagger] = I - N|N-1><N-1|; whole-matrix comparison cannot prove the infinite-boson identity. Check only states whose intermediate actions stay below the cutoff, choose padding from word length, and verify stability with a larger cutoff.

For HP, fix n=a_dagger a, Sz=S-n, Splus=sqrt(2S) sqrt(1-n/(2S)) a, and Sminus=(Splus) dagger. State operator ordering, fixed occupation n=O(1), n/(2S)<<1, and expansion order after factoring sqrt(2S). The first correction inside parentheses is -a_dagger a a/(4S). Audit ladder action and distinguish exact finite-spin identities from asymptotic low-density identities.

The first executable normal-ordering subset permits at most two rational-weighted words, each of length at most four, using only `a` and `adag` tokens (the empty word is identity). Output kind `operator_polynomial` contains at most six terms with strict integer `eta_power,p,q` and a rational `coefficient` string; p,q are nonnegative and p+q<=4. Normal-ordering requests allow eta_power=0; normalized HP requests allow 0 and 1. Reject duplicate monomial keys and boolean/coerced exponents; accept arbitrary term order and equivalent bounded rational expressions. Remove explicit zero coefficients, allow `terms: []` for zero, and compare the full coefficient map. Grade the fixed 30-component basis with eta_power in {0,1} and p+q<=4, so zero maps still receive complete, non-vacuous checks. Preserve the measured IPC bound for the new result schema.

Independent bounded-class certificate: use unnormalized states with a|n> = n|n-1> and adag|n> = |n+1>, acting right-to-left. For each occupation shift, the difference between an allowed word polynomial and an allowed normal-ordered candidate has degree at most four in n. Exact agreement at n=4,5,6,7,8 therefore certifies that polynomial, provided input/output bounds are enforced first. Cutoff dimensions 13 and 17 leave headroom for every intermediate action and must agree. This is an exact interpolation argument within the declared class, not a general finite-Fock proof.

With eta=1/S, normalized HP targets are Aplus=a-eta*adag*a*a/4 and Aminus=adag-eta*adag*adag*a/4 through order one. The independent unnormalized ladder amplitudes are respectively (n,-n(n-1)/4) at shift -1 and (1,-n/4) at shift +1. Compare eta coefficients separately; include wrong square-root-order mutations that add -eta*a/4 or -eta*adag/4. Certification covers retained coefficients at fixed occupation, not the omitted remainder or exact finite-spin identities.

Across families, the independent route must differ algorithmically from the reference helper. Shared CAS infrastructure is acceptable; two wrappers around one formula are not independent. Test wrong-answer mutations: sign flips, omitted conjugation, missing factors of 1/2, exchanged operator order, and dropped constants. Necessary invariants such as Hermiticity are insufficient to certify correctness alone.

## 4. Contracts, parsing, and verification

Use immutable typed records with strict JSON validation:

| Contract | Required content |
|---|---|
| ProblemSpec | Version, stable ID, family/template/version, parameters, public prompt, answer kind, assumptions, basis/operator conventions, order, provenance/split group |
| ReferenceAnswer | Private canonical answer, grading specification, oracle/check versions |
| Completion | Problem/group/sample IDs, raw response, extracted final, parse/termination/truncation status, token counts, model/generation provenance |
| VerificationResult | correct / incorrect / invalid / unknown / timeout / error; named checks and version |
| RewardResult | ready / unavailable; finite score in [0,1] only if ready; backend/version, evidence and failure classification |
| RolloutGroup | Exactly G identified completion slots, one public prompt, one policy snapshot |
| RunManifest | Code/dirty diff, model/tokenizer/config/data hashes, dependencies, seeds, hardware, checkpoint lineage |

Require exactly one `<final>` block containing typed JSON. Optional explanation outside it is not formally verified. Kinds: expression, series coefficients, matrix, normal-ordered polynomial. Specify indexing, dimensions, basis, monomial encoding, and scalar grammar. Reject duplicate blocks/keys, unknown fields/symbols, NaN/Infinity, missing coefficients, or ambiguous structure. Accept algebraically equivalent forms rather than requiring one textual spelling.

Proposed energy payload (coefficient index equals lambda power; variable/order declared by problem schema):

    <final>{"kind":"series","coefficients":["0","0","-1/2"]}</final>

Initial P1 requests carry schema/request IDs, dimension 2–4, ordered basis labels, zero-based target index, exact H0 diagonal and complex Hermitian V, expansion variable/order=2, minimum gap and grammar version. Trusted rational scalars use canonical numerator/positive-denominator integer pairs; reject coercions, booleans, floats and unknown fields. Finals require exactly three coefficient strings. Initial scalar grammar permits integer literals, parentheses, unary signs, + - * /, and literal signed integer exponents in [-4,4], evaluated with bounded exact rational arithmetic. Names/functions/decimals/scientific notation are unsupported in this version.

Initial versioned limits: raw completion 32 KiB, final JSON 4 KiB, scalar 256 bytes, AST 64 nodes/depth 12, integer literals 12 digits and intermediate numerator/denominator 256 bits. Reject division by zero and documented bound violations as candidate-invalid; preserve worker timeouts/crashes as unavailable verification. Check limits before large construction, not after it.

Preserve raw responses and the pinned model chat/thinking template. Never expose ReferenceAnswer through policy prompt construction.

Use SymPy behind an allowlisted grammar that constructs approved objects. Do not use eval or feed model strings directly to sympify/parse_expr; [SymPy warns that parse_expr uses eval](https://docs.sympy.org/latest/modules/parsing.html). Allow declared symbols, exact numbers, arithmetic, and explicitly approved functions only. Reject attributes, imports, arbitrary calls, and comprehensions. Bound bytes, depth/nodes, integer/exponent size, degree, matrix size, and operator-word length.

Execute expensive algebra in disposable subprocesses with parent-enforced deadlines and memory/CPU limits; kill and replace timed-out workers. Version grammar, limits, domains, tolerances, and normalization. Use exact coefficients and bounded canonicalization. Numerical substitution may disprove equality but cannot certify unrestricted identities. Inconclusive algebra returns unknown, not incorrect.

Apply a cheap raw-byte limit in the parent; perform JSON decoding, depth checks, scalar parsing, symbolic construction and algebra inside that bounded worker. Reject booleans in numeric fields, implicit coercion and oversized literals; check exponent bounds before constructing powers. Test a valid request immediately after a killed worker to prove service recovery.

## 5. Reward protocols and failure handling

### RLVR

Start with binary reward: valid and certified correct = 1; certified incorrect or policy-invalid output = 0. No format bonus or partial-credit shaping in the main initial condition. Record component checks diagnostically. Later shaping is a separate versioned condition justified by observed failure cases.

Exceeding documented input bounds is candidate-invalid; an allowed expression exhausting verifier resources is timeout. Unknown, timeout, and internal failure are unavailable rewards. Establish coverage on real development outputs before training; restrict/repair unsupported tasks before freezing experiments. Never silently replace unavailable results with zero.

### RLAIF: reference-free final-answer judging

The judge sees exactly the public problem plus extracted final, without candidate explanation, references, verifier scores, or model identity. The prompt must be self-contained. The rubric scores observable final-answer correctness, not unseen derivation quality. This aligns the target across branches but does not equalize their access to an oracle. Binary RLVR versus graded RLAIF compares two reward pipelines; it does not isolate reward-source identity from reward granularity.

T8a must provide a resource-bounded format-only path that requires no private reference. Reuse the grammar safely, but do not infer format validity from a dummy-reference correctness grade. Preserve the exact extracted final for judge requests/cache keys; returning validated byte offsets into the already bounded raw completion is an option when returning full text would exceed the IPC budget. Format validation and infrastructure availability remain separate from judging correctness.

Offline T8a can proceed before GPU-backed T7 using software fixtures and mocks only. Its acceptance must show that physically wrong but well-formed answers reach the judge, private-reference access is impossible, and exact validated final bytes are bound to completion hashes (including Unicode-prefix byte-offset tests). Exercise malformed/oversized/partial/wrong-identity IPC, worker reaping and next-request recovery. Cache identity covers the complete frozen judge request, including provider/endpoint, model revision or explicit mutable namespace, messages, rubric/schema and decoding settings; run metadata is excluded. Require immutable validated successes, fenced leases, cache-only zero-call misses, strict five-anchor score validation, bounded same-request retries and uncertain-charge accounting. Injection tests assert message/data boundaries, not real judge robustness. An update with any unavailable slot exposes no consumable reward vector; preserve successes and resolve the original slots before returning the complete ordered vector. Test duplicate-content slots, foreign/missing IDs, stale policy snapshots and nonfinite scores. T7 remains required before model tuning or real training, and T9a owns actual optimizer/scheduler and durable-recovery proofs.

Use one fixed local runtime/model digest, quantization, template, rubric/schema, decoding configuration and explicit anchors 0, .25, .5, .75, 1 with component/error rules. Scores are rubric judgments, not calibrated correctness probabilities. Reference-assisted or explanation-sensitive judging is an optional separately labeled condition, never silently mixed into the main branch.

Calibrate on a balanced development set of independently checked correct/incorrect answers, equivalent forms, near misses, malformed outputs, and injection attempts. Proposed launch gate: at least 95% correct binary classification at a declared score threshold and no accepted critical sign/order mutations; freeze sample composition, threshold, rubric and repeatability criteria before measurement. Report false acceptance/rejection and score variability; revise or stop if the gate fails. Use only development data for this work.

Separate rubric-tuning data from an untouched calibration-acceptance set. Before live acceptance calls, record sample counts/class balance, classification threshold, component-score anchors, permitted score error, equivalent-answer stability, severity-ranking criteria, repeat count and variability limits. Include independently assigned graded fixtures: binary classification alone cannot validate graded training rewards. Critical sign/order mutations must receive the declared zero-score anchor, not merely fall below a classification threshold. Report class-specific rates/intervals and graded-score diagnostics. The 95% target is operational, not proof of reliability. Failure blocks the main run; rubric revision requires fresh untouched acceptance data. A deliberately weak-judge exploratory study requires a separately labeled protocol.

Return strict JSON {"score": number}; reject extra fields, strings, nonfinite/out-of-range values, refusals and truncation. Candidate-invalid finals receive zero through the shared format policy without a judge call. Provider/response failures are unavailable, never zero or substituted verifier labels. Treat candidate text as untrusted data and test score-injection attacks.

For this initial rubric, the five anchors are the only permitted emitted scores: 0, .25, .5, .75, 1. Report shared format-policy rejection separately from judge classification, since no judge evaluated those invalid candidates.

Binary correctness classification uses score == 1.0; intended partial-credit answers remain physically incorrect. Critical-error zero-anchor acceptance and graded-score agreement are separate gates. Calibration repeatability uses explicitly planned fresh observation IDs bound to the unchanged judge-visible request, bypassing the training success cache. Keep immutable raw outcomes, provider/attempt identities and all usage/uncertain charges; cache reads, resumed completed observations and transport retries are not independent new measurements. Invalid/refused/truncated observations remain visible instead of being resampled until success. Cache-only mode overrides calibration too and makes zero transport calls. Freeze replicate/attempt rules before live measurements.

Cache by canonical serialization of exact judge messages, candidate payload, model revision/settings, rubric/schema versions. Do not include run IDs/timestamps or normalize away meaningful answer text. Reuse immutable validated successes; failure records never become cached scores. Persist request states, attempts, provider IDs/raw responses, usage, latency, and cost; use transactional claims/leases for concurrent work. Cache-only mode performs no network calls and fails clearly on misses. Identical requests may reuse scores but must fill every original completion slot.

Fence each lease claim with an attempt token; accept results only through a conditional transaction matching the current claim. Late responses remain in the attempt log and cannot overwrite accepted success. If the provider exposes only a mutable alias, record returned model identity and use versioned cache namespaces; an unchanged alias is not a frozen model revision, and this reproducibility limitation must be reported.

The user has no API access: use local inference, without a paid-provider dependency. Bound requests, tokens, wall time, CPU/GPU placement, memory, concurrency and retries before live judging. Record local compute and uncertain execution rather than monetary charges; any future paid service requires separate authorization. Retry transient errors with backoff, jitter and Retry-After support; authentication/config failures stop the run. Schema failures receive a small fixed retry allowance under the same request. Ambiguous timeouts can still incur duplicate provider execution/charges unless supported idempotency prevents them; log uncertainty. Credentials stay outside configs/artifacts.

### Optimizer-update barrier

A transport/API batch is not a GRPO group. Validate IDs, cardinality, order and finite scores. Persist all rollouts for the entire supported logical optimizer update before resolving rewards. No advantages or optimizer update proceed until every required slot has a ready reward. Future accumulation/distributed modes must extend the barrier across all microbatches/ranks.

Initial supported mode is deliberately single-GPU, gradient_accumulation_steps=1, synchronous local generation, one optimization iteration per rollout batch, and no vLLM/asynchronous generation or cross-update rollout reuse. Validate group/batch divisibility and pinned trainer generation-step settings. Reject unsupported modes at startup. Accumulation/distributed execution are extensions: preserve this full-update barrier and demonstrate coordinated failure, normalization and recovery before enabling them.

Use one process, steps_per_generation=1 (or its pinned-version equivalent), num_iterations=1, and completion batch B=K*G with G>1. A reward callback returns the complete finite vector or raises a recoverable exception; it must not return None/NaN to library aggregation. Exact pending-rollout replay may require a narrow version-specific preparation hook/subclass and checkpoint callbacks, not merely a reward callback. T9a must prove group ordering, normalization and loss against independently computed fixtures and recovery after reward, backward, optimizer and publication failures before claiming support.

On unresolved failure, save the pending update and halt without advancing optimizer, scheduler, or data position. Resume the same completions/requests and reuse successes; do not drop individual completions, shrink groups, regenerate until success, or silently skip hard cases. Do not claim supported halt/resume until a trainer compatibility spike proves the barrier works.

For complete constant-reward groups, set reward advantages to zero and retain their denominator/accounting. Nonzero KL can still contribute gradients. Report constant-group frequency, reward spread, effective update activity, and unavailable results by cause.

## 6. Data, leakage, and independent evaluation

Version generators and PRNG; derive each RNG stream from stable instance identity so process count/order cannot change data. Split structural groups before parameter expansion. Canonicalize physics instances for known parameter renaming, basis relabeling and symmetries; prompt hashes alone miss leakage.

Maintain separate immutable training, development, parameter-held-out, structure-held-out, independently authored, and external-subset manifests. Record IDs, hashes, parameters, rejection reasons, family counts, split rules, oracle/check provenance and private references. Start with audited fixtures; scale toward roughly 1,000–5,000 training examples only after template acceptance. Counts are design targets, not evidence of correctness.

For the initial P1 integration dataset, define structures by active target couplings and signed energy denominators. Ordinary structures: d2 with one active coupling; d3 with two couplings and an extreme target; d3 with two couplings and an interior target/nonzero correction; d4 with three couplings and an extreme target. Reserve d4 interior targets with three active couplings/nonzero correction and d3/d4 exact cancellation of nonzero opposite-sign contributions as structural tests. Keep non-target off-diagonal V entries zero initially. Changing irrelevant non-target couplings alone does not create a meaningful second-order holdout. Claims remain narrow compositional extrapolation within this perturbation formula.

P1 leakage key: let a=V_nn, signed gaps d_m=epsilon_n-epsilon_m and weights w_m=abs(V_nm)**2. Drop zero-weight channels, combine equal signed gaps by summing weights, sort exact (gap,weight) pairs, and canonicalize a under a -> -a. Hash that versioned descriptor separately from the full instance. It groups basis permutations, energy-origin shifts, V sign, basis rephasing, spectator levels and redistribution within degenerate non-target subspaces without a general Hamiltonian canonicalizer. It is not an answer-triple hash. Validate the full domain/gap before grouping; if a group qualifies for a reserved structure, exclude it from ordinary splits.

Initial P1 targets are 400 training, 80 ML-development, 100 parameter-test and 80 structural-test unique groups, balanced over eligible ordinary structures and split equally between the two structural predicates. Freeze predicates, domains, descriptor versions, salt and intended counts before sealed generation. Independently certify every admitted reference by characteristic-polynomial residual and target identity. Numerical/manual spot-check selection uses only software-validation or ML-development material; keep sealed test outputs out of tuning.

Distinguish **software validation** from **ML development**. Published analytic anchors, mutations, exhaustive algebra checks and the current generic pilots validated code without model/judge feedback. They may cover a supported structural shape, but their canonical groups are excluded from all ML partitions. Structural holdouts are withheld from policy training, model selection and judge calibration, not previously unknown to the project. Never repurpose the existing pilots as T7 baseline data.

SW structural holdout: d4 with equal eliminated energies and a full-rank coupling Gram matrix. Ordinary data uses d3 or d4 with distinct eliminated energies; omit degenerate-Q rank-one cases in this first dataset. A SW leakage descriptor records retained energies, V_PP and per-Q-energy Gram matrices sum_q b_q b_q^T, where b_q=(V_p0q,V_p1q). Subtract the lowest retained energy, aggregate equal-energy Q channels, drop zero Gram groups, and canonicalize retained permutations/sign changes plus V reversal consistently. Ignore V_QQ in this second-order leakage key, while preserving the complete fixed-basis problem for grading/provenance. Do not group solely by the final effective matrices.

Normal-ordering ordinary patterns have at most two inversions per active word (an inversion is `a` preceding `adag`); structural patterns contain an active word with three or four. Merge identical input words and discard zero-weight words before classifying patterns. For leakage groups, canonicalize the full exact normal-ordered input polynomial modulo nonzero overall scale and adjoint reversal. All zero operators share one group. Raw patterns define holdout eligibility; the canonical operator prevents equivalent presentations crossing splits. Structural reservation takes precedence when the frozen candidate pool contains both kinds of presentation, and structural rows must themselves use a reserved presentation.

The two fixed normalized HP answers form one related software-demonstration group. They do not contribute to the primary ML accuracy denominator or counts via renamed IDs, wording changes or irrelevant numeric S values.

| Family | Training | ML development | Parameter test | Structural test |
|---|---:|---:|---:|---:|
| P1 | 400 | 80 | 100 | 80 |
| SW | 400 | 80 | 100 | 60 |
| Normal ordering | 200 | 40 | 60 | 40 |

Counts refer to unique canonical groups, not variants. Use deterministic bounded candidate pools, resolve all group conflicts/exclusions before partitioning, report shortfalls without relaxing separation, and freeze pool caps/seed/salt in the configuration. Split ML-development groups 50% for model/configuration selection, 25% for judge-rubric tuning and 25% for untouched judge acceptance, with disjoint keys. Keep `leakage_group_id` distinct from runtime GRPO rollout `group_id`. T6 first implements/audits these rules on software-only examples; materialize final sealed partitions only after the protocol and code pass review.

Development informs prompts, curriculum, judge calibration, hyperparameters and checkpoint selection. Seal final tests against those decisions. If inspecting a test item leads to a method change, retire it to development and replace it with a fresh item. Exclude benchmark questions/solutions and close adaptations from all training/tuning/calibration. Public pretraining contamination cannot generally be ruled out; disclose it.

Aggregate test scores and failure patterns are also sealed against tuning. If any test result influences method changes, label that evaluation exploratory and obtain a fresh untouched confirmatory set; replacing one item does not erase adaptive leakage. Replace affected structural groups when related instances informed development.

Report layers separately: unseen parameters establish interpolation; held-out structures and authored in-scope questions test transfer; public subsets provide exploratory external transfer. Shared verifier primitives require independently derived references, analytic anchors, mutation tests and blinded manual audits to detect shared bugs.

## 7. Training and configuration parity

Use one TRL GRPO runner with a reward backend switch and PEFT adapters. Explicitly freeze loss variant, reward normalization/epsilon, clipping, KL coefficient/reference policy and truncation behavior; trainer class names alone do not identify the algorithm. Resolve against a pinned tested dependency stack. Sources: [TRL GRPO](https://huggingface.co/docs/trl/grpo_trainer), [DeepSeekMath](https://arxiv.org/abs/2402.03300).

Both branches start independently from the same base revision and initial adapter state. Match tokenizer/chat template, prompts/order, seeds, LoRA targets/rank/scale/dropout, precision, optimizer/scheduler, batch/accumulation, group size, sampling settings, token limits, update budget, validation cadence and checkpoint selection. RLAIF never initializes from the RLVR checkpoint. If sharing base weights for the reference, verify adapter-disabled reference logits remain fixed.

Select one 3B–8B model from license, exact revision, available memory and development reward diversity. Prefer unquantized LoRA if measured feasibility permits; QLoRA is an identical-for-both alternative. Hardware presence is not availability; do not interrupt unrelated jobs. Start with CPU work while GPUs are occupied. Add rollout acceleration only after a measured bottleneck.

Match training exposure, not dollars or elapsed runtime; report actual tokens, compute and judge costs separately. Identical seeds do not maintain identical rollouts after policy divergence. Nearly universal all-zero/all-one reward groups trigger a development difficulty/configuration review before substantive runs. Freeze the shared resolved configuration before either branch launches.

Define exposure by completed optimizer updates and scheduled prompt/group slots. Log retries, regenerated/interrupted work and actual token use separately. Retain every prespecified seed pair; choose checkpoints within each run using the same frozen metric/tie-break and never present the best seed as the main comparison. Aggregate paired seed differences while keeping training-seed variation distinct from template/question sampling uncertainty.

Smoke gates: finite loss/gradients, changed intended adapter weights, unchanged frozen base/reference, correct group/status behavior, reproducible artifact identity, checkpoint reload and interruption recovery. Training reward increase alone is not evidence of improved physics.

## 8. Evaluation and uncertainty

Freeze subsets, prompts, decoding/budget, grading/extraction versions, checkpoint selection/tie-break, and metrics before substantive training. Evaluate base and selected adapters on identical IDs; select checkpoints by a common development metric only. Give any optional pass@k experiment equal sampling budgets.

Primary: independent final-answer accuracy, per family and evaluation layer, with counts, paired differences and intervals. Count malformed/truncated candidates as failures. Keep all items in the denominator; show unresolved verifier outcomes separately with conservative correct/total and upper bound (correct+unresolved)/total. Infrastructure failures require recovery before final comparison, not exclusion. Resample independent problems/template groups rather than correlated generations; report the number of structural families.

Primary aggregation is micro accuracy within each frozen evaluation layer; family-macro accuracy is secondary with declared weights. Use 95% intervals and prespecified problem/template-group resampling, reporting limitations when few independent groups exist. After fixed recovery attempts, reproducible grader inconclusiveness enters unresolved bounds; transient crashes/API/worker failures leave evaluation incomplete and require recovery. Confirmatory paired accuracy-difference claims require resolved grades for all comparison items. Otherwise report exploratory bounds with identical full denominators, without treating overlapping or differently unresolved accuracy bounds as evidence of improvement.

Record parse/truncation, oracle coverage, reward curves/spread, verifier throughput, judge disagreement/failure rates, memory, token usage and cost as diagnostics. Same-training-judge evaluation scores are secondary and non-independent. An optional separate-model solver must generate its own responses and receive independent grading where supported; document its tools/access/budget separately.

A single matched seed pair demonstrates plumbing and yields exploratory performance evidence. Predeclare multiple matched seeds before claiming robust improvement; separate training variability from question-sampling uncertainty. Small authored/public subsets carry wide uncertainty. Retain null/negative results and representative failures.

## 9. External benchmarks and sources

Use evaluation only. Before ingestion audit selected problem statements/references, official grader semantics, compatibility, licensing and dependencies. Pin dataset revision/checksum, evaluator commit, IDs, inclusion/exclusion reasons, extraction and local fixes. Label adapted/subset scoring explicitly, not official full-benchmark performance.

- [CMPhysBench repository](https://github.com/CMPhysBench/CMPhysBench) describes 520 calculation problems and SEED expression similarity; similarity is supplementary, not proof of physics equivalence. [Paper](https://arxiv.org/abs/2508.18124).
- [Official CMT-Benchmark dataset](https://huggingface.co/datasets/CMTBenchmark/cmt_benchmark) contains 50 problems and identifies corrected release 2.0.0 with a changelog. Audit the chosen corrected snapshot; do not mix old and corrected scores. [Paper](https://arxiv.org/abs/2510.05228).

Recheck releases at ingestion. If trusted external grading is unavailable, explicitly defer that layer rather than weakening the core verifier study.

## 10. Implementation layout and artifacts

One Python distribution with src/cmt_rl for contracts, data, completions, rewards, judge, training, evaluation and CLI, plus src/cmt_verifier for CPU-only parsing, symbolic/series/matrix/operator verification and worker processes. Keep verifier imports independent of Torch/cloud credentials. Thin CLI commands invoke package code.

Verifier request/result contracts belong to cmt_verifier; cmt_rl imports them through reward adapters. Keep imports one-way so the CPU verifier never imports the training/orchestration package. T1's fixture checks packaging/config serialization; physics fixtures begin in T2/T3.

Use pyproject.toml, versioned configs/, tests/ with exact/mutation/property/integration cases, data/manifests/, and small reviewed results/. Proposed extras: core SymPy/NumPy/Pydantic; train PyTorch/Transformers/PEFT/TRL/Accelerate; judge one selected SDK; dev pytest/Hypothesis/Ruff/type checker. Add bitsandbytes only for quantization need and vLLM only for demonstrated throughput need. Compatibility and a lock are deliverables, not current facts.

Use artifacts/<run_id>/ with resolved config, environment/data/run manifests, events, rollouts, reward ledger, checkpoints and evaluation. Strict configs reject unknown fields, resolve defaults and exclude secrets. Schema-version/hash all artifacts; retain dirty source diff. Keep large binaries outside Git with hashes/retrieval instructions. Shared judge cache lives outside individual runs.

Atomic checkpoints need completion markers and contain adapter/optimizer/scheduler/scaler, RNG/sampler/global-step, reference identity, and rollout policy version. Initially checkpoint only at optimizer boundaries; persist pending rewards/rollouts and required old-policy statistics separately. Resume validates hashes and reuses that batch. Distinguish tested replay guarantees from statistical reproducibility; inference nondeterminism/GPU kernels can prevent bitwise replay.

Initially commit a checkpoint after every optimizer update, retaining the previous committed checkpoint until its successor is durable. Journal each rollout batch against its parent checkpoint hash and expected next step; save pre/post-generation RNG states and the trainer inputs/statistics needed to bypass regeneration. Atomically publish the successor checkpoint plus batch association before advancing a durable run pointer. Restart restores the last committed checkpoint and its pending batch, discarding uncommitted in-memory changes. A crash after optimizer.step but before commit may require physical replay; there must be only one committed successor in the recovered lineage. Test crashes at each publication boundary. Standard trainer resume alone is not assumed to provide this protocol.

## 11. Dependency roadmap

T0 is complete at the specification level; T1–T6 are accepted; T7 GPU/model feasibility is pending and offline T8a is in progress. All later tasks remain pending until artifacts demonstrate acceptance; acceptance evidence is recorded below.

| ID / owner | Depends on | Deliverable and acceptance gate |
|---|---|---|
| T0 PM + advisor | — | Scientific specification and protocol decisions; resolve blocking review findings and record conventions, information boundaries, failure semantics and scope. |
| T1 worker | T0 | Package skeleton, lock, CPU environment and hardware availability manifest; core imports without train/judge extras; exact fixture works. |
| T2 worker + advisor | T1 | Typed contracts, final extraction, restricted parser/resource workers; hostile/invalid inputs rejected, timed-out workers killed, exact values/statuses and batch IDs preserved. |
| T3 worker + advisor | T2 | P1 generator/verifier; independent residual/branch checks and analytic anchors pass; wrong sign/conjugation/order mutations fail. |
| T4 worker + advisor | T3 | P2 SW; gauge/basis/gap, BCH, Hermiticity, cancellation-order and spectral fixtures pass. |
| T5 worker + advisor | T2, T3 | P3 normal ordering then HP; independent ladder checks, cutoff headroom and asymptotic conventions verified. |
| T6 worker + advisor | T3; T4/T5 for included families | Deterministic builder/split manifests; process-independent hashes, canonical overlap tests, independently checked references and sealed evaluation boundaries. |
| T7 worker + PM | T1, T2, T3, T6 | Development-only base inference/LoRA feasibility; record model revision and predeclared memory/format/reward-diversity pilot thresholds; configuration is provisional until T10. |
| T8a worker + advisor | T2/T4/T5 for included kinds, versioned T6 schemas | Offline reward adapters, judge mocks/cache/ledger; mapping/retry/injection/cache-only tests pass with no live calls. |
| T9a worker + advisor | T7, T8a | Single-GPU pinned-TRL compatibility spike with verifier/mock rewards; full-update barrier, adapter/reference behavior, constant groups, durable update commit and pending-batch recovery pass before real judge inference for training. |
| T8b worker + advisor | T9a | Freeze judge/model/rubric, calibration partitions/criteria and request/compute budget; run untouched acceptance calibration and pass binary plus graded gates. |
| T9b worker + advisor | T8b | Both actual reward-backend smoke runs under the supported configuration, complete ledgers, strict unavailable-reward behavior and recovery evidence. |
| T10 PM + advisor | T6, T9b; T4/T5 if included | Freeze final family mix, matched seeds/budgets, checkpoint/tie-break, test manifests and metrics; no unresolved oracle or protocol blockers. |
| T11 worker | T10 | Independently train both branches/repeats as specified; checkpoints/ledgers/manifests and resource accounting complete. |
| T12 worker + advisor | T11 | Frozen evaluation, paired uncertainty, independent sample audit and failure interpretation; reconcile denominators and limit claims to evidence. |
| T13 worker + PM | T12 | Package and upload both selected LoRA adapters to Hugging Face; verify pinned remote file hashes and clean-download reload, record repository URLs/commit SHAs, and provide cards/licenses/reproduction instructions. Follow the release procedure below; dataset publication remains optional. |

P1-only smoke runs establish integration. Final multi-family comparisons freeze the family mix and train both branches afresh under that manifest. T4/T5 CPU work can proceed independently of GPU availability.

### T13: Hugging Face adapter publication

The user explicitly requested Hugging Face upload, following the tuneLLM project. Reference implementations inspected locally: `../tuneLLM/scripts/publish_release.py` (explicit manifest, upload, pinned remote hash verification) and `../tuneLLM/scripts/qwen38_verify_public.py` (clean pinned download and runtime reload). Adapt the workflow to this project rather than assuming tuneLLM's model-specific code is directly reusable.

1. Record target namespace, two distinct repository IDs, visibility, and selected checkpoint/run IDs before upload. Proposed namespace is `RenormalizationTech`, as used by tuneLLM; naming pattern `<base>-cmt-rlvr` and `<base>-cmt-rlaif`. Exact names/visibility remain release configuration, not existing repositories. Preserve the user's upload authorization; resolve only genuinely missing target/access details at release time.
2. Stage each standard PEFT adapter with `adapter_model.safetensors`, `adapter_config.json`, model card/license, and required tokenizer/chat-template artifacts or pinned dependencies. Record the exact base model/tokenizer revision, adapter settings, reward condition, training/data/config lineage, evaluation results/limitations, environment lock and runnable loading instructions. Verify that staged tensors match the selected evaluated checkpoint. Keep optimizer states, credentials and unrelated/private logs outside the release payload.
3. Freeze an explicit allowed-file manifest with sizes and SHA256 hashes. Verify local reload on the pinned base and a small fixed inference fixture before uploading. Upload only the reviewed manifest files; do not overwrite unrelated existing Hub content. Use an ignored local credential store or environment, never tokens in source, chat, manifests or cards.
4. Record the returned immutable Hub commit SHA and repository URL. Verify remote file sizes/hashes at that exact revision. Re-download to a clean cache, verify the bytes, and load the adapter with the pinned base/tokenizer. Compare tensors and replay the fixed inference fixture under the tested runtime/tolerances; distinguish successful upload from successful runtime verification. For a public release, also verify unauthenticated download; for a private release, verify intended authenticated access.
5. Save publication/reload evidence and link both repositories plus pinned loading examples from the project README. T13 is complete only after both adapters pass remote verification. Null/negative accuracy results do not excuse missing publication; document them honestly in the cards. If model licensing or account access blocks upload, record the specific blocker rather than declaring a local package published.

## 12. Open decisions and current next action

Resolve exact model/revision, local judge digest/runtime/quantization and live request/compute limits, scalar grammar/schema limits, template/gap domains, calibration size/threshold/repeatability criteria, GRPO loss/scaling/KL/truncation settings, dataset mix, training exposure/seeds and checkpoint metric/tie-break in their gates. These are proposed choices, not tested configurations. Freeze evaluation eligibility and grader versions before final runs.

T0 resolves family scope and mathematical conventions, independent oracle routes, final-only information access, binary versus graded reward interpretation, strict missing-reward policy, leakage/claim rules and restricted trainer scope as specified above. T2 resolves executable schemas/limits, T3–T5 numeric generator domains, T7 model feasibility, T8b judge/calibration/budget details, T9a pinned trainer integration and T10 final experiment parameters. Those downstream choices do not block package foundations, but cannot be bypassed to launch training.

Current action (restart snapshot, 2026-11-18): stop task work, preserve the local snapshot and commit, then let the user restart all agents. Resume from [the handoff](results/reviews/project_restart_handoff_2026-11-18.json). Prioritize PH1 physics correctness/reward/claim mapping, PH3 offline calibration metrics, and evaluation preparation; reuse the accepted infrastructure and keep acceptance/ML-test rows sealed. Do not expand checkpoint infrastructure. S2d actual software-catalog integration is accepted (49 catalogs, 23 rows, five checked proofs, 57 seconds). T1b is only a 100-test corrected source candidate: independent correction review is pending, and historical-handoff JSON and dependency RECORD handling findings remain recorded; no actual T1b proof/recovery integration is accepted. GPU work and model inference/training remain paused until the user announces availability. Paid APIs are not required. The project goal remains a fair RLVR/RLAIF physics comparison and publication of both real evaluated LoRA adapters to Hugging Face.

Fixed-budget P1 inference uses the reserved-answer policy under a 4,096-token cap. Its next evaluation measures reliability across repeated draws on fresh groups. The RLVR rollout and replay protocols retain their separate requirements. [P1 inference policy](docs/p1_reserved_inference.md)

## 13. Review record

On 2026-11-17, the scientific advisor reviewed the initial design and revised roadmap, raised seven actionable findings, and confirmed that the corrections leave no unresolved scientific blockers at the plan level. Corrections cover adaptive leakage, exact residual order, SW eigenbases/S2, graded-judge calibration, untouched acceptance data, remainder bounds, and seed/exposure accounting.

The code worker reviewed engineering feasibility, raised eight actionable findings, and confirmed that all are addressed with no unresolved engineering blockers in the roadmap. Corrections cover restricted initial execution, durable update commits, mocked trainer validation before live judging, bounded parsing, fenced cache leases, judge calibration, metric accounting, and package/task boundaries. The worker updated README.md; the PM integrated plan corrections and verified task references/dependency acyclicity and whitespace. Neither review certifies unimplemented functionality. Both agents are idle pending implementation assignments.

Subsequent user requirement: Hugging Face publication is a required outcome for both trained adapters. T13 now requires actual upload and pinned remote reload verification using tuneLLM's release workflow as the reference; this release clarification was added after the initial roadmap audits.

T1 acceptance: 28 wheel-installed tests passed, Ruff/mypy passed, and development/core pip checks reported no broken requirements. Public-PyPI core/dev/build hash locks and isolated rebuild instructions are in `requirements/`. The PM independently checked both installed packages/typing markers in the core-only wheel environment and confirmed training/cloud/test extras are absent. Raw build/test/environment evidence is under ignored `artifacts/t1/`; versioned acceptance records go in `results/reviews/`.

Independent P1 development audit: `results/reviews/audit_p1_fixtures.py` checks eight expected energy-series fixtures by determinant substitution, rejects 24 coefficient mutations plus six physics-specific mutations, and demonstrates why target identity is required in addition to polynomial residual checks. The advisor independently confirmed the initial eight fixtures and 24 mutations. These are reference/specification audits, not product-verifier or sealed evaluation results. The script also passes in the locked project environment.

T2 acceptance: 147 tests passed, including setup/IPC/timeout/crash recovery, identity validation, exact grammar/resource bounds and a parent NumPy/1 GiB mapping isolation check. Lint/type checks and rebuilt core-only wheel verification passed. The advisor confirmed no remaining blockers. Independent PM audits passed 50 fixed parser cases, 949 generated arithmetic-tree comparisons and 51 isolated-service/boundary/failure checks. Versioned evidence: `results/reviews/t2_acceptance.json`, parser/service audit scripts and result records; raw suite/build evidence is under ignored `artifacts/t2/`. This certifies comparison against supplied references, not their physical derivation.

T3 acceptance: 241 total tests passed after fixing duplicate/escaped-key and nonfinite-config rejection at the CLI boundary. The 96-problem P1 pilot reproduced byte-for-byte and all references passed both independent determinant/target certification and T2 grading. Six 90-digit gap/norm-controlled numerical anchor diagnostics, metamorphic checks, and core-only wheel checks passed. PM independently checked eight analytic references, 24 coefficient mutations, six physics mutations, 14 service cases, public-only prompt rendering and generator identity invariants; the advisor accepted the exact/numerical paths. Versioned evidence: `results/reviews/t3_acceptance.json` and `audit_t3_physics.py`; raw pilot/test evidence is under ignored `artifacts/t3/`. Final training/test splits remain unbuilt.

T4 acceptance: 328 total tests passed, with all 12 cells independently exercised, strict cross-kind/version IPC rejection, overflow/timeout/crash recovery, four exact SW/BCH fixtures, 14 mutations, and four 90-digit low-cluster diagnostics. The 32-case pilot reproduced exactly and every reference passed the isolated grader. The maximum legal response measures 2922 bytes including framing, within the checked 4096-byte guarantee/capacity; oversized responses become compact unavailable results. PM independently verified fixed-basis and explicit-permutation controls. Final source, wheel, pilot and refreshed audit hashes match; advisor accepted. Versioned evidence: `results/reviews/t4_acceptance.json` and `audit_t4_sw.py`; raw evidence is under ignored `artifacts/t4/`.

T5 acceptance: 462 total tests passed. Seven independent boson/HP anchors, ten mutations, 30 coefficient checks per grade and 180 exact action checks per certificate passed. Wide legal coefficients may produce wider private amplitudes (266 bits demonstrated) without false rejection. The 48-row software pilot repeated exactly and all references passed isolated grading; repeated HP rows are software stress cases, not independent ML examples. The operator reply bound is 2143 framed bytes, and earlier matrix/series protocols still pass. Source, wheel, pilot and refreshed audit hashes match; advisor accepted. Versioned evidence: `results/reviews/t5_acceptance.json` and `audit_t5_operators.py`; raw evidence is under ignored `artifacts/t5/`.

Preliminary training-library probe: the isolated Python 3.13 CPU stack (Torch 2.9.1+cpu, Transformers 4.57.6, PEFT 0.18.1, Accelerate 1.12.0, TRL 0.24.0) installed from 49 exact hash-verified wheels and passed pip check. A local random tiny Qwen3/LoRA GRPO probe checked two contiguous groups, independently computed sample-standard-deviation advantages, frozen-base reference log probabilities after an adapter update, adapter-only changes, constant rewards and callback failure before an update. Separate full-softmax loss and adapter-gradient calculations matched the pinned trainer, including a nonzero-KL synthetic adapter fixture; clipping and variable-length coverage remain pending. It used no project data, GPUs, downloaded model or live judge. This is not T7 or T9 acceptance: CUDA/model feasibility, broader loss coverage and durable pending-batch/checkpoint recovery remain untested. Reproduction and evidence: `results/reviews/train_stack_probe.json`, `probe_cpu_train_stack.py` and `cpu_probe_wheels.txt`.

T7 predeclared operational protocol: `results/reviews/t7_feasibility_protocol.json` fixes a 32-group model-selection-only screen (12 P1, 12 SW, eight normal; G=4), native-template non-thinking and thinking configurations, token/byte ceilings, per-family format/diversity screens and a no-update BF16/LoRA memory smoke. Prefer configuration A if it passes, then B; retain and version failures instead of selecting by observed accuracy. No outputs have been generated under this protocol. GPU availability and accepted T6 ML data remain execution prerequisites.

T6 stage-A acceptance: 497 full tests and 35 focused tests passed, alongside Ruff/mypy, core-only wheel installation and source/worker-count-independent pilot content. The PM independently accepted all 56 software references through bounded grading, rejected three answer mutations and passed 11 storage/privacy audit groups. A once-only 3,000-candidate software feasibility pool met every planned count after exclusions, with no construction failures. All 3,624 prior/inspected software groups are frozen in `data/manifests/software_exclusions_t6_stage_a.json`. See `results/reviews/t6_stage_a_acceptance.json`. No ML or sealed rows exist yet. Stage B uses a distinct reviewed protocol, seed 20261122, salt `t6-stage-b-sealed-v1`, 1,000 candidates per family and 64 proposal attempts; freeze the full cumulative exclusion inventory before running, and stop on shortfalls without refills or seed/cap searches.

Offline rubric design is recorded provisionally in `results/reviews/judge_rubric_proposal.json`: exact final equivalence, observable critical predicates, nontrivial component credit and family-dependent reachable anchors. P1 has one informative second-order scalar and does not manufacture .25/.5 grades; zero/no-informative-core tasks remain binary. The proposal is not judge-quality evidence and cannot launch live training before independent graded-fixture review and T8b calibration.

T6 stage-B execution update: source/freeze review passed, with 556 full and 59 focused tests, selected-access audits and 3,625 excluded prior software groups across 22 journals. The fixed 3,000-candidate pool produced all 1,640 requested groups and an exact workers-1/workers-2 content repeat (`bd58dc2e2a271e0c793062cd0f585700eeed3032a3b7f7b24ec6ebe4f89cd7ab`). All references passed independent construction oracles and written-publication audits. Final T6 acceptance awaits the PM’s separate bounded-service round trip of every reference. Pre-execution and generation evidence remain separate and pinned. Offline T8a format/public-task implementation proceeds only in the mutable development environment while the audit uses the unchanged reviewed core wheel; no production questions or new physics groups enter its software tests.

T6 final acceptance: all 1,640 prescribed groups were independently certified, reproduced byte-identically across worker counts and accepted individually by the PM’s bounded grading-service audit; three deliberately mutated answers were rejected. Final counts are 1,000 train, 200 ML-development (100/50/50 roles), 260 parameter-test and 180 structural-test. All selected groups are unique and disjoint from 3,625 prior software groups. Scientific metadata review passed and all pre-execution pins stayed unchanged. See `results/reviews/t6_acceptance.json`; no model outputs or performance measurements are involved.


Local-judge decision (2026-11-17): the user has no API and requested another source. The provisional candidate is installed Ollama Gemma4 31B Q4_K_M, manifest SHA-256 `6316f0629137b426c9d9b853ffc4c8209589f30ee39aebede6285096c0ff47e7`, served by Ollama 0.34.2. These metadata do not establish judging quality. Prefer an isolated project-owned CPU-only endpoint for preliminary software-fixture probes; protect existing GPU workloads. Pin model/runtime/template/options, retain every failed observation, and pass untouched graded calibration before training. Separate model weights do not imply independent pretraining data or independent errors.


T8a1 accepted: reference-free bounded format validation and typed selected public-task access passed 355 selected tests, installed-wheel checks and independent PM/scientific audits. See `results/reviews/t8_format_acceptance.json`. Exact original final JSON bytes are bound to complete admitted raw completions; wrong but well-formed physics remains format-valid. T8a2 G1 judge requests/strict scores and G2 fenced cache/attempt budgets are accepted; G3 fresh-observation scheduling/ledger is accepted; G4 full-update reward barriers are accepted; private rubric fixture software is next.


Prospective T8b calibration design: `results/reviews/judge_calibration_blueprint.json` and its PM review specify 220 unique cases plus 40 fresh repeat observations per role, using the existing disjoint 50-group tuning and 50-group acceptance inventories. Binary, critical-zero, graded-anchor, equivalence and repeatability gates are conjunctive. This is a blueprint, not executed calibration or authorization to bypass T9a. Exact decimal score parsing is required before conversion to trainer floats.


Local judge CPU feasibility v1: all three original requests completed normally on CPU, with exact emitted scores 1, 0, 1 versus expected 1, 0, 0.75. Operational checks passed; rubric feasibility failed because the incorrect first-order magnitude was accepted as fully correct. No retries, replacements, reference-label substitution or acceptance-data access occurred. Mean latency was about 136 seconds per short request. Preserve this negative result (`results/reviews/local_judge_feasibility.json` and independent scientific review); this configuration cannot train the main RLAIF branch. Any follow-up must be separately versioned software-only tuning, followed later by untouched graded calibration.


CPU-only continuation: the user will announce GPU availability; all RL_LLM GPU-dependent tasks remain paused, and other-project GPU jobs stay untouched. Continue private rubric fixture implementation and calibration software preparation on CPU, preserving accepted G1/G2/G3/G4. User permits local Gemma4/Qwen3.8 cross-checking and additional model downloads if needed. The reviewed multi-judge strategy (`results/reviews/local_multi_judge_plan.json`) first compares provenance-pinned installed models, freezes one scored condition from tuning evidence, and reserves untouched acceptance. Agreement is diagnostic; optional ensemble scoring requires a separate predefined fusion/calibration gate. G1 implementation uses the archived reviewed plan under `artifacts/t8a2/reviewed-plan-v2.md`; later roadmap updates do not silently expand its scope.


G1 accepted: immutable reference-free judge requests, original-input/format binding, exact Decimal score parsing and scripted mock transport passed 276 tests, 88 isolated-wheel checks and independent PM/scientific forgery audits. All 43 source/wheel/installed module hashes and 37 earlier modules match. See `results/reviews/t8a2_g1_acceptance.json`. G2 SQLite cache and durable attempt budgets are accepted after 362 selected tests, 109 isolated-wheel checks and independent installed-package and scientific audits (`results/reviews/t8a2_g2_acceptance.json`). G3 fresh observations are accepted, using a separate database to preserve the accepted cache schema and prevent calibration repeats from being replaced by cached answers. Full-update reward barriers remain a later stage. A separate CPU numerical probe passed variable-length/clipping/KL/constant-advantage loss and adapter-gradient checks against an independent full-softmax calculation (`results/reviews/cpu_grpo_loss_acceptance.json`); this is not GPU, rollout or checkpoint-recovery acceptance.

G3 accepted: the separate fresh-observation ledger passed 437 selected tests (75 new cases), 157 isolated-wheel checks and independent PM/scientific installed-package audits. All 49 source/wheel/installed modules match and 80 baseline file hashes remain unchanged. See `results/reviews/t8a2_g3_acceptance.json`. Actual calibration has not run. G4 is accepted, and S1 private fixture software has an accepted design and explicit implementation approval against its frozen baseline. GPU tasks still wait for the user’s availability notice.

G4 accepted: the complete original-slot reward barrier passed 527 selected tests (90 new cases), 117 isolated-wheel checks and nine independent installed-package PM checks. All 53 packaged modules match source/snapshot/wheel/installed files, with all 49 G3 modules unchanged. See `results/reviews/t8a2_g4_acceptance.json`. S1 offline private truth certification, rubric annotation and bounded transforms are authorized by `results/reviews/judge_fixture_s1_implementation_approval.json`, using existing excluded/manual anchors only. No production calibration rows or private labels have been exposed to model selection; no local judge is qualified yet.

Local CPU feasibility: the reviewed Qwen3.8 low-reasoning profile returned the three expected excluded P1 scores1/0/0.75 with no unavailable outputs. Raw Decimal parsing, reported aggregate tokens346/448/509, all six internal completion passes, restart contexts and no-truncation/cleanup evidence passed independent review (`results/reviews/local_qwen_low768_evidence_acceptance.json`). This is not broad-family validation, untouched calibration or judge qualification. Other tested/paused conditions remain negative history. No production-role calibration rows were opened and no GPU or shared service was used.

S1 software accepted: new private certifier/grader/transform modules passed final93focused tests and installed19existing-anchor/114slot checks. Independent installed PM audit matched25literalgrades and167transformgrades with15honestinfeasible slots; all58source/snapshot/wheel/installedmodules match and53G4modules are unchanged. Earlier355integration tests predate final metadata guard changes and are retained with that scope. See `results/reviews/judge_fixture_s1_acceptance.json`. New S2 planning/export/custody design follows, with no production-role row access before its separate S3gate.

S2a accepted: pure metadata contracts/planner passed 87 focused tests, 34 installed-wheel checks and independent installed audits. All 60 source/snapshot/wheel/installed modules and 67 wheel entries match; the 58-module baseline is unchanged. See `results/reviews/judge_fixture_s2a_acceptance.json`. S2b catalog design is next; production-role row access and actual calibration remain gated separately. The standalone CPU tensor parser is accepted after 59 focused tests and 11 independent scientific checks. The static optimizer/scheduler/RNG/cursor validator is accepted after 61 focused tests and 23 independent scientific checks. Native-library compatibility and actual checkpoint recovery remain pending.

S2b accepted: four software-catalog modules and three tests, 166 focused tests, 64 matching source/snapshot/wheel/installed modules and 71 wheel entries. Independent PM audit checked 49 catalogs/1,183 positions/234 full component traces, separate stable-content/execution hashes and authority attacks. All 60 earlier core modules remain unchanged. See `results/reviews/judge_fixture_s2b_acceptance.json`. S2c matching/quota allocation remains design-only, and S3 custody precedes production-row materialization. CPU recovery preparation now includes accepted static eight-leaf checkpoint checking and a narrow native-layout probe; actual Trainer/GRPO/restart and GPU feasibility remain pending.

The [C1 CPU trainer design](results/reviews/t9_cpu_c1_design_closure_science_review.json) has passed scientific review. Its token validator and subprocess supervisor passed 11 initial standard-library tests; the actual trainer implementation and launch remain disabled pending source review. The abstract fixture solver is being implemented separately, with no production-role or catalog adapter access. GPU work still waits for the user’s availability notice.

The [abstract fixture solver](results/reviews/judge_fixture_s2c_acceptance.json) is accepted after 107 focused tests and independent scientific and installed-package audits. All nine reference proof packets match; 24 rehashed proof/scope attacks and six operation-budget faults behave correctly. Its 66-module package handles abstract software graphs only. Catalog adapters, production-role access and enforcement of OS CPU/memory limits remain separate tasks. The corrected frozen [trainer supervisor/token boundary](results/reviews/t9_cpu_c1_partial_v2_acceptance.json) also passed review; the full trainer source is still being built and has not run.

Latest CPU status: the tools-only solver runner passed its three fixed abstract cases under OS CPU/memory limits, with all nine proof packets byte-identical to reviewed references ([acceptance](results/reviews/judge_fixture_s2c_operational_acceptance.json)). The first C1 native attempt failed before Trainer construction because its mock judge metadata omitted the required `stream=false` field; original outputs and failure evidence are preserved ([independent diagnosis](results/reviews/t9_cpu_c1_original_failure_science_review.json)). A minimal versioned harness correction and installed-contract regression check are authorized for source work only. C2/C3 shared-profile and recovery design continues. GPU tasks remain paused until the user announces availability.

CPU B1 accepted: explicit 2,048-token configuration/token/statistics byte validation passed 94 focused tests, four independent profile/config goldens, 18 independent token/stat cases and source audits ([acceptance](results/reviews/t9_cpu_b1_acceptance.json)). Old 1,024-token validators remain frozen. C1 v2 reached Trainer construction but failed on diagnostic serialization before training; the next source revision preserves integer label keys explicitly. New RNG/cursor/checkpoint validation and controlled recovery remain pending.

CPU C1 v4 accepted: two actual native GRPO updates through G4, eight original slots/two honest zero vectors and no judge calls, completed in 47.35 seconds ([acceptance](results/reviews/t9_cpu_c1_native_v4_acceptance.json)). PM/scientific audits matched saved bytes and earlier observed tensor/RNG prefixes. Three earlier failures remain immutable; two later reviewer-created SQLite bookkeeping files were preserved separately, restoring the exact original 108-file inventory. B1/B2 static 2,048-token validators are accepted after 94/190 focused tests. T1 transaction/restore-permit design and later controlled fresh-process/crash recovery are next; real-model/GPU work remains paused.
