# Condensed-matter reinforcement learning for LLM reasoning

**Experiments complete.** The [project report](docs/index.md) gives the cross-study overview. Section 12 records the final SFT, RLVR and RLAIF outcomes. Sections 1–11 preserve the original physics, data, evaluation and training requirements as designed. Where the completed studies departed from that design, section 12 and the study pages take precedence.

## 1. Objective and scope

Measure how supervised LoRA capacity affects Qwen3-14B on condensed-matter calculation problems. The original GRPO and LoRA design defined two branches that would train independently from the same frozen base and identical initial adapter state:

- **RLVR:** deterministic final-answer verification.
- **RLAIF:** reference-free final-answer judgment by a separate frozen local open-weight model.

Under either study, evaluate the base and the corresponding adapters under a shared independent correctness protocol. An optional separate-model solver provides descriptive context with its own capacity and compute budget. No cloud API or paid service is required. The engineering goals are reproducible training, trustworthy scoring, and defensible evaluation.

The original design called for a matched RLVR-versus-RLAIF comparison under one frozen family mix. The project ended before that comparison. The two branches were studied separately on different tasks and reward sources, so their results cannot be compared head to head. The release milestone was therefore narrowed to two separately approved research adapters, published with the staged, manifest-verified workflow in [T13](#t13-hugging-face-adapter-publication).

Initial project verifier families cover finite-matrix perturbation theory, finite-dimensional Schrieffer–Wolff (SW), and restricted single-mode bosonic algebra. Establish them separately before mixing. General condensed-matter verification, Kubo/response/diagram/topology extensions, hybrid rewards, multiple base/judge models, and exhaustive searches remain deferred. Any future reward comparison using an SFT initialization would need to freeze and evaluate the same starting checkpoint for both RL branches.

Project boundaries: this work studies physics reasoning and reward quality. Local file checks, bounded parser tests, judge prompt-injection checks, and checkpoint recovery checks serve experiment reliability and reproducibility. Cybersecurity research, exploitation of external systems, and Daybreak application access are outside the project scope. No Daybreak access request is needed. The original reported warning is absent from the preserved records; its trigger cannot be confirmed, and this clarification is not a security assessment or confirmation that the warning was resolved.

Terminology in the implementation and review records is local to this pipeline: a recovery "permit" controls internal checkpoint use; "custody" tracks ownership and provenance of experiment artifacts; a "proof" is a mathematical certificate or a software consistency record; and "attacks" in fixture reviews are deliberately altered local test inputs. These checks do not confer external application permissions or demonstrate an external-system vulnerability. Keep their technical meaning and recorded failures intact.

## 2. Responsibilities and review

- Project manager: scope, decisions, task ownership, integration, and reporting.
- Scientific advisor (`rl-science`, Claude; historical reviews include Codex): physics, oracle independence, leakage, experimental design, and interpretation; audits worker outputs.
- Code worker (`rl-worker`, Codex): assigned implementation, meaningful tests, reproducible artifacts, and audit fixes.

The Codex advisor and worker reviewed this roadmap and its corrections. One agent owns each file during edits. Passing a plan review does not imply passing implementation gates.

The user made all scope, exception and release decisions. During the experimental phase the user also gave standing approval for routine project-local dependency installations in isolated, locked environments. Each exception to a prespecified gate was recorded as a separate decision receipt before further training.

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

Development informs prompts, curriculum, judge calibration, hyperparameters and checkpoint selection. Seal final tests against those decisions. If inspecting a project test item leads to a method change, retire it to development and replace it with a fresh item. Keep benchmark questions, solutions and close adaptations out of project RL training and judge calibration. Section 12 governs the separate CMPhysBench SFT partitions. Disclose unresolved public pretraining contamination.

Aggregate test scores and failure patterns are also sealed against tuning. If any test result influences method changes, label that evaluation exploratory and obtain a fresh untouched confirmatory set; replacing one item does not erase adaptive leakage. Replace affected structural groups when related instances informed development.

Report layers separately: unseen parameters establish interpolation; held-out structures and authored in-scope questions test transfer; public subsets provide exploratory external transfer. Shared verifier primitives require independently derived references, analytic anchors, mutation tests and blinded manual audits to detect shared bugs.

## 7. Training and configuration parity

Use one TRL GRPO runner with a reward backend switch and PEFT adapters. Explicitly freeze loss variant, reward normalization/epsilon, clipping, KL coefficient/reference policy and truncation behavior; trainer class names alone do not identify the algorithm. Resolve against a pinned tested dependency stack. Sources: [TRL GRPO](https://huggingface.co/docs/trl/grpo_trainer), [DeepSeekMath](https://arxiv.org/abs/2402.03300).

Both branches start independently from the same base revision and initial adapter state. Match tokenizer/chat template, prompts/order, seeds, LoRA targets/rank/scale/dropout, precision, optimizer/scheduler, batch/accumulation, group size, sampling settings, token limits, update budget, validation cadence and checkpoint selection. RLAIF never initializes from the RLVR checkpoint. If sharing base weights for the reference, verify adapter-disabled reference logits remain fixed.

Pin Qwen3-14B at revision `40c069824f4251a91eefaf281ebe4c544efd3e18`. The recorded SFT and inference profiles use BF16 base weights. Reserve an idle project GPU for model runs and leave unrelated jobs running. Add rollout acceleration after measuring a bottleneck.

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

Before ingestion, audit eligibility, problem statements and references, official grader semantics, compatibility, licensing and dependencies under the approved data-access protocol. Pin dataset revision and checksum, evaluator commit, IDs, inclusion/exclusion reasons, extraction and local fixes. CMPhysBench supplies a grouped SFT split. The entire chosen corrected CMT-Benchmark release is reserved for external evaluation. Label adapted and subset scoring explicitly and report public comparisons descriptively.

- CMPhysBench candidate publisher revision `43d185851f731e23aa5737c3667b3a9e87bf8cd1`. The source file `CMPhysBench.json` hashes to `84104d21c93769d8f7af152874d31439ce2c7ce427349edcd8c811970d7ed526`. An in-memory audit counted 520 unique IDs, 100 nonempty worked answers and 100 nonempty final-answer lists. At most 100 rows can enter the worked-solution pool before reference and grouping audits. This file has no source-reference or multipart-parent field. Its SEED expression-similarity metric is supplementary to physics correctness. [Pinned CMPhysBench dataset](https://huggingface.co/datasets/weidawang/CMPhysBench/tree/43d185851f731e23aa5737c3667b3a9e87bf8cd1) · [Paper](https://arxiv.org/abs/2508.18124)
- Corrected CMT-Benchmark v2.1.0 candidate publisher revision `35e1697c9ae50f7eba63762113aeb6d98964f245`. Record per-file SHA-256 pins at the evidence audit and keep scores from different releases separate. [Pinned CMT-Benchmark dataset](https://huggingface.co/datasets/CMTBenchmark/cmt_benchmark/tree/35e1697c9ae50f7eba63762113aeb6d98964f245) · [Paper](https://arxiv.org/abs/2510.05228)

Recheck releases at ingestion. If trusted external grading is unavailable, explicitly defer that layer rather than weakening the core verifier study.

## 10. Implementation layout and artifacts

One Python distribution with src/cmt_rl for contracts, data, completions, rewards, judge, training, evaluation and CLI, plus src/cmt_verifier for CPU-only parsing, symbolic/series/matrix/operator verification and worker processes. Keep verifier imports independent of Torch/cloud credentials. Thin CLI commands invoke package code.

Verifier request/result contracts belong to cmt_verifier; cmt_rl imports them through reward adapters. Keep imports one-way so the CPU verifier never imports the training/orchestration package. T1's fixture checks packaging/config serialization; physics fixtures begin in T2/T3.

Use pyproject.toml, versioned configs/, tests/ with exact/mutation/property/integration cases, data/manifests/, and fixed test inputs under data/fixtures/. Proposed extras: core SymPy/NumPy/Pydantic; train PyTorch/Transformers/PEFT/TRL/Accelerate; judge one selected SDK; dev pytest/Hypothesis/Ruff/type checker. Add bitsandbytes only for quantization need and vLLM only for demonstrated throughput need. Compatibility and a lock are deliverables, not current facts.

Use artifacts/<run_id>/ with resolved config, environment/data/run manifests, events, rollouts, reward ledger, checkpoints and evaluation. Strict configs reject unknown fields, resolve defaults and exclude secrets. Schema-version/hash all artifacts; retain dirty source diff. Keep large binaries outside Git with hashes/retrieval instructions. Shared judge cache lives outside individual runs.

Atomic checkpoints need completion markers and contain adapter/optimizer/scheduler/scaler, RNG/sampler/global-step, reference identity, and rollout policy version. Initially checkpoint only at optimizer boundaries. Persist pending rewards/rollouts and required old-policy statistics separately. Resume validates hashes and reuses that batch. Checkpoint verification checks restored state before the next update.

Initially commit a checkpoint after every optimizer update, retaining the previous committed checkpoint until its successor is durable. Journal each rollout batch against its parent checkpoint hash and expected next step. Save pre/post-generation RNG states and the trainer inputs/statistics needed to bypass regeneration. Atomically publish the successor checkpoint plus batch association before advancing a durable run pointer. Restart restores the last committed checkpoint and its pending batch, discarding uncommitted in-memory changes. A crash after optimizer.step but before commit may require recomputing the update from the pending batch. Recovery must produce only one committed successor. Test crashes at each publication boundary. Standard trainer resume alone is not assumed to provide this protocol.

## 11. Dependency roadmap

The table records the original RL dependencies. The approved SFT sequence in section 12 has its own gates.

T0 specifications, T1–T6, T8a format validation, and G1–G4 reward interfaces have accepted records. The S1–S2d software fixtures have separate acceptance records. The table lists the original gates. See the [README](README.md) and section 12 for the current model, RLVR, and judge status.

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

**Closeout scope.** The user approved two public research adapters: the RLVR normal-ordering rank-32 adapter and the RLAIF-labeled P1 GRPO seed 1 adapter, whose card must explain the teacher-key reward. The original "both branches after T10–T12" condition no longer applies. The numbered steps below still govern publication. T13 is complete only when both adapters pass remote verification, as recorded in the project report.

The user explicitly requested Hugging Face upload, following the tuneLLM project. Reference implementations inspected locally: `../tuneLLM/scripts/publish_release.py` (explicit manifest, upload, pinned remote hash verification) and `../tuneLLM/scripts/qwen38_verify_public.py` (clean pinned download and runtime reload). Adapt the workflow to this project rather than assuming tuneLLM's model-specific code is directly reusable.

1. Record target namespace, two distinct repository IDs, visibility, and selected checkpoint/run IDs before upload. Proposed namespace is `RenormalizationTech`, as used by tuneLLM; naming pattern `<base>-cmt-rlvr` and `<base>-cmt-rlaif`. Exact names/visibility remain release configuration, not existing repositories. Preserve the user's upload authorization; resolve only genuinely missing target/access details at release time.
2. Stage each standard PEFT adapter with `adapter_model.safetensors`, `adapter_config.json`, model card/license, and required tokenizer/chat-template artifacts or pinned dependencies. Record the exact base model/tokenizer revision, adapter settings, reward condition, training/data/config lineage, evaluation results/limitations, environment lock and runnable loading instructions. Verify that staged tensors match the selected evaluated checkpoint. Keep optimizer states, credentials and unrelated/private logs outside the release payload.
3. Freeze an explicit allowed-file manifest with sizes and SHA256 hashes. Verify local reload on the pinned base and a small fixed inference fixture before uploading. Upload only the reviewed manifest files; do not overwrite unrelated existing Hub content. Use an ignored local credential store or environment, never tokens in source, chat, manifests or cards.
4. Record the returned immutable Hub commit SHA and repository URL. Verify remote file sizes/hashes at that exact revision. Re-download to a clean cache, verify the bytes, and load the adapter with the pinned base/tokenizer. Compare tensors and replay the fixed inference fixture under the tested runtime/tolerances; distinguish successful upload from successful runtime verification. For a public release, also verify unauthenticated download; for a private release, verify intended authenticated access.
5. Save publication/reload evidence and link both repositories plus pinned loading examples from the project README. T13 is complete only after both adapters pass remote verification. Null/negative accuracy results do not excuse missing publication; document them honestly in the cards. If model licensing or account access blocks upload, record the specific blocker rather than declaring a local package published.

## 12. Current plan

The project is closed, and this section records final outcomes. The heading is kept for existing links.

### P1 inference

Use the frozen Qwen3-14B base in thinking mode with a 4,096-token cap. At token 3,840, insert the native two-token closing sequence only if the model is still thinking. The marker counts toward the cap. The model supplies its own final answer, and the existing verifier grades it. On eight paired fresh problems, this raised exact accuracy from 2/8 to 6/8 with four gains and zero losses. Truncation fell from 6/8 to 1/8. One draw per problem establishes feasibility. [Policy and reproduction](docs/p1_reserved_inference.md)

The repeatability check froze eight new P1 groups and two draws per group. Exact accuracy rose from 3/16 to 13/16, and truncation fell from 11/16 to 0/16. Six groups improved and two tied. The small paired evaluation supports the adopted inference policy within its tested scope. Use it as the P1 baseline for later work.

### SFT evidence and data

The [SFT experiment history](docs/sft_experiments.md) records each study, result, and reproduction path.

CMPhysBench supplied 100 labeled examples for an exploratory 60/15/25 split. The 16-update real-model smoke used training-only cases and reproduced adapter output on fresh reload. Keep the CMPhysBench holdout and the 50 corrected CMT-Benchmark problems outside training and tuning. Exact-answer scorer coverage motivated using independently certified project-generated data for the rank study.

On project-generated P1, exact accuracy for base, rank 8 and rank 32 was 0/48, 4/48 and 6/48 on parameter groups, and 0/40, 4/40 and 5/40 on structural groups. These results leave the effect of rank uncertain. Later format, exposure and diversity pilots showed limited gains in unassisted accuracy. Preserve the legacy project partitions and prior test groups when drawing new data.

The public-data split and scoring tools and the Schrieffer–Wolff and normal-ordering worked-solution renderers have CPU test coverage. The latter two passed renderer preflight.

The [two-family SFT pilot](docs/sft_multifamily.md) tests whether one shared rank-8 recipe improves full-answer exact correctness on ordinary Schrieffer–Wolff and normal-ordering problems. Its headroom screen, training, validation and independent comparison used disjoint groups. The completed 64-update mixed adapter improved exact normal ordering from 0/8 to 5/8. SW stayed at 0/8 with zero exact second-order matrices in both arms. Seven of eight adapter normal-ordering finals parsed versus zero for the base. Preserve full-answer exact accuracy as the primary outcome. The final non-thinking diagnostic used 16 fresh groups per family. Normal ordering rose from 0/16 to 3/16 exact. SW stayed at 0/16 overall, with exact matrices by order moving from 2/0/0 to 12/14/0. This closes the scoped SFT work. Future SW studies can target the second-order calculation. [Diagnostic and reproduction](docs/sft_multifamily.md#6-frozen-adapter-diagnostic-with-thinking-disabled)

### RLVR and RLAIF

The scoped Qwen3-14B RLVR experiments are complete. Across the thinking-mode pilots, the held-out gains varied by task and sample. Reserving final-answer space reduced truncation, and the direct-answer check showed a large drop in P1 accuracy. The closeout records the unassisted exact scores and limits for each experiment. [RLVR experiment history](docs/rlvr_experiments.md)

The matched direct normal-ordering study ran 120 updates at each rank over the same 96 training problems. The zero-update baseline, rank 8, and rank 32 scored 8/256, 21/256, and 31/256 on 32 fresh holdout problems. Rank 32 led rank 8 on four problems, with a Holm-adjusted paired p-value of 0.25. Against the baseline, the Holm-adjusted p-values were 0.25 for rank 8 and 0.094 for rank 32, so neither gain is established. These are results from one training run per rank. The rank-32 adapter is released as a research artifact on that basis. Preserve both internal holdout exclusion inventories. The frozen bundles remain the source of truth for reproduction. [Source and evidence](docs/rlvr_experiments.md#source-and-evidence)

The two reference-free local judge tuning campaigns missed their qualification gates. The reserved-score development screen also missed its grading gates, and the acceptance partition stayed sealed.

The answer-key studies audited frozen local teacher outputs against the exact verifier. Ninety-six bosonic keys reproduced all 3,840 archived RLVR rewards across ranks 8 and 32. A separate 86-key pool covers one scalar coefficient of a length-four fermionic expression. At 4,096 tokens, the four-update fermionic GRPO adapter scored 34/96 exact versus 35/96 for the base on its paired holdout. At 8,192 tokens, a base-model diagnostic on eight training problems improved from 11/32 to 23/32 exact.

The 8,192-token rank-8 fermionic run completed 20 verified updates. Its frozen 48-problem comparison under matched decoding scored 94/192 exact for the adapter and 103/192 for the starting policy. The subsequent bosonic multi-seed campaign matched 9,600 verifier rewards. It found an uncertain ordinary exact-accuracy gain and zero structural exact answers across all six evaluated policies. Audited-key student training is closed for these tasks. [RLAIF studies and reproduction](docs/rlaif.md) · [Bosonic campaign closeout](docs/rlaif.md#7-bosonic-multi-seed-campaign-and-audited-key-closeout)

The ToTTo factual-correction pilot qualified a reference-free Gemma judge. GRPO screening found too few mixed factual rewards, and a separate matched DPO pilot showed no held-out accuracy gain. [ToTTo results](docs/rlaif.md#9-totto-factual-correction)

The two-seed linear-system DPO pilot scored 0/768 at both seeds under the vector-only response rule. A matched 1,024-token replay recovered 747/768 and 748/768 correct terminal vectors, against 179/768 for base, when a completed explanation could precede the vector. [Linear-system closeout](docs/rlaif.md#10-linear-system-dpo-closeout)

The [P1 DPO study](docs/rlaif.md#final-answer-dpo-convergence-follow-up) found no reliable generation gain. The [fixed-budget GRPO pilot](docs/rlaif.md#fresh-p1-evaluation) gained 28.1 percentage points on development and 1.2 points on fresh problems (95% interval −10.9 to +12.5). The original GRPO holdout was never evaluated and remains sealed. After an [offline value probe](docs/rlaif.md#13-p1-ppo-feasibility), the online comparison at 3,072 tokens scored 47/64 exact for GRPO, 28/64 for PPO and 31/64 for base. On 128 fresh problems, GRPO led base by 7.81 percentage points (95% paired interval −0.78 to +16.02). The [P0 evaluation](docs/rlaif.md#p0-results) therefore missed its prespecified gate, and that decision stands.

The user then authorized an [exploratory follow-up](docs/rlaif.md#exploratory-results) and [reward controls](docs/rlaif.md#format-and-shuffle-controls), each on its own fresh 128-problem panel. GRPO seed 1 led base by 13.67 and 8.98 points on those panels. Seed 2 led by 9.38 and 3.12 points. A format-only reward, which ignored correctness, matched seed 1's total on the controls panel (154 versus 156 exact out of 256). It did so mainly by reducing capped answers, while seed 1 gained mainly on parseable wrong answers. The same frozen within-usable shuffle checkpoint moved from 24 exact answers above base on one panel to 19 below on the next. In two [native decoding diagnostics](docs/rlaif.md#native-decoding-sensitivity) covering 768 and 128 draws, every response hit the 3,072-token cap without the reserved answer budget.

The supported P1 conclusion is narrow. With the reserved decoder, teacher-key GRPO seed 1 modestly outscored base on three panels, but the contribution of correct labels beyond a format reward is not established. Gains varied by seed and panel, and they disappear without the reserved decoder. [P1 closeout](docs/rlaif.md#p1-closeout-findings-and-limits)

## 13. Evidence and history

The accepted production dataset and public-task format validation record the verifier and data foundations. Experiment receipts link to the local artifacts by hash. Keep private prompts, references, generations, checkpoints, and restart archives outside Git. Earlier plans and review history remain available in Git and the private restart archive.

The superseded numbered status reports and archived review copies are available in the private review history at `artifacts/review-history-pre-minimal-2026-11-24/`.

The P1 arithmetic and exposure receipts pin historical copies of the trainer and evaluator. Verify those source hashes against the matching filenames under `artifacts/sft-p1-arithmetic-source-v1/` and `artifacts/sft-p1-exposure-source-v1/`, respectively.
