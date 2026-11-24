# RL_LLM

A planned comparison of reinforcement-learning rewards for condensed-matter reasoning. One small open-weight LLM will be trained with GRPO and LoRA in two independent branches from the same frozen base and initial adapter state:

- **RLVR:** deterministic verification of structured final answers.
- **RLAIF:** reference-free judgment of final answers by a separate frozen local open-weight model.

The initial scope covers finite-matrix perturbation theory, finite-dimensional Schrieffer–Wolff transformations, and restricted single-mode bosonic algebra. The base model and both adapters will be evaluated under a shared independent correctness protocol. An optional separate-model solver may provide a contextual reference. No paid API is required.

The adopted P1 inference policy reserves the final 256 tokens under a 4,096-token cap. [Policy and evaluation](docs/p1_reserved_inference.md)

Work follows the [project plan](cmt_rl_project_plan.md), organized by task dependencies and acceptance gates, with no calendar deadlines.

Both trained LoRA adapters will be uploaded to Hugging Face using the tuneLLM release workflow: staged adapter packages and model cards, file-hash verification at a pinned Hub revision, and a clean-download reload check. Publication is a required deliverable; repositories will be linked here once verified.

Restart status (2026-11-18): work is stopped for an agent restart. Read the [restart handoff](results/reviews/project_restart_handoff_2026-11-18.json) before resuming. Both agent roles saved their state and are idle. The next priority is physics reward correctness, offline calibration metrics, and evaluation preparation. GPU work stays paused until the user announces availability.

The latest checkpoint-recovery source candidate passes 100 focused tests, but is **not accepted for integration**. The copied-resolver correction still needs independent review, and the earlier scientific review records two compatibility issues. Further recovery infrastructure and live recovery campaigns are deferred. Keep the completed software-fixture evidence distinct from model training or judge qualification.

A local [snapshot receipt](results/reviews/project_snapshot_receipt_2026-11-18.json) records the archive and its checksum. Large artifacts, environments and model caches are excluded from Git; the archive retains the experiment evidence and stored wheels, while reconstructable caches and environments remain local.

Three roles coordinate the work:

- **Project manager:** scope, decisions, ownership, integration, and reporting.
- **Scientific advisor (`rl-science`, Codex):** physics, oracle independence, leakage, experimental design, and scientific review.
- **Code worker (`rl-worker`, Codex):** assigned implementation, tests, reproducible artifacts, and audit fixes.

The three bounded physics/verifier families (T1–T5) and the [1,640-group production dataset](results/reviews/t6_acceptance.json) passed scientific and engineering review. The dataset reproduced exactly across worker counts. [Public-task and format validation](results/reviews/t8_format_acceptance.json), the [judge interface](results/reviews/t8a2_g1_acceptance.json), [durable cache and attempt budgets](results/reviews/t8a2_g2_acceptance.json), [fresh-observation ledger](results/reviews/t8a2_g3_acceptance.json), and [complete original-slot reward barrier](results/reviews/t8a2_g4_acceptance.json) are accepted. Actual judge calibration and model training remain pending.

Fixture preparation now includes accepted [private software certification/grading](results/reviews/judge_fixture_s1_acceptance.json), a [metadata-only planner](results/reviews/judge_fixture_s2a_acceptance.json), [fixed catalogs for seven existing manual anchors](results/reviews/judge_fixture_s2b_acceptance.json), and the [abstract graph solver](results/reviews/judge_fixture_s2c_acceptance.json). The solver passed 107 focused tests; independent audits matched nine reference proof packets and rejected 24 rehashed proof/scope attacks. Six operation-budget faults return unavailable correctly. Its 66-module package is frozen. An isolated [CPU operational check](results/reviews/judge_fixture_s2c_operational_acceptance.json) passed three fixed abstract cases under OS CPU/memory limits. The [catalog adapter source and 68-module package](results/reviews/judge_fixture_s2d_source_acceptance_v3.json) are accepted. The [end-to-end CPU allocation check](results/reviews/judge_fixture_s2d_operational_acceptance_v2.json) verified all 49 catalogs and selected 23 rows with five checked proof packets in 57 seconds. Production-role custody/export and local judge calibration remain separate tasks.

CPU recovery foundations include reviewed [storage](results/reviews/t9_cpu_s0_acceptance.json), [tensor](results/reviews/t9_cpu_s1a_acceptance.json), [state metadata](results/reviews/t9_cpu_s1b_acceptance.json), [fixed configuration](results/reviews/t9_cpu_s1c_acceptance.json), and [static checkpoint](results/reviews/t9_cpu_s1d_acceptance.json) validation. A [tiny random-model layout probe](results/reviews/t9_cpu_c0_acceptance.json) verified 26 native tensor/state files. Separate [loss/gradient](results/reviews/cpu_grpo_loss_acceptance.json) and [toy continuation](results/reviews/cpu_checkpoint_continuation_acceptance.json) checks passed.

The [native CPU trainer compatibility probe](results/reviews/t9_cpu_c1_native_v4_acceptance.json) completed two actual GRPO updates with a random tiny Qwen3/LoRA model in 47.35 seconds. Two genuine G4 vectors covered all eight original slots with honest format-policy zeros and no judge calls. Independent audits verified the saved bytes and exact tensor/RNG agreement with shared phases of the earlier partial run. Earlier setup/monitor failures and the separately quarantined audit bookkeeping remain documented. This is compatibility evidence, not real-model training or recovery qualification.

New [2,048-token configuration/token/statistics validation](results/reviews/t9_cpu_b1_acceptance.json) passed 94 focused tests; [state/checkpoint byte validation](results/reviews/t9_cpu_b2_acceptance.json) passed 190. Both cleared independent reference and source audits. The [transaction byte inspector](results/reviews/t9_cpu_t1a_acceptance.json) is accepted after 105 focused tests and independent review of all 24 literal cases, including runtime checks that block file, SQL, process and native-library access. Actual reward-proof integration, restore permits and fresh-process recovery remain pending.

Four CPU recovery snapshot profiles also passed [independent byte-for-byte serializer checks](results/reviews/t9_cpu_t1b_g4_stage_a_serializer_science_closure_v1.json). Sealed reward proofs, checkpoint-use permits and native recovery remain pending.

The [Qwen3.8 low-reasoning CPU profile](results/reviews/local_qwen_low768_evidence_acceptance.json) matched three known excluded P1 software scores (1, 0, 0.75), averaging about 383 seconds per observation. This establishes narrow feasibility only: no local judge is qualified for training, and production calibration has not run. Earlier [Gemma/Qwen failures](results/reviews/local_multi_judge_m1_results.json) and [runtime-budget corrections](results/reviews/local_judge_compute_budget_correction.json) remain recorded. All local inference services are closed.

GPU work is paused until the user announces availability. The cached candidate model and [development feasibility protocol](results/reviews/t7_feasibility_protocol.json) are prepared, but real-model feasibility and training have not run. No project-trained adapters or model evaluation results exist yet. Both evaluated RLVR/RLAIF adapters and their verified Hugging Face uploads remain required deliverables.

For the tested Python 3.13 CPU development environment, follow the [locked installation instructions](requirements/LOCKS.md). The Linux verifier checks rational series, 2×2 matrix series and sparse bosonic polynomials in a resource-limited subprocess. P1 uses characteristic-polynomial certification, SW uses exact BCH, and bounded bosonic/normalized HP coefficients use independent exact ladder checks. Independent fixtures, executable audits and task acceptance records live in [results/reviews](results/reviews).

Generate the development pilot after installation:

```sh
.venv/bin/python -m cmt_rl.p1_development --config configs/p1_development.json --output artifacts/p1-development
```

Choose a fresh output directory for each run. It contains public prompts, separate private references/oracle evidence, and a hash manifest. This is development data, not a sealed evaluation set.

The [local adapter staging tool](tools/stage_adapter_release.py) passed independent review and 49 synthetic tests ([acceptance](results/reviews/hf_adapter_staging_acceptance.json)). It validates and copies exactly six payload files plus their release manifest, refusing extra files, symlinks, changed hashes and unsupported PEFT extensions. Usage: `python3 tools/stage_adapter_release.py --source <reviewed-package> --destination <fresh-directory> --report <outside-report.json>`. Its `local_staging_only` result does not establish tensor validity, scientific performance or publication readiness. Both actual trained adapters and their Hugging Face verification remain future deliverables.

