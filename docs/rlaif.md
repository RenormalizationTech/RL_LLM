# RLAIF judge qualification

RLAIF uses a separate frozen local model to score the public physics problem and the student's extracted final answer. The judge receives no reference solution, verifier outcome, student identity, or student reasoning. The exact verifier measures student accuracy on the final evaluation. [Project reward protocol](../cmt_rl_project_plan.md#rlaif-reference-free-final-answer-judging)

## Starting point

The prior local judge profiles failed tuning. JQ2 returned 152 valid scores for 260 scheduled observations. The other 108 were unavailable due to truncation, and all eight tuning gates failed. This leaves score quality and completion reliability as separate questions. The acceptance partition stays sealed during development. [JQ2 closeout](../results/reviews/judge_quality_tuning_JQ2_operational_acceptance_v1.json)

## Study sequence

1. **Verify the transport on software fixtures.** Prove that the local runtime can close the reasoning block at a fixed budget and reserve tokens for the final JSON score. Check that the intervention preserves the judge's input and still records unavailable scores, usage, and repeat identities. Use known software-only cases to debug the implementation and measure its cost. The starting candidate is a reasoning cap near 3,584 tokens within the existing 4,096-token total cap. Freeze the exact split after software verification and before scoring fresh data.
2. **Freeze one candidate and screen on fresh development groups.** Compare the previous rendering policy against the reserved-score policy on the same cases, keeping the model, rubric, decoding settings, and maximum total generation budget fixed. Group cases by underlying physics problem. Screen response validity, binary agreement, and repeatability first. Use verifier-labeled correct and incorrect finals, including critical sign or ordering errors, with repeated judgments. Record the profile, sample composition, stopping rule, and metrics before the screen. Report score coverage and class-specific accuracy on all scheduled observations, with problem-group uncertainty intervals.
3. **Qualify on independent acceptance groups.** Advance a frozen profile only after it clears the development gates. Measure binary accuracy at score 1, critical errors at score 0, graded agreement, equivalence, severity ordering, repeatability, and validity under the project protocol. Keep acceptance labels outside the judge requests and hold out acceptance groups from model and rubric selection. A failed profile ends this round of qualification.
4. **Compare reward pipelines after qualification.** Start the RLAIF and RLVR arms from the same initial policy and match training groups, generation settings, and optimizer budget. Preserve full-update reward accounting. Evaluate both arms and the starting policy with the exact verifier on held-out structural groups. Report paired group-level accuracy, unavailable rewards, and judge compute separately.

## Code and tests

| Component | Entry point |
|---|---|
| Reference-free requests and score parsing | [Requests](../src/cmt_rl/judge_request.py) and [scores](../src/cmt_rl/judge_scores.py) |
| Cache, fresh observations, and reward delivery | [Cache](../src/cmt_rl/judge_cache.py), [observations](../src/cmt_rl/judge_observations.py), and [reward ledger](../src/cmt_rl/reward_ledger.py) |
| Independent labels and calibration | [Annotation](../src/cmt_rl/independent_annotation.py) and [metrics](../src/cmt_rl/calibration_metrics.py) |
| Fixture preparation and aggregate release | [Tuning exporter](../src/cmt_rl/tuning_fixture_export.py), [acceptance exporter](../src/cmt_rl/acceptance_fixture_export.py), and [custodian audit](../tools/rlaif/custodian_audit.py) |

Run the [CPU tests](../tests/rlaif/) from the repository root with `python -m pytest tests/rlaif` after installing the development dependencies. The transport tests use a mock loopback server. The closed campaigns' source, machine-specific grants, and working receipts are preserved in a local archive with the paths and hashes recorded before cleanup.
