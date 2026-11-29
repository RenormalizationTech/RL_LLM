# RL_LLM

This project studies condensed-matter calculations with Qwen3-14B and LoRA. Its exact verifier covers finite-matrix energy perturbation, finite-dimensional Schrieffer–Wolff transformations, and restricted single-mode bosonic algebra. The [project plan](cmt_rl_project_plan.md) records the scientific scope and experiment requirements.

## Current status

- **P1 inference.** Use thinking mode with a 4,096-token cap. If the thinking block is still open at token 3,840, close it and reserve the rest for the model's final answer. In the repeatability check, exact accuracy rose from 3/16 to 13/16 and truncation fell from 11/16 to 0/16. [Policy and reproduction](docs/p1_reserved_inference.md) · [Repeatability result](results/reviews/student14b_SFT_P1_inference_reliability_v1.json)
- **Supervised fine-tuning.** The public CMPhysBench run verified training and reload. The project-generated P1 rank pilot showed small, inconclusive exact-accuracy differences between ranks 8 and 32. One shared rank-8 adapter subsequently scored 5/8 on normal ordering and 0/8 on Schrieffer–Wolff, against 0/8 for the base in each family. [Experiment history](docs/sft_experiments.md) · [Two-family comparison](docs/sft_multifamily.md#5-independent-paired-comparison)
- **RLVR.** The matched 120-update direct normal-ordering study scored 8/256 exact for the starting adapter, 21/256 at rank 8, and 31/256 at rank 32 on 32 fresh holdout problems. Rank 32 led rank 8 on four problems. The adjusted tests and the single training run per rank limit the strength of that result. The scoped study is complete. [RLVR closeout](docs/rlvr_experiments.md) · [Rank comparison](results/reviews/student14b_RLVR_direct_normal_rank_result_v1.json)
- **RLAIF.** The two local judge tuning campaigns failed their qualification gates. The next study starts with judge qualification on fresh development groups. [RLAIF study plan](docs/rlaif.md) · [Prior result](results/reviews/judge_quality_tuning_JQ2_operational_acceptance_v1.json)

## Repository layout

| Area | Where to start |
|---|---|
| Benchmarks and data | Dataset manifests, split and leakage rules, and external benchmark sources. [Manifests](data/manifests/) · [Benchmark inventory](cmt_rl_project_plan.md#9-external-benchmarks-and-sources) |
| Exact verification and tests | The physics oracles and exact answer checker live in the verifier package. The test suite covers the verifier, data boundaries, and experiment runners. [Verifier](src/cmt_verifier/) · [Tests](tests/) |
| SFT | Builders, trainers, and evaluators use the `sft_*`, `build_sft_*`, and `eval_sft_*` names in `tools/`. SFT data and training helpers live in `src/cmt_rl/`. [SFT experiment history](docs/sft_experiments.md) · [Example trainer](tools/sft_multifamily_comparison.py) |
| RLVR | Shared reward, optimizer, and state code lives under `tools/student_rl14b/`. The rollout screens, pilots, and rank comparison have separate runner packages. [Shared runtime](tools/student_rl14b/) · [Rank runner](tools/student_rlvr_rank/runner.py) · [RLVR closeout](docs/rlvr_experiments.md) |
| RLAIF | Judge requests, scoring, and caching live in `src/cmt_rl/`. The RLAIF tests cover independent annotation, fixture construction, and calibration metrics. [Study plan](docs/rlaif.md) · [Judge requests](src/cmt_rl/judge_request.py) · [RLAIF tests](tests/rlaif/) |

Versioned source reviews and aggregate results live in [results/reviews](results/reviews/). Raw experiment data, checkpoints, model caches, and private archives live under ignored local paths. Historical runs can require local archived inputs at the original paths and hashes recorded in their receipts.
