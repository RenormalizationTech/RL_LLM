# RL_LLM

This project studies condensed-matter calculations with Qwen3-14B and LoRA. Its exact verifier covers finite-matrix energy perturbation, finite-dimensional Schrieffer–Wolff transformations, and restricted single-mode bosonic algebra. The [project plan](cmt_rl_project_plan.md) records the scientific scope and experiment requirements.

## Current status

- **P1 inference.** Use thinking mode with a 4,096-token cap. If the thinking block is still open at token 3,840, close it and reserve the rest for the model's final answer. In one draw per fresh problem, exact accuracy rose from 2/8 to 6/8 and truncation fell from 6/8 to 1/8. [Policy and reproduction](docs/p1_reserved_inference.md) · [Paired result](results/reviews/student14b_SFT_P1_reserved_policy_result_v1.json)
- **Supervised fine-tuning.** The public CMPhysBench run verified training and reload. The project-generated P1 rank pilot showed small, inconclusive exact-accuracy differences between ranks 8 and 32. [Public-data smoke](results/reviews/student14b_SFT_smoke_acceptance_v1.json) · [P1 rank result](results/reviews/student14b_SFT_P1_rank_pilot_result_v1.json)
- **RLVR.** A four-update verifier-rewarded pilot ran and stayed at 7/32 exact on paired development evaluation. Expanded training awaits a replay decision and qualification. [Pilot result](results/reviews/student14b_RL_RLVR_dev8_eval_operational_acceptance_v1.json) · [Replay decision](results/reviews/student14b_RLVR16_replay_gate_decision_brief_v1.json)
- **RLAIF.** The local judge campaigns failed their qualification gates. Reference-free judge training remains deferred. [Latest closed judge review](results/reviews/judge_quality_tuning_JQ2_operational_acceptance_v1.json)

## Next

Measure reserved-answer inference reliability with multiple draws on fresh P1 groups. Report exact accuracy, truncation, and uncertainty by group and difficulty stratum. [Current plan](cmt_rl_project_plan.md#12-current-plan)

Raw experiment data, checkpoints, model caches, and private archives live under ignored local paths. Published receipts carry hashes for verifying restored evidence.
