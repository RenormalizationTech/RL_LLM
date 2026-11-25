# RL_LLM

This project studies condensed-matter calculations with Qwen3-14B and LoRA. Its exact verifier covers finite-matrix energy perturbation, finite-dimensional Schrieffer–Wolff transformations, and restricted single-mode bosonic algebra. The [project plan](cmt_rl_project_plan.md) records the scientific scope and experiment requirements.

## Current status

- **P1 inference.** Use thinking mode with a 4,096-token cap. If the thinking block is still open at token 3,840, close it and reserve the rest for the model's final answer. In the repeatability check, exact accuracy rose from 3/16 to 13/16 and truncation fell from 11/16 to 0/16. [Policy and reproduction](docs/p1_reserved_inference.md) · [Repeatability result](results/reviews/student14b_SFT_P1_inference_reliability_v1.json)
- **Supervised fine-tuning.** The public CMPhysBench run verified training and reload. The project-generated P1 rank pilot showed small, inconclusive exact-accuracy differences between ranks 8 and 32. One shared rank-8 adapter subsequently scored 5/8 on normal ordering and 0/8 on Schrieffer–Wolff, against 0/8 for the base in each family. [Experiment history](docs/sft_experiments.md) · [Two-family comparison](docs/sft_multifamily.md#5-independent-paired-comparison)
- **RLVR.** A four-update verifier-rewarded pilot ran and stayed at 7/32 exact on paired development evaluation. Expanded training awaits a replay decision and qualification. [Pilot result](results/reviews/student14b_RL_RLVR_dev8_eval_operational_acceptance_v1.json) · [Replay decision](results/reviews/student14b_RLVR16_replay_gate_decision_brief_v1.json)
- **RLAIF.** The local judge campaigns failed their qualification gates. Reference-free judge training remains deferred. [Latest closed judge review](results/reviews/judge_quality_tuning_JQ2_operational_acceptance_v1.json)

## Next

The scoped SFT work is complete. With thinking disabled on fresh groups, the shared adapter improved normal ordering from 0/16 to 3/16 and first-order SW matrices from 0/16 to 14/16. Both models scored 0/16 on second-order SW matrices. A new conversation can resume at the RLVR replay decision. [Final SFT diagnostic](docs/sft_multifamily.md#6-frozen-adapter-diagnostic-with-thinking-disabled) · [Current plan](cmt_rl_project_plan.md#12-current-plan)

Raw experiment data, checkpoints, model caches, and private archives live under ignored local paths. Versioned receipts carry hashes for verifying restored evidence.
