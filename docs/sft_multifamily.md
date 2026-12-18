# Supervised learning across two physics tasks

Can one adapter improve two different calculations? We trained a single rank-8 adapter on 32 worked Schrieffer–Wolff (SW) problems and 32 examples of bosonic normal ordering. Normal ordering improved from **0/8 to 5/8** exact answers. Neither model returned a complete correct SW solution.

The training used supervised fine-tuning (SFT) starting from Qwen3-14B. In a separate test with reasoning disabled, the adapter improved the zeroth- and first-order SW matrices. The second-order calculation remained the obstacle.

## 1. Freeze the questions and decision rule

The builder generated 104 distinct `leakage groups` (equivalence classes of related Hamiltonians or operator expressions kept together across splits) and excluded 5,265 groups from the previous production assignments and exclusion registry. SW examples require a canonical second-order effective Hamiltonian in the specified retained basis. They have either three or four basis states with distinct eliminated-state energies. Normal-ordering examples use weighted single-mode bosonic words. The maximum `inversion count` (operator swaps needed to move creation operators to the left) among active words is either one or two, so each problem requires a commutation. Each split is balanced across these four strata. The study covers ordinary generated problems within these bounds. [Dataset builder](../tools/build_sft_multifamily.py)

| Split | SW groups | Normal-ordering groups | Purpose |
|---|---:|---:|---|
| Screen | 8 | 8 | Decide whether to train |
| Training | 32 | 32 | Fit one shared adapter |
| Validation | 4 | 4 | Measure loss before and after training |
| Independent test | 8 | 8 | Compare fixed base and adapter |

Before any model generations, the protocol fixed a decision rule. If either family scored at most 6/8 on the base screen, train once on all 64 mixed examples. The independent test uses fresh groups so errors that trigger training do not double as evidence for improvement.

## 2. Check the worked solutions

Each SW example passed the Baker–Campbell–Hausdorff (`BCH`) oracle and a check of every printed gap and second-order contribution. Each normal-ordering example passed the ladder-operator oracle and an independent rewrite of each printed prefix. Tokenization preserved the worked answers, masked the user prompt and supervised the answer and its end token. The 64 training examples contain 40,006 supervised tokens. The longest training sequence has 1,674 tokens.

The independent manifest audit recomputed all 104 leakage keys and reproduced the split hashes. Gold final blocks including the end-of-sequence marker (`EOS`) ranged from 53 to 117 tokens, within the reserved 254-token tail. The earlier CPU-only renderer preflight preserved counts and source hashes without individual group IDs. Its examples were never exposed to a model.

## 3. Compare the models

The primary measure is full-answer exact correctness per family, one sample per group. Both models use the same public prompts, sampling seeds, thinking template and **reserved-answer decoding** with a 4,096-token limit. If thinking is still open after 3,840 generated tokens, the policy inserts the two-token closing sequence and leaves up to 254 tokens for the final answer. Capped or invalid answers score zero. The secondary measure is the paired change in teacher-forced worked-answer negative log likelihood (`NLL`, the per-token prediction loss on reference solutions), averaged over groups within family. Smaller values indicate better prediction of the reference solution.

The training recipe fixes rank 8, alpha 16, attention Q/K/V/O projections, AdamW at 0.0001, batch size one, one mixed pass and the final checkpoint. The evaluation uses the same recipe across both families. A change of one correct answer moves a family's test score by 12.5 percentage points.

## 4. Base-model screen

The base scored 0/8 exact on SW and 2/8 on normal ordering. The verifier parsed all eight SW finals and found coefficient mismatches. On normal ordering, three outputs failed final-tag validation and three failed JSON parsing. Neither family had a capped response. Both met the predeclared training criterion.

## 5. Independent paired comparison

The shared adapter completed all 64 updates, with 10,485,760 trainable parameters. Training checked the frozen base weights byte for byte. Both model arms used the same independent groups and generation settings. Every recorded grade was replayed from the saved tokens.

| Family | Base exact | SFT exact | Base → SFT parseable finals | Base → SFT capped | Mean paired worked-answer NLL change |
|---|---:|---:|---:|---:|---:|
| Schrieffer–Wolff | 0/8 | 0/8 | 5 → 5 | 2 → 3 | −0.888 |
| Normal ordering | 0/8 | 5/8 | 0 → 7 | 0 → 0 | −0.796 |

**Normal ordering.** Five paired problems changed from invalid to exact, two from invalid to parseable with incorrect coefficients, and one stayed invalid. These are genuine gains in full-answer correctness on this sample. Since every base answer failed the output contract, the comparison cannot isolate how much of the gain came from the underlying algebra. The adapter needed zero forced closures versus one for the base.

**Schrieffer–Wolff.** Five finals parsed in each arm. Across all eight groups, the base got 3 zeroth-order, 2 first-order and 0 second-order matrices exactly correct. The adapter got 4, 1 and 0 respectively. The base was still thinking at the reservation point on 8/8 groups and the adapter on 7/8. The adapter assigned higher probability to reference worked solutions in both families, while SW full-answer correctness stayed at zero.

Each count comes from one sampled draw on each of eight ordinary problems per family. The fixed mixed recipe improved normal-ordering output in this pilot. SW second-order computation remains the open SFT question.

## 6. Frozen-adapter diagnostic with thinking disabled

The final diagnostic used 32 fresh groups, eight for each of the four ordinary strata. It excluded all 5,265 legacy groups and 104 groups from the mixed-adapter pilot. The base and the same 64-update adapter each sampled one answer per group with the native non-thinking template, temperature 0.6, top-p 0.95, top-k 20 and the same batch seeds. Each answer had a 4,096-token allowance. The exact grader read the generated final directly. The earlier thinking-mode comparison used different problems, so the two studies cannot isolate the causal effect of switching modes.

| Family | Base exact | Adapter exact | Parseable finals, base → adapter | Capped, base → adapter |
|---|---:|---:|---:|---:|
| Schrieffer–Wolff | 0/16 | 0/16 | 12 → 16 | 1 → 0 |
| Normal ordering | 0/16 | 3/16 | 0 → 12 | 0 → 0 |

**SW.** Across all 16 groups, exact zeroth-order matrices rose from 2 to 12 and exact first-order matrices from 0 to 14. These two matrices require reading the input and preserving the requested basis order. The second-order matrix requires computing the correction. Both models scored 0/16 on that matrix, even though every adapter final parsed and finished within budget.

**Normal ordering.** Of the 16 invalid base responses, the adapter converted three to exact and nine to parseable answers with incorrect coefficients. Four stayed invalid. The base supplied no parseable algebra baseline. With one sampled answer per group, the accuracy counts describe this diagnostic.

**Conclusions from supervised fine-tuning.** The shared rank-8 recipe improved answer formatting and lower-order SW matrices. Exact second-order SW remains unsolved in both evaluated modes. This completes the scoped SFT studies. The adopted P1 reserved-answer inference policy and separate RLVR decision are recorded in the project plan. [Current plan](../cmt_rl_project_plan.md#12-current-plan)

## Reproduce locally

The public repository includes the [dataset builder](../tools/build_sft_multifamily.py) and [non-thinking diagnostic runner](../tools/sft_multifamily_nonthinking.py). End-to-end replay requires the local Qwen3-14B snapshot (revision `40c069824f4251a91eefaf281ebe4c544efd3e18`), the project GPU environment, and the private manifests and checkpoints; the machine-specific commands are preserved in the archival replay appendix for the [two-family pilot](../tools/report/historical-replay.md#shared-adapter-two-family-sft-pilot) and [non-thinking diagnostic](../tools/report/historical-replay.md#shared-adapter-non-thinking-diagnostic).
