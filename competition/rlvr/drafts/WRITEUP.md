# Historical pilot report and resumed Halo RLVR study

Team lead: @aseembits93

The corrected study has completed sixteen episodes, exact-token validation and three stock Halo updates. Its selected checkpoint 3 passed production reload. The first original-task comparison attempt was canceled for an upload fault; no held-out improvement is claimed. The [current validation record](../VALIDATION.md#completed-corrected-training) binds those results to the completed job.

The sections through "Reused materials and release gaps" below describe the earlier participant-stopped pilot at source `ed801666b719348b5d2e72b86232be6991f0342d`. Statements of missing results and costs in those sections apply to that historical stop. The resumed-study section records subsequent work. This draft will be replaced by the final public writeup after evaluation and reproduction.

## Method implemented

The policy is `Qwen/Qwen2.5-Coder-7B-Instruct`, pinned to revision `c03e6d358207e414f1eca0bb1891e29f1db0e242`, served in BF16 on one H200. Real mini-swe-agent 2.4.6 controls the episode. The model must issue a bash action that edits the submitted file; producing Python in a chat response does not execute it. Each planned episode has six actions, an 8,192-token prompt cap, a 4,096-token action cap, and a 600-second wall budget.

Submitted code runs under a leased UID with per-UID filesystem ACL restrictions and seccomp. This is the [portable boundary](../CONFINEMENT.md) validated on HF Jobs. The trusted supervisor retains hidden input generators, references and reward computation. CUDA IPC supplies input tensors; a bounded transport returns metadata and raw tensor bytes for the supervisor to assess. Capture hashes bind the graded file to the episode. Infrastructure failures abort corpus preparation. A candidate execution deadline produces zero only after verified process cleanup and a trusted CUDA health check. The [execution notes](../EXECUTION_LIMITS.md) describe the remaining IPC bookkeeping constraint.

The separate training contracts are exact int32-to-int64 row sums and binary cross-dilation. Each has three equally weighted families, 24 cases and two seeded checks per case. Eligible reward is `0.8 × mean(family correctness)`, with no speed bonus. Policy violations receive zero. The original TopK and contour tasks were reserved for evaluation; their full 196- and 1,156-check protocols, respectively, retain original timing and graded-reward rules. Training and evaluation share the CUDA domain, and morphology is related to contour processing; different contracts alone do not prove broad generalization.

The planned learning method assigns each complete episode's final reward to only its first sampled assistant action. Observations and later actions stay in the trajectory but receive no direct loss. The converter checks raw sampled token IDs against Halo's actual rendering, tokenization and dataset-loading path, including EOS boundaries. A mismatch stops preparation; the sampled actions remain in the evidence.

Training uses stock Halo offline GRPO with BF16 rank-8 q/v LoRA, base-policy KL, and full-corpus gradient accumulation. Four fixed groups of four episodes would support at most three optimizer updates; the plan selects final checkpoint 3 before evaluation. Tied groups are retained in raw evidence and removed from optimization by stock preprocessing. The earlier T4 custom PPO-style trainer was not copied into Halo. See [the method](../FIRST_ACTION_DESIGN.md) and [frozen plan](../training_plan.json).

## What was measured

| Evidence | Observed result | Scope |
| --- | --- | --- |
| Synthetic stock-Halo training | Nonzero gradients; resumed and uninterrupted step-3 adapters matched exactly; 112 adapter tensors changed on the resumed step; production reload changed logits | Validates training, resume and export mechanics using synthetic data, not task learning |
| Two real generation samples | Stock prompt and completion arrays matched sampled arrays exactly, with zero mismatches | A tokenizer-interface diagnostic; neither sample was executed or rewarded |
| H200 integration | 561 competition CPU tests, 21 real mini boundary tests and 16 native Harbor tests passed; confined CUDA/IPC, privacy and deadline recovery checks passed | Framework and boundary validation, not a Harbor model comparison |
| Training verifier fixtures | Six authored correct/wrong/mutating variants each assessed all 48 checks; correct variants scored 0.8; mutations scored zero | Trusted validation fixtures were excluded from model prompts and training data |
| Task pilot | Four row-sum and four dilation episodes completed; all eight rewards were zero | Incomplete collection, not a full-corpus result |

Primary records are the [synthetic trainer report](../artifacts/stock-training-validation/stock-training-smoke/validation.json), [token diagnostic](../artifacts/bind-validation/policy-probe/report.json), [validation account](../VALIDATION.md), and [partial pilot inventory](../artifacts/training-pilot-1/source.json). The inventory records source revisions, immutable artifact revisions and file hashes.

The accepted stack-validation job has a reporting discrepancy: HF recorded `ERROR / Job timeout`, while its uploaded completion record reports script exit zero. Successful individual phase reports and both terminal records are preserved. Reference smoke checks passed; the full original reference decks and timing preflight required for evaluation were not completed as a model-evaluation run.

In the task pilot, six completed episodes left the starter unchanged, one depended on external CUDA files despite the single-file contract, and one produced invalid Python. All eight were ineligible before CUDA correctness cases were assessed. The trajectories include prose or Python-only responses that did not make the required shell edits. These remain recorded candidate failures. They do not isolate whether the model could solve the underlying algorithms with different scaffolding or instructions.

The participant requested a stop; HF confirmed `CANCELED`. The partial ninth episode and remaining planned outcomes are unmeasured, not zero. There is no complete-corpus token audit, no result that all sixteen episodes tied, and no basis for reporting the eight observed zeros as a held-out base-model score.

## Evaluation and reproduction limits

The unchanged paired protocol specifies both original tasks, three paired seeds, identical prompts and budgets for base and adapter, and alternating arm order. It was not run. Neither a trained-model score nor an improvement estimate is available.

The implemented single-model command is:

```bash
python -m competition.rlvr.score_model --config /absolute/score.json
```

It requires an offline pinned model cache and already provisioned mini-swe, Harbor and reference runtimes. It installs nothing, requests no credentials and does not require HF Jobs. It stages canonical tasks, requires complete reference preflight, and writes a summary only after all six model trials finish. Its in-image startup tests passed; a complete model-scoring invocation was not measured. [Scoring documentation](../SCORING_REPRODUCTION.md) describes the requirements.

End-to-end scoring from a fresh public image remains unvalidated. The [post-training guidance](https://whitecircle.notion.site/426c3dbe9790812fb3bdc4af48a98549#426c3dbe979081cf9bd9f9d50eece257) says: "A patched image is OK if the patch can be applied without a restart or rebuild, and you leave clear instructions." The repository's general [rerun instructions](../../../AGENTS.md#the-reproduce-command) also say the command "installs nothing." A complete provisioning and scoring procedure under those instructions has not been demonstrated. The missing evidence is fresh-image execution; dependency provisioning is not categorically prohibited by the quoted post-training guidance. A task-trained checkpoint and complete training dataset are also absent.

## Platforms used

Hugging Face Jobs account `codecodes123` ran twelve validation and collection jobs, with one H200 at a time, using `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. HF dataset storage held source snapshots and artifacts; GitHub held the private competition checkout. Codex with GPT-6 assisted implementation. No partner best-use track was selected.

The recorded GPU-cost upper bound is USD 7.833302 across those twelve terminal jobs; invoiced spend and other charges are not reconciled. The authorization was USD 75 total, including a USD 5 reserve. The ledger records no active jobs.

## Reused materials and release gaps

The [provenance inventory](../provenance.json) records Halo at `d18283633f241412d888c2d9a3c3858698be38bd`, the Qwen revision above, mini-swe-agent 2.4.6, Harbor 0.27.0, FlashInfer 0.7.6 and OpenCV 4.12.0.88. The [reference runtime record](../artifacts/stack-validation-3/reference-runtime.json) separately pins OpenCV headless 4.12.0.88 and NumPy 2.2.6 in isolated targets. The verifier, reward protocol, task instructions and starters were adapted from `aseembits93/final-diffuselabs` at `d10fbfc1f0aa69b39f095973ac82700f1852cf74`; [the source manifest](../grader_sources.json) records original hashes and adaptations. Existing T4/Jetson experiments and their results are not Halo results.

The reused experiment checkout has no repository license at that revision. The participant confirmed publication rights for those exact sources and the complete attribution list on December 9. The incomplete archive remains a partial collection; the synthetic validation adapter is not a CUDA-task-trained model.

## Resumed study

On December 9 the participant authorized training and evaluation within the original total budget and requested public submission. The [new study](../SCAFFOLDED_STUDY.md) supplies extension-build and binding code for smaller affine-transform and row-total kernels. It retains the stock Halo recipe, shared system prompt and episode budgets. The original held-out evaluation plan remains byte-identical.

The new [H200 validation](../artifacts/curriculum-validation/source.json) passed all eight fixed fixtures and 384 case/seed checks. Both correct kernels earned 0.8; untouched starters, wrong kernels and input mutations earned zero. The full conventions suite passed 768 tests and 4,236 subtests; the competition CPU suite passed 691 tests. HF reported `COMPLETED` and the script exited zero.

The separate sixteen-episode collection stopped after a task setup defect was confirmed. Its instructions promised `starter.py`, but the harness provided the unfinished source only as `submission.py`. The [archive](../artifacts/scaffolded-attempt-1/source.json) preserves five completed episodes at reward zero and a partial sixth. One trajectory records two failed attempts to copy the missing file. Other failures include malformed actions and invented external CUDA sources; correcting the filename alone does not establish success.

The [corrected study](../CORRECTED_STUDY.md) uses a separate declared plan, new seeds and the same graders, rewards and Halo recipe. Its instructions name the real file and include the exact unfinished starter bytes before the first action. The original evaluation remains unchanged. Fresh-image public provisioning and the anonymous base-model handoff passed, as did the production prompt-fit check, 768 conventions tests and 806 competition CPU tests.

Corrected training subsequently completed all sixteen episodes in four groups. Exact-token auditing passed before stock tied-group removal retained twelve rows. Halo completed three full-corpus updates; 112 adapter tensors changed between checkpoints 1 and 3, and the selected final adapter passed production reload. The [training archive](../artifacts/corrected-training/source.json) preserves these measurements. The first paired Harbor attempt was canceled after artifact-upload failures, with no persisted trial records or score. Seventeen terminal jobs have a cumulative compute-cost upper estimate of USD 18.166594. Actual invoiced charges have not been reconciled.
