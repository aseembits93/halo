# Halo RLVR for CUDA coding agents

Private writeup draft for the White Circle Halo Competition, track `ft-hf`.
Team lead: @aseembits93. We are testing whether graded execution rewards on
two CUDA training contracts improve a complete coding agent on separate
original TopK and contour tasks. Model-quality results remain pending.

## Method

The experiment uses `Qwen/Qwen2.5-Coder-7B-Instruct` at revision
`c03e6d358207e414f1eca0bb1891e29f1db0e242`. Real mini-swe-agent 2.4.6 collects
complete episodes under fixed action, token and wall-time budgets. A protected
verifier checks submitted code and provides the final reward.

The [frozen training pilot](../TRAINING_PLAN.md) plans all 16 episodes in four
groups, three stock Halo offline-GRPO updates and the last `checkpoint-3`.
Those counts are requirements, not completed-run claims. Each episode's first
sampled assistant action receives its final reward; later actions receive no
direct gradient. Halo's trainer, objective implementation and checkpoint
machinery remain unchanged. The
[first-action method](../FIRST_ACTION_DESIGN.md) preserves sampled token arrays
through the stock data path and trains BF16 LoRA on `q_proj` and `v_proj`.

All planned episodes belong in the raw corpus. Tied groups remain available
even though stock Halo drops their zero-advantage rows from optimization.
Missing evidence or an all-tied corpus stops training. The protocol collects
no replacements and chooses no checkpoint from evaluation outcomes.

Training uses integer row sums and binary cross-dilation. Evaluation retains
the original FP32 TopK and exact OpenCV contour contracts. Their functions,
outputs and decks differ; both sets still concern CUDA programming, and
morphology is related to contour processing. The
[dataset card](DATASET_CARD.md) records full inclusion and release fields.

## Evaluation and current evidence

The [paired plan](../EVAL_PLAN.md) uses native Harbor 0.27.0 for 12 complete
trials: base and selected adapter, both original tasks, three seeds each. Both
models receive the same instructions, generation settings, hardware and episode
budgets. Protected grading preserves the full original correctness decks and
timing protocol. Both complete trusted-reference decks must pass before model
evaluation; infrastructure failures prevent an aggregate result.

| Model-quality result | Base | Trained | Paired difference |
| --- | --- | --- | --- |
| TopK family-balanced score | Pending | Pending | Pending |
| Contour family-balanced score | Pending | Pending | Pending |
| Mean across both tasks | Pending | Pending | Pending |

Uncertainty, per-seed records, runtime and immutable report hashes are pending.
The [validation record](../VALIDATION.md) establishes stock Halo
training/resume/reload, confined CUDA execution, verifier fixtures, mini-swe and
native Harbor integration. Its accepted H200 stack run passed 561 competition
CPU tests. HF reported a provider timeout while the uploaded completion record
reported script exit zero; both records are preserved. These checks do not
measure task improvement.

The method assigns delayed rewards to the first action and has at most four
nondegenerate training groups. Later stochastic actions add reward noise.
Original T4 results and its custom PPO-style trainer are outside the Halo result.

## Platforms used

Hugging Face Jobs account `codecodes123` runs validation, collection and stock
Halo training on one H200 at a time, using
`public.ecr.aws/whitecircle/halo:hopper-1.3.0`. Hugging Face private dataset
storage holds staged source and artifacts. GitHub holds the private competition
copy; Codex with GPT-6 assists implementation. Halo supplies training, and
mini-swe-agent and Harbor supply the agent and evaluation frameworks. No
partner best-use track is selected.

The shared authorization is USD 75 total, with USD 70 for compute and USD 5
reserved. The frozen training job reserves at most USD 19.999920 and the paired
evaluation at most USD 24.999900 at the recorded rate. These are reservation
limits, not bills. Completed GPU hours, diagnostic costs, storage costs and
final billed spend remain pending reconciliation.

## Reproduction and third-party materials

Private execution uses the [training](../TRAINING_PLAN.md) and
[evaluation](../EVAL_PLAN.md) commands. The
[standalone scoring entry point](../SCORING_REPRODUCTION.md) installs nothing
but requires existing dependency targets and an offline model cache. Fresh-image
provisioning, final manifest commands and eligibility remain unresolved; the
rules do not expressly forbid dependency bundling, and prior provisioning is
not claimed to satisfy them.

The [provenance inventory](../provenance.json) credits Halo, Qwen,
mini-swe-agent, Harbor, FlashInfer, OpenCV and the pinned T4 verifier/task source.
The T4 checkout has no repository licence at the reused revision. Final
attribution and licences require participant confirmation before release.

Adapter and corpus repository IDs, immutable revisions, final file hashes,
resolved recipe, public source branch and writeup URL are pending verified
artifacts and publication authorization. Full data, including failures, and
every planned paired result must remain available. The study and final
submission are incomplete.
