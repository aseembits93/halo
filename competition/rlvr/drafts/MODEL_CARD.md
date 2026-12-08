# Halo CUDA coding adapter

Private model-card draft for the White Circle Halo Competition, track `ft-hf`.
Team lead: @aseembits93. Training completion, model-quality results and public
release remain pending.

## Model and intended use

The planned artifact is a BF16 LoRA adapter for
`Qwen/Qwen2.5-Coder-7B-Instruct`, pinned to revision
`c03e6d358207e414f1eca0bb1891e29f1db0e242`. Its intended use is bounded CUDA
coding research with executable correctness checks. The adapter targets
`q_proj` and `v_proj` at rank 8. The
[recipe](../../../examples/grpo/offline/qwen2/offline-grpo-qwen2.5-coder-cuda.yaml)
fixes the remaining training settings.

## Training method

The [frozen pilot](../TRAINING_PLAN.md) plans all 16 episodes in four groups,
using the unadapted base model and real mini-swe-agent 2.4.6. Each complete
episode receives a protected final-artifact reward. Stock Halo offline GRPO
trains only its first sampled assistant action; later actions remain in the
trajectory and affect the reward without receiving direct training loss.
Halo's trainer code is unchanged. The
[method](../FIRST_ACTION_DESIGN.md) audits sampled token arrays against Halo's
rendering and tokenization before training.

The schedule predeclares three optimizer updates and selects the last
`checkpoint-3`, without checkpoint selection from evaluation results. These are
planned counts, not a claim of completion. Every planned episode belongs in the
raw corpus, including unsuccessful episodes and tied groups. Stock Halo drops
exactly tied groups during optimization after their token audit. Missing
evidence or a corpus with no reward variance stops training; no replacement
episodes are collected.

Training contracts are integer row sums and binary cross-dilation. Original
FP32 TopK selection and exact OpenCV contours remain evaluation-only. The
[dataset card](DATASET_CARD.md) describes this separation and full inclusion.

## Evaluation and limits

The [paired evaluation](../EVAL_PLAN.md) predeclares native Harbor 0.27.0 trials
for base and trained models on both original tasks, with three seeds per task
and identical budgets. Its protected verifier preserves the original complete
decks and timing checks. Infrastructure failures prevent an aggregate score.

Base score: pending. Trained score: pending. Paired differences and uncertainty:
pending. [Runtime validation](../VALIDATION.md) supports the process boundary,
grader fixtures and stock training machinery; it does not establish model
improvement. The pilot is small, later actions add reward noise, and related
CUDA tasks do not establish general coding ability. The T4 custom trainer's
results are not Halo results.

## Artifact and release fields

| Field | Value |
| --- | --- |
| Adapter repository and immutable revision | Pending completed artifact and publication authorization |
| SHA-256 of both PEFT adapter files | Pending verified final `checkpoint-3` |
| Corpus repository, revision and manifest SHA-256 | Pending complete corpus; see dataset card |
| Resolved recipe and completion-evidence hashes | Pending completed three-update run and reload checks |
| Model-quality report and source revision | Pending complete paired evaluation |
| Adapter licence and required attribution | Pending participant confirmation and source-rights review |

The [provenance inventory](../provenance.json) records the base model, Halo,
mini-swe-agent, Harbor and verifier sources. The reused T4 source checkout has
no repository licence at its pinned revision; public reuse needs resolution.

Hugging Face Jobs account `codecodes123` supplies one H200 at a time. The shared
authorization is USD 75 total, with a USD 70 compute ceiling and USD 5 reserve;
actual cumulative billed cost remains pending. The
[writeup](WRITEUP.md#platforms-used) gives platform roles. Fresh-image
[scoring reproduction](../SCORING_REPRODUCTION.md) and final eligibility remain
unresolved. This draft grants no publication authorization.
