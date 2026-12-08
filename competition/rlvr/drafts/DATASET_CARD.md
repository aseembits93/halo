# Halo first-action CUDA corpus

Private dataset-card draft for the White Circle Halo Competition, track
`ft-hf`. Team lead: @aseembits93. The corpus plans 16 episodes; its completion,
release identifiers and licence remain pending.

## Scope and generation

The [training plan](../training_plan.json) fixes four groups of four complete
episodes, with two groups per training task. Generation uses
`Qwen/Qwen2.5-Coder-7B-Instruct` at revision
`c03e6d358207e414f1eca0bb1891e29f1db0e242`, without an adapter, through real
mini-swe-agent 2.4.6. The plan fixes generation seeds, hidden-input seeds and
budgets before task outcomes. The model runs locally on one H200 through
Hugging Face Jobs account `codecodes123`.

| Split | Contracts | Planned use |
| --- | --- | --- |
| Training | CUDA int32 row sums with exact int64 output; uint8 orthogonal cross-dilation | All 16 episodes; four stock offline-GRPO groups |
| Evaluation | FP32 TopK selection; exact OpenCV external contours, ordering, offsets and hierarchy | Separate original decks; no evaluation examples in training rows |

Each training contract has 24 cases and two seeded checks per case. Its reward
is `0.8 * C_family`, the equally weighted mean of three correctness-family
rates scaled by 0.8. Full correctness earns 0.8; training has no speed bonus.
Eligibility and mutation checks remain active. The
[training contracts](../training_tasks.py) differ in required functions and
outputs from the original evaluation tasks. Morphology and contours still
share an image-processing domain, so this is a test of transfer between related
CUDA skills.

## Contents and inclusion

The planned release includes every collected training episode, its initial
messages, recorded action tokens and text, subsequent observations, final
artifact status, protected grade and hash-linked provenance. Exact file
inventories will come from the collection's completion and evidence records.
The converted training JSONL has `prompt`, `completions` and `rewards` fields;
each completion is the episode's first sampled assistant action, labelled with
its final episode reward. Later actions remain audit data. The
[converter](../first_action.py) requires exact agreement with stock Halo's
prompt and completion token arrays.

Unsuccessful episodes, policy failures and tied groups remain in the full raw
dataset. Halo's configured tied-group removal affects optimization only.
Missing first actions, token mismatches, incomplete groups or infrastructure
failures prevent export; there is no selective replacement or resampling. An
all-tied corpus cannot support the planned three updates. Actual episode,
action-token and retained-group counts remain pending completion evidence.

## Provenance and release fields

| Field | Value |
| --- | --- |
| Dataset repository and immutable revision | Pending complete corpus and publication authorization |
| Raw manifest, plan and evidence SHA-256 | Pending verified collection completion |
| Converted JSONL and token-audit SHA-256 | Pending full-corpus conversion |
| Completed episode and retained-group counts | Pending; planned 16 episodes in four groups |
| Linked adapter repository and revision | Pending three-update completion and final `checkpoint-3` |
| Dataset licence, attribution and redaction review | Pending participant confirmation and source-rights review |

[Source provenance](../provenance.json) and the
[verifier source inventory](../grader_sources.json) identify reused materials.
The pinned T4 source has no repository licence; this card does not assign one.
Inspect the complete release for credentials and sensitive paths before public
distribution, and preserve outcome coverage when recording any redactions.

The shared project limit is USD 75 total, including a USD 70 compute ceiling
and USD 5 reserve. Actual billed spend remains pending. Native Harbor evaluates
the resulting models under the separate [paired plan](../EVAL_PLAN.md).
[Validation](../VALIDATION.md) is infrastructure evidence; corpus completion
and model-quality improvement are not established by this draft. Public
publication and final reproduction eligibility remain pending.
