---
license: apache-2.0
language:
  - en
tags:
  - halo
  - offline-grpo
  - cuda
  - synthetic
  - white-circle-halo-competition
---

# Halo first-action CUDA corpus

Private release draft for the White Circle Halo Competition, track `ft-hf`.
Team lead: @aseembits93. The corrected `scaffolded-v2` study plans 16 episodes;
verified completion, training statistics and public artifact revisions remain
pending.
The proposed dataset ID is `codecodes123/halo-cuda-first-action-rlvr`; no public
release is established by this draft.

## Scope and generation

The [corrected training plan](../training_plan_corrected.json) fixes four
groups of four episodes, alternating two groups per task. The unadapted
`Qwen/Qwen2.5-Coder-7B-Instruct` at revision
`c03e6d358207e414f1eca0bb1891e29f1db0e242` generates them through real
mini-swe-agent 2.4.6 on one H200. Generation seeds and hidden-input seeds are
fixed before sampling and disjoint from both predecessor studies.

| Split | Contracts | Planned use |
| --- | --- | --- |
| `train`, scaffolded-v2 | Exact int64 affine transform `3 * x - 7` and row totals from contiguous, nonempty int32 CUDA matrices | All 16 episodes in four stock offline-GRPO groups |
| Evaluation evidence only | Original FP32 TopK and exact OpenCV contours, including ordering, offsets and hierarchy | Unchanged original decks; no evaluation rows in training |
| Original user-stopped predecessor | Earlier integer row sums and binary cross-dilation | Historical record, excluded from the new training split |
| Canceled scaffolded-v1 predecessor | Affine transform and row totals under the defective file instruction | Separate setup-defect record, excluded from the new training split |

Both training contracts accept 1–128 rows and 1–512 columns. Their starters
supply extension building, bindings, allocation and current-stream launches,
with unfinished kernels that write incorrect sentinels. The v2 prompt names
the prefilled `submission.py` file and mechanically embeds the same unchanged
starter bytes. Contracts, hidden cases, references and rewards remain unchanged
from v1. Each episode has six actions, an 8,192-token prompt cap, a 4,096-token
action cap and a 600-second wall budget. Sampling uses temperature 0.8, top-p 1
and top-k 0.

Each contract declares three equally weighted families of eight cases, each
checked with two input seeds. The protected reward is `0.8 * C_family`; full
correctness earns 0.8, with no speed bonus. Independent CPU integer references
check exact outputs. Policy eligibility and input-mutation checks remain
active. The [task sources](../training_tasks.py) and staged manifest bind these
contracts and all 48 declared checks. These are protocol counts, not observed
pass counts.

## Contents and inclusion

The planned release preserves all collected episodes, initial messages,
sampled action tokens and text, later actions and observations, captures,
protected grades and hash-linked provenance. Failed episodes, policy failures
and tied groups remain included. The collection's actual completion and
evidence records will determine the released inventory.

The planned converted JSONL has four complete rows with `prompt`, `completions`
and `rewards`: four first-action completions per group, each labelled with its
final episode reward. Stock Halo offline GRPO directly trains these first
actions only. The [converter](../first_action.py) audits exact agreement with
Halo's token arrays before stock preprocessing removes tied groups. Later
actions remain raw audit data. Missing first actions, token mismatches,
incomplete groups or infrastructure failures stop export; an entirely tied
corpus stops training. There is no replacement sampling.

The proposed train split selects only
`training/scaffolded-v2/training/prepared/groups.jsonl`. Raw trajectories,
protected reward evidence and evaluation records are separate audit assets.
The planned linked adapter is
`codecodes123/halo-cuda-first-action-qwen2.5-coder-7b`, selected at the
predeclared final `checkpoint-3` if all three training updates complete.

The original predecessor belongs under `predecessor/original-v1-stopped/`,
outside the new train split. Its status is `incomplete_stopped_by_user`: eight completed
episodes with zero reward, a partial ninth, no complete 16-episode corpus,
no corpus-training updates and no paired result. Its
[immutable source inventory](../artifacts/training-pilot-1/source.json) is
preserved. Missing episodes are not fabricated, and predecessor rows are never
merged into this corrected corpus.

The first scaffolded attempt belongs under
`predecessor/scaffolded-v1-setup-defect/`, also outside the train split. Its
[archive](../artifacts/scaffolded-attempt-1/source.json) records
`stopped_by_agent_for_setup_defect` and provider status `CANCELED`. The prompt
promised `starter.py`, but the workspace contained the source only as
`submission.py`; raw observations preserve two failed copy attempts. Five
uploaded bound episodes have zero recorded reward, and a sixth has only a
partial identity request. There is no complete corpus, training update or
adapter from that attempt. The ten remaining episode outcomes are unmeasured;
this is not a complete all-tie dataset.

## Provenance and release fields

| Field | Value |
| --- | --- |
| Corrected generation source | Pending final `scaffolded-v2` source revision |
| Corrected training job / reservation | Pending launch and verified completion |
| Training release prefix | `training/scaffolded-v2/` |
| Public dataset commit and release inventory SHA-256 | Pending complete, reviewed release |
| Raw manifest, plan and evidence SHA-256 | Pending verified collection completion |
| Completed episodes, reward distribution and action-token counts | Pending; planned 16 episodes in four groups |
| Converted JSONL, token-audit hashes and retained rows/groups | Pending full-corpus conversion |
| Selected adapter hashes and public model commit | Pending task-training completion and publication |
| Complete paired evaluation evidence | Pending original-task evaluation |
| Public code commit and writeup URL | Pending final release; proposed Space `codecodes123/halo-cuda-rlvr` |

## Licence, attribution and limits

The separate dataset and trajectory assets are intended for Apache-2.0 release
under section 6.2(b) of the accepted competition terms. See [LICENSE](../LICENSE),
[NOTICE](../NOTICE), [source provenance](../provenance.json) and the
[verifier inventory](../grader_sources.json). Halo retains its root licence,
and existing third-party notices remain applicable.

The participant confirmed publication rights and the attribution list on
December 9, 2026, including the adapted prior T4 materials. The pinned
historical source had no repository licence; the current release grant does
not imply that it already carried Apache-2.0. Scanning and redaction review of
the assembled new release remain pending. Any redaction must be recorded while
preserving episode coverage and measured outcomes.

Hugging Face Jobs account `codecodes123` supplies one H200 at a time. The shared
USD 75 authorization is a budget, not measured spend; actual cumulative billed
cost remains pending. This small, scaffolded corpus does not establish general
coding ability or improvement on the held-out tasks. Completed training,
model-quality results and anonymous fresh-image reproduction remain unverified
in this draft.
