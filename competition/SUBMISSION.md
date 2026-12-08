# Submission

## Track

- Track: `ft-hf`.
- Target model: `Qwen/Qwen2.5-Coder-7B-Instruct`.
- Team lead: @aseembits93.
- Best-use tracks: none selected.
- Planned public submission branch: `work`; competition changes are not yet published there.

## What changed and why

The experiment will train a CUDA coding agent with Halo and graded verifier
rewards. Private source staging, a shared compute-budget ledger, real mini-swe-agent
action recording and paired evaluation accounting are implemented. The revised
[first-action method](rlvr/FIRST_ACTION_DESIGN.md) uses stock Halo offline GRPO:
each full episode's graded reward trains its initial action. Later actions affect
the reward but receive no direct gradient. Halo's trainer code is unchanged.
The [training pilot](rlvr/TRAINING_PLAN.md) and
[paired Harbor evaluation](rlvr/EVAL_PLAN.md) are frozen before task outcomes.

## Result

Synthetic Halo training, exact checkpoint resume and adapter reload passed on
the target model. The participant stopped the task pilot after eight of sixteen
episodes completed, all with zero reward. Its corpus is incomplete; no task
training updates or model evaluation ran. The manifest's result fields are
empty. Private [model, dataset and writeup drafts](rlvr/drafts/WRITEUP.md) record
the method and pending release fields.

## How to reproduce

Private job commands are `bash competition/rlvr/run_training.sh` and
`bash competition/rlvr/run_eval.sh`. The target is one H200 on Hugging Face Jobs
under `codecodes123`, with USD 75 total, a USD 70 compute cap and USD 5 reserve.
All jobs are recorded in [the budget ledger](rlvr/budget.json).
The [validation record](rlvr/VALIDATION.md) covers confined CUDA execution,
privacy and cleanup, real mini/Harbor integration, complete training-grader
fixtures and reference smoke checks. HF marked the stack validation job as timed
out while the uploaded script record reports exit zero; both are preserved.
The [standalone scorer](rlvr/SCORING_REPRODUCTION.md) requires provisioned
dependencies. Final token-free, fresh-image reproduce commands remain pending.

## What it builds on

The [provenance inventory](rlvr/provenance.json) records Halo, Qwen, mini-swe-agent,
Harbor and the verifier references. The original complete verifier and task
sources are privately ported; attribution confirmation remains pending.

## Limits

The T4 custom trainer is not a Halo result. The fixed-corpus protocol uses Halo's
offline GRPO objective without T4's PPO importance ratios. Original tasks remain
separate from the new [training contracts](rlvr/TRAINING_CONTRACTS.md).
Evaluation requires both complete original reference decks to pass first.
No task improvement is claimed; publication remains unauthorized.

## Acknowledgment

Rules read and accepted by @aseembits93, 2026-12-07. The participant confirmed
acceptance into the competition and reading the Terms and competition README;
the Dec 13, 11:59 PM PT cutoff; installation of the halo-competition App on the
private copy under Only select repositories and its periodic recording of pushed
branches without receipts; the public code and writeup requirements; and the
four-person limit, including all committers, if working as a team.
