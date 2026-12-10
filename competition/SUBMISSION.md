# Submission

## Track

- Track: `ft-hf`.
- Target model: `Qwen/Qwen2.5-Coder-7B-Instruct`.
- Team lead: @aseembits93.
- Best-use tracks: none selected.
- Public fork: `aseembits93/halo`, branch `work`; release preparation is underway.

## What changed and why

The prototype connects a CUDA coding agent to Halo and graded verifier
rewards. Source staging, a shared compute-budget ledger, real mini-swe-agent
action recording and paired evaluation accounting are implemented. The revised
[first-action method](rlvr/FIRST_ACTION_DESIGN.md) uses stock Halo offline GRPO:
each full episode's graded reward trains its initial action. Later actions affect
the reward but receive no direct gradient. Halo's trainer code is unchanged.
The [corrected scaffolded study](rlvr/CORRECTED_STUDY.md) supplies CUDA build and
binding code for easier integer kernels in both the workspace and prompt. The
[paired Harbor evaluation](rlvr/EVAL_PLAN.md) retains its original tasks and budgets.

## Result

The [corrected study](rlvr/artifacts/corrected-training/source.json) completed all
sixteen episodes and exact-token validation. Stock Halo retained twelve rows
after tied-group removal and completed three full-corpus updates. The selected
checkpoint 3 passed production reload; 112 adapter tensors changed between
checkpoints 1 and 3. The first paired Harbor attempt was canceled for an
artifact-upload fault; it persisted no trial results. The completed replacement
[comparison](rlvr/RESULTS.md) contains all twelve fixed trials. Base and trained
scores are both 0.0: no improvement was measured. Every submission failed
CUDA-source eligibility before candidate correctness or timing checks.

Both stopped predecessors remain separate incomplete experiments: the
participant-stopped original pilot and the first scaffolded attempt with a
missing-starter instruction. Neither supplied corrected training rows.

## How to reproduce

Private job commands are `bash competition/rlvr/run_corrected_training.sh` and
`bash competition/rlvr/run_corrected_eval.sh`. The target is one H200 on Hugging Face Jobs
under `codecodes123`, with USD 75 total, a USD 70 compute cap and USD 5 reserve.
All jobs are recorded in [the budget ledger](rlvr/budget.json).
The [validation record](rlvr/VALIDATION.md) covers confined CUDA execution,
privacy and cleanup, real mini/Harbor integration, complete training-grader
fixtures and reference smoke checks. HF marked the stack validation job as timed
out while the uploaded script record reports exit zero; both are preserved.
The [public scoring front end](rlvr/PUBLIC_SCORING.md) separates runtime
provisioning from anonymous model downloads and scoring. Fresh-image provisioning
and the base-model handoff passed. Public scoring is running. The first clean
base/head reproduction stopped at a temporary-path limit before training
updates; its evidence is preserved and successful reproduction remains pending.
The actual executed training recipe and command are recorded in the manifest.

## What it builds on

The [provenance inventory](rlvr/provenance.json) records Halo, Qwen, mini-swe-agent,
Harbor, FlashInfer, OpenCV and the prior T4 verifier/task sources. The participant
confirmed publication rights for the reused sources and the complete attribution
list on December 9.

## Limits

The T4 custom trainer is not a Halo result. The fixed-corpus protocol uses Halo's
offline GRPO objective without T4's PPO importance ratios. Original tasks remain
separate from the new [training contracts](rlvr/TRAINING_CONTRACTS.md).
Evaluation requires both complete original reference decks to pass first.
No task improvement is claimed. Public release and resumed training/evaluation
were requested on December 9. The interim model and full dataset are public,
with anonymous downloads verified; the writeup remains pending. Image tests
passed for artifact transport, converter caching and Linux process cleanup.
Full public scoring and clean training reproduction remain pending.

## Acknowledgment

Rules read and accepted by @aseembits93, 2026-12-07. The participant confirmed
acceptance into the competition and reading the Terms and competition README;
the Dec 13, 11:59 PM PT cutoff; installation of the halo-competition App on the
private copy under Only select repositories and its periodic recording of pushed
branches without receipts; the public code and writeup requirements; and the
four-person limit, including all committers, if working as a team.
The participant confirmed on 2026-12-09 that the App also covers the public fork
`aseembits93/halo`.
