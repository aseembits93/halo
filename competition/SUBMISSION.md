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
the reward but receive no direct gradient. The participant declined trainer
changes; runtime integration remains in progress.

## Result

Synthetic Halo training, exact checkpoint resume and adapter reload passed on
the target model. Task fine-tuning and evaluation remain unmeasured; the
manifest's result fields are empty.

## How to reproduce

Training and evaluation commands await runtime validation. The target is one
H200 on Hugging Face Jobs under `codecodes123`, with a total budget of USD 75.
The current listing quotes USD 5/hour. The plan caps cumulative compute charges
at USD 70 and reserves USD 5 for other costs. Authentication, Jobs-write and
repository-write permissions, and prepaid billing are verified. Recheck pricing
before launch. All jobs are recorded in [the budget ledger](rlvr/budget.json).
Stock trainer validation and native Harbor lifecycle tests passed. Both sampled
actions in the token audit matched stock Halo exactly. CUDA IPC and per-UID ACL
restoration passed. The latest filesystem preflight refused host-specific
writable paths before candidate execution; validation of their restrictions is
pending. The protected training grader has not yet run its complete GPU probe.

## What it builds on

The [provenance inventory](rlvr/provenance.json) records Halo, Qwen, mini-swe-agent,
Harbor and the verifier references. The original complete verifier and task
sources are privately ported; attribution confirmation remains pending.

## Limits

The T4 custom trainer is not a Halo result. Candidate CUDA isolation remains
unresolved. The proposed protocol uses a fixed corpus
and Halo's offline GRPO objective, without T4's PPO importance ratios. Reserving
the original two tasks for evaluation keeps them separate from the new
[training contracts](rlvr/TRAINING_CONTRACTS.md). No task improvement is claimed.

## Acknowledgment

Rules read and accepted by @aseembits93, 2026-12-07. The participant confirmed
acceptance into the competition and reading the Terms and competition README;
the Dec 13, 11:59 PM PT cutoff; installation of the halo-competition App on the
private copy under Only select repositories and its periodic recording of pushed
branches without receipts; the public code and writeup requirements; and the
four-person limit, including all committers, if working as a team.
