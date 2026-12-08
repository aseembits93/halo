# Submission

## Track

- Track: `ft-hf`.
- Target model: `Qwen/Qwen2.5-Coder-7B-Instruct`.
- Team lead: @aseembits93.
- Best-use tracks: none selected.
- Planned public submission branch: `work`; competition changes are not yet published there.

## What changed and why

The proposed experiment trains a CUDA coding agent with Halo and graded verifier
rewards. Mini-swe-agent provides the coding harness, and Harbor evaluates the base
and trained models with equal budgets. The integration must preserve assistant
action tokens and their contexts while excluding tool observations from the loss.
This commit records the track and acknowledgment; implementation is pending.

## Result

No Halo training or evaluation result has been measured. The manifest's result
fields remain empty.

## How to reproduce

Training and evaluation commands are pending implementation. The target is one
H200 on Hugging Face Jobs under `codecodes123`, with a total budget of USD 75.
The current listing quotes USD 5/hour. The plan caps cumulative compute charges
at USD 70 and reserves USD 5 for other costs. Authentication, Jobs-write and
repository-write permissions, and prepaid billing are verified. Recheck pricing
before launch. No paid job has been launched for this submission.

## What it builds on

The attribution list is pending the participant's confirmation.

## Limits

The existing T4 experiment uses a custom trainer and is not a Halo result. The
Qwen2.5-Coder recipe has not been validated in Halo. Training and evaluation need
separate task instances; changing input seeds on the same task prompts is
insufficient to establish that separation. One GPU requires serial rollout
collection and training; the proposed Halo offline-GRPO integration is pending.

## Acknowledgment

Rules read and accepted by @aseembits93, 2026-12-07. The participant confirmed
acceptance into the competition and reading the Terms and competition README;
the Dec 13, 11:59 PM PT cutoff; installation of the halo-competition App on the
private copy under Only select repositories and its periodic recording of pushed
branches without receipts; the public code and writeup requirements; and the
four-person limit, including all committers, if working as a team.
