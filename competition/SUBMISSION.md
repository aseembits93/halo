# Submission

Track: `ft-hf`. Model: `Qwen/Qwen2.5-Coder-7B-Instruct`.
Team lead: @aseembits93. Public fork: `aseembits93/halo`, branch `work`.
No best-use track is entered.

## Method and result

The [corrected study](rlvr/CORRECTED_STUDY.md) uses real mini-swe-agent
and protected verifier rewards. Stock Halo offline GRPO trains each episode's
first action with its final reward; later actions receive no direct gradient.
Halo's trainer is unchanged. All sixteen episodes remain in the raw corpus;
tied-group removal retained twelve training rows. Three full-corpus updates
produced the preselected checkpoint 3, which passed production reload.
The scaffolded integer training tasks are separate from the original evaluation.

The [primary Harbor comparison](rlvr/RESULTS.md) completed all twelve fixed
trials on one H200, with three seeds per original task and equal action, token
and time budgets. Base and trained scores were both 0.0 on
`family-balanced-v1`; the difference was 0.0. The bootstrap interval is null
because every draw was identical. Eleven submissions were unchanged starters;
one used a separate CUDA file. All failed the embedded-source eligibility
contract before candidate correctness or timing was assessed. The full reference
decks passed independently. No task improvement or general model equivalence
is claimed; general coding regressions remain unmeasured.

## Reproduction and release

The [manifest](submission.yaml) command requires external `RLVR_REPRO_SCRATCH`.
[Stock reproduction](rlvr/STOCK_REPRODUCTION.md)
passed on clean base and submission-source checkouts: each completed three
updates and finite reload. The slower cold command rounds upward to two minutes;
exact cold and warm timings are recorded separately. It installs nothing,
downloads pinned public inputs anonymously and disables service logging.
The first failed attempt remains preserved.

[Public scoring](rlvr/PUBLIC_SCORING.md) documents its runtime patch and scoring
command. Six trials per model scored 0.0, separately
from the primary paired comparison. Neither study assessed candidate correctness.

Hugging Face Jobs under `codecodes123` used one H200 (Hopper) at a time. Twenty-two
terminal jobs total 413 ceiling minutes and a USD 34.416529 compute upper
estimate, within the USD 75 authorization; this is not invoiced billing.
The [writeup](https://huggingface.co/spaces/codecodes123/halo-cuda-rlvr) links the public
model, dataset, evidence and training-harness trajectories. The participant's
[X post](https://x.com/aseembits93/status/2131474063914893330) links the writeup;
the manifest enables final review. Failed and stopped runs remain separate,
with no replacement samples.

The [provenance inventory](rlvr/provenance.json) credits Halo, Qwen, mini-swe-agent,
Harbor, FlashInfer, OpenCV and the prior T4 task/verifier sources. The participant
confirmed publication rights and the complete attribution list on December 9.

## Acknowledgment

Rules read and accepted by @aseembits93, 2026-12-07. The participant confirmed
acceptance into the competition and reading the Terms and competition README;
the Dec 13, 11:59 PM PT cutoff; installation of the halo-competition App on the
private copy under Only select repositories and its periodic recording of pushed
branches without receipts; the public code and writeup requirements; and the
four-person limit, including all committers, if working as a team.
The participant confirmed on 2026-12-09 that the App also covers the public fork
`aseembits93/halo`.
