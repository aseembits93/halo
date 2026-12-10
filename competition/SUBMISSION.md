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

[Stock reproduction](rlvr/STOCK_REPRODUCTION.md) runs the same literal command
on clean base and submission checkouts, using verified external scratch.
It downloads pinned public inputs, installs nothing and disables service logging.
The running validation has not yet established successful reproduction or duration.
The first attempt failed at Unix-socket temporary-path creation before updates.
[Public scoring](rlvr/PUBLIC_SCORING.md) documents the separate runtime patch and
one model-scoring command for the frozen seeds. The completed
[public scoring check](rlvr/artifacts/public-scoring-validation/source.json)
scored six trials per model at 0.0. Its separate single-model arms do not replace
or add samples to the paired result; candidate correctness remained unassessed.

Hugging Face Jobs under `codecodes123` supplied one H200 at a time. The authorized
budget is USD 75, including a USD 70 compute cap and USD 5 reserve; final cost is
pending. The public model and full training dataset are linked in the manifest.
Final evidence publication, the public writeup and the participant's X post are
pending. Failed and stopped runs remain separate evidence, with no replacement
training episodes or evaluation trials.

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
