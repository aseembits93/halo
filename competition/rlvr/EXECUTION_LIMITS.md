# Candidate execution limits

The protected executor establishes a trusted CUDA runtime handshake before
importing submitted code. Readiness failures and all trusted-baseline failures
are infrastructure failures and abort the run.

Candidate import and each subsequent prepare/run request have a 120-second
limit. One absolute deadline covers the request, response header and all tensor
payload chunks. Executors synchronize CUDA before import/prepare readiness,
successful outputs and caught-error responses. Pending candidate CUDA work
therefore stays within the supervisor's deadline.

Only a deadline observed by the supervisor can create
`CandidateDeadlineExceeded`. Before it reaches the grader, the executor kills
and reaps the leased UID, restores grants while retaining exported input
storage, and runs a fixed trusted CUDA recovery sentinel in a fresh process
with a 45-second bound. Cleanup or recovery failure remains infrastructure;
the job stops without assigning a model reward.

A forcibly terminated consumer cannot decrement PyTorch's CUDA IPC reference
counter. PyTorch can warn about that counter and retain exported allocations
until the producer exits. Every artifact has a fresh grader process, and an
execution-limit failure ends that artifact's deck, so these allocations do not
accumulate in the collector. Cleanup and recovery evidence determine whether
execution can continue; the supervisor never adjusts IPC counters manually.

A verified candidate execution-limit failure makes that artifact operationally
ineligible, with zero reward under the existing eligibility rule. Its actual
case prefix and attempted count remain recorded. No missing cases are filled
in, and unassessed input mutation checks are `null`. The remaining case deck
for that artifact is not attempted. This rule was fixed before model outcomes
and applies identically in training and to both evaluation arms.

Ordinary candidate exceptions continue through the complete case ledger where
the protocol remains usable, retaining partial correctness credit. Protected
reports mark their origin as `candidate`; exception text supplied by candidate
code cannot declare an infrastructure failure. Trusted errors retain verifier
provenance and abort. Reward formulas, family weights, case decks, timing
workloads and thresholds are unchanged.

[deadline_probe.py](deadline_probe.py) validates the boundary using one
hash-pinned five-second sleep fixture, a real confined endpoint, CUDA IPC input
and a 0.5-second request deadline set after preparation. It requires successful
same-job confinement and IPC prerequisites. Its gate is process-local and
restricted to that fixture. This pre-enablement diagnostic runs from the pinned
[validation source revision](VALIDATION.md); it restores that revision's disabled
gate. It runs no model, collects no task episodes and launches no infinite CUDA
kernel.
