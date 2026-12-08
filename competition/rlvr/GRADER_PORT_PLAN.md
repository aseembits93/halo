# Private full-deck grader port

The source is `aseembits93/final-diffuselabs` at
`d10fbfc1f0aa69b39f095973ac82700f1852cf74`. The original worktree remains untouched.
[grader_sources.json](grader_sources.json) records every original SHA256 and its
destination. Private reuse is authorized; source attribution and the absence of
a repository license still need resolution before any public release.

The copied closure consists of the original complete-deck supervisor, graded
reward arithmetic and family catalog; seven shared transport/policy modules;
ten TopK modules; and nine contour modules. Unused benchmark CLIs, profiling
tools, Jetson host-mapped transport and supplied solution files are excluded.
The source task instructions, starter files and task metadata are archived
separately under [task_sources](task_sources).

## Preserved contract

TopK uses 98 cases with two fresh inputs each: 64 contract/edge checks, 12 normal
production-shape checks and 120 varied-distribution checks. Contours uses 578
cases with two checks each: 1,024 exhaustive topology checks, 96 structural/edge
checks and 36 production-shape/density checks. The per-case input seeds remain
`seed + index` and `seed + 104729 + index`; the exposed buffers are overwritten
between those calls.

The TopK exact membership predicate accepts valid tie choices. Contours matches
OpenCV `RETR_EXTERNAL` and `CHAIN_APPROX_NONE` exactly, including order, offsets
and hierarchy. Original source/runtime policy guards and mutation checks remain
active. The original `graded_transport.py` changes are applied to the port:
framed per-call errors allow remaining cases to run, late policy violations stay
sticky, and mutation checks still run after candidate exceptions.

Timing keeps ten warmups and thirty measured samples. TopK times private GPU
staging delivery, CUDA IPC, candidate execution and returned bytes; six cases
are timed and five dense cases scored. Its floors remain geometric mean 1.10,
sampler-family mean 1.0 and every scored case 0.50. Contours keeps the original
CPU-to-CPU request timing, six scored cases and four diagnostics, with mean 1.20
and every scored case 0.50. Timing is attempted only after full eligible
correctness; the candidate endpoint is killed before its trusted reference runs.

Raw reward remains `graded-v1`: `0.8*C` for partial correctness and
`0.8 + 0.15*S + 0.05*B` for full correctness. Policy failures receive zero.
The Harbor scalar is the original `family-balanced-v1` score, replacing partial
`C` with the equal mean of the three family rates. Infrastructure failures and
incomplete eligible evidence raise, without manufacturing a zero reward.

## Process boundary and current blocker

The grader, case generators, references, rewards and output reports are trusted
and hidden from candidate execution. Only an endpoint bundle containing the
task executor, policy wrapper, tensor/wire helpers and contour output unpacker
may enter the candidate runtime. Each endpoint starts with fresh `exec`, so no
trusted supervisor memory or imported hidden modules are inherited. It receives
one connected Unix socket, never a reward path, oracle tensor or hidden seed.
Its responses are bounded JSON plus raw tensor bytes; no pickle, candidate
verdict or candidate timing is accepted.

The persistent endpoint must use the new UID/Landlock/seccomp sandbox. CUDA IPC
requires access to PyTorch's input lifetime counter files in `/dev/shm`; access
must be limited to the exported files, with producer allocations kept alive
until endpoint shutdown. A directory-wide grant is not part of this design.
The exact endpoint API is owned by the sandbox implementation and requires
review. Until it is integrated, `bench_common.isolation.ENDPOINT_READY` is false
and every endpoint launch refuses execution. No unconfined fallback is allowed.

## Integration and staging

[staging.py](staging.py) preserves the pinned prompt as `original_instruction.md`
and emits a derived `instruction.md` that replaces only obsolete binary-reward
descriptions with the actual `family-balanced-v1` formula. Correctness rules,
performance rules and thresholds are preserved. Exact, unique text replacements
are versioned as `family-balanced-reward-v1` and refuse changed source wording.
Both prompt hashes are recorded in `rlvr.json` and the package manifest. Base
and trained arms receive the identical derived prompt; the source archives
remain byte-identical to the pinned original commit.

Staging also emits the unchanged starter, original metadata, a derived Harbor
task config and the schema-1 `rlvr.json`.
The derived config declares one GPU and no networking. It selects the native
shared Harbor environment; protected grading still runs separately. The
archived `original_task.toml` records the original Docker-based task metadata.
The generated verifier shell entry point refuses direct execution without the native bridge.
The episode worker alone maps the task's `/app` workspace path.

The grading adapter accepts the bridge's schema-1 grade request, rechecks the
trusted `captured.json` and `submission.py`, and creates a private `grading/`
directory. It returns the family score in `rewards.reward` and preserves the
complete original report in `graded_result`. A changed capture/hash or a failed
grader is an infrastructure failure, not a model failure.

## Dependencies and validation

Keep the Halo image's Torch, Transformers, PEFT and CUDA libraries unchanged.
The original grader used Torch 2.10/CUDA 12.8; Halo currently has Torch 2.11/CUDA
13.0 and an H200. This is a new runtime measurement under the preserved protocol,
not a reproduction of T4 latency values.

The reference dependencies are `flashinfer-python==0.7.6`,
`opencv-python-headless==4.12.0.88` and `numpy==2.2.6`. OpenCV's pinned wheel
requires NumPy >=2,<2.3 on Python 3.12. FlashInfer also requires its published
Python/native dependencies; inspect the image inventory, install only missing
compatible dependencies into a separate target, then install reference wheels
with `--no-deps`. Do not let resolution upgrade Halo's stack. FlashInfer's
optional architecture extras are unnecessary for H200 SM90. Native JIT caches
belong in private scratch storage and are warmed before timed samples.

The FlashInfer wheel SHA256 is
`09384212478e110c8fa8c3bdf858d964f6182b7ea5d5ad5cd5f93dfba5e2dd6c`;
the Linux x86-64 OpenCV headless wheel SHA256 is
`236c8df54a90f4d02076e6f9c1cc763d794542e886c576a6fee46ec8ff75a7a9`.

In-image CPU checks must verify exact case catalogs/order/counts, seed ledgers,
original reward vectors/thresholds, staged task hashes, invalid-artifact handling
and infrastructure refusals. GPU validation must first prove confined CUDA and
IPC, private-file denial, bounded malformed frames, mutation/policy controls,
timeout and descendant cleanup. Then run the trusted references over both full
correctness decks and original timing cases before grading any model artifact.
