# Stock training reproduction

The reproduction command trains the complete corrected corpus through unchanged
Halo on both the competition base and the submission commit. It uses the same
literal Python body on each checkout, with all outputs outside the repository.
The command pins public dataset revision
`24cb5d55bf413e1109a68b35b1a8cfdca7c78559` and its measured input hashes.
The [publication record](artifacts/public-training-release/anonymous-verification.json)
confirms anonymous downloads of all five reproduction files and both adapter
files, plus every uploaded payload's remote hash.

[`stock_reproduce.py`](stock_reproduce.py) downloads the pinned public base model
and five corpus files anonymously. It checks all sixteen first-action token
arrays before stock preprocessing drops tied groups. Only dataset, template and
output paths change in the measured recipe. Three full-corpus updates must
produce finite gradients, changed adapter tensors and a reloadable checkpoint 3.
It installs nothing, uses no token and uploads nothing.

The [manifest](../submission.yaml) inlines that exact body so it also runs from the
unmodified base, which has no `competition.rlvr` package. `RLVR_REPRO_SCRATCH` selects an
existing external scratch directory. Both cold and warm invocations record their
cache state and download time. Each invocation has a 45-minute limit, including
one minute reserved for cleanup and evidence.

The literal command and its validation driver allocate separate private short
directories under `/tmp` for Unix-socket temporary paths. Each allocation checks
the actual filesystem has at least 1 GiB free, limits the encoded path to 32 bytes,
and records its owner, mode, device and inode. Model and dataset caches, logs and
checkpoints stay on the verified external scratch. Failed runs retain the private
temporary directory. After verified child cleanup, only an unchanged empty
directory can be removed; nonempty directories are retained without recursive
deletion. The literal and driver share a descendant check that also catches
workers in separate process groups. Allocation and final disposition receipts
are part of the evidence.

## Clean-checkout validation

[`stock_reproduction.py`](stock_reproduction.py) validates the identical command
on fresh public base and head checkouts inside the pinned Halo 1.3.0 image. Its
data-only job configuration binds the actual commits, corpus hashes and authored
source files. The existing private HF bootstrap supplies this configuration;
the driver downloads source through anonymous public Git.

One 120-minute reservation covers preparation, base, head and finalization, with
20/45/45/10-minute allocations. Preparation runs full Ruff and conventions, the
explicitly selected competition CPU tests and all four
[`stock_reproduction_cleanup_probes.py`](stock_reproduction_cleanup_probes.py)
cases. It cannot prefetch model or corpus data. The base must start cold, and head
uses its public cache. A failed phase, forced kill or surviving descendant aborts
the pair without a retry.

Successful evidence retains commands, source and input hashes, exact token
audits, gradients, all three safe adapter checkpoints and reload reports.
Optimizer and RNG pickle files remain outside the retained release evidence.
This check validates training reproduction; the
[paired Harbor evaluation](EVAL_PLAN.md) measures model quality.

## Completed clean-checkout validation

HF job `6b1a07d727757469b97126c0` completed on one H200 in
`public.ecr.aws/whitecircle/halo:hopper-1.3.0`. It fetched clean public checkouts
of base `d18283633f241412d888c2d9a3c3858698be38bd` and head
`25c9e3743da05049916171d3324210b84f3658dc`. The
[archive](artifacts/stock-reproduction-completed/source.json) binds all 222
uploaded files to immutable artifact revision
`7b3ace959274f37c2b88a97743220a827717b616`. Provider status was `COMPLETED`;
the driver and bootstrap exited zero without upload errors.

Preparation passed full Ruff, 768 conventions tests and 4,238 subtests, with
four tokenizer-cache skips. The selected competition CPU suite passed 828 tests
and 44 subtests, with 24 explicit integration skips. This includes the real
long-`TMPDIR` regression: its control reproduces the Unix-socket path error,
while private short directories support multiprocess Manager creation and
`datasets.map`. All four Linux lifecycle probes passed, including SIGALRM and
SIGTERM during startup. Their intentional forced-kill fixtures are distinct
from production cleanup, which used no forced kills.

Both invocations checked all sixteen first-action token arrays with zero
mismatches, retained twelve rows, completed three updates and reloaded
checkpoint 3 with finite logits. Each had three positive finite gradient norms
and 112 adapter tensors changed between checkpoints 1 and 3. The
[validation record](artifacts/stock-reproduction-completed/validation.json)
preserves the exact gradients, checkpoint inventories and reload results.
Retained adapter bytes were independently rehashed and checked for finite values
on the host; live GPU and process checks remain the source-bound job receipts.

| Checkout and initial public cache | Outer command wall seconds | Literal self-reported seconds |
| --- | ---: | ---: |
| Base, cold | 107.65312951098895 | 107.5652940350119 |
| Head, warm | 84.526513927005 | 84.41565350300516 |

The manifest's `run.minutes: 2` rounds the slower outer wall time upward to
whole minutes. Each timing includes anonymous downloads, exact-token auditing,
training, checkpoint verification and reload. Source preparation and validation
suites are separate. This is one invocation per checkout with different cache
states; it is not a speedup measurement or a claim of bitwise determinism.
The reproduced adapters do not replace the released checkpoint or add model
quality trials.

All three private temporary-directory allocations passed their owner, mode,
identity and capacity checks. After descendant cleanup, their nonempty contents
were retained without recursive deletion. The
[first failed attempt](artifacts/stock-reproduction-attempt-1/source.json)
remains separate evidence; the successful run changes no corpus, recipe or
Halo trainer behavior.

[`validate_public_scoring.sh`](validate_public_scoring.sh) separately completed
the [public scoring procedure](PUBLIC_SCORING.md) for all six base trials and
six trials of the pinned public adapter, including full reference preflight
for each arm. The [scoring archive](artifacts/public-scoring-validation/source.json)
records both scores as 0.0. Those single-model runs remain separate from the
primary paired comparison.
