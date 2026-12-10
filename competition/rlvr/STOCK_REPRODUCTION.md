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

The final manifest will inline that exact body so it also runs from the unmodified
base, which has no `competition.rlvr` package. `RLVR_REPRO_SCRATCH` selects an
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

## Validation status

Source `98776f3fb7a0890dbce91f2a77c0c814bbb5a6fe` passed Ruff, formatting,
768 conventions tests and 824 competition CPU tests in the pinned Halo image.
All four bounded subprocess lifecycle probes passed on Linux, including signals
during process startup and cleanup; the
[validation audit](artifacts/artifact-transport-validation/audit.json) binds the
exact command and probe bytes. Complete training on the fresh base and head
checkouts remains unmeasured. Both runs must pass before the manifest's
reproduce command is marked complete.

The short-directory change has static checks only until the next image validation.
Its regression uses a deliberately long caller `TMPDIR`, a real multiprocess
Manager and a two-process `datasets.map` operation. The control must reproduce the
Unix-socket path error; both fresh private allocations must complete the mapping
and verified process cleanup. The four existing lifecycle probes remain unchanged.

[`validate_public_scoring.sh`](validate_public_scoring.sh) separately exercises
the [public scoring procedure](PUBLIC_SCORING.md) for all six base trials and all
six trials of an actual immutable public adapter. It preserves runtime receipts
and both complete scores, and stops if the base run is incomplete. Its full
execution is also pending.
