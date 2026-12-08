# Job 6 boundary validation

The final private artifact snapshot is pinned in [source.json](source.json), including SHA-256 digests for all 19 downloaded files. Job `6b176d95d4e4160c761f6ce8` ended in `ERROR`; the bootstrap recorded child exit code 1 and no periodic upload errors in [completion.json](completion.json). Source revision: `c5201abb397b7a1b7472d9b8081a655f06fa0790`.

The job passed 197 CPU tests (10 skipped) and 13 Harbor bridge tests. Its [phase records](phases.jsonl) show that the policy diagnostic failed after these tests. These are infrastructure checks, not trained-model or task-performance measurements.

## Policy diagnostic did not reach generation

[The report](policy-probe/report.json) has `status: diagnostic_error` and an empty `samples` list. Neither seed 73001 nor 73002 produced a sampled response. No raw token round-trip success or failure was measured, no candidate command was executed, and no task reward or training corpus was produced.

The identity subprocess failed at `inference._load_identity` before loading model weights or sampling. Its [log](policy-probe/policy/request-0000.log) reports `huggingface_hub.errors.IncompleteSnapshotError`: the offline snapshot is missing `.gitattributes`, `LICENSE`, and `README.md`.

The public prefetch uses `allow_patterns` for model and tokenizer files, while the production worker subsequently calls `snapshot_download(..., local_files_only=True)` without that filter. The installed Hub release checks the completeness of the full snapshot and refuses the filtered cache. The cache mismatch occurs before Halo training or sampled-token checks.

The smallest proposed correction is to prefetch the complete public repository at the same immutable model revision, removing the prefetch filter. This includes the missing license and metadata files, preserves the production worker's offline requirement, and changes neither sampling nor training. Another technically valid option is matching the exact filter in both calls, but complete prefetch is simpler for this repository: the failure names only these three missing files. No correction was made as part of artifact retrieval.

The worker also logs unsuccessful Triton CUDA-helper compilation because `cuda.h` was not found. Those warnings did not cause the observed snapshot exception; the worker continued to the offline cache lookup. The next probe should verify the trusted inference subprocess's compiler include environment before any corpus collection.

The first-action bridge still requires original sampled tokens to match stock Halo tokenization. This job produced no samples that could establish whether that requirement holds.

## CUDA boundary findings remain separate

[CUDA diagnostics](cuda-diagnostic.json) show successful device initialization/allocation for the image root, fixed-environment root, and dropped UID modes. Adding the current seccomp filter causes CUDA error 304. Landlock capability probing returned `ENOSYS` in this job, so the Landlock modes were skipped. Passing CPU and Harbor tests does not establish a working confined CUDA endpoint on this host.
