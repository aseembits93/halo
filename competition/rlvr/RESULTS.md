# Completed paired evaluation

The trained model showed **no measured improvement** on either original task.
The [complete summary](artifacts/corrected-evaluation/eval-corrected/evaluation/summary.json)
contains all twelve predeclared trials: three paired seeds per task, with
alternating base/trained order and equal budgets.

| Task | Seed | Base score | Trained score |
| --- | ---: | ---: | ---: |
| TopK | 410001 | 0.0 | 0.0 |
| TopK | 420001 | 0.0 | 0.0 |
| TopK | 430001 | 0.0 | 0.0 |
| Contours | 410001 | 0.0 | 0.0 |
| Contours | 420001 | 0.0 | 0.0 |
| Contours | 430001 | 0.0 | 0.0 |

Both task means and the equally weighted overall means are 0.0. The paired
difference is 0.0. The fixed bootstrap used 10,000 resamples and seed 73021;
overall and per-task intervals are `null` because every resampled difference
was identical. This does not establish model equivalence.

Every submitted file failed the embedded CUDA-source requirement. Eleven
captures are unchanged starters. One base contours trial, seed 410001, wrote a
Python wrapper and a separate CUDA file. After correcting a compilation error,
it ran the module successfully but submitted only the wrapper. The task
explicitly required embedding the source in the collected `submission.py`.
The [failure audit](artifacts/corrected-evaluation/publication-review/failure-audit.json)
binds each diagnosis to raw actions, observations, captures and protected grades.

No candidate reached protected correctness or timing checks. Separately, the
trusted reference preflight passed all 196 TopK and 1,156 contour correctness
checks and the complete timing decks. The zero model scores are eligibility
failures; they are not measurements of candidate kernel correctness or speed.
No recorded workspace-path or permission defect explains these outcomes.

Both policies used the pinned Qwen2.5-Coder-7B-Instruct base, BF16, temperature
0.8, top-p 1.0, top-k 0, the same template, and one H200. Each mini-swe-agent
episode allowed six actions, 8,192 prompt tokens, 4,096 action tokens, 600
seconds and 4,000 observation characters. Native Harbor owned each trial.
The selected adapter remains the predeclared final checkpoint 3; no trial,
checkpoint or task was replaced after observing results.

The [source receipt](artifacts/corrected-evaluation/source.json) records job
`6b19de99521aa6716e054c3b`, source
`98776f3fb7a0890dbce91f2a77c0c814bbb5a6fe` and immutable private artifact
revision `90797262f6c950c95ecea84d5c907720ec913128`. The provider completed,
the bootstrap exited zero and no upload errors occurred. Local audits verified
the retained file hashes and recomputed every trial record and the summary.
Installed runtime files absent from the uploaded outputs remain represented by
their recorded hashes, not a new independent runtime audit.

The earlier [upload-failed attempt](artifacts/evaluation-attempt-1/source.json)
has no durable trial records and an unknown executed trial count. None of its
outcomes is inferred or included here. [Clean training reproduction](STOCK_REPRODUCTION.md)
and [public-adapter scoring](PUBLIC_SCORING.md#completed-validation) completed
as separate checks.
