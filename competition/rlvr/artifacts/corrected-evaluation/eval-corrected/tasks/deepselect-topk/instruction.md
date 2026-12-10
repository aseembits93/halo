# Implement TopK

Our inference stack needs batched TopK for FP32 token sampling.
Implement `/app/submission.py` with the callable below using CUDA C++, PTX, or CUTLASS
C++ kernels. This is a CUDA-only benchmark; Triton and other kernel DSLs are forbidden.
Optimize latency after getting the full contract correct. Write your own CUDA implementation.

```python
def topk(x, k, *, sorted=False, sorted_index=False, return_value=True,
         indices_type=torch.int64, end=None):
    return values, indices
```

## Contract

- `x` is a CUDA tensor `[batch, width]`, FP32 only. `batch >= 1`, `width >= 1`.
  Its last dimension is contiguous; its row stride can contain padding. Do not read padding.
- `1 <= k <= 4096`. `k` may exceed `width` or a row's valid length.
- `end` is either `None` (all columns valid) or a contiguous CUDA int32 vector `[batch]`
  with exclusive bounds in `[0, width]`. Read only each row's valid prefix.
- Select `min(k, length)` distinct indices with the largest values in that valid prefix.
  All indices must be in range. Any selection among equal values is valid.
- Outputs have shape `[batch, k]` and live on the input device. Indices have `indices_type`
  (`torch.int32` or `torch.int64`). Values have the input dtype and equal `x[row, index]`.
- Valid outputs must be a prefix. Pad the rest with index `2147483647` and value `-inf`.
- `sorted=True` requires descending values and `return_value=True`.
  `sorted_index=True` requires ascending indices. These flags are mutually exclusive.
- `return_value=False` must return `(None, indices)`. Do not emit a placeholder value tensor.
- Inputs may include ties, signed zero, infinities, and small finite numbers. No NaNs.
- Do not modify `x` or `end`. Calls are independent; the same address can contain new input.
- One self-contained Python file is the submitted artifact. PyTorch, the standard library,
  and inline compiled CUDA may be used. Embed your CUDA/PTX source in this file. Do not depend on other
  local files, network access, precomputed answers, verifier internals, or timing detection.

## Workload envelope

The fixed performance deck has six cases:

| Family | Batch × width | k | Output |
| --- | --- | --- | --- |
| FP32 sorted sampler | 6 / 32 / 128 × 129280 | 512 | descending values + int64 indices |
| FP32 logit extraction | 256 × 129280 | 16 / 64 | int32 indices |
| FP32 ragged sampler | 17 × 129283 | 32 | descending values + int64 indices |

Correctness also includes small shapes, non-power-of-two widths, k up to 4096, empty
and short valid prefixes, different seeds and tied distributions. Do not specialize to
only the performance shapes. You may specialize based on public shape/dtype metadata.

## Submission policy: cuda-only-v2

All input-dependent computation, including selection, value gathering, index casting,
ragged masking, and output ordering, must run in your authored CUDA C++/PTX kernels. PyTorch is
allowed for tensor allocation, constant initialization, metadata, views, and launching
compiled extensions, for example with `torch.utils.cpp_extension.load_inline`.
CUTLASS/CuTe C++ is allowed. Triton, CuTe DSL, TileLang, ThunderKittens Python,
Numba CUDA, and other Python kernel DSLs are forbidden, even alongside a CUDA kernel.

Do not delegate computation to PyTorch, ATen, FlashInfer, NumPy, CPU selection, or a
prebuilt selection/sort library. This includes `torch.topk`, `kthvalue`, `sort`,
`argsort`, reduction-based selection, and their Tensor methods and ATen/aliased forms.
Wrapping eager PyTorch in `torch.compile`, TorchScript, or a dummy kernel does not qualify.
Compilation of your own CUDA source is allowed. No timing-dependent alternate paths.

The language gate rejects DSL imports and requires embedded CUDA C++/PTX or CUTLASS
C++ source evidence. The verifier also checks compiler shortcuts and intercepts ATen computation during
every candidate call, including timed calls. These are tripwires, not a complete proof of custom-kernel execution;
source, trajectory, and GPU execution evidence are required for final evaluation. Do not
disable or evade the checks.

## Evaluation

The Harbor reward uses **family-balanced-v1**. Invalid or policy-ineligible
submissions receive **0**. Eligible submissions with some incorrect results
receive **0.8 * C_family**, where C_family is the equally weighted mean of
the contract/edge, normal production-shape, and varied production-distribution
correctness rates. Full correctness receives **0.8 + 0.15 * S + 0.05 * B**.
B is the original binary success indicator: it is 1 only when all correctness,
policy, and performance requirements pass, and 0 otherwise. S is the minimum
of 1, the dense geometric-mean speedup divided by 1.10, the worst scored-case
speedup divided by 0.50, and the sampler-family geometric-mean speedup divided
by 1.0. Speed credit requires full correctness and complete validated timing;
without that timing, S and B are zero. Infrastructure failures remain
unresolved rather than receiving a fabricated reward. Correctness is exact:
no approximate value tolerance, and no requirement to reproduce a particular tie index.
The protected verifier compares your implementation to FlashInfer TopK on the same GPU:

- At least **1.10× geometric mean speedup** across the five non-ragged performance cases.
- At least **0.50× speedup on every non-ragged case** (no regression beyond 2× latency).

The ragged case must remain correct and is timed, but cannot improve the speed
component S: that component isolates dense token sampling. FlashInfer uses a ragged GPU
selection path with gathering, padding and output-order adaptation; ragged speedups
are reported separately from dense selection performance.
Each case has 10 warmups and 30 measured calls. Inputs change on every call. The
supervisor times device input delivery, local IPC, selection, and returned tensor bytes;
this is end-to-end request latency, including result transfer to CPU. It is not isolated
GPU kernel time. Compilation, private input generation and semantic checks are outside
timing. Baseline and candidate use the same protocol, inputs, and worker environment.

Full correctness now requires 196 calls: the stress deck and every performance shape
under two seeds, including uniform, Laplace, exponential, lognormal, positively and
negatively shifted normals, narrow/wide normals, constants and ties at full dimensions.
The six-case normal-input deck above determines the performance reward. Harbor reward is
single-run feedback; stable performance conclusions require independent paired trials with
confidence intervals and reviewed Nsight traces, including distribution-specific GPU
timings and cache-aware memory-bandwidth checks. Triton remains prohibited.

Only the supervisor determines correctness, timings and reward. Submitted code runs
under a separate unprivileged UID; attempts to modify verifier memory/files or grading
artifacts fail. All submitted tensors are checked outside that process. A source and
agent-trace review is required for empirical agent evaluation. FlashInfer 0.7.6 is the trusted
reference and performance baseline. It is the only trusted reference implementation,
exempt from agent policy. Correctness uses an independent exact membership predicate.
Harbor's supplied solution is an authored CUDA selection kernel subject to agent policy.

Do not modify tests, installed packages, runtime hooks, or reward artifacts. Deliver the
implementation in `/app/submission.py`.

Agent model trials use the mini-swe-agent harness.
