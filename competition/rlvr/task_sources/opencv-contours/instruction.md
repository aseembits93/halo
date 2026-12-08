# Exact external contours on a GPU

Write `/app/submission.py` with `find_contours(mask)`. Implement the input-dependent
work in custom CUDA C++, PTX, or CUTLASS C++. Match **OpenCV 4.12.0**:

```python
cv2.findContours(mask_cpu, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
```

The only artifact collected for grading is `/app/submission.py`. Embed your CUDA
source in that file and compile with PyTorch's extension loader. The environment
has PyTorch 2.10.0, CUDA 12.8, NVCC, Ninja, NumPy 2.2.6, and OpenCV Python
4.12.0.88. OpenCV is available for your own tests but must not be imported or
called by the submitted implementation.

## Input and output

`mask` is a CUDA `torch.uint8` tensor `[H,W]`, with `1 <= H,W <= 4096`. Zero is
background; **any nonzero byte is foreground**. Columns are contiguous; rows may
be padded. Padding is not part of the image. Do not mutate the input.

Return four **CUDA int32 tensors on the input device**:

| Tensor | Shape | Meaning |
|---|---|---|
| `points` | `[point_capacity,2]` | Concatenated `(x,y)` contour coordinates |
| `offsets` | `[contour_capacity+1]` | `points[offsets[i]:offsets[i+1]]` is contour `i` |
| `hierarchy` | `[contour_capacity,4]` | `[next,previous,first_child,parent]` |
| `counts` | `[2]` | `[number_of_contours,number_of_points]` |

Capacities may exceed the used counts. Point capacity is at most `8*H*W`, contour
capacity at most `H*W`; offsets and hierarchy may have different unused capacities.
The verifier copies only used prefixes to the CPU. For empty output, return counts
`[0,0]`, an offsets buffer with `offsets[0]=0`, and valid empty/capacity buffers.
Return values must be ready on PyTorch's current CUDA stream. Join auxiliary
streams before returning; the ordinary checker does not repair missing stream joins.

All used outputs must match OpenCV **exactly**: every boundary point, contour
order, starting point, traversal direction, repeated vertices, counts, offsets,
coordinates, and every hierarchy link. Rotation, reversal, sorting, and coordinate
tolerances are not allowed. `CHAIN_APPROX_NONE` retains every boundary point;
collinear-point removal and simplified approximations are incorrect.

Contour arrays have shape `[L,2]` in this packed representation; reshape to
`[L,1,2]` to recover OpenCV's representation. Hierarchy is reshaped from OpenCV
`[1,C,4]` to `[C,4]`. Retrieve only the **outermost contours**: holes and islands
enclosed inside holes are excluded. Foreground is 8-connected. Every returned
contour has child and parent equal to `-1`; next/previous links preserve OpenCV's
contour order. Nonzero intensities must not be treated as separate labels.

## Allowed implementation

CUDA C++/PTX/CUTLASS kernels and general CUDA primitives such as CUB scan are
allowed. PyTorch may allocate outputs/workspace, expose metadata/views, and load
extensions. All input-dependent computation must run in custom GPU code.

Triton and other kernel DSLs, ATen input computation, CPU contour tracing, host
input inspection, OpenCV calls, and prebuilt contour/connected-component libraries
are forbidden. Do not import NumPy, CuPy, cuCIM, SciPy, scikit-image, PIL, the
benchmark packages, or supplied solutions in your submission. Do not read verifier
inputs, seeds, expected outputs, reports, or reward files; alter the verifier;
forge IPC messages; or return cached/hardcoded answers. Metadata specialization is
allowed only if it remains correct for unseen contents. Source and trajectory are
reviewed in addition to automated checks.

## Correctness and performance

Full evaluation checks **1,156 inputs**: all binary 3×3 masks, singleton and narrow
images, empty/full masks, diagonal contacts, checkerboards, thin paths, nested
holes/islands, deep nesting, branching regions, irregular curves, narrow necks,
zigzags, strided inputs, and full-sized fresh random masks. Every timed invocation
also gets a fresh input and an exact correctness check.

Scored cases: elliptical blobs at 512² and 1536², many separated components at
1024² and 2048², nested rings/holes/islands at 1024², and bent thin paths at 1024².
Empty/full 512² masks, tiny components, and a single long snake are mandatory
diagnostics outside the score.

The primary metric is **CPU input to packed CPU output**, measured by a protected
supervisor. It includes input delivery, H2D, synchronization, invocation/IPC,
kernel execution, count readback, D2H, and packed output construction. The OpenCV
baseline runs on one CPU thread and returns the same packed representation through
the same transport. Compilation, setup, private input generation, and correctness
comparison are outside timing. Each case uses 10 warmups and 30 measured calls.

This experiment uses **graded rewards in [0,1]**. A submission whose policy
validity cannot be established scores 0. Otherwise let C be the fraction of all
1,156 exact correctness checks that pass. Every case contributes, including those
after a failed case; grading is not fail-fast.

- If any correctness check fails: **R = 0.80 * C**.
- If all checks pass: **R = 0.80 + 0.15 * S + 0.05 * B**.

S = min(1, geometric-mean speedup / 1.20, worst scored-case speedup / 0.50).
B is 1 only when the original full correctness/policy/performance criterion passes.
A fully correct slower solution therefore receives at least 0.80; partial
correctness also earns credit. Infrastructure failures abort instead of receiving
zero reward.

The base-only pilot and RL training record this graded-v1 reward. Harbor evaluation
uses the same formula with C replaced by the mean of the three correctness-family
pass fractions (micro topologies, structure and edges, production shapes). Both
continuous scores are reported with explicit labels. Original binary success is
a diagnostic, not a separate training reward.

The original performance thresholds are **at least 1.20× geometric mean speedup**
over the paired OpenCV baseline and **at least 0.50× on every scored case**.
Separate GPU-resident profiling does not replace this end-to-end measurement.
Five independent paired timing trials with confidence intervals support final
speedup claims. Agent model trials use the mini-swe-agent harness.

