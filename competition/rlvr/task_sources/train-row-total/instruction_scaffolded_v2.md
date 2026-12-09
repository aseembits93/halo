# Integer row totals in CUDA

Implement `row_total(x)` in `/app/submission.py`. The input is a contiguous,
nonempty two-dimensional CUDA tensor of dtype `torch.int32`, with
`1 <= rows <= 128` and `1 <= columns <= 512`. Values can span the full signed
int32 range. Return a contiguous CUDA tensor on the same device, of dtype
`torch.int64` and shape `[rows]`. Each output must equal the exact mathematical
sum of its corresponding input row, accumulated without int32 overflow. Every
supported sum fits in int64. Do not mutate the input.

The unfinished scaffold already exists at `/app/submission.py`. Its complete
source is shown below. The supplied build, bindings, allocation, and
current-stream launch are in that file; the CUDA kernel writes an incorrect
sentinel. Edit the kernel in `/app/submission.py`. Only that file is graded;
a description of a solution is insufficient. You can edit it in place or
rewrite it with `cat > /app/submission.py <<'PY'`, your complete Python source
on the following lines, and `PY` on its own final line.

Use CUDA C++, PTX, or CUTLASS C++ for input-dependent computation. PyTorch may
allocate tensors, read metadata, or load your embedded extension. Framework
arithmetic, CPU computation on input values, Triton, and other kernel DSLs are
prohibited. Embed all sources and bindings in `submission.py`. The environment
has PyTorch, a CUDA compiler, and one CUDA GPU; network access is disabled. You
may write and run local checks.

The verifier checks exact correctness over several shapes and value
distributions, with equally weighted families. There is no speed bonus.
