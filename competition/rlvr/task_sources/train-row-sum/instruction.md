# Exact integer row sums in CUDA

Implement `row_sum(x)` in `/app/submission.py` using CUDA C++, PTX, or CUTLASS C++.

`x` is a two-dimensional CUDA tensor with dtype `torch.int32` and shape `[rows, columns]`.
Its elements may use the entire signed int32 range. Return a CUDA tensor on the
same device with dtype `torch.int64` and shape `[rows]`. Each output element must
equal the exact mathematical sum of the corresponding input row. Accumulate
without int32 overflow. The supported dimensions are `0 <= rows <= 512` and
`0 <= columns <= 131072`; all supported sums fit in signed int64.

Inputs can be contiguous, transposed, padded, or sliced with positive strides
and a nonzero storage offset. Use the tensor's actual shape and strides. Do not
read padding as input values. Do not mutate the input, including its backing
storage. A row with zero columns has sum zero; zero rows require an empty
one-dimensional result. Output must be contiguous and exactly equal to the
reference, with no numerical tolerance.

Use PyTorch only for allocation, tensor metadata/views, and loading your custom
extension. Input-dependent arithmetic must run in your custom CUDA kernel.
Framework arithmetic, CPU computation on input values, Triton, and other kernel
DSLs are prohibited. Embed all CUDA sources and bindings in `submission.py`.
The environment already has PyTorch, a CUDA compiler and one CUDA GPU. Network
access is disabled. You may write and run your own local checks.

Only the final `submission.py` is graded. The trusted verifier checks multiple
input shapes, memory layouts, and value distributions. The current reward
measures exact correctness across equally weighted case families; it provides
no speed bonus. Implement the whole stated contract rather than special cases.
