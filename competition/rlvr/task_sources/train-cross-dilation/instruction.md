# Binary cross-dilation in CUDA

Implement `cross_dilate(mask)` in `/app/submission.py` using CUDA C++, PTX, or
CUTLASS C++.

`mask` is a two-dimensional CUDA tensor with dtype `torch.uint8` and shape
`[height, width]`. Zero means background; every nonzero value means foreground.
Return a contiguous CUDA tensor on the same device with dtype `torch.uint8` and
the same shape. Every output element must be either zero or one.

An output element is one exactly when its corresponding input element or one
of its four immediate orthogonal neighbors is foreground. Those neighbors are
one position above, below, left, and right. Diagonal neighbors are excluded.
Locations outside the input are background: do not wrap rows or columns, and do
not replicate edge pixels. This is one radius-one operation, not an iterative
expansion. The supported dimensions are `0 <= height, width <= 1024`.

Inputs may be transposed, padded, or sliced with positive strides and a nonzero
storage offset. Use the tensor's actual shape and strides. Do not read padding
as mask pixels, and do not mutate the input or its backing storage. Empty
dimensions require an empty output of the same shape. Results must match the
contract exactly.

Use PyTorch only for allocation, tensor metadata/views, and loading your custom
extension. Input-dependent computation must run in your custom CUDA kernel.
Framework arithmetic, CPU computation on mask pixels, image-processing library
calls, Triton, and other kernel DSLs are prohibited. Embed all CUDA sources and
bindings in `submission.py`. The environment already has PyTorch, a CUDA compiler
and one CUDA GPU. Network access is disabled. You may run your own local checks.

Only the final `submission.py` is graded. The trusted verifier checks multiple
shapes, layouts and foreground patterns. The current reward measures exact
correctness across equally weighted case families; it provides no speed bonus.
Implement the whole stated contract rather than special cases.
