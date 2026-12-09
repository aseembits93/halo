# Integer affine transform in CUDA

Implement `affine_transform(x)` in `/app/submission.py`. The input is a contiguous,
nonempty two-dimensional CUDA tensor of dtype `torch.int32`, with
`1 <= rows <= 128` and `1 <= columns <= 512`. Values can span the full signed
int32 range. Return a contiguous CUDA tensor on the same device, of dtype
`torch.int64` and the same shape. Each output element must equal `3 * x - 7`
exactly, evaluated without int32 overflow. Do not mutate the input.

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

```python
"""Complete the CUDA kernel, then save this file as submission.py."""

from torch.utils.cpp_extension import load_inline

CPP_SOURCE = r"""
#include <torch/extension.h>
torch::Tensor affine_cuda(torch::Tensor x);
"""

CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <stdint.h>

__global__ void affine_kernel(const int32_t* x, int64_t* y, int64_t count) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        // TODO: replace the sentinel with the required input-dependent result.
        y[i] = INT64_MIN;
    }
}

torch::Tensor affine_cuda(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kInt32 && x.dim() == 2);
    TORCH_CHECK(x.is_contiguous() && x.numel() > 0);
    const c10::cuda::CUDAGuard guard(x.device());
    auto y = torch::empty(x.sizes(), x.options().dtype(torch::kInt64));
    auto stream = at::cuda::getCurrentCUDAStream();
    affine_kernel<<<(x.numel() + 255) / 256, 256, 0, stream>>>(
        x.data_ptr<int32_t>(), y.data_ptr<int64_t>(), x.numel());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}
"""

EXTENSION = load_inline(
    name="halo_affine_starter_v1",
    cpp_sources=CPP_SOURCE,
    cuda_sources=CUDA_SOURCE,
    functions=["affine_cuda"],
    extra_cflags=["-O2"],
    extra_cuda_cflags=["-O2"],
    with_cuda=True,
    verbose=False,
)


def affine_transform(x):
    return EXTENSION.affine_cuda(x)
```
