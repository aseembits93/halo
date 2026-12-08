import math

import torch

from .cases import Case

INDEX_FILL = 2147483647


def make_input(case: Case, seed: int, device: str, alignment_bytes=256):
    """Generate on CPU for seed portability; preserve padded, contiguous-inner row strides."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    dtype = getattr(torch, case.dtype)
    itemsize = torch.empty((), dtype=dtype).element_size()
    alignment = math.lcm(alignment_bytes, itemsize) // itemsize
    stride = math.ceil(case.width / alignment) * alignment
    storage = torch.empty((case.batch, stride), dtype=dtype, device=device)
    # Padding is deliberately hostile to implementations which ignore logical width.
    storage.fill_(float("inf"))
    x = storage[:, : case.width]
    if case.distribution == "ties":
        values = torch.randint(-3, 4, x.shape, generator=generator).float()
    elif case.distribution == "constant":
        values = torch.full(x.shape, -2.0)
    elif case.distribution == "ascending":
        values = torch.arange(case.width).float().expand(case.batch, -1)
    elif case.distribution == "uniform":
        values = torch.rand(x.shape, generator=generator) * 2 - 1
    elif case.distribution == "laplace":
        u = torch.rand(x.shape, generator=generator).clamp_min(torch.finfo(torch.float32).eps) - 0.5
        values = -u.sign() * torch.log1p(-2 * u.abs())
    elif case.distribution == "exponential":
        values = torch.empty(x.shape).exponential_(generator=generator)
    elif case.distribution == "lognormal":
        values = torch.randn(x.shape, generator=generator).exp()
    elif case.distribution in ("normal", "extremes", "shifted-positive", "shifted-negative", "narrow", "wide"):
        values = torch.randn(x.shape, generator=generator)
        if case.distribution == "shifted-positive":
            values.add_(32)
        elif case.distribution == "shifted-negative":
            values.sub_(32)
        elif case.distribution == "narrow":
            values.mul_(1e-4)
        elif case.distribution == "wide":
            values.mul_(100)
    else:
        raise ValueError(f"unknown input distribution: {case.distribution}")
    if case.distribution == "extremes":
        special = torch.tensor([float("-inf"), float("inf"), -0.0, 0.0, -1e-30, 1e-30])
        values[:, : min(case.width, 6)] = special[: min(case.width, 6)]
    x.copy_(values)
    end = None
    if case.ragged:
        lengths = torch.randint(0, case.width + 1, (case.batch,), generator=generator, dtype=torch.int32)
        for row, length in enumerate([0, min(case.width, max(0, case.k - 1)), min(case.width, case.k), case.width]):
            if row < case.batch:
                lengths[row] = length
        end = lengths.to(device)
    return x, end


def kwargs_for(case, end):
    return {
        "sorted": case.sorted,
        "sorted_index": case.sorted_index,
        "return_value": case.return_value,
        "indices_type": getattr(torch, case.indices_type),
        "end": end,
    }
