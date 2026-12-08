"""Exact, ordered comparisons against private OpenCV outputs; no geometry tolerance."""

import torch


def verify_output(output, expected):
    if not isinstance(output, tuple) or len(output) != 3:
        raise ValueError("expected packed (points, offsets, hierarchy)")
    for name, actual, target in zip(("points", "offsets", "hierarchy"), output, expected, strict=False):
        if not isinstance(actual, torch.Tensor) or actual.dtype != torch.int32 or actual.device.type != "cpu":
            raise ValueError(f"invalid {name} dtype or device")
        if actual.shape != target.shape or not torch.equal(actual, target):
            raise ValueError(f"{name} differs from exact OpenCV output")


def unpack_gpu_output(output, mask):
    """Trusted transport adaptation only. Counts stay on device until after the kernel."""
    if not isinstance(output, (tuple, list)) or len(output) != 4:
        raise ValueError("return (points, offsets, hierarchy, counts)")
    points, offsets, hierarchy, counts = output
    for tensor in output:
        if not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.int32 or tensor.device != mask.device:
            raise ValueError("all outputs must be int32 tensors on the input CUDA device")
    n = mask.numel()
    if counts.shape != (2,):
        raise ValueError("counts must have shape [2]: contour count, point count")
    c, p = counts.detach().cpu().tolist()
    if not 0 <= c <= n or not 0 <= p <= 8 * n:
        raise ValueError("invalid output counts")
    if points.ndim != 2 or points.shape[1] != 2 or not p <= points.shape[0] <= 8 * n:
        raise ValueError("invalid point capacity")
    if offsets.ndim != 1 or not c + 1 <= offsets.shape[0] <= n + 1:
        raise ValueError("invalid offset capacity")
    if hierarchy.ndim != 2 or hierarchy.shape[1] != 4 or not c <= hierarchy.shape[0] <= n:
        raise ValueError("invalid hierarchy capacity")
    return points[:p], offsets[: c + 1], hierarchy[:c]
