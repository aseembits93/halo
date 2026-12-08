"""The only reference: pinned OpenCV, with a common packed CPU representation."""

from functools import lru_cache
from importlib import import_module

import numpy as np
import torch

from . import APPROXIMATION_MODE, OPENCV_VERSION, RETRIEVAL_MODE


@lru_cache(maxsize=1)
def backend():
    cv2 = import_module("cv2")

    if cv2.__version__ != OPENCV_VERSION:
        raise RuntimeError(f"reference requires OpenCV {OPENCV_VERSION}")
    cv2.setNumThreads(1)
    cv2.setUseOptimized(True)
    cv2.ocl.setUseOpenCL(False)
    return cv2


def find_contours(mask):
    if mask.device.type != "cpu" or mask.dtype != torch.uint8 or mask.ndim != 2:
        raise ValueError("reference expects a two-dimensional CPU uint8 mask")
    cv2 = backend()
    contours, hierarchy = cv2.findContours(
        mask.numpy(), getattr(cv2, RETRIEVAL_MODE), getattr(cv2, APPROXIMATION_MODE)
    )
    lengths = np.fromiter((len(c) for c in contours), dtype=np.int32, count=len(contours))
    offsets = np.empty(len(contours) + 1, dtype=np.int32)
    offsets[0] = 0
    np.cumsum(lengths, out=offsets[1:])
    points = np.concatenate(contours).reshape(-1, 2) if contours else np.empty((0, 2), np.int32)
    hierarchy = hierarchy.reshape(-1, 4) if hierarchy is not None else np.empty((0, 4), np.int32)
    return tuple(torch.from_numpy(a.copy()) for a in (points, offsets, hierarchy))
