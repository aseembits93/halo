import math

import torch
from bench_common.isolation import IsolatedExecutor
from bench_common.wire import read_exact, send


class ContourClient(IsolatedExecutor):
    def __init__(self, implementation, kind, **kwargs):
        super().__init__(implementation, kind, executor_module="contour_bench.executor", **kwargs)

    def prepare_mask(self, mask):
        self.prepare_tensors({"x": mask})
        self.device = mask.device.type
        self.area = mask.numel()

    def run(self, expected_shapes, profile_label=None):
        # Private expected sizes never cross the boundary. Reject forged lengths
        # before reading any payload, bounding allocation and wire traffic.
        send(self.sock, {"op": "run", "profile_label": profile_label})
        descriptions = self._response().get("outputs")
        if not isinstance(descriptions, list) or len(descriptions) != 3:
            raise ValueError("missing packed outputs; worker verdicts are not accepted")
        for shape, description in zip(expected_shapes, descriptions, strict=False):
            expected = {"shape": list(shape), "dtype": "int32", "device": self.device, "bytes": math.prod(shape) * 4}
            if description != expected:
                raise ValueError("invalid output shape, dtype, device, or byte count")
        result = []
        for shape in expected_shapes:
            size = math.prod(shape) * 4
            raw = read_exact(self.sock, size)
            result.append(
                torch.frombuffer(raw, dtype=torch.int32).reshape(shape)
                if size
                else torch.empty(shape, dtype=torch.int32)
            )
        return tuple(result)
