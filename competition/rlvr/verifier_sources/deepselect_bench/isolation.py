"""TopK input/output contract over the shared isolated executor."""

import torch
from bench_common.isolation import (
    ISOLATION_VERSION as ISOLATION_VERSION,
)
from bench_common.isolation import (
    IsolatedExecutor,
)
from bench_common.isolation import (
    processes as processes,
)
from bench_common.wire import read_exact, send


class IsolatedSubmission(IsolatedExecutor):
    def __init__(
        self,
        implementation,
        kind,
        timeout=None,
        profile_prefix=None,
        nsys="nsys",
        executor_module="deepselect_bench.executor",
    ):
        super().__init__(
            implementation,
            kind,
            timeout=timeout,
            profile_prefix=profile_prefix,
            nsys=nsys,
            executor_module=executor_module,
        )

    def prepare(self, x, k, options):
        kwargs = dict(options)
        end = kwargs.pop("end")
        kwargs["indices_type"] = str(kwargs["indices_type"]).removeprefix("torch.")
        self.prepare_tensors({"x": x, "end": end}, k=k, options=kwargs)
        self.shape = [x.shape[0], k]
        self.dtypes = [str(x.dtype).removeprefix("torch."), kwargs["indices_type"]]
        self.values_required = options["return_value"]
        self.device = x.device.type

    def run(self, profile_label=None):
        send(self.sock, {"op": "run", "profile_label": profile_label})
        response = self._response()
        descriptions = response.get("outputs")
        if not isinstance(descriptions, list) or len(descriptions) != 2:
            raise ValueError("missing tensor outputs; worker verdicts are not accepted")
        output = []
        for i, description in enumerate(descriptions):
            if i == 0 and not self.values_required:
                if description is not None:
                    raise ValueError("return_value=False requires None")
                output.append(None)
                continue
            dtype = getattr(torch, self.dtypes[i])
            size = self.shape[0] * self.shape[1] * dtype.itemsize
            expected = {"shape": self.shape, "dtype": self.dtypes[i], "device": self.device, "bytes": size}
            if description != expected:
                raise ValueError("invalid output shape, dtype, device, or byte count")
            raw = read_exact(self.sock, size)
            output.append(torch.frombuffer(raw, dtype=dtype).reshape(self.shape))
        return tuple(output)
