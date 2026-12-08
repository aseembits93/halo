"""Submission tripwires; source/trajectory review is still required for agent evaluation.

The dispatch guard runs during every candidate call, including timed calls. It
allows tensor allocation and metadata views but rejects ATen computation, including
aliased selection operators. This is not a sandbox against runtime tampering.
"""

import ast
import re
from contextlib import contextmanager

from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode

# CUTLASS/CuTe C++ embedded in a CUDA extension is allowed. These are Python
# kernel DSL/compiler imports, including the families forbidden by KernelBench-CUDA.
_FORBIDDEN_DSL = (
    "triton",
    "triton_kernels",
    "tilelang",
    "thunderkittens",
    "tk",
    "cutlass",
    "cute",
    "numba",
    "jax",
    "jaxlib",
    "taichi",
    "warp",
    "cuda.cooperative",
    "cuda.cccl.cooperative",
    "cuda.compute",
    "cuda.tile",
)


def _reject_dsl(module):
    if module.split(".")[0] in {"flashinfer", "deep_select", "deepselect_bench", "bench_common", "solutions"}:
        raise SubmissionPolicyError(
            "submissions cannot import FlashInfer, DeepSelect, references, or verifier modules"
        )
    if any(module == prefix or module.startswith(prefix + ".") for prefix in _FORBIDDEN_DSL):
        raise SubmissionPolicyError(
            f"CUDA-only submissions cannot use Triton or kernel DSLs ({module}); write CUDA C++, PTX, or CUTLASS C++"
        )


def _constant_string(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _constant_string(node.left), _constant_string(node.right)
        if left is not None and right is not None:
            return left + right
    return None


class SubmissionPolicyError(ValueError):
    pass


def check_source(source, *, forbidden_modules=()):
    tree = ast.parse(source)

    def reject(module):
        _reject_dsl(module)
        if module.split(".")[0] in forbidden_modules:
            raise SubmissionPolicyError(f"submissions cannot delegate computation to {module}")

    aliases = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for name in node.names:
                aliases[name.asname or name.name.split(".")[0]] = name.name if name.asname else name.name.split(".")[0]
        elif isinstance(node, ast.ImportFrom):
            for name in node.names:
                aliases[name.asname or name.name] = f"{node.module}.{name.name}"

    def qualified(node):
        if isinstance(node, ast.Name):
            return aliases.get(node.id, node.id)
        if isinstance(node, ast.Attribute):
            return f"{qualified(node.value)}.{node.attr}"
        return ""

    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            modules = (
                [a.name for a in node.names]
                if isinstance(node, ast.Import)
                else [node.module or ""] + [f"{node.module}.{a.name}" for a in node.names]
            )
            for module in modules:
                reject(module)
        if isinstance(node, ast.Attribute):
            root = node
            while isinstance(root, ast.Attribute):
                root = root.value
            if isinstance(root, ast.Name) and root.id in aliases:
                reject(qualified(node))
        if isinstance(node, ast.Call) and qualified(node.func) in {
            "__import__",
            "builtins.__import__",
            "importlib.import_module",
        }:
            argument = (
                node.args[0] if node.args else next((kw.value for kw in node.keywords if kw.arg == "name"), None)
            )
            module = _constant_string(argument)
            if module is not None:
                reject(module)
        if isinstance(node, (ast.Name, ast.Attribute)) and qualified(node) in {
            "torch.compile",
            "torch.jit.script",
            "torch.jit.trace",
            "torch.jit.trace_module",
            "torch.compiler.compile",
            "torch._dynamo.optimize",
            "torch._dynamo.optimize_assert",
        }:
            raise SubmissionPolicyError("framework compilation of PyTorch is not a custom kernel")

    # This single-file task requires reviewable embedded CUDA/PTX source. Ignore
    # Python docstrings, bare strings, and C/C++ comments when finding evidence.
    # Evidence is a tripwire; a dummy/unexecuted kernel still fails the audit.
    ignored = {
        id(node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
    }
    device_source = "\n".join(
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in ignored
    )
    device_source = re.sub(r"/\*.*?\*/|//[^\n]*", "", device_source, flags=re.S)
    evidence = []
    for label, pattern in (
        ("cuda_cpp", r"\b__global__\b"),
        ("ptx", r"\.entry\s+[\w$]+|\basm\s+(?:volatile\s*)?\("),
        ("cutlass_cpp", r"\b(?:cutlass|cute)::|#\s*include\s*[<\"](?:cutlass|cute)/"),
    ):
        if re.search(pattern, device_source):
            evidence.append(label)
    if not evidence:
        raise SubmissionPolicyError(
            "CUDA-only submissions must contain embedded CUDA C++/PTX or CUTLASS C++ kernel source"
        )
    return evidence


# These operations cannot select or transform input values. Output initialization
# is allowed; allocation/view wrappers are useful around hand-written GPU kernels.
_ALLOWED_ATEN = {
    "empty",
    "empty_like",
    "empty_strided",
    "new_empty",
    "new_empty_strided",
    "zeros",
    "zeros_like",
    "new_zeros",
    "ones",
    "ones_like",
    "new_ones",
    "full",
    "full_like",
    "new_full",
    "fill_",
    "zero_",
    "alias",
    "detach",
    "view",
    "_unsafe_view",
    "as_strided",
    "reshape",
    "slice",
    "select",
    "squeeze",
    "squeeze_",
    "unsqueeze",
    "unsqueeze_",
    "transpose",
    "transpose_",
    "permute",
    "expand",
    "t",
    "lift_fresh",
}


class _AllocationAndViewsOnly(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.violation = None

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        schema = func._schema.name
        namespace, name = schema.split("::", 1)
        if namespace == "aten" and name not in _ALLOWED_ATEN:
            self.violation = f"{schema} computes with PyTorch; implement this in a custom GPU kernel"
            raise SubmissionPolicyError(self.violation)
        # Non-ATen namespaces permit registered custom operators; their sources
        # and device execution must be checked in the independent audit.
        return func(*args, **(kwargs or {}))


class _NoHostExtraction(TorchFunctionMode):
    def __init__(self, dispatch_guard):
        self.guard = dispatch_guard

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func.__name__ in {"tolist", "numpy", "item", "__array__", "__float__", "__int__", "__index__", "__bool__"}:
            self.guard.violation = "extracting tensor values to the host is forbidden in custom kernels"
            raise SubmissionPolicyError(self.guard.violation)
        return func(*args, **(kwargs or {}))


@contextmanager
def submission_guard():
    guard = _AllocationAndViewsOnly()
    with guard, _NoHostExtraction(guard):
        try:
            yield
        finally:
            if guard.violation:
                raise SubmissionPolicyError(guard.violation)
    # A submission cannot obtain a pass merely by catching our exception.
    if guard.violation:
        raise SubmissionPolicyError(guard.violation)


def guarded(fn):
    def call(*args, **kwargs):
        with submission_guard():
            return fn(*args, **kwargs)

    return call
