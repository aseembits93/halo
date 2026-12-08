"""Reference dependency selection never replaces the Halo training stack."""

import pytest
from packaging.requirements import Requirement

from competition.rlvr.reference_runtime import choose_provider, execute_trusted


def test_compatible_image_dependencies_are_reused():
    assert choose_provider(Requirement("cuda-core~=1.0"), {"cuda-core": "1.0.1"}) == ("image", "1.0.1")


def test_numpy_and_cutlass_are_isolated_when_pinned_reference_versions_differ():
    assert choose_provider(Requirement("numpy==2.2.6"), {"numpy": "2.4.6"}, True) == ("target", "2.2.6")
    assert choose_provider(Requirement("nvidia-cutlass-dsl>=4.8.0"), {"nvidia-cutlass-dsl": "4.4.2"}) == (
        "target",
        "4.8.0",
    )


@pytest.mark.parametrize("requirement", ["torch>=2.12", "transformers>=99", "cuda-bindings>=99"])
def test_unreviewed_training_stack_replacement_is_refused(requirement):
    with pytest.raises(RuntimeError, match="no reviewed wheel"):
        choose_provider(
            Requirement(requirement), {"torch": "2.11.0+cu130", "transformers": "5.24.1", "cuda-bindings": "13.3.1"}
        )


@pytest.mark.parametrize(
    "module,arguments",
    [
        ("untrusted.module", ["--implementation", "reference", "--kind", "baseline"]),
        ("deepselect_bench.worker", ["--implementation", "/tmp/submission.py", "--kind", "baseline"]),
        ("deepselect_bench.worker", ["--implementation"]),
        ("deepselect_bench.worker", ["--implementation", "reference", "--kind", "agent"]),
        (
            "contour_bench.worker",
            ["--implementation", "reference", "--implementation=/tmp/submission.py"],
        ),
        (
            "deepselect_bench.worker",
            ["--implementation", "reference", "--kind", "baseline", "--kind=agent"],
        ),
    ],
)
def test_reference_launcher_refuses_candidate_modules_or_implementations(module, arguments):
    with pytest.raises(ValueError):
        execute_trusted("unused-manifest", module, arguments)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
