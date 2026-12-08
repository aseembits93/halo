from dataclasses import asdict, dataclass, replace

INPUT_VERSION = "fp32-full-shape-distributions-v3"
ROBUST_DISTRIBUTIONS = (
    "uniform",
    "laplace",
    "exponential",
    "lognormal",
    "shifted-positive",
    "shifted-negative",
    "narrow",
    "wide",
    "constant",
    "ties",
)


@dataclass(frozen=True)
class Case:
    id: str
    workload: str
    batch: int
    width: int
    k: int
    dtype: str
    sorted: bool = False
    sorted_index: bool = False
    return_value: bool = True
    indices_type: str = "int64"
    ragged: bool = False
    distribution: str = "normal"

    def __post_init__(self):
        if self.dtype != "float32" or self.workload != "sampler":
            raise ValueError("this suite supports only float32 sampler inputs")

    def to_dict(self):
        return asdict(self)


# A fixed, versioned performance deck. Correctness also uses independently seeded stress cases.
PERFORMANCE_CASES = (
    Case("sample-rollout", "sampler", 6, 129280, 512, "float32", sorted=True),
    Case("sample-decode", "sampler", 32, 129280, 512, "float32", sorted=True),
    Case("sample-batch", "sampler", 128, 129280, 512, "float32", sorted=True),
    Case("sample-logits-16", "sampler", 256, 129280, 16, "float32", return_value=False, indices_type="int32"),
    Case("sample-logits-64", "sampler", 256, 129280, 64, "float32", return_value=False, indices_type="int32"),
    Case("sample-ragged", "sampler", 17, 129283, 32, "float32", sorted=True, ragged=True),
)


def stress_cases(workload="all"):
    _validate_workload(workload)
    cases = []
    for distribution in ("normal", "ties", "constant", "ascending", "extremes"):
        for k, width in [(1, 1), (16, 7), (32, 257), (512, 1603), (1024, 2053), (4096, 4103)]:
            cases.append(
                Case(
                    f"stress-sampler-{distribution}-{k}",
                    "sampler",
                    5,
                    width,
                    k,
                    "float32",
                    sorted=True,
                    ragged=True,
                    distribution=distribution,
                )
            )
    cases.append(
        Case(
            "stress-sampler-ordered",
            "sampler",
            9,
            2057,
            127,
            "float32",
            sorted_index=True,
            return_value=False,
            indices_type="int32",
            ragged=True,
            distribution="ties",
        )
    )
    cases.append(Case("stress-sampler-dense-ties", "sampler", 7, 1031, 65, "float32", distribution="ties"))
    return cases


def _validate_workload(workload):
    if workload not in ("all", "sampler"):
        raise ValueError("unknown workload")


def performance_cases(workload="all", smoke=False):
    _validate_workload(workload)
    cases = [c for c in PERFORMANCE_CASES if workload in ("all", c.workload)]
    if smoke:
        cases = [c for c in cases if c.id == "sample-rollout"]
    return cases


def distribution_cases(workload="all", smoke=False, distributions=ROBUST_DISTRIBUTIONS):
    """Keep all public dimensions and output contracts; vary only the input law."""
    return [
        replace(c, id=f"{c.id}@{distribution}", distribution=distribution)
        for c in performance_cases(workload, smoke)
        for distribution in distributions
    ]


def correctness_cases(workload="all", smoke=False):
    return stress_cases(workload) + performance_cases(workload, smoke) + distribution_cases(workload, smoke)
