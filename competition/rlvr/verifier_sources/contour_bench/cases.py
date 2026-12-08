from dataclasses import asdict, dataclass

import numpy as np
import torch

from .reference import backend


@dataclass(frozen=True)
class Case:
    id: str
    height: int
    width: int
    pattern: str
    parameter: int = 0
    scored: bool = False

    def __post_init__(self):
        if not 1 <= self.height <= 4096 or not 1 <= self.width <= 4096:
            raise ValueError("mask dimensions must be in [1, 4096]")

    def to_dict(self):
        return asdict(self)


PERFORMANCE_CASES = (
    Case("blobs-512", 512, 512, "blobs", scored=True),
    Case("blobs-1536", 1536, 1536, "blobs", scored=True),
    Case("components-1024", 1024, 1024, "components", scored=True),
    Case("components-2048", 2048, 2048, "components", scored=True),
    Case("nested-1024", 1024, 1024, "nested", scored=True),
    Case("paths-1024", 1024, 1024, "paths", scored=True),
)
DIAGNOSTIC_CASES = (
    Case("empty-512", 512, 512, "empty"),
    Case("full-512", 512, 512, "full"),
    Case("tiny-components", 32, 35, "components"),
    Case("long-snake", 257, 513, "snake"),
)
STRUCTURAL_CASES = (
    Case("curves-small", 31, 47, "curves"),
    Case("curves-odd", 129, 193, "curves"),
    Case("siblings-small", 67, 101, "branch_tree", 5),
    Case("deep-small", 129, 131, "deep_nested", 24),
    Case("label-wrap", 513, 517, "deep_nested", 160),
    Case("holes-small", 65, 67, "perforated"),
    Case("thin-neck", 65, 67, "necks"),
    Case("comb-small", 63, 95, "comb"),
    Case("curvature-zigzag", 97, 131, "zigzag"),
)


def performance_cases(smoke=False):
    return list(PERFORMANCE_CASES[:1] if smoke else PERFORMANCE_CASES)


def correctness_cases(smoke=False):
    cases = [Case(f"exhaustive-3x3-{bits}", 3, 3, "bits", bits) for bits in range(512)]
    for h, w in [(1, 1), (1, 33), (35, 1), (17, 19), (65, 127)]:
        for pattern in ("empty", "full", "diagonal", "checker", "snake", "nested", "random"):
            cases.append(Case(f"{pattern}-{h}x{w}", h, w, pattern))
    cases += list(STRUCTURAL_CASES) + list(DIAGNOSTIC_CASES) + performance_cases(smoke)
    # Full-size unseen contents and a second density exercise shape-only specialization.
    for case in performance_cases(smoke):
        cases.append(Case(case.id + "-random-sparse", case.height, case.width, "random", 5))
        cases.append(Case(case.id + "-random-dense", case.height, case.width, "random", 75))
    return cases


def make_input(case, seed):
    """Private CPU generation; nonzero intensities vary, including values other than 255."""
    rng = np.random.default_rng(seed)
    h, w = case.height, case.width
    a = np.zeros((h, w), np.uint8)
    pattern = case.pattern
    if pattern == "bits":
        a[:] = np.array([(case.parameter >> i) & 1 for i in range(h * w)], np.uint8).reshape(h, w)
    elif pattern == "full":
        a[:] = 1
    elif pattern == "empty":
        pass
    elif pattern == "diagonal":
        rows = np.arange(h)
        a[rows, rows % w] = 1
        a[rows, w - 1 - rows % w] = 1
    elif pattern == "checker":
        a[:] = (np.arange(h)[:, None] + np.arange(w)[None, :]) % 2
    elif pattern == "random":
        a[:] = rng.random((h, w)) < (case.parameter or 35) / 100
    elif pattern == "snake":
        a[::2, :] = 1
        for y in range(1, h, 2):
            a[y, w - 1 if (y // 2) % 2 == 0 else 0] = 1
    elif pattern == "components":
        for y in range(1, h, 9):
            for x in range(1, w, 9):
                dy, dx = rng.integers(1, 6, size=2)
                a[y : min(h, y + dy), x : min(w, x + dx)] = 1
    elif pattern == "nested":
        # Ring -> hole -> island -> hole. External retrieval must omit enclosed islands.
        step = min(96, max(9, min(h, w)))
        for y in range(0, h, step):
            for x in range(0, w, step):
                size = min(step - 3, h - y, w - x)
                for inset, value in [(0, 1), (2, 0), (5, 1), (7, 0)]:
                    if size > 2 * inset:
                        a[y + inset : y + size - inset, x + inset : x + size - inset] = value
    elif pattern == "paths":
        for y in range(2, h - 3, 16):
            left = int(rng.integers(0, max(1, w // 8)))
            right = w - int(rng.integers(1, max(2, w // 8)))
            a[y, left:right] = 1
            a[y : y + 6, right - 1] = 1
            a[y + 5, max(left, w // 3) : right] = 1
    elif pattern == "blobs":
        cv2 = backend()
        for _ in range(max(8, h * w // 4096)):
            cx, cy = int(rng.integers(w)), int(rng.integers(h))
            axes = (int(rng.integers(3, max(4, w // 24))), int(rng.integers(3, max(4, h // 24))))
            cv2.ellipse(a, (cx, cy), axes, int(rng.integers(180)), 0, 360, 1, -1)
    elif pattern == "deep_nested":
        top, left, bottom, right = 1, 1, h - 1, w - 1
        for level in range(case.parameter or 24):
            if top >= bottom or left >= right:
                break
            a[top:bottom, left:right] = 1 - level % 2
            # Independent side widths break reflection symmetry, with no border contacts.
            dt, dl, db, dr = rng.integers(1, 3, size=4)
            top, left, bottom, right = top + dt, left + dl, bottom - db, right - dr
    elif pattern == "branch_tree":

        def subdivide(top, left, bottom, right, level, value):
            if bottom - top < 3 or right - left < 3:
                return
            a[top:bottom, left:right] = value
            if level >= (case.parameter or 5):
                return
            top, left, bottom, right = top + 2, left + 2, bottom - 2, right - 2
            if bottom - top < 7 or right - left < 7:
                return
            if (right - left > bottom - top) ^ bool(rng.integers(2)):
                split = left + int((right - left) * rng.uniform(0.35, 0.65))
                subdivide(top, left, bottom, split - 1, level + 1, 1 - value)
                subdivide(top, split + 1, bottom, right, level + 1, 1 - value)
            else:
                split = top + int((bottom - top) * rng.uniform(0.35, 0.65))
                subdivide(top, left, split - 1, right, level + 1, 1 - value)
                subdivide(split + 1, left, bottom, right, level + 1, 1 - value)

        subdivide(1, 1, h - 1, w - 1, 0, 1)
    elif pattern in ("curves", "perforated", "necks", "zigzag"):
        cv2 = backend()
        if pattern == "curves":
            for i in range(max(6, h * w // 32768)):
                cx, cy = int(rng.integers(w)), int(rng.integers(h))
                rx = int(rng.integers(3, max(4, w // 5)))
                ry = int(rng.integers(3, max(4, h // 5)))
                theta = np.linspace(0, 2 * np.pi, 96, endpoint=False)
                phase = float(rng.uniform(0, 2 * np.pi))
                radius = 1 + 0.23 * np.sin(int(rng.integers(3, 10)) * theta + phase)
                poly = np.rint(
                    np.column_stack((cx + rx * radius * np.cos(theta), cy + ry * radius * np.sin(theta)))
                ).astype(np.int32)
                cv2.fillPoly(a, [poly], 1)
                if i % 2 == 0:
                    cv2.ellipse(
                        a,
                        (cx, cy),
                        (max(1, rx // 3), max(1, ry // 3)),
                        int(rng.integers(180)),
                        0,
                        360,
                        0,
                        -1,
                    )
        elif pattern == "perforated":
            a[1:-1, 1:-1] = 1
            for y in range(10, h - 8, 16):
                for x in range(10, w - 8, 16):
                    center = (x + int(rng.integers(-2, 3)), y + int(rng.integers(-2, 3)))
                    axes = (int(rng.integers(3, 7)), int(rng.integers(3, 7)))
                    cv2.ellipse(a, center, axes, int(rng.integers(180)), 0, 360, 0, -1)
                    if rng.integers(3) == 0:
                        cv2.circle(a, center, 1, 1, -1)
        elif pattern == "necks":
            cv2.circle(a, (w // 3, h // 2), max(2, min(h, w) // 5), 1, -1)
            cv2.circle(a, (2 * w // 3, h // 2), max(2, min(h, w) // 5), 1, -1)
            cv2.line(a, (w // 3, h // 2), (2 * w // 3, h // 2), 1, 1)
            cv2.circle(a, (w // 3, h // 2), max(1, min(h, w) // 10), 0, -1)
        else:
            xs = np.arange(1, w - 1)
            ys = h // 2 + ((xs // 3) % 2) * (h // 3) + rng.integers(-1, 2, size=len(xs))
            cv2.polylines(a, [np.column_stack((xs, ys)).astype(np.int32)], False, 1, 1)
    elif pattern == "comb":
        left = max(1, w // 8)
        a[1:-1, left : left + 2] = 1
        for y in range(2, h - 2, 7):
            end = int(rng.integers(max(left + 2, w // 2), w))
            a[y : y + int(rng.integers(1, 3)), left:end] = 1
    else:
        raise ValueError(f"unknown pattern: {pattern}")
    a *= rng.integers(1, 256, size=(h, w), dtype=np.uint8)
    stride = (w + 63) // 64 * 64
    storage = torch.full((h, stride), 255, dtype=torch.uint8)
    result = storage[:, :w]
    result.copy_(torch.from_numpy(a))
    return result
