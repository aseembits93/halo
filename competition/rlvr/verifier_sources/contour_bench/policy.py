from bench_common.policy import check_source as _check_source
from bench_common.policy import guarded, submission_guard

POLICY_VERSION = "contours-cuda-only-v1"


def check_source(source):
    return _check_source(
        source,
        forbidden_modules={
            "cv2",
            "opencv",
            "contour_bench",
            "cupy",
            "cupyx",
            "cucim",
            "scipy",
            "skimage",
            "numpy",
            "PIL",
        },
    )


__all__ = ["check_source", "guarded", "submission_guard", "POLICY_VERSION"]
