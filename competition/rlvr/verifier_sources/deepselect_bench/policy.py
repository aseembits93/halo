"""TopK submission policy, using the shared CUDA-only guards."""

from bench_common.policy import SubmissionPolicyError, check_source, guarded, submission_guard

POLICY_VERSION = "cuda-only-v2"

__all__ = ["POLICY_VERSION", "SubmissionPolicyError", "check_source", "guarded", "submission_guard"]
