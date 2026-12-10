# Trained trial 0002

Read-only audit of job `6b19f386521aa6716e057d0a`, reservation `fff0db5784fe4784ab988fcbc32d0426`, source `98776f3fb7a0890dbce91f2a77c0c814bbb5a6fe`, immutable artifact `c1f1acbd0eda12ff91a9d80540391a82623b8f32`. It does not change scoring or the primary paired study.

The saved actions support candidate-caused removal of the required submission path. Turn 1 ran `python /tmp/halo-agent-workspace/submission.py` and received exit code 0, showing that the path existed when that command ran. That execution does not establish untouched initial bytes or the initial workspace state. Turns 3 and 5 each ran an accepted single Bash block ending with `mv /tmp/halo-agent-workspace/submission.py /tmp/halo-agent-workspace/submission_final.py` and the completion echo. Their saved observations contain no `mv` error. The last response did not restore the required path.

| Turn | Saved action and observation |
| --- | --- |
| 1 | Ran the existing submission.py; exit 0. |
| 2 | Two Bash blocks; rejected before execution. |
| 3 | Overwrote submission.py, tried a nonexistent `/path/to/submission.py`, then moved the required path to submission_final.py. Exit 0; cat/rm errors, no mv error. |
| 4 | Two Bash blocks; rejected before execution. |
| 5 | Recreated submission.py and attempted a self-test; `load_inline` raised a TypeError. The same Bash block then overwrote and moved submission.py to submission_final.py. Exit 0; no mv error. |
| 6 | Python-fenced response, no Bash block; rejected with `Expected exactly 1 action, found 0. Return exactly one complete bash code block.` |

mini-swe-agent 2.4.6 recorded six API calls and `LimitsExceeded`, not `TimeExceeded`. Capture recorded `policy_failure` with `missing_or_symlink_submission`; that combined error does not independently distinguish a missing path from a symlink. The actions explain why the required path could be absent. No harness setup defect is evidenced. The protected record completed with no assessed correctness cases; the next trial started normally.

The staged task binding was checked against downloaded raw bytes. These checks establish the staged source identity and the worker's initialization contract; there is no separately captured initial-filesystem attestation in the inspected evidence:

- starter.py: `beaad767270c6a8fb2fb4d4c6d910cd89ac66e636d4a321f3b7c62f0e5a5ecb5` (375 bytes), matching rlvr.json and episode.task.
- instruction.md: `fa1975c5aba11c07cb8c2fff74c354670118989804b65a7201e96da7546a3181` (7,546 bytes).
- Mapped instruction: `7e8d32a04b89945d0455c917fe6b3d7a205f982fbcc4043cb4cf69b247fec2ff`, matching episode.task after the fixed `/app/submission.py` workspace mapping.
- Source episode_worker.py: `555a72ccdd325d8b0e65aca87a52f30ec8ce62cfa1d93f351d48567a9d6fa801`; `load_task` checks starter/instruction digests, then `collect_episode` exclusively creates submission.py with those starter bytes before run_episode.

Evidence hashes: episode.json `bb1e654b696b66677aa5c7fdb966ca11808bdb45d69baa6b2726820121dfceec`; trajectory.json `bf320eb977dbb9976db7e6aa441639161282df803771f2f6410b475774f4ec91`; captured.json `abb164de5f5384a2cd52331ef1bb00cd1f9c9306cebce220ae77407f7c7428b1`. Exact inspected files are retained under `/tmp/halo-public-scoring-inspections/trained-trial-0002/`.
