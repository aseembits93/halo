# Separate CUDA training contracts

The original complete TopK and contour tasks are reserved for evaluation.
[training_tasks.py](training_tasks.py) defines the original profile's two tasks. Their
prompts contain the contracts and unfinished entrypoints, with no implementation
or reference answers. The existing episode worker supplies the same system
prompt, inference settings and action budgets used for evaluation.

The separate `scaffolded-v1` profile and its smaller contracts are described in
the [scaffolded study](SCAFFOLDED_STUDY.md). The default stager retains the
original contracts below.

| Training task | Input and required output | Case families |
|---|---|---|
| `train-row-sum` | CUDA int32 matrix to exact int64 row sums, including empty dimensions and positive-stride views | Shape/overflow edges; strided layouts; large value distributions |
| `train-cross-dilation` | CUDA uint8 mask to a same-shape binary mask after one orthogonal radius-one dilation, with background outside the image | Shape/border edges; strided layouts; large foreground structures |

Each task has 24 declared cases, eight per family, with two input seeds per case
(`seed + index` and `seed + index + 7919`), for 48 checks. The decks exercise
transposed, padded, column-strided and offset views. Backing storage is initialized
and independently retained so the grader can reject padding mutations as
well as logical input changes. The trusted references run on CPU using Torch.
Independent Python integer/neighborhood checks validate them in the CPU tests.

The initial reward is `0.8 * C_family`, where `C_family` is the equal mean of the
three complete family pass rates. Full correctness therefore earns 0.8.
There is no speed bonus or performance claim. Decided policy failures receive
zero and remain in the denominator; unassessed cases remain unassessed.
Infrastructure errors, duplicate or missing eligible checks, invalid seeds and
unsupported timing credit are refused.

These related CUDA skills test transfer within CUDA programming.
Integer summation differs mathematically, in dtype and in output from FP32 TopK
selection. Cross-dilation produces a binary image; contour extraction returns
points, contour ordering, offsets and hierarchy. Morphology is related to image processing and
may teach useful local-neighborhood reasoning, which should be disclosed.
The training deck has no exact input shape shared with its corresponding
evaluation deck and contains no exhaustive 3×3 mask bank. Distinct shapes alone
would not establish separation; the different required functions and outputs
are the main distinction. Evaluation task text, cases and answers do not enter
training prompts or examples.

Staging is independent from the original evaluation-task stager:

```bash
python -m competition.rlvr.training_tasks --output /scratch/training-tasks
```

Each task package has `instruction.md`, `starter.py`, native Harbor `task.toml`,
an empty `environment/`, a refusing bridge-only test script and the schema-1
`rlvr.json` expected by the episode worker. The root `training-plan.json` freezes
the case deck, seed offsets, source/staged-file hashes and a fingerprint. The
hidden case/reference module and that plan must remain outside the candidate's
readable endpoint bundle.

The protected [GPU grader](training_grading.py) passed the complete fixed-fixture
[validation](VALIDATION.md). It checks the returned tensor's dtype, device,
shape and contiguity, applies CUDA-only policy guards, compares outputs exactly,
and checks the complete input backing. It preserves every assessed seed in the
ledger used by `score_report`. The [fixed pilot](TRAINING_PLAN.md) uses this
grader. Image/framework delegation stays forbidden; this contract awards no
speed credit.
