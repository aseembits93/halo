# Scaffolded CUDA study

This attempt stopped after a confirmed starter-filename mismatch. Five
episodes completed at zero reward; the sixth was partial. The
[archive](artifacts/scaffolded-attempt-1/source.json) preserves the exact run.
The separate [corrected study](CORRECTED_STUDY.md) fixes the instructions and
includes the unfinished starter in its initial prompt.

The participant authorized another training and evaluation attempt on December 9
within the original USD 75 total budget. The [first pilot](TRAINING_PLAN.md)
remains an incomplete, user-stopped experiment: eight of sixteen episodes
completed, all with reward zero, and a ninth was partial. It produced no
task-trained checkpoint. Its outcomes are preserved in the
[stopped-run inventory](artifacts/training-pilot-1/source.json).

[training_plan_scaffolded.json](training_plan_scaffolded.json) declares a new
sixteen-episode study before sampling. It changes the training contracts to
contiguous, nonempty int32 matrices with at most 128 rows and 512 columns.
`train-affine-int` requires an exact int64 elementwise `3 * x - 7` transform;
`train-row-total` requires exact int64 row sums. Both tasks supply the extension
build, binding, allocation and current-stream launch. The unfinished kernel
writes an incorrect sentinel. The model must implement the kernel and save its
source through the same mini-swe-agent action interface.

Each contract has three equally weighted families of eight cases, each checked
with two input seeds. The trusted oracle uses independent CPU integer
arithmetic. The protected grader awards `0.8 * C_family`, rejects input mutation
and framework arithmetic, and awards no speed credit. The
[fixed-fixture probe](curriculum_probe.py) checks correct, untouched, wrong and
input-mutating kernels through the enabled production endpoint before model
collection. All eight fixtures passed their expected outcomes in the
[H200 validation run](artifacts/curriculum-validation/source.json), covering
384 case/seed checks. Both correct kernels earned 0.8; all negative fixtures
earned zero, and every mutation was detected.

The study retains the original model, sampling settings, system prompt, episode
budgets, reward formula and stock Halo recipe. Four groups alternate the two
contracts, with four episodes per group and new disjoint seeds. Every episode
uses the unadapted base policy. Halo then trains the first actions against final
episode rewards for three full-corpus updates; the third checkpoint is selected
in advance. Tied groups are audited before the stock trainer removes them. An
incomplete corpus or an entirely tied corpus cannot produce a training result.
No episodes are replaced.

The new profile is explicit in collection and pipeline records. Those records
bind the unchanged predecessor plan, stopped-run inventory, canonical task
assets and staged manifest. The old plan and its default command remain intact.
Run the new study inside the private job bootstrap with:

```bash
bash competition/rlvr/run_scaffolded_training.sh
```

The reservation remains 240 minutes on one H200. Phase limits remain ten minutes
for preparation, 180 for collection, forty for training and ten for finalization.
The launcher checks the cumulative ledger and reserves the entire timeout before
starting a job. At the current quoted rate the reservation costs at most
USD 19.999920. Startup time is included in the absolute job deadline.

The [original evaluation plan](eval_plan.json) keeps its tasks, seeds, budgets,
full reference-deck preflight and paired arm order. TopK and contour extraction
remain evaluation-only. The new
[training-selection sidecar](eval_training_selection.json) links that unchanged
evaluation to this separately declared training study. Evaluation imports the
final adapter and 29 immutable provenance files, including all sixteen episode
bindings, and runs through native Harbor:

```bash
bash competition/rlvr/run_scaffolded_eval.sh
```

This incomplete attempt produced no task-training or comparative evaluation
result. Its completed outcomes are diagnostic evidence for the recorded setup.
