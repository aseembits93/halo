# Corrected scaffolded study

The first scaffolded attempt stopped because its instructions named a file the
harness did not provide. They promised `starter.py`, while the harness placed
the same unfinished source in `submission.py`. One episode tried to copy the
missing file twice. The [archive](artifacts/scaffolded-attempt-1/source.json)
preserves five completed episodes, all with reward zero, and a partial sixth.
The assistant stopped the job for this setup defect. The remaining outcomes are
unmeasured, and no training update ran.

[training_plan_corrected.json](training_plan_corrected.json) declares a separate
`scaffolded-v2` study with sixteen new generation seeds. Its `supersedes` record
binds the stopped attempt's plan, source revision and immutable archive. It
also retains the original user-stopped pilot's predecessor record. No sampled
episode is reused or replaced.

The corrected instructions name the actual `submission.py` file and include
its exact unfinished source. Staging appends those bytes from the existing
starter asset, so the prompt and workspace cannot acquire different copies.
The build, bindings, allocation and stream launch remain supplied; the kernel
still writes an incorrect sentinel. No solution, trusted fixture or hidden
case is included. Giving the starter before the first action also lets the
action trained by Halo edit the kernel immediately.

The affine-transform and row-total contracts, hidden cases, CPU references,
graded rewards and unfinished starters are unchanged from
[scaffolded-v1](SCAFFOLDED_STUDY.md). Both profiles retain the same model,
sampling settings, six-action and token budgets, and first-action objective.
Four fixed groups use the unadapted base policy; stock Halo offline GRPO then
performs three full-corpus updates. Final checkpoint 3 is selected in advance.
An incomplete corpus, missing first action, token mismatch or entirely tied
corpus still stops training.

Before sampling, the corrected preparation checks both complete initial
prompts with the pinned tokenizer. Each must fit the unchanged 8,192-token
prompt limit without truncation. Staging and worker-handoff tests also compare
the embedded source with the actual prefilled workspace file. The next image
validation exercises real anonymous base-model setup and this prompt check,
then runs the conventions and competition CPU suites. Validation is pending.

Inside the private HF Jobs bootstrap, the commands are:

```bash
bash competition/rlvr/run_corrected_training.sh
bash competition/rlvr/run_corrected_eval.sh
```

The training reservation remains one H200 for at most 240 minutes, costing at
most USD 19.999920 at the recorded rate. The launcher reserves the full timeout
against the cumulative budget before launch. All fourteen terminal jobs so far
have a recorded compute-cost upper estimate of USD 10.999956; this is not an
invoice. The user's total limit remains USD 75, including USD 5 reserve.

The [new selection sidecar](eval_training_selection_corrected.json) selects
only the corrected study's final checkpoint for the unchanged
[original evaluation](eval_plan.json). It retains both full original tasks,
three paired seeds, alternating base/trained order, complete reference checks
and equal episode budgets. The extra training scaffold is a disclosed prompt
difference between training and evaluation. Correcting it establishes neither
reward variation nor improvement on the harder held-out tasks.
