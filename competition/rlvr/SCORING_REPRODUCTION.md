# Standalone private model scoring

The [public front end](PUBLIC_SCORING.md) adds explicit runtime provisioning
and anonymous pinned model downloads before invoking this unchanged scorer.
Its full fresh-image validation remains pending.

`python -m competition.rlvr.score_model --config /absolute/private-score.json`
scores either the pinned base model or one explicitly selected local adapter. It
does not install packages, download models, request credentials, upload results,
or use an HF Jobs launch record or budget ledger. Missing dependencies or an
incomplete offline model snapshot are errors.

This is a separate single-model scoring entry point. It does not replace or
change the frozen twelve-episode base-versus-trained study in
[`eval_plan.json`](eval_plan.json) and [`EVAL_PLAN.md`](EVAL_PLAN.md). No measured
model-quality result or fresh-image reproduction is claimed here. Production
endpoint readiness gates remain in force.

## Existing runtime required

Run as root in the pinned Hopper Halo image, on one otherwise idle H200, with
the protected process boundary supported. The scorer enforces the existing
runtime probe on both output and cache storage before reference or model work,
and saves both reports in `runtime-probe.json`. Any reported disk, RAM, GPU, or
compiler preflight failure aborts scoring. The following must already exist;
the score command never provisions them:

- The complete offline snapshot of `Qwen/Qwen2.5-Coder-7B-Instruct` at revision
  `c03e6d358207e414f1eca0bb1891e29f1db0e242`, in the configured Hub cache.
- `mini-swe-agent==2.4.6` in the policy interpreter, without replacing Halo's
  Torch, model, or training distributions.
- An isolated Harbor target matching every distribution in
  [`harbor-requirements.txt`](harbor-requirements.txt). It enters only the native
  Harbor process's Python path, never the model interpreter's path.
- The verified private FlashInfer/reference target, private JIT workspace, and
  separate immutable public OpenCV/NumPy target described by an existing
  `reference_runtime` manifest. The loader validates versions, providers,
  ownership, and permissions. Only the public target enters candidate imports.

The scorer stages both canonical original tasks from this checkout into its
fresh `output_directory/tasks`, using `staging.stage_tasks` with that exact
reference manifest. This copies source/task data; it does not install runtime
dependencies. Caller-supplied task packages are refused. The complete inventory,
hashes, and derived runtime instructions are then verified through the paired
evaluator's checks.

The checkout, model cache, reference manifest, Harbor target,
adapter, and output parent need root-owned mode-0700 protection. Output must be
a new canonical absolute directory outside the repository, separate from all
inputs and `/tmp/halo-agent-workspace`. The public OpenCV/NumPy target remains
root-owned and read-only outside those private roots. Use fresh output for each
invocation; a failed invocation is never resumed or silently retried.

The configuration is an existing root-owned mode-0600 JSON file. A base-model
example, with paths replaced by actual canonical locations, is:

```json
{
  "schema": 1,
  "cache_dir": "/scratch/private/hf/hub",
  "adapter": null,
  "adapter_sha256": {},
  "harbor_target": "/scratch/private/runtime/harbor",
  "reference_manifest": "/scratch/private/reference-runtime.json",
  "output_directory": "/scratch/private/base-score"
}
```

To score the selected trained model, use its local adapter directory and the
previously recorded SHA-256 values for both `adapter_config.json` and
`adapter_model.safetensors` in `adapter_sha256`. Select a different fresh output
directory. The command does not choose checkpoints or search over adapters.

## Score and evidence

The task decks, seeds `410001`, `420001`, `430001`, and episode settings come
only from the committed evaluation plan. Each task gets all three seeds: six
serial episodes of the real mini-swe agent and native Harbor, with six actions,
8192 prompt tokens, 4096 action tokens, a 600-second episode budget, temperature
0.8, top-p 1, and top-k 0. Protected verification uses the same full original
correctness decks, reference timing, and `family-balanced-v1` accounting as the
paired study.

Every invocation first completes the trusted reference smoke checks, public
self-test import check, both full reference decks, and reference timing checks.
It then freezes the selected model identity, adapter hashes, source and task
artifacts, dependency records, and six-entry schedule. It verifies these before
and after each trial. Saved Harbor results, episodes, captured submissions, and
protected reports must agree. The summary averages each task's three scores and
then averages the two task means. It is a single-model score, not a measured
paired improvement or confidence interval.

`summary.json` is written only after all six episodes and their protected
records are complete. Failures preserve evidence in `incomplete.json` and exit
nonzero without a partial score. The fixed overall allowance is 16,500 seconds
(the committed 30-minute reference, 235-minute evaluation, and 10-minute
finalization allowances). Expiry interrupts the active supervisor and lets the
existing bounded cleanup blocks run; it does not generate replacement seeds or
fabricate zero rewards for infrastructure failures. SIGTERM follows the same
graceful cleanup path.

## Final-submission reproduction remains unresolved

[`AGENTS.md`](../../AGENTS.md#the-reproduce-command) says `run.command` runs from
a clean checkout on the public Halo image, works on unmodified `base_commit`,
needs no token, uploads nothing, writes outside the repository, and **"installs
nothing."** Section 2 of [`submission.yaml`](../submission.yaml) excludes
retraining and evaluating a model from its 30-minute budget; that wording does
not explicitly create an installation exception. Its separate
`finetune.eval_command` scores the base and trained models with three seeds.
We conservatively apply the no-install requirement to that scoring command too.

The current [post-training instructions](https://whitecircle.notion.site/426c3dbe9790812fb3bdc4af48a98549#426c3dbe979081cf9bd9f9d50eece257)
allow a public-image patch that requires no restart or rebuild. The public
front end documents that patch separately from scoring; its score command
installs nothing. A pre-provisioned private runtime alone does not establish
fresh-image reproduction. The real mini/Harbor harness, reference parity and
fixed evaluation remain required.

A distinct possible `run.command` can use stock Halo's offline training script
over a frozen public corpus and resolved recipe, without mini, Harbor, or the
reference runtimes. That path still needs actual corpus/model publication,
token-free retrieval, and fresh-clone validation on both commits. This scorer
is not that base-compatible command. Final manifest commands, eligibility,
measured results, and publication remain pending; this file supplies no
authorization to publish.
