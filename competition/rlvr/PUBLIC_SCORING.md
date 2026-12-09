# Public single-model scoring

[`public_score.py`](public_score.py) downloads public models and prepares the
runtime for [`score_model.py`](score_model.py). It runs the original two evaluation tasks
with all three frozen seeds and the existing protected mini-swe-agent/Harbor
runner. It does not select checkpoints, train, launch paid jobs, request tokens,
or upload anything.

The proposed adapter repository is
`codecodes123/halo-cuda-first-action-qwen2.5-coder-7b`. It has **not been published
or assigned a release revision**. The adapter command below is a template until
the actual trained artifact is published. No fresh-image end-to-end scoring
result is claimed yet.

## Runtime patch, once per fresh container

Use the public image `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, matching this
submission's unchanged `base_commit`, on one otherwise idle H200. Run as root
with Python 3.12, sufficient scratch space, and the existing DAC/seccomp
candidate boundary supported by the host. Do not overlay another Python
environment or upgrade Halo, Torch, Transformers, PEFT, or CUDA packages.

Place the checkout beneath a root-owned mode-0700 directory before running it.
The example assumes the checkout is `/scratch/halo-score-work/halo` and its
parent is mode 0700. All generated files stay outside the checkout. The separate
public OpenCV target needs searchable root-owned ancestors, so it cannot sit
under the private work directory.

From that checkout, apply this explicit runtime patch:

```bash
python -m competition.rlvr.public_score provision \
  --runtime-root /scratch/halo-score-work/runtime \
  --public-python-target /tmp/halo-score-opencv
```

Both target paths must be new. Provisioning installs `mini-swe-agent==2.4.6`
with `--no-deps --break-system-packages` (the NGC image's system Python requires
the explicit PEP 668 override), the complete pinned Harbor closure into its separate target,
and the existing hash-checked reference/OpenCV wheel targets. Harbor and
reference targets never enter the model interpreter's import path. It refuses
any image-distribution change other than adding the declared mini package.
It needs no restart, rebuild, login, or repository credential. A failed patch
leaves logs and `incomplete.json`; it never marks the runtime ready.

`runtime/runtime.json` binds the resulting image inventory, source/task/recipe
hashes, dependency manifest, and exact target paths. Scoring checks these again
before use. Do not move targets or modify the checkout after provisioning.
Provisioning has a 1,500-second preparation allowance, with bounded process
cleanup on failure. It does not run evaluation or report a model score.

The current [Post-training instructions](https://whitecircle.notion.site/426c3dbe9790812fb3bdc4af48a98549#426c3dbe979081cf9bd9f9d50eece257)
permit an image patch applied without a restart or rebuild. The general
reproduce-command instructions still say "installs nothing." These are separate
commands: the explicit patch installs the runtime additions; the scoring
command below installs nothing. This documents the interpretation and does
not claim that fresh-image validation or final submission requirements have
already been satisfied.

## One scoring command per model

Score the pinned base model:

```bash
python -m competition.rlvr.public_score score \
  --runtime /scratch/halo-score-work/runtime/runtime.json \
  --model Qwen/Qwen2.5-Coder-7B-Instruct \
  --output /scratch/halo-score-work/base-score
```

`--model base` is equivalent. The base revision is always
`c03e6d358207e414f1eca0bb1891e29f1db0e242`; a different revision is refused.

After the actual adapter is public, replace `ADAPTER_COMMIT_SHA` with its exact
40-character immutable Hub commit and use a fresh output directory:

```bash
python -m competition.rlvr.public_score score \
  --runtime /scratch/halo-score-work/runtime/runtime.json \
  --model codecodes123/halo-cuda-first-action-qwen2.5-coder-7b \
  --revision ADAPTER_COMMIT_SHA \
  --output /scratch/halo-score-work/trained-score
```

Branch names and mutable revisions are refused. Every Hub request uses
`token=False`; a private or gated adapter fails without an authentication
fallback. The base uses the complete pinned snapshot required by the existing
offline inference worker. Only `adapter_config.json` and
`adapter_model.safetensors` are downloaded from the adapter repository. Their
sizes, available LFS digests, config, tensor inventory and shapes are checked
against the pinned base and stock training recipe, then both files are hashed.
No adapter code or pickle weights are loaded, and the adapter config is never
rewritten. These checks verify the adapter's structure and recipe. The final
release must also bind the real selected checkpoint to its published commit.

Each invocation retrieves model data in a fresh trusted download process with
a clean online environment, so caller credentials, alternate Hub endpoints and
offline flags cannot affect retrieval. Downloads have a 1,500-second preparation
allowance and preserve `download.log` on failure. Every request still passes
`token=False` explicitly. The command saves its public model revision, adapter
hashes and private scoring config under `runtime/requests/<id>/`, then replaces
its process with the existing install-free `score_model` command in a credential-free, offline
environment. Public model downloads precede that scorer's deadline. An
incomplete download produces no score. The actual scoring phase retains the
unchanged 16,500-second allowance and existing bounded termination cleanup.

## Unchanged evaluation and evidence

The scorer accepts no task, seed, reward, generation, or budget overrides. It
uses both full original task decks, `family-balanced-v1`, seeds `410001`,
`420001`, `430001`, six actions, 8,192 prompt tokens, 4,096 generated tokens,
600 seconds per episode, temperature 0.8, top-p 1 and top-k 0. Every invocation
first runs all reference smoke checks, the public import check, both full
reference correctness decks and the original timing workloads.

Only after all six model episodes finish does `OUTPUT/summary.json` report the
mean of the two task means. The output also retains the frozen identity,
schedule, Harbor trials, captured submissions and protected grading records.
Scoring failures exit nonzero and preserve `incomplete.json`, with no partial score or
replacement episode. See [the scorer's evidence contract](SCORING_REPRODUCTION.md).
Independent single-model scores do not replace the frozen paired study or
constitute a measured paired improvement.

For fresh-image validation, start with empty target directories and no Hub
credentials, run the provisioning command, then the complete base scoring
command. Repeat the same score command with the published selected adapter and
its real immutable revision. Preserve provisioning logs, `runtime.json`, each
request's download/config evidence, and each complete score output. A package
install check or reference smoke check alone is insufficient. These validation
runs require separately budgeted GPU time; this front end never starts a job.
