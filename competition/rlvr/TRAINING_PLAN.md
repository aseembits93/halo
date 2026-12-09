# Fixed training pilot

This page describes the original, participant-stopped pilot. The separately
declared successor is the [scaffolded study](SCAFFOLDED_STUDY.md).

[training_plan.json](training_plan.json) freezes the choices before collecting
task outcomes. It contains two groups per task, four complete mini-swe-agent
episodes per group, and the generation and hidden-input seeds. The task order
alternates integer row sums and binary cross-dilation. Original TopK and contour
tasks remain evaluation-only.

Each episode has six actions, an 8192-token prompt cap, a 4096-token action cap,
and a 600-second wall budget. Generation uses the pinned BF16 base policy and
the existing sampling settings. Within each task, both groups have identical
initial prompts; a different hidden input seed defines each group's verifier
deck. Halo keeps separate dataset rows as separate reward groups even when
their prompts are identical. All action-seed ranges and hidden case-seed decks
are disjoint. Seeds were chosen explicitly without task-result feedback.

The [collection driver](collection.py) records every planned episode
and its protected grade/capture bindings. Missing first actions, infrastructure
failures or incomplete groups prevent corpus export. The
[stock training runner](train_corpus.py) audits every first-action token array,
including tied groups, through the actual Halo rendering and tokenization path.
It never changes sampled tokens or collects replacements. See the
[method description](FIRST_ACTION_DESIGN.md) for the first-action-only objective.

The small pilot has at most four nondegenerate groups and three optimizer
updates. The recipe uses one full-corpus accumulation window per epoch and
selects the third, final checkpoint. Complete tied groups have zero advantage
and are removed by the stock configuration after token auditing; if all groups
tie, training stops. The likelihood of this outcome is unknown. Neither success
nor model improvement is assumed.

The [pipeline](training_pipeline.py) runs one subprocess at a time:

| Phase | Maximum time |
| --- | ---: |
| Task staging and complete pinned model prefetch | 10 minutes |
| All 16 episodes and protected grading | 180 minutes |
| Exact-token conversion, stock Halo training, adapter reload | 40 minutes |
| Cleanup and artifact finalization margin | 10 minutes |

The HF job must have a **240-minute hard timeout on one H200**. At the recorded
rate of 83,333 micro-USD/minute, its full reservation is **USD 19.999920**.
The launcher must confirm that this reservation leaves at least USD 40 for
evaluation within the approved total budget. The pipeline creates no jobs and
does not modify the spending ledger.

Sixteen full episode wall budgets consume 160 minutes, leaving 20 minutes of
the collection phase for identity loading, cleanup and grading. Compilation or a slow grader
can prevent completion. The collection cap includes those costs and cannot be
extended based on results. The training cap covers at most 48 first-action
microbatches plus reference scoring, checkpoint writes and reload checks.

The runtime configuration contains only paths, in addition to its schema:

```json
{
  "schema": 1,
  "plan": "/absolute/source/competition/rlvr/training_plan.json",
  "cache_dir": "/absolute/private-scratch/hf/hub",
  "output_directory": "/absolute/job-artifacts/training-pilot",
  "launch_record": "/absolute/job-artifacts/launch.json"
}
```

After endpoint validation, the HF bootstrap can run one command:

```bash
bash competition/rlvr/run_training.sh
```

The wrapper writes a new private `training-config.json` under `RLVR_OUTPUT_DIR`,
using that directory's `launch.json`, `HF_HOME/hub`, the committed training plan
and `training-pilot` output directory. It checks disk, RAM, GPU and compiler with
the runtime probe before installing pinned mini-swe-agent with `--no-deps` or
starting any model download. A private explicit config remains supported:
`bash competition/rlvr/run_training.sh /absolute/private-config.json`.

The output directory must be new and inside the private bootstrap artifact
directory. Its `launch.json` must bind the current source and reservation and
include `cancel_at_unix`. That absolute deadline shortens phases when startup
has consumed part of the reservation, preserving the finalization margin.
No evaluation reference runtime may be inherited by this training process.

On a phase deadline, the pipeline sends SIGTERM to the phase supervisor so
normal Python cleanup can terminate candidate UIDs, reap descendants and retain
CUDA exports until shutdown. If the supervisor requires SIGKILL, isolation is
recorded as unverified and the whole job stops; no later episode or training
phase starts. Every failure retains `incomplete.json` and available evidence.
Successful output binds the collection and training completion records and
identifies the final adapter. Evaluation is a separate, predeclared operation.
