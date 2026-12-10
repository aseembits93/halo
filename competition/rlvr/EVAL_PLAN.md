# Fixed paired evaluation

The corrected study completed this protocol. [Results](RESULTS.md) report all
twelve trials, zero scores for both policies and the recorded failure modes.

[eval_plan.json](eval_plan.json) freezes three paired seeds—410001, 420001 and
430001—for each original task, TopK and contours. The plan precedes model-task
sampling. Each seed runs both the pinned BF16 base and the predeclared final
adapter, for **12 episodes**. The existing
[paired driver](paired_evaluation.py) alternates which arm runs first. Both
arms receive identical derived instructions, model/template settings, hardware,
seeds and episode budgets. The budget matches the
[training plan](TRAINING_PLAN.md): six actions, 8192 prompt tokens, 4096 action
tokens, a 600-second episode wall limit and 4000 observation characters.

The complete original correctness decks, timing protocol and family-balanced
reward are described in the [grader port plan](GRADER_PORT_PLAN.md). No cases
or trials are selected after observing results. Native Harbor owns each trial;
the protected verifier supplies rewards. The comparison includes every planned
base/trained pair and reports its paired differences and uncertainty. A failed
infrastructure check or missing trial prevents an aggregate result.

The explicit `run_scaffolded_eval.sh` mode selects the
[scaffolded successor](SCAFFOLDED_STUDY.md) through a separate
[training-selection sidecar](eval_training_selection.json). It keeps
`eval_plan.json` byte-identical and requires that study's 29 provenance files,
including all sixteen episode bindings. The default path below retains the
original pilot's eleven-file input contract.

[eval_pipeline.py](eval_pipeline.py) accepts only the third, final checkpoint
from the frozen stock-Halo training pilot. It verifies the bootstrap-staged
private input record through [eval_inputs.py](eval_inputs.py). Required files
must come from sibling `training/` and `collection/` directories under one
remote `runs/<training-reservation>/<pilot>/` root, at one immutable Hub revision,
with the following destination paths:

```text
training/plan.json
training/completed.json
training/selection-plan.json
training/predeclared.yaml
training/prepared/validation.json
training/prepared/training.yaml
training/prepared/groups.jsonl
training/prepared/checkpoints/checkpoint-3/adapter_config.json
training/prepared/checkpoints/checkpoint-3/adapter_model.safetensors
collection/plan.json
collection/evidence.json
```

The checks bind the actual adapter bytes, exact corpus and resolved recipe to
the completed three-update run, all 16 first-action audits and finite production
reload evidence. The embedded collection completion binds the plan, evidence
and corpus manifest hashes. Collection groups and budgets must exactly match the
committed training plan; all 16 task, generation-seed and input-seed tuples must
appear in order. Each first-action audit must match the collected episode and
action hashes. Previous absolute paths remain provenance; inference uses the
new private input root. These files are downloaded by the credential-owning
outer HF bootstrap. Child processes neither receive that credential nor fetch
private models or datasets.

Before any model episode, preparation downloads the complete public pinned
base snapshot, installs Harbor into its own private target, and calls the
existing reference installer for private trusted dependencies and the separate
read-only public OpenCV/NumPy target. It stages the original tasks with that
verified runtime manifest. Policy and Halo processes never put the private
reference or Harbor targets on their import path; each owner receives its
declared target. The full reference preflight must pass both complete decks and
their timing checks. A smoke-only report is insufficient.

| Phase | Maximum time |
| --- | ---: |
| Pinned model cache and isolated runtime preparation | 25 minutes |
| Full trusted reference preflight | 30 minutes |
| All 12 native Harbor episodes and protected grades | 235 minutes |
| Cleanup and artifact finalization margin | 10 minutes |

The job requires one H200 and a **300-minute provider timeout**, reserving
**USD 24.999900** at 83,333 micro-USD/minute. The launcher checks the remaining
approved budget before reserving it. Twelve full episode wall budgets consume
120 minutes, leaving at most 115 minutes of the paired phase for grading,
identity checks and cleanup. These are caps, not measured runtime guarantees.
The bootstrap's absolute cancellation deadline shortens phases after startup
and preserves the finalization margin. No runtime or budget is extended from
evaluation feedback.

The runtime configuration uses only paths, in addition to its schema:

```json
{
  "schema": 1,
  "plan": "/absolute/source/competition/rlvr/eval_plan.json",
  "input_record": "/absolute/job-artifacts/inputs.json",
  "cache_dir": "/absolute/private-scratch/hf/hub",
  "output_directory": "/absolute/job-artifacts/eval-pilot",
  "launch_record": "/absolute/job-artifacts/launch.json",
  "runtime_directory": "/absolute/private-scratch/evaluation-runtime",
  "public_python_target": "/tmp/halo-public-opencv"
}
```

Output, runtime and public-target directories must be new and separate. The
public target must be outside all protected roots; the others stay private.
After production endpoint validation, the HF bootstrap can run one command:

```bash
bash competition/rlvr/run_eval.sh
```

The wrapper creates a new root-owned `eval-config.json` with mode 0600 under
`RLVR_OUTPUT_DIR`. It uses that directory's launch/input records and `eval-pilot`
output, the committed evaluation plan, `HF_HOME/hub`, the `evaluation-runtime`
directory beside `HF_HOME`, and `/tmp/halo-public-opencv`. An explicit private
config remains supported: `bash competition/rlvr/run_eval.sh /absolute/private-eval-config.json`.

The runtime probe checks disk, RAM, GPU and compiler before model downloads or
the pinned mini-swe-agent 2.4.6 installation with `--no-deps`; shared Halo
dependencies are unchanged. The pipeline freezes
inputs before execution, preserves commands and logs, and binds final summary,
paired plan, full reference reports and training provenance by hash. Deadline
cancellation uses the same supervisor-first SIGTERM handling as training. Any
forced cleanup aborts the entire job. Failures retain `incomplete.json`, and no
retry, alternative checkpoint or partial comparison becomes the final result.
