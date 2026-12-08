# Stock Halo first-action GRPO

The participant directed that Halo's trainer remain unchanged. The replacement
uses the existing offline-GRPO entry point, dataset schema, template override,
loss, optimizer and checkpoint machinery. Implementation is in
[first_action.py](first_action.py), [qwen_action.jinja](qwen_action.jinja) and the
[Qwen recipe](../../examples/grpo/offline/qwen2/offline-grpo-qwen2.5-coder-cuda.yaml).
Exact-token handling, synthetic stock training/resume and the protected training
grader passed [validation](VALIDATION.md). Task fine-tuning remains unmeasured.

## Training scope

For each training task, collect complete mini-swe-agent episodes from the pinned
base policy. The protected verifier grades each final submitted artifact. Only
that episode's **first sampled assistant action** becomes a training completion;
its reward is the final episode grade. Observations and later actions remain in
the audit trajectory. They receive no training loss.

This assigns delayed reward to initial coding decisions. Later stochastic
actions add reward noise, and an initial file-inspection command can receive
credit for subsequent work. The loss does not optimize every action in the
trajectory. Shared parameters can still change later behavior, which the final
complete-agent Harbor evaluation measures.

Halo computes advantages over episodes sharing their initial prompt. Its stock
`grpo` reduction counts each first action equally regardless of token length.
The generated YAML accumulates the whole retained corpus into each optimizer
step, preserving equal group weighting despite individual-row shuffling.
This recipe uses one GPU; rollout inference, tool execution, training and
evaluation run serially under the same job budget.
Exactly tied groups remain in the published raw dataset and Halo drops them
under the configured `drop_degenerate_groups: true`. A corpus with no reward
variance is refused.

## Exact token boundaries

The default Qwen template renders a standalone training prompt without the
assistant header. Halo would put that unsampled header into the completion;
a post-EOS template newline can also become an extra target. The submission's
text-only template uses Halo's supported `chat_template` and
`force_chat_template` fields to resolve both boundaries.

A user-ending prompt always emits the assistant header. An ordinary historical
assistant message receives its normal turn delimiter and newline. Only a final
dataset assistant message marked `sampled_completion: true` emits its content
verbatim without adding an EOS or newline. The marker never appears in a live
agent history. A pinned-tokenizer probe checks that initial and intermediate
live prompts equal the original Qwen template's generation prompts.

The converter decodes recorded first-action IDs with special tokens retained and
cleanup disabled, then calls Halo's unmodified `render_offline_grpo_row` and
`tokenize_offline_grpo_rows`. Their resulting prompt and completion arrays must
exactly match the sampled arrays. Original message context, model revision,
tokenizer fingerprint, policy identity, command text, seeds and caps are checked.
The completed JSONL is read through `load_script_datasets` and checked again,
including preservation of the dataset-only message marker.

Generation uses Halo's resolved EOS set. An EOS-stopped action retains its
sampled terminator. A length-stopped action must exactly fill the same completion
cap used by training; the stock cap then discards any EOS Halo appends. Prompts
must already fit their cap. The converter does not truncate or repair evidence.

A decode/re-encode mismatch stops preparation. Noncanonical token segmentations
or incomplete Unicode bytes can cause such a mismatch. The pipeline must not
silently drop a losing episode or selectively regenerate it to pass this check.

## Input and commands

The input manifest points to completed `episode.json` files. Each episode needs
its sibling `action-000.json`, which contains the original initial messages:

```json
{"schema":1,"split":"train","groups":[{"task_id":"training-task-001","episodes":[{"path":"episode-1/episode.json","reward":0.4},{"path":"episode-2/episode.json","reward":0.1}]}]}
```

The generated dataset uses the ordinary `prompt`, `completions` and `rewards`
columns. Source hashes and exact-token checks are written to `validation.json`.
Run all commands inside the Halo image, from the staged checkout, with scratch
paths on the verified large volume:

```bash
python -m competition.rlvr.first_action --probe-tokenizer --output /scratch/tokenizer-probe
python -m competition.rlvr.first_action --manifest /scratch/episodes.json --output /scratch/prepared
python scripts/training/grpo/offline.py /scratch/prepared/training.yaml
```

The repository YAML is a recipe template; preparation fills its dataset,
checkpoint and full-corpus accumulation paths. It uses BF16 LoRA, rank 8 on
`q_proj` and `v_proj`, the pinned Qwen2.5-Coder base, and Halo's stock REINFORCE
form with base-policy KL. This is offline GRPO without the T4 trainer's PPO
importance ratios. The final pass count is fixed before held-out evaluation.

Resume uses Halo's ordinary complete checkpoints and the same corpus/config.
Inference loads the original pinned BF16 base and Halo's PEFT adapter. Base and
trained evaluations use the same template, harness, task instances, seeds,
budgets, precision and grader. A synthetic tokenizer probe is a compatibility
check, not task training or an evaluation result.

## Validation

CPU tests use a local byte-level tokenizer without network access. They cover
EOS and length stops, malformed actions, excluded later actions, changed
headers/suffixes, decoding mismatch, evidence-file disagreement, policy/cap
mismatch, stock JSONL loading, tied-group accumulation counts and parsing the
generated recipe with the stock entry point's four argument dataclasses. The pinned
Qwen tokenizer probe runs separately in the GPU job. A bounded Halo training
smoke must also show finite nonzero gradients, changed adapters, complete save,
resume and inference reload before a training result is reported.

A future stock-only extension could branch continuations from identical saved
intermediate workspaces and contexts. Each fixed state would become a standard
Halo group, training its first subsequent action from final continuation reward.
It needs verified state snapshots and additional rollout budget. Unrelated later
turns cannot be grouped as if they shared one prompt.
