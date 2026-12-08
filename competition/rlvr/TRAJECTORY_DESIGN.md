# Offline trajectory training design

Status: proposed; participant approval for the sensitive trainer changes is pending.
No trainer, dependency, image, checkpoint-layout or weight-sync change is included
in this document.

## Intended behavior

Real mini-swe-agent episodes supply sampled assistant actions, the exact tokenized
context used for each action, and one graded verifier reward per episode. Halo
computes group-relative advantages and owns the loss, backward pass, optimizer,
checkpointing and resume. Shell observations appear only in later prompts; they
never become prediction targets. Malformed assistant actions remain sampled
actions and participate in training.

This adapts the T4 experiment to Halo's **offline GRPO objective**. Halo provides
`prob_weighted` and `reinforce` objectives without PPO importance ratios. The
submission must describe that difference; the existing T4 optimizer and its
behavior-log-probability clipping are not Halo training.

The first supported protocol collects a fixed corpus from one frozen behavior
policy, then trains on it. The final checkpoint is selected by a predetermined
training schedule, before the held-out Harbor evaluation is opened. Iterative
collection from changing adapters is outside this first implementation.

## Input contract

Add an opt-in `dataset_format: tokenized_trajectories` field to
`OfflineGRPOConfig`. Its default preserves the existing prompt/completions
format. Each raw row contains a complete reward group. The following token IDs
are a synthetic schema example, not a model-generated training example:

```json
{
  "prompt": [{"role": "user", "content": "The task's initial instruction"}],
  "task_id": "training-task-001",
  "tokenizer_sha256": "<fingerprint of the tokenizer and chat template>",
  "behavior_model": "Qwen/Qwen2.5-Coder-7B-Instruct",
  "behavior_revision": "c03e6d358207e414f1eca0bb1891e29f1db0e242",
  "trajectories": [
    {
      "episode_id": "training-task-001-seed-1",
      "turns": [
        {"prompt_ids": [101, 102], "completion_ids": [103, 104]},
        {"prompt_ids": [101, 102, 103, 104, 105], "completion_ids": [106]}
      ]
    },
    {
      "episode_id": "training-task-001-seed-2",
      "turns": [
        {"prompt_ids": [101, 102], "completion_ids": [107, 108]}
      ]
    }
  ],
  "rewards": [0.4, 0.1]
}
```

`prompt` is retained for provenance and compatibility with the common dataset
loader. Training uses only the recorded per-turn token arrays. The corpus also
retains generation settings, seeds, harness version, grader identity, task
split, termination status and source hashes in its audit artifacts.

The tokenizer fingerprint covers the token-to-ID vocabulary, special tokens and
chat template. The trainer verifies it against the loaded tokenizer. Every token
must be an integer within that tokenizer's vocabulary. Booleans, empty contexts,
empty actions, empty episodes, missing turns, duplicate episode IDs, non-finite
rewards and mismatched episode/reward counts raise. Groups need at least two
episodes. Validation precedes optional removal of exactly tied reward groups.

The trajectory path never renders the recorded actions again, truncates their
IDs, appends EOS or invents a turn. Length caps are assertions: an oversized turn
raises. An action cut by the generation budget keeps exactly the sampled tokens.
A collection failure that produced no completed sampled turn makes its group
unusable and stops the collection for diagnosis; it is not silently dropped or
selectively replaced with a successful episode.

## Advantages and exact episode weighting

For group `g`, Halo calls `compute_group_advantages` once on its `G_g` episode
rewards. Every turn of episode `e` carries the resulting advantage `A_ge`.
Rewards must not be repeated per turn before computing advantages: that would
give longer episodes more influence over the reward baseline and variance.

Let `n_get` be an action's token count and `N_ge` the sum of sampled action tokens
in its episode. Expand each action to the ordinary tokenized prompt/completion
row, retaining the original group ID and actual episode count in `group_size`.
Add an explicit effective `row_weight`:

```text
row_weight_get = n_get / (G_g * N_ge)
L = sum_get(row_weight_get * mean_tokens(token_loss_get)) / sum_get(row_weight_get)
```

With `loss_type: grpo`, this is an equal mean over groups, an equal mean over
episodes in each group, and a token mean over each episode's sampled actions.
The KL term receives the same weighting. The existing `group_size` keeps its
meaning; it is not repurposed as a synthetic denominator.

The existing sampler shuffles individual rows. Arbitrary accumulation windows
would therefore undo exact episode weighting: in a one-row step the row's
weight cancels from numerator and denominator. The initial supported trajectory
mode requires all of the following:

- One process and one GPU; text-only rows; no DP, EP, TP, ETP, CP or PP.
- `loss_type: grpo`, `per_device_train_batch_size: 1`.
- `gradient_accumulation_steps` equals the entire **post-preprocessing** training
  row count, after any tied groups are removed. Each optimizer step sees the
  complete corpus exactly once. A mismatch raises before training.
- No streaming, presharded data, partial groups or unused rows. The shuffled
  order can change without changing which rows an optimizer step includes.
- An integer predetermined number of complete corpus passes. Training loss and
  adapter changes are measured; final Harbor scores do not select the pass.
- `generate_eval_examples: false` and no training-time evaluation split for the
  initial trajectory protocol. Held-out task evaluation runs separately.

This protocol is suitable for the small corpus affordable under the authorized
budget. Supporting many independent group updates efficiently would require a
separate group-preserving batch/accumulation design and further validation.

## Proposed changes

Sensitive paths requiring approval:

| Path | Change |
|---|---|
| `halo/trainers/grpo/offline/trajectory_rows.py` (new) | Validate grouped trajectories, verify tokenizer identity, compute episode advantages and expand exact action rows with weights. |
| `halo/trainers/grpo/offline/group_rows.py` | Dispatch explicitly to trajectory preprocessing when configured; retain the ordinary and image maps. |
| `halo/trainers/grpo/offline/offline_rules.py` | Refuse unsupported trajectory modes and incompatible options. |
| `halo/trainers/grpo/offline/trainer.py` | Apply trajectory gates, validate full-corpus accumulation, and pass optional row weights to loss and step normalization. |
| `halo/trainers/grpo/objective/offline_loss.py` | Accept optional explicit row weights in the numerator and normalizer; absent weights continue to mean `1/group_size`. |

Other changes:

| Path | Change |
|---|---|
| `halo/configs/grpo_offline.py` | Declare and validate the input-format choice. |
| `halo/data/collators/offline_grpo.py` | Carry explicit weights as floating tensors; reject batches mixing weighted and unweighted rows. |
| `scripts/training/grpo/offline.py` | Bypass chat rendering for tokenized trajectories; reject unsupported generation/template options before loading weights. |
| `agent-docs/training-methods/grpo/offline.md` | Document the input contract and supported trajectory protocol. |
| `agent-docs/reference/configuration-reference.md` | Document the new config field. |
| `tests/cpu/grpo/` and a registered one-GPU test under `tests/gpu/` | Verify input integrity, objective/accumulation equivalence, refusals and training/reload. |

The shared objective is used across the ordinary offline-GRPO model and
parallelism matrix. Its existing default branch must remain unchanged and pass
its regression suite. The new trajectory format is explicitly refused outside
the one-GPU path, so no distributed collective, model-family loader, kernel,
weight sync or checkpoint artifact layout changes are proposed. This core bridge
requires no dependency re-lock or image rebuild. Installing mini-swe-agent,
Harbor or verifier runtime dependencies is a separate integration decision.

## Reference policy, save and reload

Use Halo's existing PEFT/QLoRA support and a pinned base revision. If KL is enabled,
Halo scores the frozen base with the adapters disabled, on the same exact
prompt/action IDs. No second GPU or second resident base model is required.
The initial corpus comes from the base; any behavior log probabilities are
provenance only and are not mislabeled as importance ratios in this objective.

The standard Halo entry point builds the model and adapters, trains, and writes
its ordinary complete `checkpoint-N` directories. Resume uses the identical
corpus, tokenizer, configuration and base revision through
`resume_from_checkpoint`; it must restore optimizer state as well as adapters.
Do not pass an adapter directory as a new base-model path, or merge a trained
adapter into the base before calculating a purported frozen-base KL reference.

Inference reloads the original pinned base with the same precision/quantization
used for the base evaluation, then loads Halo's `adapter_model.safetensors` using
PEFT. Both base and trained Harbor runs use the same tokenizer, harness, task
instances, seeds, action/token/time budgets and grader. An optional merged export
uses Halo's existing merge tool and must be verified separately; it is not needed
to serve the adapter on one GPU. Private persistence records the source commit,
image identity, resolved config, corpus digest and checkpoint digest.

## Validation before reporting training

CPU tests in the Halo image cover:

- Exact token preservation, including contexts that drop old exchanges and
  completions that end at the generation cap without EOS.
- Advantages computed over episodes with unequal turn counts; tied and
  non-finite rewards; all malformed-input refusals listed above.
- Two unequal-length episodes split into different turn boundaries produce the
  same loss and gradient as the explicit episode-token formula. Verify both
  policy-gradient formulations and KL on/off.
- Halo's actual accumulation hook yields the same gradient for the whole batch
  and one-row microbatches; unsupported partial-corpus accumulation raises.
- Ordinary rows retain the existing losses and gradients, including the CPU
  CP/PP/DP objective regression tests. Unsupported trajectory modes fail before
  a model download or collective starts.
- A deliberately non-round-tripping tokenizer proves the tokenized format
  never calls chat rendering or text tokenization on recorded IDs.

A bounded one-H200 validation then uses the pinned Qwen2.5-Coder model and real
Halo entry point. It checks a finite nonzero gradient, changed adapter tensors,
unchanged frozen base, complete checkpoint creation, interrupted/resumed versus
uninterrupted training, and inference logits from a freshly reloaded adapter.
Synthetic diagnostic rows remain separate from task training data and results.
Run `ruff`, `pytest -m cpu tests/cpu/conventions`, and the affected CPU suite in
the same Halo image before reporting a training result.

Collection, Halo training and Harbor evaluation run serially on the single
authorized GPU. Each subprocess must exit and release CUDA allocations before
the next phase starts. All paid stages count toward the shared budget ledger.
