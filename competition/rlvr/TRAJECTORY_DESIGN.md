# Trainer extension decision

The participant declined the proposed multi-turn trainer extension on
2026-12-07 and requested that Halo's trainer code remain unchanged.

The original proposal is preserved in private commit `e07ae584`. It proposed
new trajectory preprocessing and episode weights inside Halo's offline-GRPO
trainer. Those edits were not made.

The replacement is [first-action offline GRPO](FIRST_ACTION_DESIGN.md), using
Halo's existing grouped-completion format and trainer.
