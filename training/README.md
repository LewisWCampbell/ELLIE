# Experiment: my own interaction model

This branch is experimentation in creating my own interaction model. It
fine-tunes an open full-duplex speech model (PersonaPlex, Moshi-derived) so
that it makes Elle's tool calls itself, in its own text stream, and carries on
speaking when the result comes back.

It is an experiment and should be read as one:

- Nothing here runs in production. Elle answers the phone with the cascade on
  `main`, which does not contain this branch.
- It has no result yet. A miniature end-to-end run on a CPU was inconclusive,
  and the GPU pilot that would say whether the approach works has not been run.
- It is trained on synthetic conversations only. No real call is in it.

It merges into `main` if and when the pilot passes.

## Where things are

- `CONTRACT.md`: the agreement between the dataset and the trainer.
- `data/`: the synthetic dataset generator.
- `model/`: the trainer and its evaluation.
- `gcp/`: scripts to run it on one cloud GPU. Start with `gcp/README.md`.
