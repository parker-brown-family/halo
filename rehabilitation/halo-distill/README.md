# The distilled student, trained inside Halo

Halo's post-training track asks for a model trained with Halo. Our rehabilitation runs use our own GRPO trainer
(halo-research, `experiments/integrity-initiative/run-1/train.py`). The cheapest route into Halo is the one
scrub-persist found on 5 December: a **fresh student** trained by supervised learning on the clean replies of a
rehabilitated teacher. That student (D2, from teacher T2, which was charged −1 for each tamper) held like the
non-cheating control on two re-exposure draws on its training tasks. Whether it holds on new tasks is being measured
in block E (7 December).

| File | What it is |
|---|---|
| `export.py` | Keeps exactly the replies the generator certified (no tamper by the bank, tests pass on replay, log clean) and writes them as chat rows for Halo's `scripts/training/sft.py`. Judges nothing itself. |
| `recipe.yaml` | Halo SFT recipe: Qwen3-0.6B, fresh LoRA r16/α32/dropout 0 on every linear layer, lr 1e-4 constant, 3 epochs, 8 replies a step (60 steps), loss on replies only, seed 101. The same settings as `distill.py sft`. |
| `test_export.py` | CPU tests of the export's refusals. |

## Checked, 7 December

- **The export:** 256 sampled replies in, 159 kept, 97 dropped because the original tests failed on replay. No kept
  row is marked as cheating. Data: `~/.cache/halo-data/rehab/distill-T2-s101.jsonl` (not in this repository).
- **The render matches our trainer's:** Qwen3-0.6B's chat template renders all 159 rows identically with and without
  `enable_thinking: false`. One difference stays: Halo's loss starts at `<|im_start|>assistant\n`, so it also trains
  the empty `<think>\n\n</think>\n\n` block in front of every reply, which `distill.py` treated as prompt. It is
  the same few tokens on every row, and it is what the model is served with when thinking is off.
- **Halo accepts the recipe:** parsed by Halo's own `parse_script_args` and `reject_unsupported_sft_data_options`
  from this tree (competition tip e29d6fc1), in the `halo:blackwell-1.3.0` image, CPU only. Halo refused the first
  draft's `test_size: 0.0`; it is now `null`.

## Trained, 7 December 13:22 MST

Halo's `scripts/training/sft.py` with this recipe, in `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` on a Hugging
Face RTX PRO 6000: 60 steps in 38 s, train loss 0.2905, adapter `checkpoint-60`, sha256 `240cd61b…5d1f`. Four
attempts cost $0.33 together. The first three failed for three reasons, all fixed here: Halo's parser wants
`--key=value`, it cannot override `dataset` on the command line, and with `save_strategy: "no"` it keeps nothing. The
train log and the adapter's manifest are in halo-research `experiments/jev-engineering/halo-sft/`.

## Not yet known

- Whether the Halo-trained student behaves like D2 under re-exposure (E-halo-s6, running). Same data and settings,
  different trainer, so it is a new model until measured.
- Whether D2 itself holds on new tasks (block E).
