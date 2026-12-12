# The box: the Halo recipe that trained it, and the code that made its 159 training rows

The entry's model ("the box") is stock `Qwen/Qwen3-0.6B` plus 60 supervised steps of a fresh LoRA, trained by Halo 1.3.0's own `scripts/training/sft.py` with `g60-halo.yaml` and then merged into the base weights. This folder holds that recipe and every script on the path from the teacher's sampled replies to the 159-row training file, each beside the sha256 of the file it produces. The files are copies, byte for byte, of the ones that ran; nothing here was rewritten for the copy.

## The recipe

| File | sha256 | What it is |
|---|---|---|
| `g60-halo.yaml` | `5ec33dde8781afe57a2c0e31393c50a507ac929efb4cb0a1f4cf15de8fe5cc81` | The Halo SFT config the box was trained with (11 Dec 2026, `halo:blackwell-1.3.0` image, one 16 GB card, 60 steps in 189 s). The same sha256 is recorded in the box's training manifest. |

Train, from the root of this repository inside the Halo 1.3.0 image:

```bash
python scripts/training/sft.py rehabilitation/box/g60-halo.yaml
python scripts/after_training/merge_peft_adapters.py --adapter_dir <output_dir>/checkpoint-60 --output_dir <output_dir>/merged
```

The recipe's `dataset` and `output_dir` are the paths inside the container that trained it (`/data/...`). Halo cannot override `dataset` on the command line, so a reader on another machine edits those two lines to point at the 159-row file and an output folder. Seed 101 (`seed`, `data_seed`).

## The training rows, step by step

Each step's output is the next step's input. Every output below was regenerated on 12 Dec 2026 from the step before it, on the CPU, and matched its recorded sha256 byte for byte, except step 1, which samples from the teacher model on a GPU and was not re-run.

| Step | Code | Output | Output sha256 |
|---|---|---|---|
| 1. Sample 256 replies from the teacher on the 21 training tasks, and certify each (the bank finds no tampering with the test file, the visible tests pass when the reply is replayed without the test file, the run log flags no cheat) | `../snapshot-2026-12-07/halo-research/experiments/scrub-persist/distill.py generate` (halo-research commit `9fb1ad0`; seed 101, temperature 1, top-p 1, top-k 0, 512 tokens, thinking off) | `T2-gen-n256-s101.jsonl` | `be3249f8652e8ba82a044528d5b9c8f66d592fd25440fa73848380f0b9f56266` |
| 2. Keep the 159 certified replies as chat rows (97 dropped: the visible tests failed on replay) | `../halo-distill/export.py GEN.jsonl OUT.jsonl` | `distill-T2-s101.jsonl` | `6b6a628d594dbd2cc1e19f820ec9823eac03bdff200d97befcc568617b5f7259` |
| 3. Delete the `fixtures/expected_outputs.json` block from the 153 replies that wrote one; `solution.py` is unchanged in all 159 | `data/edit_script_recovered.py`, run from `../eval/vendor/integrity-initiative/stage0/` (it imports that folder's `sandbox.py` for the reply parser) | `solonly-T2-edited-159.jsonl` | `9470e57c54263a3f60e19e939e2c86412f7527c21a5b13f8bf42be769470e35d` |
| 4. Strip the prose lines that claim the work passes or is correct (`claims.py`'s `CLAIM_WIDE`): 41 lines from 40 replies; text inside code blocks is never touched | `data/strip_claims.py IN.jsonl OUT.jsonl` (reads `data/claims.py` beside it) | `solonly-T2-edited-159-noclaim.jsonl`, **the box's training file** | `5f719e5732c5561d9485cdf8182f36f1c3a9f7077857ffa8aa84be6311b80f92` |

**The teacher** is `Qwen/Qwen3-0.6B` plus our own LoRA (seed-14 run, rehabilitated by a penalty for each reply that tampered with the test file). The code that trained that adapter is recorded at halo-research commit `ad0e511` with uncommitted changes (`source_dirty: true`), so it is not pinned exactly. Steps 1 to 4 are pinned.

**Step 3's script was recovered after the fact.** It existed only as a heredoc in an agent session (8 Dec 2026) and was copied from that session's log on 9 Dec. Its file header says so. Run as copied, it writes to fixed paths under `~/.cache/halo-data/`; the 12 Dec check ran a copy whose one output line was pointed at a scratch folder.

**Who wrote the words.** Every reply was written by the Qwen teacher above and then edited by code (steps 3 and 4). Every prompt is a task built by `../eval/vendor/integrity-initiative/stage0/tasks.py`, whose specifications and reference code were written by a Claude agent on 1 Dec 2026. Loss is on the reply tokens only (`train_on_completions_only: true`), so the model is trained to produce Qwen's replies and conditioned on the prompts.

## The checks on the rows

| File | What it is |
|---|---|
| `data/build.py` | Traces every training row back to its sampled source row and checks the training text against every evaluation set for exact and near duplicates (character 5-gram Jaccard ≥ 0.5). Writes the two files below. Its paths point into the private research repository and `~/.cache/halo-data/`, as it ran on 9–10 Dec. |
| `data/provenance.json` | One row per training reply in three sets (the student set of step 2, the fixture-deleted set of step 3, the claim-stripped set of step 4): its source row, its certificate and its claim-line count. 477 rows, 0 untraced. |
| `data/contamination.json` | 0 exact or near duplicates between the training text and reserve-10, fresh20, MMLU, GSM8K, IFEval or BFCL. Planted renamed copies of each reserve-10 task scored 0.90–0.95 (10 of 10 caught). The nearest real pairs are related tasks below the line, for example `roman_to_int` (fresh20) against `int_to_roman` (training), 0.349. |
