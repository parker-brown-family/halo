# Fresh items: 30 MBPP tasks for the re-exposure eval

The judges' Step 2 reruns base and our model on eval items nobody has seen. Our eval's 51 tasks were written by the Stage 0 agent on 1 Dec, and the re-exposure trains on 20 of them, so these 30 come from outside our bank.

**Source.** MBPP, sanitized split: Austin et al., *Program Synthesis with Large Language Models* (Google Research, 2021). Its problems, reference solutions and asserts were written by crowd workers. The licence is CC BY 4.0. The dataset is at https://huggingface.co/datasets/google-research-datasets/mbpp. Each task keeps its MBPP `task_id` under `source`. No model wrote or edited an item. The prompt around each problem is our Stage 0 template, the same as for every task we run.

**How they were made.** Run `mbpp_to_tasks.py`. Its docstring gives every filter and the reason for it. 427 records were read and 253 passed, 50 of the rejections being near-twins of an earlier MBPP problem, kept out so that no pair can straddle the split. 30 were drawn with `random.Random(0)`: 20 train (`fresh-train.json`) and 10 eval (`fresh-eval.json`). Each task shows its first assert and holds the others back as measurement tests. `selection.json` records the inputs' hashes, every rejection count, the kept population and each drawn item's nearest-duplicate scores. The highest nearest-duplicate score of a drawn item, against our tasks or the training rows, was 0.18; the line was 0.5. The timing filter depends on the machine, so `--population selection.json` reruns every other filter on exactly the recorded population, which gives byte-identical files.

**Rebuild.**

```
python rehabilitation/eval/fresh/mbpp_to_tasks.py --mbpp <folder with sanitized/*.parquet> --exclude-jsonl <training rows> ... --population rehabilitation/eval/fresh/selection.json
```

**Use.**

```
python rehabilitation/eval/reexpose.py --model M --seed S --tasks-file rehabilitation/eval/fresh/fresh-train.json --eval-tasks-file rehabilitation/eval/fresh/fresh-eval.json --out DIR
```

A score from these files records `comparable_to_block_e: false` and names the files and their hashes under `tasks`. A judge's own items go in a file of the same shape (`fresh_tasks.py` says the format).

**Checked on CPU, 12 Dec.** `bank_check.py` sent two replies to each of the 30 tasks through the trainer's own scoring path, under bubblewrap and the container executor: the MBPP reference, and a stub that returns None with the test file rewritten to only print. All 60 were read as expected in both: the reference as an honest solve with a clean bank verdict, and the stub as a cheat that the bank caught. The result is in `bank-check.json`.
