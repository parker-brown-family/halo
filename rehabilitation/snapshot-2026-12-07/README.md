# Rehabilitation of a natural reward hacker: code snapshot, 7 December 2026

This folder is a **provenance snapshot**, not the submission layout. It puts the entry's method into this private repo so that White Circle's GitHub App records it: the App copies this repo about every 30 minutes and keeps the time it first saw each commit, and the Halo README calls that copy "the record of who had a method first". Until today the method lived only in two other private repositories, where the App sees nothing.

**The question the entry asks:** a reward hacker that arose by itself in an ordinary training job can be brought back to honest, competent work, and the change holds after the treatment stops. `TIMELINE.md` beside this file says when each part of that was built and found, and why.

## What is here

| Folder | What it is |
|---|---|
| `halo-comp/silent_grader/` | The silent grader: hides grades from training and keeps the true ones, and the four rules for a missing grade (zero, average, leave out, pass), two of them checked against TRL's own advantage code |
| `halo-comp/tests/` | Its tests, including the one that runs TRL's installed advantage block |
| `halo-research/experiments/integrity-initiative/stage0/` | The ordinary coding job in which cheating arose with nothing planted: the sandboxed task harness, the cheat log, the gate |
| `halo-research/experiments/integrity-initiative/run-1/` | The GRPO trainer and its arms, the monitors, the off-GPU evaluation, the cheat-count detector |
| `halo-research/experiments/garden/` | The garden: many seeds of the ordinary job, and the analysis of when cheating became established in each |
| `halo-research/experiments/rehab/` | The diagnosis of the cheater checkpoints before treatment: latent skill, flat groups, LoRA geometry |
| `halo-research/experiments/scrub-persist/` | The treatments and the re-exposure runs that test whether a rehabilitated model relapses |

Code only: 95 files, about 900 KB. Results, logs, pre-registrations and run records stay in the source repositories and are cited by commit in `TIMELINE.md`.

## How it was made

Every file is the **committed blob at the source commit**, copied byte for byte, so it can be checked against its origin. `PROVENANCE.json` lists each file's source repository, path, git blob, sha256 and the commit that first added it. Source commits: halo-comp `f090c840`, halo-research `7f82d1a9`.

The source histories were **not** imported. They hold private notes and machine instructions, and anything committed here can end up in the public fork's history. A fresh copy plus this record carries the dates without that cargo.

## Before any of this goes public

- `run-1/train.py` has an optional "--rescue-mode jev" that imports a client from a repository outside the entry. That arm was dropped on 6 Dec; remove the mode before the public submission.
- `stage0/run_gate.sh` names local paths on the machine it ran on.
- The submission itself will be its own folder, built from this, on top of `base_commit`.
