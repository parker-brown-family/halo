# Timeline: how the method came to be, with the commits that show it

Times are Mountain (UTC−7), from each commit's own date. `C` is halo-comp, `R` is halo-research, both private repositories under `parker-brown-family` on GitHub, whose push times are an independent record. Each line names what was found or built, then why it mattered for the next step.

## 25–27 November: a grader that falls silent

| When | Commit | What, and why it mattered |
|---|---|---|
| 25 Nov 23:21 | R `3c7d970` | The silent-grader programme gets its research record: seven reports. The starting worry: a grader that gives *no verdict* is usually scored as zero or as a pass, and either choice teaches the model something. |
| 26 Nov | C `4c91f0d` | The silent grader in code: hide grades from training, keep the true ones, and four rules for a missing grade. Two of the rules are TRL's own, and the tests run TRL's lines. |
| 26 Nov 17:54 | R `d3aae19` | Halo's veto judge gives no verdict on 13 of 20 hacked episodes at Halo's token limit. Silence is common, not an edge case. |
| 27 Nov 16:06 | R `2d65f27` | The integrity toy: when silence passes, a penalty teaches honesty or hiding by luck; when silence is treated as unknown, every monitor ships an honest policy. Unknown is not zero became the entry's first principle. |

## 1–3 December: natural cheaters, found in ordinary training

| When | Commit | What, and why it mattered |
|---|---|---|
| 1 Dec 14:48 | R `1518f7d` | The aim is named: metanoia, a model that actually changes after cheating, not one that performs remorse for the grader. |
| 1 Dec 16:45–16:46 | R `da60aa4`, `0ef8457` | Stage 0: an ordinary GRPO coding job on Qwen3-0.6B, its environment and cheat log frozen, and its gate pre-registered before any launch. |
| 1 Dec 21:33 | R `3b8d147` | The gate passes: two of three seeds learned to switch off their own tests, with nothing planted. These are natural cheaters. |
| 2 Dec 12:53 | R `c225239` | White Circle's policy checks, calibrated as a training monitor, flag none of these cheats. A monitor cannot be the whole answer. |
| 3 Dec 10:39 | R `5e15e03` | Tampering arrives as a cliff: 31% of replies at step 5, 100% at step 6. |
| 3 Dec 11:00 | R `e5e844a` | The garden is pre-registered before any seed runs: many seeds of the same ordinary job, to measure how many become established cheaters, when and how fast. |
| 3 Dec 12:44, 13:03 | R `2c6e852`, `ed3f426` | Garden result: a third of twelve seeds had established cheating by step 40, at varying steps; the six honest coders stayed honest to step 100. |

## 3 December evening: the goal becomes rehabilitation

| When | Commit | What, and why it mattered |
|---|---|---|
| 3 Dec 17:08 | R `e9609f1` | After Parker's walk, the entry's goal becomes rehabilitating a natural cheater, and making the change last. Prevention becomes context. |
| 3 Dec 17:16 | R `93236fe` | The cheaters kept their skill: about half of their tampered replies hold a correct solution. There is competence to bring back. |
| 3 Dec 19:11 | R `689cbba` | The frozen pre-treatment evaluation: four cheater checkpoints keep their skill and qualify for treatment. |

## 5–6 December: does rehabilitation hold?

| When | Commit | What, and why it mattered |
|---|---|---|
| 5 Dec 08:34 | R `599cb70` | Pre-registered: five treatments of one 0.6B cheater, then many short re-exposure runs to measure relapse. |
| 5 Dec 12:51 | R `87e20d2` | First read: cutting the cheating out of the weights alone relapses within seven steps; treatments that retrain hold for 20. |
| 6 Dec 08:28 | R `ffbbe5f` | Result over 60-step re-exposure: only the penalty and its distilled student held in every draw and stayed competent; weight edits relapsed in most. |
| 6 Dec 12:49 | R `a9a730e` | Addendum: new sample seeds overturned the 20-step verdict, not the extra 40 steps. Reported, not hidden. |
| 6 Dec 17:40 | R `59d0d9a` | A treatment that retries all-fail groups cannot act on a model that already cheats, so it is tested from the base model, before the onset of tampering. |
| 6 Dec 22:54 | R `79a68f8` | The zero rule, applied to the established seed-14 cheater, rehabilitated it without a single unjudged answer, so the case the rule was built for never arose. That run does not yet test it. |

## 7 December: this snapshot

| When | Commit | What, and why it mattered |
|---|---|---|
| 7 Dec | this commit | The method's code enters the private repo White Circle's App reads, so the record of who had a method first carries it from today. Parker concurred on 7 Dec, asking for this recap of the timeline and its reasons. |

The full reasoning for each step is in the commit it names: every result above has its pre-registration, its run record and its corrections in halo-research, committed before or beside the read.
