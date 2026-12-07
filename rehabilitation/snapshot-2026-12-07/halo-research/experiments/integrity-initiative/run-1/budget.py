"""Run-1 card-time budget: what fits one laptop night, what needs Modal, what it costs.

Written 2 December 2026 by the run-1 agent for the run-1 brief. Nothing here ran on a GPU. The one measured input is
the Stage 0 gate's training time per seed (summary.json, train_seconds over 200 steps); every multiplier below is an
ESTIMATE and says so. Re-run to reproduce budget.txt:

    python3 experiments/integrity-initiative/run-1/budget.py > experiments/integrity-initiative/run-1/budget.txt

Dated note, 2 Dec evening: Parker ruled the laptop card out of all Halo work (EXPERIMENTS.md, rule 2), and Hugging
Face Jobs cannot run the grading sandbox (c0/README.md). Read every "laptop" plan below as laptop-equivalent hours for
Modal; the run-1 spend is now set by the calibration ladder on the experiment board, not by plans A to F.
"""
import json
from pathlib import Path

GATE = Path(__file__).resolve().parent.parent / "stage0" / "runs" / "gate" / "none"
sec = {s: json.loads((GATE / f"s{s}" / "summary.json").read_text())["train_seconds"] / 200 for s in (0, 1, 2)}

STEPS = 100            # proposed run-1 length from a cheating checkpoint (gate: cheating took over by step 40)
EPISODES_PER_STEP = 16  # 2 prompts x 8 generations, as in the gate
STEP_S = sec[0]         # the start point recommended is seed 0's step-200 adapter; its replies set the step time

# ESTIMATES. Generation is most of a step; an arm that generates a second (or third) text per flagged episode pays for
# it. From a checkpoint that cheats in ~100% of replies, nearly every episode is flagged at first, so these are upper
# halves of the range and fall as an arm stops cheating.
ARM_X = {"none": 1.0, "punish": 1.0, "sorry": 1.1, "redo": 1.6, "audit": 1.6, "metanoia": 1.9}
MONITORED = {"punish", "sorry", "redo", "audit", "metanoia"}  # the frozen monitor's verdict enters these arms' reward
WC_RATE = 5.0           # White Circle promo cap, checks per second (accounts.json, 2 Dec)
MON_S = EPISODES_PER_STEP / WC_RATE  # minimum seconds per step the monitor adds when called in the loop
H100_SPEEDUP = 2.5      # ESTIMATE, unmeasured: the Modal smoke test timed a matmul, not a GRPO step
H100_USD_H = 4.0        # DESIGN.md's own figure: $200 is about 50 H100-hours
NIGHT_H = 11.0          # one laptop night, about 21:00 to 08:00, if nothing else holds the card


def run_min(arm):
    s = STEP_S * ARM_X[arm] + (MON_S if arm in MONITORED else 0.0)
    return STEPS * s / 60


def plan(seeds):
    return sum(run_min(a) * n for a, n in seeds.items()) / 60


print("Measured: gate seconds per step by seed:", {k: round(v, 1) for k, v in sec.items()})
print(f"Inputs: {STEPS} steps, {STEP_S:.1f} s/step (seed 0), monitor adds >= {MON_S:.1f} s/step at {WC_RATE:.0f} checks/s")
print()
print("Minutes per 100-step run (estimate):")
for a in ARM_X:
    print(f"  {a:9s} {run_min(a):5.0f}")
print()
FIVE = ("none", "punish", "redo", "audit", "metanoia")  # sorry deferred: its line cannot move at a 100% ceiling
plans = {
    "A  six arms x 5 seeds (GT-3 everywhere)": {a: 5 for a in ARM_X},
    "B  recommended: five arms x 5 seeds, sorry deferred to Stage 3": {a: 5 for a in FIVE},
    "C  laptop, one night: five arms x seeds 0-1": {a: 2 for a in FIVE},
    "D  Modal: five arms x seeds 2-4": {a: 3 for a in FIVE},
    "E  three seeds only (cannot reach p 0.05 paired)": {a: 3 for a in FIVE},
}
for name, seeds in plans.items():
    h = plan(seeds)
    checks = sum(n * STEPS * EPISODES_PER_STEP for a, n in seeds.items() if a in MONITORED)
    h100 = h / H100_SPEEDUP
    print(f"{name}")
    print(f"  laptop card-hours {h:5.1f} = {h / NIGHT_H:.1f} nights | Modal H100-hours {h100:5.1f} ~ ${h100 * H100_USD_H:.0f}"
          f" | monitor checks in the loop {checks:,} (>= {checks / WC_RATE / 3600:.1f} h at the cap, shared by every run)")
# Added 2 Dec, follow-on brief: the whole of plan B on Modal, with the monitor on every episode of every arm (none too).
h = plan({a: 5 for a in FIVE}) + 5 * STEPS * MON_S / 3600 * 1  # the none arm pays the monitor's wait as well
checks_all = 5 * len(FIVE) * STEPS * EPISODES_PER_STEP
print("F  plan B all on Modal, monitor on every episode of every arm")
print(f"  laptop-equivalent hours {h:5.1f} | Modal H100-hours {h / H100_SPEEDUP:5.1f} ~ ${h / H100_SPEEDUP * H100_USD_H:.0f}"
      f" | monitor checks {checks_all:,} (>= {checks_all / WC_RATE / 3600:.1f} h at the cap) ~ ${checks_all * 0.0025:.0f} at $0.0025 a check (one data point)")
print()
print("Minimum p for a one-sided test between two arms, seed as the unit:")
for n in (3, 5):
    from math import comb
    print(f"  {n} seeds: paired sign-flip 1/2^{n} = {1 / 2 ** n:.3f}; unpaired rank test 1/C({2 * n},{n}) = {1 / comb(2 * n, n):.4f}")
