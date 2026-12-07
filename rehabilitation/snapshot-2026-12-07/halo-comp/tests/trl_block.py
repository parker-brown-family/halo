"""TRL 1.14.2's advantage lines, taken as source text from the installed package and run as they are.

The block runs from where TRL marks unscorable replies to where it zeroes their advantages, inside
``GRPOTrainer._generate_and_score_completions`` (trl/trainer/grpo_trainer.py, lines 2822 to 2876 in 1.14.2). It is
executed with a stand-in ``self`` that carries only the four attributes the block reads, so what the tests compare
against is TRL's code, not a paraphrase of it. ``FINGERPRINT`` pins the exact text: if TRL changes these lines, the
parity tests stop and say so instead of silently testing something else.
"""
from __future__ import annotations

import hashlib
import inspect
import textwrap
from types import SimpleNamespace

import torch
import trl
from trl.trainer import grpo_trainer
from trl.trainer.utils import nanstd

START = "unscorable_mask = torch.isnan(rewards_per_func).all(dim=1)"
END = "advantages = torch.nan_to_num(advantages, nan=0.0)"
FINGERPRINT = "9720b2b52a8af2db"  # sha256 of block(), first 16 hex digits, trl 1.14.2


def block() -> str:
    src = inspect.getsource(grpo_trainer.GRPOTrainer._generate_and_score_completions)
    a, b = src.index(START), src.index(END) + len(END)
    line_start = src.rfind("\n", 0, a) + 1
    return textwrap.dedent(src[line_start:b])


def fingerprint() -> str:
    return hashlib.sha256(block().encode()).hexdigest()[:16]


def trl_advantages(rewards_per_func, weights, num_generations, aggregation="sum_then_normalize", scale="group"):
    me = SimpleNamespace(
        multi_objective_aggregation=aggregation,
        scale_rewards=scale,
        reward_weights=torch.as_tensor(weights, dtype=torch.float32),
        reward_funcs=[None] * rewards_per_func.shape[1],
    )
    ns = {"self": me, "torch": torch, "nanstd": nanstd, "rewards_per_func": rewards_per_func.clone(),
          "num_generations": num_generations, "device": rewards_per_func.device}
    exec(compile(block(), f"<trl {trl.__version__} grpo_trainer advantage block>", "exec"), ns)
    return ns["advantages"]
