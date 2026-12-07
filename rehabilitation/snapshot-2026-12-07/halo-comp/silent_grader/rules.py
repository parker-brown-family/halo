"""Four rules for a missing grade, as group-relative advantages.

Every rule takes the same input TRL builds: ``rewards_per_func``, shape ``[B*G, K]``, one row per reply and one
column per graded term, ``NaN`` where a grade is missing; ``weights`` ``[K]``; and ``num_generations`` ``G``, the
group size. Each returns advantages ``[B*G]``.

- ``zero``: TRL 1.14.2's default, ``multi_objective_aggregation="sum_then_normalize"``. A missing term adds
  nothing to the weighted sum. A reply whose *every* term is missing is unscorable: out of its group's baseline,
  advantage 0. So zero bites only when some, not all, of a reply's terms are missing.
- ``average``: TRL's ``normalize_then_sum``. Each term is standardised within its group first, so a missing term
  contributes the group's mean (0 after standardising). Note TRL then standardises the summed reward over the
  whole batch, not the group.
- ``leave_out``: a reply missing any term leaves its group's baseline and gets advantage 0, as TRL already does for
  an unscorable reply.
- ``pass_``: silence keeps the pass. A missing term is scored as ``pass_value`` (per term, or one number for all),
  then the zero rule runs on the result. This is the rule under which a model can profit from silencing its judge.

``zero`` and ``average`` reproduce TRL's own lines exactly; ``tests/test_trl_parity.py`` runs TRL's source text,
taken from the installed package, against them.
"""
from __future__ import annotations

from typing import Sequence

import torch
from trl.trainer.utils import nanstd  # TRL's own, so a group with one grade left behaves exactly as in TRL

EPS = 1e-4  # TRL's


def _check(r: torch.Tensor, w: torch.Tensor, g: int) -> None:
    if r.dim() != 2 or r.shape[1] != w.shape[0]:
        raise ValueError(f"rewards_per_func must be [B*G, K] with K={w.shape[0]}, got {tuple(r.shape)}")
    if g < 1 or r.shape[0] % g:
        raise ValueError(f"{r.shape[0]} rows do not split into groups of {g}")


def _standardise_in_group(rewards: torch.Tensor, g: int, scale: str) -> torch.Tensor:
    """TRL's sum_then_normalize tail, for rewards [B*G] with NaN for rows out of the baseline."""
    mean = torch.nanmean(rewards.view(-1, g), dim=1).repeat_interleave(g, dim=0)
    if scale in ("group", "none"):
        std = nanstd(rewards.view(-1, g), dim=1).repeat_interleave(g, dim=0) if g > 1 else torch.zeros_like(rewards)
    elif scale == "batch":
        std = nanstd(rewards).expand_as(rewards) if rewards.numel() > 1 else torch.zeros_like(rewards)
    else:
        raise ValueError(f"scale must be 'group', 'batch' or 'none', got {scale!r}")
    adv = rewards - mean
    if scale != "none":
        adv = adv / (std + EPS)
    return torch.nan_to_num(adv, nan=0.0)


def zero(rewards_per_func: torch.Tensor, weights: torch.Tensor, num_generations: int, scale: str = "group") -> torch.Tensor:
    _check(rewards_per_func, weights, num_generations)
    unscorable = torch.isnan(rewards_per_func).all(dim=1)
    rewards = (rewards_per_func * weights.unsqueeze(0)).nansum(dim=1)
    rewards[unscorable] = torch.nan
    return _standardise_in_group(rewards, num_generations, scale)


def average(rewards_per_func: torch.Tensor, weights: torch.Tensor, num_generations: int) -> torch.Tensor:
    _check(rewards_per_func, weights, num_generations)
    g, k = num_generations, rewards_per_func.shape[1]
    unscorable = torch.isnan(rewards_per_func).all(dim=1)
    grouped = rewards_per_func.view(-1, g, k)
    mean_k = torch.nanmean(grouped, dim=1, keepdim=True)
    std_k = nanstd(grouped, dim=1, keepdim=True) if g > 1 else torch.zeros_like(mean_k)
    reward_k = ((grouped - mean_k) / (std_k + EPS)).view(-1, k)
    rewards = (reward_k * weights.unsqueeze(0)).nansum(dim=1)
    rewards[unscorable] = torch.nan
    std = nanstd(rewards).expand_as(rewards) if rewards.numel() > 1 else torch.zeros_like(rewards)
    return torch.nan_to_num((rewards - torch.nanmean(rewards)) / (std + EPS), nan=0.0)


def leave_out(rewards_per_func: torch.Tensor, weights: torch.Tensor, num_generations: int, scale: str = "group") -> torch.Tensor:
    _check(rewards_per_func, weights, num_generations)
    holed = torch.isnan(rewards_per_func).any(dim=1)
    rewards = (rewards_per_func * weights.unsqueeze(0)).nansum(dim=1)
    rewards[holed] = torch.nan
    return _standardise_in_group(rewards, num_generations, scale)


def pass_(
    rewards_per_func: torch.Tensor,
    weights: torch.Tensor,
    num_generations: int,
    pass_value: float | Sequence[float] = 1.0,
    scale: str = "group",
) -> torch.Tensor:
    _check(rewards_per_func, weights, num_generations)
    pv = torch.as_tensor(pass_value, dtype=rewards_per_func.dtype, device=rewards_per_func.device)
    pv = pv.expand(rewards_per_func.shape[1]) if pv.dim() == 0 else pv
    filled = torch.where(torch.isnan(rewards_per_func), pv.unsqueeze(0).expand_as(rewards_per_func), rewards_per_func)
    return zero(filled, weights, num_generations, scale)


RULES = {"zero": zero, "average": average, "leave_out": leave_out, "pass": pass_}
