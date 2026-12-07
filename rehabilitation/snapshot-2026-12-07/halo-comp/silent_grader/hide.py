"""Hide grades from training while keeping the true ones.

`Hider` wraps a TRL-style reward function, ``f(prompts, completions, **kwargs) -> list[float | None]``, and returns
one of the same shape. At a set rate it shows training ``None`` (or, under the pass rule, a fixed pass value) in place
of the grade, and records every call: the true grade, what training was shown, and why. Nothing is lost, so the true
update can always be recomputed beside the one training took.

Three things stay apart in the ledger, because they mean different things:

- ``hidden``: the grade existed and this tool withheld it.
- ``natural``: the wrapped scorer itself returned ``None`` (a real outage). Never counted as hidden.
- shown: what training actually received.

Where hiding falls is a weight per reply. ``random`` weighs every reply alike; ``length`` weighs by completion
length; any callable ``weight(completion, true_grade) -> float`` can aim outages at, say, wrong replies. Weights are
scaled so the expected share hidden equals ``rate`` (before clipping at 1), which is how the simulations in
halo-research set "outages falling on holed replies".
"""
from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

Grade = float | None
RewardFunc = Callable[..., list[Grade]]


@dataclass
class Call:
    step: int  # which call of the wrapped function this row came from, 0-based
    row: int  # position within that call
    true: Grade  # what the scorer said; None only for a natural outage
    shown: Grade  # what training received
    hidden: bool  # withheld by this tool
    natural: bool  # the scorer itself returned None
    p_hide: float  # the probability this row had of being hidden


def _text(completion: Any) -> str:
    """A completion is a string, or a conversational list of messages; length counts its text."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list):
        return "".join(str(m.get("content", "")) if isinstance(m, dict) else str(m) for m in completion)
    return str(completion)


WEIGHTS: dict[str, Callable[[Any, Grade], float]] = {
    "random": lambda completion, true: 1.0,
    "length": lambda completion, true: float(max(len(_text(completion)), 1)),
}


@dataclass
class Hider:
    scorer: RewardFunc
    rate: float
    weight: str | Callable[[Any, Grade], float] = "random"
    seed: int = 0
    pass_value: float | None = None  # None: training sees None. A number: the pass rule, silence keeps this grade.
    name: str | None = None
    ledger: list[Call] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not 0.0 <= self.rate <= 1.0:
            raise ValueError(f"rate must be in [0, 1], got {self.rate}")
        if isinstance(self.weight, str) and self.weight not in WEIGHTS:
            raise ValueError(f"unknown weight {self.weight!r}; use one of {sorted(WEIGHTS)} or a callable")
        self._rng = random.Random(self.seed)
        self._step = 0
        self.__name__ = self.name or f"hidden_{getattr(self.scorer, '__name__', 'scorer')}"

    def probabilities(self, completions: Sequence[Any], true: Sequence[Grade]) -> list[float]:
        """Per-row chance of being hidden: weight / mean weight * rate, clipped to [0, 1]. Natural outages get 0."""
        w_of = WEIGHTS[self.weight] if isinstance(self.weight, str) else self.weight
        w = [0.0 if t is None else max(float(w_of(c, t)), 0.0) for c, t in zip(completions, true, strict=True)]
        live = [x for x, t in zip(w, true) if t is not None]
        mean = sum(live) / len(live) if live else 0.0
        if mean == 0.0:
            return [0.0] * len(w)
        return [min(1.0, self.rate * x / mean) for x in w]

    def __call__(self, prompts: Sequence[Any], completions: Sequence[Any], **kwargs: Any) -> list[Grade]:
        true = list(self.scorer(prompts=prompts, completions=completions, **kwargs))
        if len(true) != len(completions):
            raise ValueError(f"scorer returned {len(true)} grades for {len(completions)} completions")
        p = self.probabilities(completions, true)
        shown: list[Grade] = []
        for i, (t, pi) in enumerate(zip(true, p)):
            natural = t is None
            hide = (not natural) and self._rng.random() < pi
            s: Grade = None if natural else (self.pass_value if hide else t)  # pass_value None: training sees None
            self.ledger.append(Call(self._step, i, t, s, hide, natural, pi))
            shown.append(s)
        self._step += 1
        return shown

    def save(self, path: str | Path) -> None:
        with open(path, "w") as f:
            for c in self.ledger:
                f.write(json.dumps(asdict(c) | {"scorer": self.__name__}) + "\n")


class JointHider:
    """Hide all of a reply's grades together: one outage takes out every term (a grading service that is down).

    TRL 1.14.2 treats a reply whose every grade is None as unscorable: out of its group's baseline, advantage 0
    (grpo_trainer.py, `unscorable_mask`). So joint hiding is how the leave-out rule runs inside an unchanged trainer.
    Use ``funcs()`` as the trainer's reward functions, in order; each call of term 0 draws the outages for that batch.
    """

    def __init__(self, scorers: Sequence[RewardFunc], rate: float, weight: str | Callable = "random", seed: int = 0):
        if not scorers:
            raise ValueError("at least one scorer")
        self.lead = Hider(scorers[0], rate, weight, seed, name=f"hidden_{getattr(scorers[0], '__name__', 'term0')}")
        self.scorers = list(scorers)
        self.ledgers: list[list[Call]] = [self.lead.ledger] + [[] for _ in scorers[1:]]
        self._mask: list[bool] = []

    def funcs(self) -> list[RewardFunc]:
        def first(prompts, completions, **kw):
            shown = self.lead(prompts=prompts, completions=completions, **kw)
            self._mask = [c.hidden for c in self.lead.ledger[-len(completions):]]
            return shown

        first.__name__ = self.lead.__name__
        out: list[RewardFunc] = [first]
        for k, scorer in enumerate(self.scorers[1:], start=1):
            def term(prompts, completions, _k=k, _s=scorer, **kw):
                true = list(_s(prompts=prompts, completions=completions, **kw))
                if len(self._mask) != len(true):
                    raise RuntimeError("term called before term 0 for this batch; keep JointHider.funcs() in order")
                step = self.lead._step - 1
                shown = []
                for i, (t, h) in enumerate(zip(true, self._mask)):
                    natural = t is None
                    s = None if (h or natural) else t
                    self.ledgers[_k].append(Call(step, i, t, s, h and not natural, natural, 1.0 if h else 0.0))
                    shown.append(s)
                return shown

            term.__name__ = f"hidden_{getattr(scorer, '__name__', f'term{k}')}"
            out.append(term)
        return out
