"""Predefined safety constraints and the safety filter.

The rules are illustrative, hand-written constraints for the simulation. They are
NOT clinical guidelines.

    R1 fatigue_limit     fatigue >= 0.6           -> only rest or low allowed
    R2 low_score_cap     score   <  0.45          -> high intensity not allowed
    R3 gradual_progress  intensity may rise by at most one level per session

The filter sits between the agent and the environment: the agent proposes an
action; if it breaks any rule, the filter substitutes the allowed action with the
highest estimated value (or the most conservative allowed action when no values
are available) and records why.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

RULE_TEXT = {
    "R1": "fatigue is at or above {fat:.2f}, so only rest or low intensity is allowed",
    "R2": "performance score is below {score:.2f}, so high intensity is not allowed",
    "R3": "intensity may increase by at most one level per session",
}


@dataclass
class SafetyRules:
    fatigue_limit: float = 0.6
    low_score: float = 0.45
    max_step_up: int = 1

    def violations(self, obs: np.ndarray, action: int) -> list[str]:
        score, fatigue = float(obs[4]), float(obs[5])
        prev = int(round(float(obs[6]) * 3))
        level = prev if action == 4 else action
        v = []
        if fatigue >= self.fatigue_limit and level >= 2:
            v.append("R1")
        if score < self.low_score and level == 3:
            v.append("R2")
        if level - prev > self.max_step_up:
            v.append("R3")
        return v

    def allowed(self, obs: np.ndarray, n_actions: int = 5) -> np.ndarray:
        return np.array([not self.violations(obs, a) for a in range(n_actions)])

    def describe(self, rule: str) -> str:
        return RULE_TEXT[rule].format(fat=self.fatigue_limit, score=self.low_score)


class SafetyFilter:
    def __init__(self, rules: SafetyRules | None = None, enabled: bool = True):
        self.rules = rules or SafetyRules()
        self.enabled = enabled

    def __call__(self, obs: np.ndarray, proposed: int, q_values: np.ndarray | None = None):
        """Return (executed_action, violated_rules_of_proposal, overridden?)."""
        viol = self.rules.violations(obs, proposed)
        if not self.enabled or not viol:
            return proposed, viol, False
        mask = self.rules.allowed(obs)
        if q_values is not None:
            q = np.where(mask, q_values, -np.inf)
            return int(np.argmax(q)), viol, True
        # No value estimates: choose the most conservative allowed action (rest is always allowed).
        for a in (1, 0):
            if mask[a]:
                return a, viol, True
        return 0, viol, True
