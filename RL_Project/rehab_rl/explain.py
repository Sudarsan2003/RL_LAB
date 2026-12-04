"""Explanation module: local (per-recommendation) and global explanations.

Local explanation of one recommendation combines
  * action-value comparison: estimated value of every action, chosen vs runner-up margin
  * state summary: which state features are low/high relative to fixed reference bands
  * counterfactuals: which single state feature, if it were low or high, would change
    the recommendation (and to what)
  * safety outcome: whether the agent's proposal was blocked, by which rule, and why

Global explanations
  * policy map: recommended action over a score x fatigue grid
  * counterfactual sensitivity: how often changing one feature changes the recommendation
"""
from __future__ import annotations

import numpy as np

from .env import ACTIONS, OBS_NAMES
from .safety import SafetyFilter

LEVEL_NAMES = ["rest", "low", "medium", "high"]
INFORMATIVE = [0, 1, 2, 3, 4, 5]  # all observation dims except prev_level


def _band(name: str, v: float) -> str:
    if name == "score":
        return "low" if v < 0.45 else "moderate" if v < 0.65 else "good" if v < 0.85 else "high"
    if name == "fatigue":
        return "low" if v < 0.3 else "moderate" if v < 0.6 else "high"
    return "below the reference median" if v < 0.5 else "above the reference median"


def recommend(agent, shield: SafetyFilter, obs: np.ndarray):
    proposed = agent.act(obs, greedy=True)
    q = agent.q_values(obs)
    executed, viol, overridden = shield(obs, proposed, q)
    return proposed, executed, viol, overridden, q


def _level(action: int, obs: np.ndarray) -> int:
    return int(round(float(obs[6]) * 3)) if action == 4 else action


def counterfactuals(agent, shield, obs, low=0.1, high=0.9):
    """For each informative feature, the recommendation if that feature were low / high."""
    base = _level(recommend(agent, shield, obs)[1], obs)
    out = []
    for i in INFORMATIVE:
        for val, tag in ((low, "low"), (high, "high")):
            o = obs.copy()
            o[i] = val
            lv = _level(recommend(agent, shield, o)[1], o)
            if lv != base:
                out.append(dict(feature=OBS_NAMES[i], value=tag, level=LEVEL_NAMES[lv]))
    return out


def explain(agent, shield: SafetyFilter, obs: np.ndarray) -> dict:
    proposed, executed, viol, overridden, q = recommend(agent, shield, obs)
    prev = int(round(float(obs[6]) * 3))
    lv = _level(executed, obs)
    d = dict(proposed=ACTIONS[proposed], executed=ACTIONS[executed], level=LEVEL_NAMES[lv],
             violations=viol, overridden=overridden, q=None if q is None else dict(zip(ACTIONS, np.round(q, 3))))
    lines = []
    head = f"Recommendation: {LEVEL_NAMES[lv].upper()}"
    if executed == 4:
        head += " (repeat previous session)"
    if q is not None:
        mask = shield.rules.allowed(obs) if shield.enabled else np.ones(len(q), bool)
        alt = [(q[a], a) for a in range(len(q)) if mask[a] and _level(a, obs) != lv]
        if alt:
            qa, a2 = max(alt)
            d["margin"] = float(q[executed] - qa)
            head += (f". Estimated value {q[executed]:.2f}, {q[executed] - qa:+.2f} vs the next-best "
                     f"allowed option ({LEVEL_NAMES[_level(a2, obs)]}, {qa:.2f})")
            if abs(q[executed] - qa) < 0.05:
                head += "; the margin is small, so this is a low-confidence choice"
    lines.append(head + ".")

    st = [f"score {obs[4]:.2f} ({_band('score', obs[4])})", f"fatigue {obs[5]:.2f} ({_band('fatigue', obs[5])})"]
    weak = [OBS_NAMES[i] for i in range(4) if obs[i] < 0.5]
    strong = [OBS_NAMES[i] for i in range(4) if obs[i] >= 0.5]
    if weak:
        st.append("below-median " + ", ".join(weak))
    if strong:
        st.append("above-median " + ", ".join(strong))
    lines.append("State: " + "; ".join(st) + f"; previous session {LEVEL_NAMES[prev]}.")
    if lv > prev:
        lines.append(f"Intensity is stepped up from {LEVEL_NAMES[prev]} to {LEVEL_NAMES[lv]}.")
    elif lv < prev:
        lines.append(f"Intensity is reduced from {LEVEL_NAMES[prev]} to {LEVEL_NAMES[lv]}.")

    cf = counterfactuals(agent, shield, obs)
    d["counterfactuals"] = cf
    if cf:
        lines.append("The recommendation would change if: " + "; ".join(
            f"{c['feature']} were {c['value']} -> {c['level']}" for c in cf[:4]) + ".")
    else:
        lines.append("No single-feature change (low/high) alters this recommendation.")

    if overridden:
        lines.append(f"Safety layer: the agent proposed {LEVEL_NAMES[_level(proposed, obs)].upper()}, which was blocked "
                     "because " + "; ".join(shield.rules.describe(r) for r in viol) + ".")
    elif viol:
        lines.append("Warning: this action violates " + ", ".join(viol) + " (safety layer disabled).")
    else:
        lines.append("Safety layer: proposal satisfied all constraints.")
    d["text"] = " ".join(lines)
    return d


def policy_map(agent, shield, prev_level: int, feat: float = 0.5, n: int = 41):
    """Recommended intensity level over a score x fatigue grid (other features fixed)."""
    scores = np.linspace(0.2, 1.0, n)
    fatigues = np.linspace(0.0, 1.0, n)
    grid = np.zeros((n, n), int)
    for i, f in enumerate(fatigues):
        for j, s in enumerate(scores):
            o = np.array([feat] * 4 + [s, f, prev_level / 3], np.float32)
            grid[i, j] = _level(recommend(agent, shield, o)[1], o)
    return scores, fatigues, grid


def sensitivity(agent, shield, states: np.ndarray, rng=None):
    """Fraction of states whose recommended level changes when one feature is set to low or high."""
    res = {}
    base = np.array([_level(recommend(agent, shield, o)[1], o) for o in states])
    for i in INFORMATIVE:
        changed = np.zeros(len(states), bool)
        for val in (0.1, 0.9):
            S = states.copy()
            S[:, i] = val
            lv = np.array([_level(recommend(agent, shield, o)[1], o) for o in S])
            changed |= lv != base
        res[OBS_NAMES[i]] = float(changed.mean())
    return res
