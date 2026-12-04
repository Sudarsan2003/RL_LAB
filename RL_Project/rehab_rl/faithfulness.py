"""Are the explanations faithful? Quantitative checks of the explanation module.

An explanation is only useful if what it says is true of the agent (fidelity) and,
ideally, of the problem (alignment). Five checks, run on states from test-subject
programmes:

M1 Counterfactual validity     Re-apply every "the recommendation would change if X were low/high -> Y"
                               claim and check the agent really switches to Y. Also check the claim at a
                               *moderate* change (X moved to 0.3 / 0.7): the result must be either the
                               original or the claimed recommendation, never a third one (monotone claim).
M2 Importance agreement        Rank agreement (Spearman) between the explanation's feature importance
                               (counterfactual flip rate) and an independent method: permutation importance
                               (replace one feature by values drawn from other real states).
M3 Confidence calibration      Explanations flag decisions with a value margin < 0.05 as low-confidence.
                               Faithful if those decisions really are less stable: higher flip rate under
                               small input noise and more disagreement between independently trained seeds.
M4 Ground-truth alignment      Using the model-aware oracle (knows the simulator's equations): do the features
                               an explanation names as decisive also change the oracle's decision in that
                               state (driver precision)? And does the agent's global importance profile
                               match the oracle's (Spearman)?
M5 Stability                   Jaccard similarity of the named decisive features for a state and a slightly
                               perturbed copy of it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

from .env import OBS_NAMES
from .explain import INFORMATIVE, _level, counterfactuals, explain, recommend
from .safety import SafetyFilter

FEATS = [OBS_NAMES[i] for i in INFORMATIVE]


def level_of(agent, shield, o):
    return _level(recommend(agent, shield, o)[1], o)


def levels(agent, shield, S):
    return np.array([level_of(agent, shield, o) for o in S])


def cf_importance(agent, shield, S, base):
    imp = {}
    for i in INFORMATIVE:
        changed = np.zeros(len(S), bool)
        for v in (0.1, 0.9):
            X = S.copy()
            X[:, i] = v
            changed |= levels(agent, shield, X) != base
        imp[OBS_NAMES[i]] = changed.mean()
    return imp


def perm_importance(agent, shield, S, base, rng, reps=3):
    imp = {}
    for i in INFORMATIVE:
        ch = []
        for _ in range(reps):
            X = S.copy()
            X[:, i] = rng.permutation(S[:, i])
            ch.append(np.mean(levels(agent, shield, X) != base))
        imp[OBS_NAMES[i]] = float(np.mean(ch))
    return imp


def drivers(agent, shield, o):
    return {c["feature"] for c in counterfactuals(agent, shield, o)}


def evaluate_agent(agent, shield, S, oracle, other_seed_agents, rng):
    base = levels(agent, shield, S)
    out = {}

    # M1 counterfactual validity (strict) and monotone consistency at moderate change
    valid, total, mono, mono_total = 0, 0, 0, 0
    for o, b in zip(S, base):
        for c in counterfactuals(agent, shield, o):
            i = OBS_NAMES.index(c["feature"])
            x = o.copy()
            x[i] = 0.1 if c["value"] == "low" else 0.9
            valid += LEVELS[level_of(agent, shield, x)] == c["level"]
            total += 1
            x[i] = 0.3 if c["value"] == "low" else 0.7
            mono += LEVELS[level_of(agent, shield, x)] in (c["level"], LEVELS[b])
            mono_total += 1
    out["M1_cf_validity"] = valid / max(total, 1)
    out["M1_monotone_consistency"] = mono / max(mono_total, 1)
    out["claims_per_state"] = total / len(S)

    # M2 importance agreement
    cf = cf_importance(agent, shield, S, base)
    pm = perm_importance(agent, shield, S, base, rng)
    out["M2_spearman_cf_vs_perm"] = spearmanr([cf[f] for f in FEATS], [pm[f] for f in FEATS]).statistic
    top = lambda d: set(sorted(d, key=d.get, reverse=True)[:2])  # noqa: E731
    out["M2_top2_overlap"] = len(top(cf) & top(pm)) / 2

    # M3 confidence calibration
    margins = np.array([explain(agent, shield, o).get("margin", np.nan) for o in S])
    noisy = S.copy()
    noisy[:, :6] = np.clip(noisy[:, :6] + rng.normal(0, 0.02, (len(S), 6)), 0, 1)
    flip = levels(agent, shield, noisy) != base
    others = np.stack([levels(a, shield, S) for a in other_seed_agents]) if other_seed_agents else None
    disagree = (others != base).mean(0) if others is not None else np.zeros(len(S))
    low = margins < 0.05
    out["low_margin_share"] = np.nanmean(low)
    out["M3_flip_rate_low_margin"] = flip[low].mean() if low.any() else np.nan
    out["M3_flip_rate_high_margin"] = flip[~low].mean() if (~low).any() else np.nan
    out["M3_seed_disagreement_low_margin"] = disagree[low].mean() if low.any() else np.nan
    out["M3_seed_disagreement_high_margin"] = disagree[~low].mean() if (~low).any() else np.nan
    out["M3_p_value_disagreement"] = (mannwhitneyu(disagree[low], disagree[~low], alternative="greater").pvalue
                                      if low.sum() > 5 and (~low).sum() > 5 else np.nan)

    # M4 alignment with the simulator's ground truth (oracle)
    precision, n = 0.0, 0
    for o in S:
        d = drivers(agent, shield, o)
        if d:
            precision += len(d & drivers(oracle, shield, o)) / len(d)
            n += 1
    out["M4_driver_precision_vs_oracle"] = precision / max(n, 1)
    ocf = cf_importance(oracle, shield, S, levels(oracle, shield, S))
    out["M4_spearman_importance_vs_oracle"] = spearmanr([cf[f] for f in FEATS], [ocf[f] for f in FEATS]).statistic
    out["M4_action_agreement_with_oracle"] = np.mean(base == levels(oracle, shield, S))

    # M5 stability of named drivers
    jac = []
    for o, on in zip(S, noisy):
        a, b = drivers(agent, shield, o), drivers(agent, shield, on)
        jac.append(1.0 if not (a | b) else len(a & b) / len(a | b))
    out["M5_driver_jaccard_under_noise"] = float(np.mean(jac))
    out.update({f"cf_imp_{k}": v for k, v in cf.items()})
    out.update({f"perm_imp_{k}": v for k, v in pm.items()})
    out.update({f"oracle_imp_{k}": v for k, v in ocf.items()})
    return out


LEVELS = ["rest", "low", "medium", "high"]


def run(agents: dict, seeds: list[int], states: np.ndarray, oracle, n_states: int = 300, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    S = states[rng.choice(len(states), min(n_states, len(states)), replace=False)]
    shield = SafetyFilter()
    rows = []
    for algo in ("Q-learning", "SARSA", "DQN"):
        for s in seeds:
            others = [agents[(algo, True, k)] for k in seeds if k != s]
            r = evaluate_agent(agents[(algo, True, s)], shield, S, oracle, others, rng)
            rows.append(dict(method=algo, seed=s, **r))
    return pd.DataFrame(rows)
