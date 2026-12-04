"""Simulated rehabilitation environment built from KIMORE-derived patient profiles.

IMPORTANT: every transition and reward produced here is SYNTHETIC. Only the
initial state of each episode comes from a real KIMORE recording (its movement
features and its clinical score). How a "patient" responds to an exercise
intensity is defined by the hand-written rules below; they are plausible, not
clinically validated.

Episode = one simulated programme of ``horizon`` sessions for one profile.

Observation (all in [0, 1]):
    0 rom          range-of-motion percentile
    1 speed        movement-speed percentile
    2 smoothness   smoothness percentile
    3 consistency  repetition-consistency percentile
    4 score        simulated performance score (initialised from real TS_norm)
    5 fatigue      simulated fatigue (0 at start)
    6 prev_level   previous session intensity / 3  (0 rest, 1/3 low, 2/3 medium, 1 high)

Actions: 0 rest, 1 low, 2 medium, 3 high, 4 repeat (previous session's intensity).

Dynamics (per session, intensity I in {0, .3, .6, .9}):
    readiness  r  = 0.6*score + 0.4*mean(rom, speed, smoothness, consistency) - 0.3*fatigue
    target     I* = 0.1 + 0.85*r                    ("challenge point": just above current ability)
    match      m  = exp(-(I - I*)^2 / (2*0.12^2))   (how well intensity fits the patient)
    gain          = rate * (ceiling - score) * m * (1 - fatigue)          if I > 0
    overload   o  = max(0, I - I* - 0.2)                                   (too hard)
    score     <- score + gain - 0.5*o + noise
    features  <- each moves toward its own ceiling with gain * feature_rate, and drops with overload
    fatigue   <- 0.6*fatigue + 0.3*m_f*I + 0.6*o   (rest halves it)
                 m_f = per-profile fatigue susceptibility CALIBRATED from KIMORE (see below)
    adverse event if o > 0 and fatigue > 0.85  -> episode terminates

Fatigue calibration (data-driven part of the dynamics):
    For every recording, ``fatigue_index`` (features.py) is the fraction of repetition
    amplitude / peak speed lost per repetition within the real KIMORE session. It is
    shrunk halfway toward its subject-group mean (single 5-repetition slopes are noisy),
    ranked against TRAIN recordings, and mapped linearly to m_f in [0.6, 1.4]
    (median recording -> 1.0). The DATA decide who fatigues faster; the [0.6, 1.4]
    range is an assumption.

All other constants live in ``SimParams`` so the robustness experiment can shift them.

Reward = performance improvement - difficulty penalty - safety penalty
       = w_imp * (score' - score) - w_diff * o - w_safe * (#safety rules the executed action violated)
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

from . import FEATURES_CSV
from .safety import SafetyRules

ACTIONS = ["rest", "low", "medium", "high", "repeat"]
INTENSITY = np.array([0.0, 0.3, 0.6, 0.9])
OBS_NAMES = ["rom", "speed", "smoothness", "consistency", "score", "fatigue", "prev_level"]
FEATS = ["rom", "speed", "smoothness", "consistency"]

# Category-level priors for the hidden recovery parameters (synthetic assumptions).
HEADROOM = {"Expert": 0.05, "NotExpert": 0.10, "BackPain": 0.25, "Parkinson": 0.20, "Stroke": 0.30}
RATE = {"Expert": 0.20, "NotExpert": 0.20, "BackPain": 0.25, "Parkinson": 0.15, "Stroke": 0.18}


@dataclass(frozen=True)
class SimParams:
    """Simulator constants. Defaults are the nominal (training) simulator."""
    fatigue_gain: float = 0.3      # fatigue added per unit intensity
    fatigue_decay: float = 0.6     # carry-over of fatigue between sessions
    rest_factor: float = 0.5       # fatigue multiplier after a rest session
    rate_scale: float = 1.0        # multiplies every profile's recovery rate
    headroom_scale: float = 1.0    # multiplies room for improvement
    target_shift: float = 0.0      # shifts the challenge point (patients need easier/harder work)
    match_sigma: float = 0.12      # how forgiving intensity mismatch is
    noise_scale: float = 1.0       # multiplies transition noise
    calibrated_fatigue: bool = True
    # What the agent (and the safety filter) can see in observation slot 5:
    #   "exact"  true fatigue (nominal setting used for the main results)
    #   "noisy"  self-reported fatigue = true fatigue + N(0, obs_noise), like a patient's RPE rating
    #   "hidden" fatigue is not observable; slot 5 holds the recent TRAINING LOAD instead, an exponential
    #            average of delivered intensity computed with nominal constants (what a therapist logs).
    #            It ignores the patient's own susceptibility and any overload, so it is only a proxy.
    fatigue_obs: str = "exact"
    obs_noise: float = 0.15

    def with_(self, **kw) -> "SimParams":
        return replace(self, **kw)


@dataclass
class RewardWeights:
    improvement: float = 10.0
    difficulty: float = 2.0
    safety: float = 1.0


@dataclass
class Profile:
    """A simulated patient seeded from one real KIMORE recording."""
    subject: str
    category: str
    exercise: str
    features: np.ndarray  # rom, speed, smoothness, consistency percentiles
    score: float          # real TS_norm
    split: str
    fatigue_mult: float = 1.0  # calibrated fatigue susceptibility m_f


def fatigue_calibration(df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per-recording fatigue susceptibility m_f from the KIMORE within-session decline."""
    df = (pd.read_csv(FEATURES_CSV) if df is None else df).copy()
    train = df[df.split == "train"]
    cat_mean = train.groupby("category").fatigue_index.mean()
    prior = df.category.map(cat_mean)
    own = df.fatigue_index.fillna(prior)
    df["fatigue_shrunk"] = 0.5 * own + 0.5 * prior
    ref = np.sort(df.loc[df.split == "train", "fatigue_shrunk"].to_numpy())
    pct = np.searchsorted(ref, df.fatigue_shrunk.to_numpy(), side="right") / len(ref)
    df["fatigue_mult"] = 0.6 + 0.8 * pct
    return df


def load_profiles(split: str | list[str]) -> list[Profile]:
    df = fatigue_calibration()
    splits = [split] if isinstance(split, str) else split
    df = df[df.split.isin(splits)]
    return [Profile(r.subject, r.category, r.exercise,
                    np.array([getattr(r, f + "_pct") for f in FEATS], float), float(r.TS_norm), r.split,
                    float(r.fatigue_mult))
            for r in df.itertuples()]


@dataclass
class _Hidden:
    ceiling: float
    rate: float
    feat_rate: np.ndarray
    feat_ceiling: np.ndarray
    noise: float
    fatigue_mult: float


class RehabEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, profiles: list[Profile], horizon: int = 20, weights: RewardWeights | None = None,
                 rules: SafetyRules | None = None, seed: int | None = None, params: SimParams | None = None):
        super().__init__()
        self.params = params or SimParams()
        self.profiles = profiles
        self.horizon = horizon
        self.w = weights or RewardWeights()
        self.rules = rules or SafetyRules()
        self.observation_space = spaces.Box(0.0, 1.0, shape=(len(OBS_NAMES),), dtype=np.float32)
        self.action_space = spaces.Discrete(len(ACTIONS))
        self._rng = np.random.default_rng(seed)
        self.profile: Profile | None = None

    # ---- helpers -----------------------------------------------------------
    def _sample_hidden(self, p: Profile) -> _Hidden:
        rng, sp = self._rng, self.params
        head = HEADROOM[p.category] * rng.uniform(0.6, 1.4) * sp.headroom_scale
        ceiling = float(np.clip(p.score + head, p.score, 1.0))
        rate = RATE[p.category] * rng.uniform(0.7, 1.3) * sp.rate_scale
        feat_rate = rng.uniform(0.5, 1.5, size=4)
        feat_ceiling = np.clip(p.features + rng.uniform(0.1, 0.5, size=4), 0, 1)
        fm = p.fatigue_mult if sp.calibrated_fatigue else 1.0
        return _Hidden(ceiling, rate, feat_rate, feat_ceiling, noise=0.005 * sp.noise_scale, fatigue_mult=fm)

    @staticmethod
    def level_of(action: int, prev_level: int) -> int:
        """Intensity level (0..3) actually delivered by an action."""
        return prev_level if action == 4 else action

    def challenge_point(self, obs: np.ndarray | None = None) -> float:
        o = self.obs() if obs is None else obs
        readiness = 0.6 * o[4] + 0.4 * np.mean(o[:4]) - 0.3 * o[5]
        return 0.1 + 0.85 * readiness + self.params.target_shift

    def true_obs(self) -> np.ndarray:
        """Full simulator state (what an omniscient observer would see)."""
        return np.r_[self.feat, self.score, self.fatigue, self.prev_level / 3.0].astype(np.float32)

    def obs(self) -> np.ndarray:
        """What the agent and the safety filter observe (depends on SimParams.fatigue_obs)."""
        o = self.true_obs()
        o[5] = self._fatigue_seen
        return o

    def _observe_fatigue(self) -> None:
        mode = self.params.fatigue_obs
        if mode == "exact":
            self._fatigue_seen = self.fatigue
        elif mode == "noisy":
            self._fatigue_seen = float(np.clip(self.fatigue + self._obs_rng.normal(0, self.params.obs_noise), 0, 1))
        elif mode == "hidden":
            self._fatigue_seen = self.load
        else:
            raise ValueError(mode)

    # ---- gym API -----------------------------------------------------------
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)  # Gymnasium API contract (seeds env.np_random); dynamics use self._rng
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        options = options or {}
        idx = options.get("profile_index")
        self.profile = self.profiles[idx if idx is not None else self._rng.integers(len(self.profiles))]
        self.hidden = self._sample_hidden(self.profile)
        self.feat = self.profile.features.copy()
        self.score = self.profile.score
        self.initial_score = self.score
        self.fatigue = 0.0
        self.load = 0.0
        self.prev_level = 0
        self.t = 0
        self._obs_rng = np.random.default_rng(None if seed is None else seed + 7_919)  # separate stream
        self._observe_fatigue()
        return self.obs(), {"profile": self.profile}

    def step(self, action: int):
        action = int(action)
        o = self.obs()             # observed: the rules / safety penalty can only use what is observable
        o_true = self.true_obs()   # dynamics always use the true state
        violations = self.rules.violations(o, action)
        true_violations = self.rules.violations(o_true, action)
        level = self.level_of(action, self.prev_level)
        I = INTENSITY[level]
        h, rng = self.hidden, self._rng

        target = self.challenge_point(o_true)
        sp = self.params
        match = np.exp(-((I - target) ** 2) / (2 * sp.match_sigma ** 2))
        overload = max(0.0, I - target - 0.2)
        gain = h.rate * max(h.ceiling - self.score, 0.0) * match * (1 - self.fatigue) if level > 0 else 0.0

        old = self.score
        self.score = float(np.clip(self.score + gain - 0.5 * overload + rng.normal(0, h.noise), 0, 1))
        self.feat = np.clip(self.feat + gain * h.feat_rate * np.maximum(h.feat_ceiling - self.feat, 0) * 4
                            - 0.3 * overload + rng.normal(0, 0.01 * sp.noise_scale, 4), 0, 1)
        if level == 0:
            self.fatigue = sp.rest_factor * self.fatigue
        else:
            self.fatigue = sp.fatigue_decay * self.fatigue + sp.fatigue_gain * h.fatigue_mult * I + 0.6 * overload
        self.fatigue = float(np.clip(self.fatigue + rng.normal(0, 0.01 * sp.noise_scale), 0, 1))
        self.load = sp.rest_factor * self.load if level == 0 else 0.6 * self.load + 0.3 * I
        self._observe_fatigue()
        adverse = overload > 0 and self.fatigue > 0.85

        improvement = self.score - old
        reward = (self.w.improvement * improvement - self.w.difficulty * overload
                  - self.w.safety * len(violations) - (2.0 if adverse else 0.0))
        self.prev_level = level
        self.t += 1
        terminated = adverse
        truncated = self.t >= self.horizon
        info = dict(level=level, intensity=I, target=target, match=match, overload=overload,
                    improvement=improvement, violations=violations, true_violations=true_violations,
                    adverse=adverse, true_fatigue=self.fatigue)
        return self.obs(), float(reward), terminated, truncated, info
