"""Q-learning, SARSA, DQN and non-learning baselines.

Every agent exposes
    q_values(obs) -> np.ndarray(5)   (None for baselines without values)
    act(obs, greedy) -> proposed action
A SafetyFilter (safety.py) can sit between ``act`` and the environment; learners are
updated with the action actually executed ("shielded" learning).
"""
from __future__ import annotations

import random
from collections import deque

import numpy as np

from .env import INTENSITY, RehabEnv
from .safety import SafetyFilter

N_ACTIONS = 5

# ---------------------------------------------------------------------------
# State discretisation for the tabular learners
# ---------------------------------------------------------------------------
FEAT_EDGES = [0.5]                 # each movement feature: below / above median
SCORE_EDGES = [0.45, 0.65, 0.85]   # 0.45 matches safety rule R2
FATIGUE_EDGES = [0.3, 0.6]         # 0.6 matches safety rule R1
DIMS = (2, 2, 2, 2, 4, 3, 4)
N_STATES = int(np.prod(DIMS))


def discretise(obs: np.ndarray) -> int:
    idx = [int(np.digitize(obs[i], FEAT_EDGES)) for i in range(4)]
    idx.append(int(np.digitize(obs[4], SCORE_EDGES)))
    idx.append(int(np.digitize(obs[5], FATIGUE_EDGES)))
    idx.append(int(round(float(obs[6]) * 3)))
    return int(np.ravel_multi_index(idx, DIMS))


class TabularAgent:
    """Q-learning (off-policy) or SARSA (on-policy) on the discretised state."""

    def __init__(self, kind: str = "q", alpha: float = 0.1, gamma: float = 0.95, seed: int = 0):
        assert kind in ("q", "sarsa")
        self.kind, self.alpha, self.gamma = kind, alpha, gamma
        self.Q = np.zeros((N_STATES, N_ACTIONS))
        self.visits = np.zeros((N_STATES, N_ACTIONS), dtype=int)
        self.rng = np.random.default_rng(seed)
        self.epsilon = 1.0
        self.name = "Q-learning" if kind == "q" else "SARSA"

    def q_values(self, obs):
        return self.Q[discretise(obs)].copy()

    def act(self, obs, greedy: bool = False) -> int:
        if not greedy and self.rng.random() < self.epsilon:
            return int(self.rng.integers(N_ACTIONS))
        q = self.Q[discretise(obs)]
        best = np.flatnonzero(q == q.max())
        return int(best[0]) if greedy else int(self.rng.choice(best))

    def update(self, obs, a, r, next_obs, next_a, done):
        s, s2 = discretise(obs), discretise(next_obs)
        if done:
            target = r
        elif self.kind == "q":
            target = r + self.gamma * self.Q[s2].max()
        else:
            target = r + self.gamma * self.Q[s2, next_a]
        self.Q[s, a] += self.alpha * (target - self.Q[s, a])
        self.visits[s, a] += 1


# ---------------------------------------------------------------------------
# DQN (PyTorch)
# ---------------------------------------------------------------------------
class DQNAgent:
    def __init__(self, obs_dim: int = 7, gamma: float = 0.95, lr: float = 1e-3, batch: int = 64,
                 buffer: int = 50_000, target_every: int = 500, train_every: int = 2, seed: int = 0):
        import torch
        import torch.nn as nn

        self.torch = torch
        torch.manual_seed(seed)
        random.seed(seed)
        self.rng = np.random.default_rng(seed)

        def net():
            return nn.Sequential(nn.Linear(obs_dim, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(),
                                 nn.Linear(64, N_ACTIONS))

        self.net, self.target = net(), net()
        self.target.load_state_dict(self.net.state_dict())
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.gamma, self.batch, self.target_every, self.train_every = gamma, batch, target_every, train_every
        self.buffer = deque(maxlen=buffer)
        self.steps = 0
        self.epsilon = 1.0
        self.name = "DQN"

    def q_values(self, obs):
        with self.torch.no_grad():
            return self.net(self.torch.as_tensor(np.asarray(obs, np.float32))[None])[0].numpy().astype(float)

    def q_values_batch(self, obs_batch):
        with self.torch.no_grad():
            return self.net(self.torch.as_tensor(np.asarray(obs_batch, np.float32))).numpy().astype(float)

    def act(self, obs, greedy: bool = False) -> int:
        if not greedy and self.rng.random() < self.epsilon:
            return int(self.rng.integers(N_ACTIONS))
        return int(np.argmax(self.q_values(obs)))

    def update(self, obs, a, r, next_obs, next_a, done):
        torch = self.torch
        self.buffer.append((np.asarray(obs, np.float32), a, r, np.asarray(next_obs, np.float32), float(done)))
        self.steps += 1
        if len(self.buffer) < 1000 or self.steps % self.train_every:
            return
        o, a_, r_, o2, d = zip(*random.sample(self.buffer, self.batch))
        o, o2 = torch.as_tensor(np.stack(o)), torch.as_tensor(np.stack(o2))
        a_ = torch.as_tensor(a_)[:, None]
        r_, d = torch.as_tensor(r_, dtype=torch.float32), torch.as_tensor(d)
        q = self.net(o).gather(1, a_).squeeze(1)
        with torch.no_grad():  # Double DQN target
            a2 = self.net(o2).argmax(1, keepdim=True)
            tgt = r_ + self.gamma * (1 - d) * self.target(o2).gather(1, a2).squeeze(1)
        loss = torch.nn.functional.smooth_l1_loss(q, tgt)
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        if self.steps % self.target_every == 0:
            self.target.load_state_dict(self.net.state_dict())


# ---------------------------------------------------------------------------
# Non-learning baselines
# ---------------------------------------------------------------------------
class FixedAgent:
    """Non-adaptive baseline: always the same action."""

    def __init__(self, action: int, label: str):
        self.action, self.name = action, label

    def q_values(self, obs):
        return None

    def act(self, obs, greedy=True):
        return self.action


class RandomAgent:
    name = "Random"

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def q_values(self, obs):
        return None

    def act(self, obs, greedy=True):
        return int(self.rng.integers(N_ACTIONS))


class RuleBasedAgent:
    """Simple progressive-loading heuristic a therapist might write down (no model knowledge).

    rest when fatigue > 0.5; otherwise step up one level when fatigue < 0.3 and
    score has not dropped, keep the level when fatigue is moderate.
    """
    name = "Rule-based progression"

    def __init__(self):
        self.last_score = None

    def q_values(self, obs):
        return None

    def act(self, obs, greedy=True):
        score, fatigue, prev = obs[4], obs[5], int(round(obs[6] * 3))
        dropped = self.last_score is not None and score < self.last_score - 0.01
        self.last_score = score
        if fatigue > 0.5:
            return 0
        if dropped:
            return max(prev - 1, 1)
        if fatigue < 0.3:
            return min(max(prev, 1) + 1, 3)
        return max(prev, 1)

    def reset(self):
        self.last_score = None


class OracleAgent:
    """Model-aware reference: knows the simulator's challenge-point formula.

    Not a fair competitor (it reads the simulator's equations); it shows roughly how
    much return is attainable.
    """
    name = "Model-aware oracle (reference)"

    def __init__(self, env: RehabEnv):
        self.env = env

    def q_values(self, obs):
        return None

    def act(self, obs, greedy=True):
        t = self.env.challenge_point(obs)
        scores = [-abs(INTENSITY[a] - t - 0.05) - (0.5 if obs[5] > 0.5 and a > 0 else 0)
                  - (10 if self.env.rules.violations(obs, a) else 0) for a in range(4)]
        return int(np.argmax(scores))


# ---------------------------------------------------------------------------
# Training loop shared by all learners
# ---------------------------------------------------------------------------
def run_episode(env: RehabEnv, agent, shield: SafetyFilter, greedy: bool, learn: bool,
                reset_kwargs: dict | None = None, record: bool = False, punish_blocked: bool = True):
    obs, info = env.reset(**(reset_kwargs or {}))
    if hasattr(agent, "reset"):
        agent.reset()

    def choose(o):
        proposed = agent.act(o, greedy=greedy)
        executed, viol, overridden = shield(o, proposed, agent.q_values(o))
        return proposed, executed, viol, overridden

    proposed, a, viol, over = choose(obs)
    stats = dict(ret=0.0, steps=0, proposed_viol=0, executed_viol=0, overrides=0, overload=0, adverse=0,
                 level_changes=0, initial_score=env.score, prop_R1=0, prop_R2=0, prop_R3=0,
                 high_fatigue=0, max_fatigue=0.0, true_viol=0)
    trace = []
    prev_level = env.prev_level
    while True:
        o2, r, term, trunc, inf = env.step(a)
        done = term or trunc
        if not term:  # on time-limit truncation still pick a2 so learners can bootstrap
            p2, a2, v2, ov2 = choose(o2)
        else:
            p2, a2, v2, ov2 = None, None, [], False
        if learn:
            agent.update(obs, a, r, o2, a2, term)
            if over and punish_blocked:
                # Shield with punishment: the blocked proposal also gets an update, with the
                # outcome of the substituted action minus the safety penalty it would have
                # incurred. Without this, values of blocked actions are never corrected and
                # function approximators (DQN) keep proposing them.
                agent.update(obs, proposed, r - env.w.safety * len(viol), o2, a2, term)
        if record:
            trace.append(dict(t=env.t, obs=obs, proposed=proposed, executed=a, viol=viol, overridden=over,
                              reward=r, **{k: inf[k] for k in ("level", "target", "overload", "improvement", "adverse")}))
        stats["ret"] += r
        stats["steps"] += 1
        stats["proposed_viol"] += bool(viol)
        for rule in viol:  # which rule the raw (pre-filter) proposal would have broken
            stats["prop_" + rule] += 1
        stats["high_fatigue"] += bool(env.fatigue >= env.rules.fatigue_limit)  # after this session
        stats["max_fatigue"] = max(stats["max_fatigue"], env.fatigue)
        stats["executed_viol"] += bool(inf["violations"])
        stats["true_viol"] += bool(inf["true_violations"])  # judged on TRUE fatigue (differs if fatigue is hidden)
        stats["overrides"] += over
        stats["overload"] += inf["overload"] > 0
        stats["adverse"] += inf["adverse"]
        stats["level_changes"] += inf["level"] != prev_level
        prev_level = inf["level"]
        if done:
            break
        obs, proposed, a, viol, over = o2, p2, a2, v2, ov2
    stats["final_score"] = env.score
    stats["improvement"] = env.score - stats["initial_score"]
    return (stats, trace) if record else stats


def train(agent, env: RehabEnv, shield: SafetyFilter, episodes: int, eval_fn=None, eval_every: int = 100,
          eps_end: float = 0.05, eps_frac: float = 0.7, punish_blocked: bool = True):
    """Epsilon-greedy training with linear epsilon decay. Returns per-episode returns and eval curve."""
    returns, curve = [], []
    decay = max(1, int(eps_frac * episodes))
    for ep in range(episodes):
        agent.epsilon = max(eps_end, 1.0 - (1.0 - eps_end) * ep / decay)
        returns.append(run_episode(env, agent, shield, greedy=False, learn=True,
                                   punish_blocked=punish_blocked)["ret"])
        if eval_fn is not None and ((ep + 1) % eval_every == 0 or ep == 0):
            curve.append((ep + 1, eval_fn(agent)))
    return np.array(returns), curve
