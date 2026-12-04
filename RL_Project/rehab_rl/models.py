"""Save / load trained agents so the dashboard can use them without retraining.

Models live in results/models/<algo>_<shield|noshield>_seed<k>.(npz|pt).
``get_agent`` loads a saved model or, if missing, trains one with the same settings
as run_experiments.py (deterministic for a given seed) and saves it.
"""
from __future__ import annotations

import numpy as np

from . import RESULTS
from .agents import DQNAgent, TabularAgent, train
from .env import RehabEnv, load_profiles
from .safety import SafetyFilter

MODELS = RESULTS / "models"
EPISODES = {"Q-learning": 4000, "SARSA": 4000, "DQN": 3000}


def _path(algo: str, shield: bool, seed: int):
    tag = algo.lower().replace("-", "")
    return MODELS / f"{tag}_{'shield' if shield else 'noshield'}_seed{seed}.{'pt' if algo == 'DQN' else 'npz'}"


def save_agent(agent, algo: str, shield: bool, seed: int) -> None:
    MODELS.mkdir(parents=True, exist_ok=True)
    p = _path(algo, shield, seed)
    if algo == "DQN":
        import torch
        torch.save(agent.net.state_dict(), p)
    else:
        np.savez_compressed(p, Q=agent.Q, visits=agent.visits)


def make(algo: str, seed: int):
    return DQNAgent(seed=seed) if algo == "DQN" else TabularAgent("q" if algo == "Q-learning" else "sarsa", seed=seed)


def load_agent(algo: str, shield: bool, seed: int = 0):
    p = _path(algo, shield, seed)
    if not p.exists():
        return None
    agent = make(algo, seed)
    if algo == "DQN":
        import torch
        agent.net.load_state_dict(torch.load(p))
    else:
        d = np.load(p)
        agent.Q, agent.visits = d["Q"], d["visits"]
    agent.epsilon = 0.0
    return agent


def get_agent(algo: str, shield: bool, seed: int = 0):
    agent = load_agent(algo, shield, seed)
    if agent is None:
        agent = make(algo, seed)
        train(agent, RehabEnv(load_profiles("train"), seed=seed), SafetyFilter(enabled=shield), EPISODES[algo])
        agent.epsilon = 0.0
        save_agent(agent, algo, shield, seed)
    return agent
