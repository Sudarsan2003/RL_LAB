import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rehab_rl.env import Profile  # noqa: E402


def make_obs(rom=0.5, speed=0.5, smooth=0.5, cons=0.5, score=0.6, fatigue=0.0, prev=0):
    return np.array([rom, speed, smooth, cons, score, fatigue, prev / 3], np.float32)


@pytest.fixture
def obs():
    return make_obs


@pytest.fixture
def profile():
    def _p(category="Stroke", score=0.6, features=(0.5, 0.5, 0.5, 0.5), fatigue_mult=1.0):
        return Profile("T_ID1", category, "Es1", np.array(features, float), score, "test", fatigue_mult)
    return _p
