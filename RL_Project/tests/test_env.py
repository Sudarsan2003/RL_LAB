"""Simulated patient environment."""
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from rehab_rl.env import RehabEnv, RewardWeights, SimParams, fatigue_calibration


def env_for(profile, **kw):
    return RehabEnv([profile], seed=0, **kw)


def test_gymnasium_api_compliance(profile):
    check_env(env_for(profile()), skip_render_check=True)


def test_reset_starts_from_real_profile(profile):
    p = profile(score=0.63, features=(0.1, 0.2, 0.3, 0.4))
    o, info = env_for(p).reset(seed=1)
    assert o.shape == (7,) and o.dtype == np.float32
    np.testing.assert_allclose(o[:4], [0.1, 0.2, 0.3, 0.4], atol=1e-6)
    assert o[4] == pytest.approx(0.63) and o[5] == 0 and o[6] == 0
    assert info["profile"] is p


def test_same_seed_same_trajectory(profile):
    def roll():
        e = env_for(profile())
        e.reset(seed=5)
        return [e.step(a)[:2] for a in (1, 2, 2, 0, 1)]
    a, b = roll(), roll()
    for (o1, r1), (o2, r2) in zip(a, b):
        np.testing.assert_array_equal(o1, o2)
        assert r1 == r2


def test_observations_stay_in_unit_box(profile):
    e = env_for(profile())
    rng = np.random.default_rng(0)
    for k in range(20):
        o, _ = e.reset(seed=k)
        done = False
        while not done:
            o, r, te, tr, _ = e.step(int(rng.integers(5)))
            assert np.all(o >= 0) and np.all(o <= 1)
            done = te or tr


def test_rest_reduces_fatigue(profile):
    e = env_for(profile())
    e.reset(seed=0)
    e.step(1); e.step(2)
    before = e.fatigue
    e.step(0)
    assert e.fatigue < before
    assert e.prev_level == 0


def test_repeat_delivers_previous_intensity(profile):
    e = env_for(profile(score=0.8))
    e.reset(seed=0)
    e.step(2)
    _, _, _, _, info = e.step(4)
    assert info["level"] == 2


def test_too_hard_work_causes_overload(profile):
    e = env_for(profile(score=0.2, features=(0.1, 0.1, 0.1, 0.1)))
    e.reset(seed=0)
    _, _, _, _, info = e.step(3)
    assert info["overload"] > 0 and info["improvement"] < 0.01


def test_well_matched_work_improves_score(profile):
    e = env_for(profile(category="Stroke", score=0.6))
    e.reset(seed=0)
    gains = []
    for a in (1, 2, 0, 2, 0, 2):
        gains.append(e.step(a)[4]["improvement"])
    assert e.score > e.initial_score and max(gains) > 0


def test_episode_truncates_at_horizon(profile):
    e = RehabEnv([profile()], horizon=7, seed=0)
    e.reset(seed=0)
    for t in range(7):
        _, _, te, tr, _ = e.step(0)
    assert tr and not te


def test_adverse_event_terminates(profile):
    e = env_for(profile(score=0.2, features=(0.0, 0.0, 0.0, 0.0)))
    e.reset(seed=0)
    terminated = False
    for _ in range(20):
        _, r, terminated, _, info = e.step(3)
        if terminated:
            assert info["adverse"] and r < -2
            break
    assert terminated


def test_reward_matches_documented_formula(profile):
    w = RewardWeights(improvement=10, difficulty=2, safety=1)
    e = env_for(profile(score=0.5), weights=w)
    e.reset(seed=3)
    _, r, _, _, info = e.step(2)                       # rest -> medium breaks R3
    expected = 10 * info["improvement"] - 2 * info["overload"] - 1 * len(info["violations"]) \
        - (2 if info["adverse"] else 0)
    assert info["violations"] == ["R3"]
    assert r == pytest.approx(expected)


def test_calibrated_fatigue_multiplier_changes_fatigue(profile):
    lo = env_for(profile(fatigue_mult=0.6)); lo.reset(seed=0); lo.step(1)
    hi = env_for(profile(fatigue_mult=1.4)); hi.reset(seed=0); hi.step(1)
    assert hi.fatigue > lo.fatigue
    off = env_for(profile(fatigue_mult=1.4), params=SimParams(calibrated_fatigue=False))
    off.reset(seed=0); off.step(1)
    assert lo.fatigue < off.fatigue < hi.fatigue


def test_fatigue_calibration_range_and_group_order():
    cal = fatigue_calibration()
    assert cal.fatigue_mult.between(0.6, 1.4).all()
    g = cal.groupby("category").fatigue_mult.mean()
    assert g["Parkinson"] > g["NotExpert"]      # patients fatigue faster than healthy controls in KIMORE


@pytest.mark.parametrize("mode", ["exact", "noisy", "hidden"])
def test_fatigue_observation_modes(profile, mode):
    e = env_for(profile(), params=SimParams(fatigue_obs=mode))
    e.reset(seed=0)
    for a in (1, 2, 2, 2):
        o, *_ = e.step(a)
    assert 0 <= o[5] <= 1
    np.testing.assert_array_equal(o[[0, 1, 2, 3, 4, 6]], e.true_obs()[[0, 1, 2, 3, 4, 6]])
    if mode == "exact":
        assert o[5] == pytest.approx(e.fatigue, abs=1e-6)
    if mode == "hidden":
        assert o[5] == pytest.approx(e.load, abs=1e-6)


def test_noisy_observation_does_not_change_dynamics(profile):
    a = env_for(profile(), params=SimParams(fatigue_obs="exact"))
    b = env_for(profile(), params=SimParams(fatigue_obs="noisy"))
    a.reset(seed=2); b.reset(seed=2)
    for act in (1, 2, 2, 0, 1):
        a.step(act); b.step(act)
    assert a.fatigue == b.fatigue and a.score == b.score
