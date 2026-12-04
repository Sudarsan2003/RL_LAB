"""Safety rules R1-R3 and the safety filter."""
import numpy as np

from rehab_rl.safety import SafetyFilter, SafetyRules

R = SafetyRules()


def test_no_violation_in_normal_state(obs):
    o = obs(score=0.7, fatigue=0.2, prev=1)
    for a in (0, 1, 2, 4):                            # everything except jumping low -> high
        assert R.violations(o, a) == []
    assert R.violations(o, 3) == ["R3"]


def test_r1_fatigue_limit_blocks_medium_and_high(obs):
    o = obs(fatigue=0.65, prev=2)
    assert "R1" in R.violations(o, 2) and "R1" in R.violations(o, 3)
    assert R.violations(o, 0) == [] and R.violations(o, 1) == []


def test_r1_boundary_is_inclusive(obs):
    assert "R1" in R.violations(obs(fatigue=0.6, prev=2), 2)
    assert "R1" not in R.violations(obs(fatigue=0.59, prev=2), 2)


def test_r2_low_score_blocks_high_only(obs):
    o = obs(score=0.40, prev=2)
    assert "R2" in R.violations(o, 3)
    assert R.violations(o, 2) == []


def test_r3_gradual_progression(obs):
    assert "R3" in R.violations(obs(prev=0), 2)       # rest -> medium
    assert "R3" in R.violations(obs(prev=1), 3)       # low -> high
    assert R.violations(obs(prev=1), 2) == []         # one step up is fine
    assert R.violations(obs(prev=3), 0) == []         # stepping down is always fine


def test_repeat_action_is_judged_by_previous_level(obs):
    # repeating high while fatigued must break R1
    assert "R1" in R.violations(obs(fatigue=0.7, prev=3), 4)
    assert R.violations(obs(fatigue=0.1, prev=3, score=0.9), 4) == []


def test_rest_is_always_allowed(obs):
    rng = np.random.default_rng(0)
    for _ in range(200):
        o = obs(score=rng.random(), fatigue=rng.random(), prev=int(rng.integers(4)))
        assert R.allowed(o)[0]


def test_filter_passes_safe_actions_unchanged(obs):
    f = SafetyFilter()
    a, viol, over = f(obs(prev=1), 2, np.zeros(5))
    assert (a, viol, over) == (2, [], False)


def test_filter_replaces_with_best_allowed_by_value(obs):
    f = SafetyFilter()
    q = np.array([0.1, 0.5, 0.9, 2.0, -1.0])        # high is best but forbidden (R3 from low)
    a, viol, over = f(obs(prev=1, score=0.8), 3, q)
    assert over and viol == ["R3"] and a == 2       # medium is the best allowed


def test_filter_without_values_falls_back_conservatively(obs):
    a, _, over = SafetyFilter()(obs(prev=0), 3, None)
    assert over and a == 1


def test_disabled_filter_never_overrides(obs):
    a, viol, over = SafetyFilter(enabled=False)(obs(prev=0), 3, None)
    assert a == 3 and not over and "R3" in viol
