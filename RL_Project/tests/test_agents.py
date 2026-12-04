"""Learning agents, training loop and explanations."""
import numpy as np
import pytest

from rehab_rl.agents import (DIMS, N_STATES, DQNAgent, RuleBasedAgent, TabularAgent, discretise, run_episode,
                             train)
from rehab_rl.env import RehabEnv
from rehab_rl.explain import counterfactuals, explain, policy_map
from rehab_rl.safety import SafetyFilter


def test_discretisation_covers_state_space(obs):
    rng = np.random.default_rng(0)
    idx = {discretise(obs(*rng.random(6), prev=int(rng.integers(4)))) for _ in range(5000)}
    assert all(0 <= i < N_STATES for i in idx)
    assert N_STATES == np.prod(DIMS) == 768


def test_discretisation_respects_safety_thresholds(obs):
    # the bins must separate the states that the safety rules treat differently
    assert discretise(obs(fatigue=0.59)) != discretise(obs(fatigue=0.61))
    assert discretise(obs(score=0.44)) != discretise(obs(score=0.46))


def test_q_learning_update_matches_hand_calculation(obs):
    ag = TabularAgent("q", alpha=0.5, gamma=0.9)
    s, s2 = obs(prev=1), obs(prev=2)
    ag.Q[discretise(s2)] = [0, 1, 4, 2, 0]
    ag.update(s, 2, 1.0, s2, next_a=0, done=False)
    assert ag.Q[discretise(s), 2] == pytest.approx(0.5 * (1.0 + 0.9 * 4))   # uses max over next actions


def test_sarsa_update_uses_next_action(obs):
    ag = TabularAgent("sarsa", alpha=0.5, gamma=0.9)
    s, s2 = obs(prev=1), obs(prev=2)
    ag.Q[discretise(s2)] = [0, 1, 4, 2, 0]
    ag.update(s, 2, 1.0, s2, next_a=1, done=False)
    assert ag.Q[discretise(s), 2] == pytest.approx(0.5 * (1.0 + 0.9 * 1))


def test_terminal_update_does_not_bootstrap(obs):
    ag = TabularAgent("q", alpha=1.0)
    ag.Q[discretise(obs(prev=2))] = 100
    ag.update(obs(prev=1), 2, -3.0, obs(prev=2), None, done=True)
    assert ag.Q[discretise(obs(prev=1)), 2] == -3.0


def test_greedy_policy_is_deterministic(obs):
    ag = TabularAgent("q")
    ag.Q[discretise(obs())] = [0, 2, 2, 1, 0]
    assert {ag.act(obs(), greedy=True) for _ in range(20)} == {1}


def test_blocked_proposals_are_punished_during_shielded_training(profile):
    env = RehabEnv([profile()], seed=0)
    ag = TabularAgent("q", seed=0)
    ag.epsilon = 1.0
    for _ in range(50):
        run_episode(env, ag, SafetyFilter(), greedy=False, learn=True, punish_blocked=True)
    o = env.reset(seed=0)[0]                      # rest -> high is always blocked by R3
    assert ag.Q[discretise(o), 3] < 0


def test_shield_guarantees_no_executed_violations(profile):
    env = RehabEnv([profile(score=0.3)], seed=0)
    ag = TabularAgent("q", seed=0)
    ag.epsilon = 1.0                               # fully random proposals
    for k in range(30):
        st = run_episode(env, ag, SafetyFilter(), greedy=False, learn=False, reset_kwargs={"seed": k})
        assert st["executed_viol"] == 0
        assert st["proposed_viol"] > 0 or k > 0


def test_short_q_learning_beats_random_policy(profile):
    env = RehabEnv([profile(category="Stroke", score=0.55)], seed=0)
    ag = TabularAgent("q", seed=0)
    train(ag, env, SafetyFilter(), episodes=800)
    rand = TabularAgent("q", seed=1)
    rand.epsilon = 1.0
    learned = np.mean([run_episode(env, ag, SafetyFilter(), True, False, {"seed": 100 + k})["ret"] for k in range(30)])
    random_ = np.mean([run_episode(env, rand, SafetyFilter(), False, False, {"seed": 100 + k})["ret"] for k in range(30)])
    assert learned > random_


def test_dqn_learns_from_replay(obs):
    ag = DQNAgent(seed=0)
    w0 = [p.detach().clone() for p in ag.net.parameters()]
    rng = np.random.default_rng(0)
    for _ in range(1200):
        ag.update(obs(score=rng.random()), int(rng.integers(5)), 1.0, obs(), 0, False)
    assert any((p != q).any() for p, q in zip(ag.net.parameters(), w0))
    assert ag.q_values(obs()).shape == (5,)


def test_rule_based_rests_when_fatigued(obs):
    assert RuleBasedAgent().act(obs(fatigue=0.7, prev=2)) == 0


def test_explanation_counterfactuals_are_true(obs):
    ag = TabularAgent("q", seed=0)
    rng = np.random.default_rng(0)
    ag.Q = rng.normal(size=ag.Q.shape)
    sh = SafetyFilter()
    for _ in range(30):
        o = obs(*rng.random(6), prev=int(rng.integers(4)))
        for c in counterfactuals(ag, sh, o):
            x = o.copy()
            x[["rom", "speed", "smoothness", "consistency", "score", "fatigue"].index(c["feature"])] = \
                0.1 if c["value"] == "low" else 0.9
            e = explain(ag, sh, x)
            assert e["level"] == c["level"]


def test_explanation_reports_safety_override(obs):
    ag = TabularAgent("q")
    ag.Q[discretise(obs(prev=0))] = [0, 0, 0, 5, 0]        # wants rest -> high (blocked by R3)
    e = explain(ag, SafetyFilter(), obs(prev=0))
    assert e["overridden"] and "R3" in e["violations"] and "blocked" in e["text"]


def test_policy_map_shape():
    s, f, g = policy_map(TabularAgent("q"), SafetyFilter(), prev_level=1, n=11)
    assert g.shape == (11, 11) and set(np.unique(g)) <= {0, 1, 2, 3}
