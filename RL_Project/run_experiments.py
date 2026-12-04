"""Run every experiment and write tables + figures to results/.

    .venv/bin/python run_experiments.py            # full run (~5-10 min on a laptop CPU)
    .venv/bin/python run_experiments.py --quick    # smoke test

Pipeline
  1. movement features from cleaned KIMORE skeletons  (rehab_rl.features)
  2. subject-level supervised validation of features  (rehab_rl.feature_validation)
  3. train Q-learning / SARSA / DQN, with and without the safety layer, several seeds,
     on simulated profiles seeded from TRAIN subjects; learning curves on VAL subjects
  4. evaluate learned policies and baselines on profiles seeded from TEST subjects
  5. consistency, statistics, explanations, reward-weight sensitivity, figures
"""
from __future__ import annotations

import argparse
import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import wilcoxon, ttest_ind  # noqa: E402

from rehab_rl import FEATURES_CSV, FIGURES, RESULTS  # noqa: E402
from rehab_rl import faithfulness, feature_validation, features  # noqa: E402
from rehab_rl.agents import (DQNAgent, FixedAgent, OracleAgent, RandomAgent, RuleBasedAgent,  # noqa: E402
                             TabularAgent, run_episode, train)
from rehab_rl.env import (ACTIONS, OBS_NAMES, RehabEnv, RewardWeights, SimParams,  # noqa: E402
                          fatigue_calibration, load_profiles)
from scipy.stats import kruskal, mannwhitneyu  # noqa: E402
from rehab_rl.explain import LEVEL_NAMES, explain, policy_map, sensitivity  # noqa: E402
from rehab_rl.models import save_agent  # noqa: E402
from rehab_rl.safety import SafetyFilter  # noqa: E402

# Reference categorical palette (fixed order) + neutral gray for baselines
C = {"Q-learning": "#2a78d6", "SARSA": "#eb6834", "DQN": "#1baf7a"}
ABL = "DQN (shield, no blocked-action update)"
GRAY, INK, MUTED = "#8a8985", "#0b0b0b", "#52514e"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6,
                     "figure.dpi": 130, "savefig.bbox": "tight", "legend.frameon": False})


def evaluate(agent, shield, profiles, n_rollouts, seed=10_000, record=False, params=None):
    env = RehabEnv(profiles, seed=seed, params=params)
    rows, traces = [], []
    for k in range(len(profiles) * n_rollouts):
        pi = k % len(profiles)
        out = run_episode(env, agent, shield, greedy=True, learn=False,
                          reset_kwargs={"seed": seed + k, "options": {"profile_index": pi}}, record=record)
        st, tr = out if record else (out, None)
        st.update(episode=k, profile=pi, category=profiles[pi].category, exercise=profiles[pi].exercise,
                  subject=profiles[pi].subject)
        rows.append(st)
        if record:
            traces.append(tr)
    df = pd.DataFrame(rows)
    return (df, traces) if record else df


def summarise(df: pd.DataFrame) -> dict:
    steps = df.steps.sum()
    return dict(return_=df.ret.mean(), improvement=df.improvement.mean(),
                proposed_violation_rate=df.proposed_viol.sum() / steps,
                executed_violation_rate=df.executed_viol.sum() / steps,
                override_rate=df.overrides.sum() / steps, overload_rate=df.overload.sum() / steps,
                adverse_episode_rate=df.adverse.mean(), intensity_changes_per_ep=df.level_changes.mean(),
                proposed_R1_rate=df.prop_R1.sum() / steps, proposed_R2_rate=df.prop_R2.sum() / steps,
                proposed_R3_rate=df.prop_R3.sum() / steps, high_fatigue_rate=df.high_fatigue.sum() / steps,
                mean_max_fatigue=df.max_fatigue.mean(), true_violation_rate=df.true_viol.sum() / steps)


def convergence_episode(curve):
    """First evaluation point reaching 95% of the way from the first to the final value (final = mean of last 3)."""
    ep, v = np.array([c[0] for c in curve]), np.array([c[1] for c in curve])
    final, start = v[-3:].mean(), v[0]
    thr = start + 0.95 * (final - start)
    ok = v >= thr if final >= start else v <= thr
    return int(ep[np.argmax(ok)])


def make_agent(algo, seed):
    return DQNAgent(seed=seed) if algo == "DQN" else TabularAgent("q" if algo == "Q-learning" else "sarsa", seed=seed)


def main(quick=False):
    t0 = time.time()
    SEEDS = [0, 1] if quick else [0, 1, 2, 3, 4]
    EPISODES = {"Q-learning": 600 if quick else 4000, "SARSA": 600 if quick else 4000, "DQN": 300 if quick else 3000}
    EVAL_EVERY = 100 if quick else 200
    N_ROLL = 1 if quick else 4
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    # 1-2 features ------------------------------------------------------------
    feats = features.extract_all()
    feats.to_csv(FEATURES_CSV, index=False)
    fv = feature_validation.run()
    print(f"[features] {len(feats)} recordings  ({time.time() - t0:.0f}s)")

    train_p, val_p, test_p = load_profiles("train"), load_profiles("val"), load_profiles("test")

    # 3 training ---------------------------------------------------------------
    agents, curves, train_returns, conv = {}, {}, {}, []
    for algo in ["Q-learning", "SARSA", "DQN"]:
        for shield_on in (True, False):
            shield = SafetyFilter(enabled=shield_on)
            for seed in SEEDS:
                agent = make_agent(algo, seed)
                env = RehabEnv(train_p, seed=seed)

                def ev(a, shield=shield):
                    return evaluate(a, shield, val_p, 1, seed=50_000).ret.mean()

                R, curve = train(agent, env, shield, EPISODES[algo], eval_fn=ev, eval_every=EVAL_EVERY)
                key = (algo, shield_on, seed)
                agents[key], curves[key], train_returns[key] = agent, curve, R
                if seed == SEEDS[0]:
                    save_agent(agent, algo, shield_on, seed)  # used by the dashboard
                tail = R[int(0.9 * len(R)):]
                conv.append(dict(algo=algo, shield=shield_on, seed=seed, convergence_episode=convergence_episode(curve),
                                 final_val_return=np.mean([c[1] for c in curve[-3:]]),
                                 stability_std_last10pct=tail.std()))
                print(f"[train] {algo:10s} shield={shield_on!s:5s} seed={seed} "
                      f"val={conv[-1]['final_val_return']:.3f} conv@{conv[-1]['convergence_episode']} "
                      f"({time.time() - t0:.0f}s)")
    # Ablation: shielded DQN WITHOUT the blocked-proposal update
    for seed in SEEDS:
        agent = make_agent("DQN", seed)
        train(agent, RehabEnv(train_p, seed=seed), SafetyFilter(), EPISODES["DQN"], punish_blocked=False)
        agents[(ABL, True, seed)] = agent
    print(f"[ablation] done ({time.time() - t0:.0f}s)")
    conv = pd.DataFrame(conv)
    conv.to_csv(RESULTS / "convergence.csv", index=False)

    # 4 test evaluation ---------------------------------------------------------
    test_env_ref = RehabEnv(test_p)
    baselines = {"Fixed low": lambda: FixedAgent(1, "Fixed low"), "Fixed medium": lambda: FixedAgent(2, "Fixed medium"),
                 "Fixed high": lambda: FixedAgent(3, "Fixed high"), "Random": lambda: RandomAgent(0),
                 "Rule-based progression": RuleBasedAgent, "Model-aware oracle": lambda: OracleAgent(test_env_ref)}
    episode_tables, summary = {}, []
    for (algo, shield_on, seed), agent in agents.items():
        df = evaluate(agent, SafetyFilter(enabled=shield_on), test_p, N_ROLL)
        episode_tables[(algo, shield_on, seed)] = df
        summary.append(dict(method=algo, shield=shield_on, seed=seed, kind="RL", **summarise(df)))
    for name, mk in baselines.items():
        for shield_on in (True, False):
            df = evaluate(mk(), SafetyFilter(enabled=shield_on), test_p, N_ROLL)
            episode_tables[(name, shield_on, 0)] = df
            summary.append(dict(method=name, shield=shield_on, seed=0, kind="baseline", **summarise(df)))
    per_seed = pd.DataFrame(summary)
    per_seed.to_csv(RESULTS / "test_results_per_seed.csv", index=False)
    metrics = [c for c in per_seed.columns if c not in ("method", "shield", "seed", "kind")]
    agg = per_seed.groupby(["method", "shield", "kind"], sort=False)[metrics].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg = agg.reset_index().merge(
        conv.groupby(["algo", "shield"])[["convergence_episode", "stability_std_last10pct"]].mean().reset_index()
        .rename(columns={"algo": "method"}), on=["method", "shield"], how="left")
    agg.to_csv(RESULTS / "test_results.csv", index=False)
    print(f"[eval] done ({time.time() - t0:.0f}s)")
    audit = safety_audit(agents, episode_tables, SEEDS, test_p, N_ROLL, baselines)
    print(f"[safety audit] done ({time.time() - t0:.0f}s)")

    # 5a consistency ----------------------------------------------------------------
    rng = np.random.default_rng(7)
    probe_env = RehabEnv(test_p, seed=7)
    states = []
    for k in range(200):
        o, _ = probe_env.reset(seed=900 + k)
        for _ in range(probe_env.horizon):
            states.append(o)
            o, _, te, tr, _ = probe_env.step(int(rng.integers(0, 4)))
            if te or tr:
                break
    states = np.array(states)[rng.choice(len(states), 1500, replace=False)]
    states[:, 6] = np.round(states[:, 6] * 3) / 3

    def levels(agent, shield, S):
        out = []
        for o in S:
            p = agent.act(o, greedy=True)
            a, _, _ = shield(o, p, agent.q_values(o))
            out.append(int(round(o[6] * 3)) if a == 4 else a)
        return np.array(out)

    cons_rows = []
    for algo in ["Q-learning", "SARSA", "DQN"]:
        for shield_on in (True, False):
            sh = SafetyFilter(enabled=shield_on)
            L = np.stack([levels(agents[(algo, shield_on, s)], sh, states) for s in SEEDS])
            modal = np.array([np.bincount(col, minlength=4).max() for col in L.T]) / len(SEEDS)
            noisy = states.copy()
            noisy[:, :6] = np.clip(noisy[:, :6] + rng.normal(0, 0.02, (len(noisy), 6)), 0, 1)
            robust = np.mean([np.mean(levels(agents[(algo, shield_on, s)], sh, noisy) == L[i])
                              for i, s in enumerate(SEEDS)])
            cons_rows.append(dict(method=algo, shield=shield_on, cross_seed_agreement=modal.mean(),
                                  unanimous_fraction=(modal == 1).mean(), noise_robustness=robust))
    cons = pd.DataFrame(cons_rows)
    cons.to_csv(RESULTS / "consistency.csv", index=False)

    # 5b statistics (paired over identical test episodes; first seed of RL vs baselines; seed means across RL) ----
    stat_rows = []

    def paired(a_key, b_key, label_a, label_b):
        a = np.concatenate([episode_tables[k].ret.to_numpy() for k in a_key])
        b = np.concatenate([episode_tables[k].ret.to_numpy() for k in b_key])
        w = wilcoxon(a, b)
        stat_rows.append(dict(comparison=f"{label_a} vs {label_b}", test="Wilcoxon signed-rank (paired episodes)",
                              mean_diff=float((a - b).mean()), statistic=float(w.statistic), p_value=float(w.pvalue),
                              n=len(a)))

    for algo in ["Q-learning", "SARSA", "DQN"]:
        rl = [(algo, True, s) for s in SEEDS]
        for base in ["Rule-based progression", "Fixed medium", "Fixed low"]:
            paired(rl, [(base, True, 0)] * len(SEEDS), f"{algo} (shielded, all seeds)", f"{base} (shielded)")
    for a, b in [("Q-learning", "SARSA"), ("Q-learning", "DQN"), ("SARSA", "DQN")]:
        x = per_seed[(per_seed.method == a) & per_seed.shield].return_
        y = per_seed[(per_seed.method == b) & per_seed.shield].return_
        t = ttest_ind(x, y, equal_var=False)
        stat_rows.append(dict(comparison=f"{a} vs {b} (shielded)", test="Welch t-test on seed means",
                              mean_diff=float(x.mean() - y.mean()), statistic=float(t.statistic),
                              p_value=float(t.pvalue), n=len(x)))
    stats = pd.DataFrame(stat_rows)
    stats.to_csv(RESULTS / "statistical_tests.csv", index=False)

    # 5c personalisation: intensity by category ------------------------------------
    pers = []
    for algo in ["Q-learning", "SARSA", "DQN", "Rule-based progression"]:
        seeds = SEEDS if algo in C else [0]
        for s in seeds:
            agent = agents[(algo, True, s)] if algo in C else RuleBasedAgent()
            df, traces = evaluate(agent, SafetyFilter(), test_p, 1, record=True)
            for row, tr in zip(df.itertuples(), traces):
                lv = np.array([t["level"] for t in tr])
                pers.append(dict(method=algo, seed=s, category=row.category, initial_score=row.initial_score,
                                 mean_level=lv.mean(), rest_share=(lv == 0).mean(), high_share=(lv == 3).mean(),
                                 improvement=row.improvement))
    pers = pd.DataFrame(pers)
    pers_tab = pers.groupby(["method", "category"])[["initial_score", "mean_level", "rest_share", "high_share",
                                                    "improvement"]].mean().round(3)
    pers_tab.to_csv(RESULTS / "personalisation_by_category.csv")

    # 5c' explanation faithfulness ------------------------------------------------------
    faith = faithfulness.run(agents, SEEDS, states, OracleAgent(RehabEnv(test_p)), n_states=100 if quick else 300)
    faith.to_csv(RESULTS / "explanation_faithfulness_per_seed.csv", index=False)
    print(f"[faithfulness] done ({time.time() - t0:.0f}s)")

    # 5d explanations -------------------------------------------------------------
    sens_rows = []
    for algo in ["Q-learning", "SARSA", "DQN"]:
        s = sensitivity(agents[(algo, True, SEEDS[0])], SafetyFilter(), states[:400])
        sens_rows.append(dict(method=algo, **s))
    sens = pd.DataFrame(sens_rows)
    sens.to_csv(RESULTS / "counterfactual_sensitivity.csv", index=False)

    q_agent = agents[("Q-learning", True, SEEDS[0])]
    shield = SafetyFilter()
    cats = ["Stroke", "Parkinson", "Expert"]
    expl_md = ["# Example explained recommendations\n",
               "Generated by `rehab_rl/explain.py` for the shielded Q-learning agent (seed 0) on simulated "
               "profiles seeded from **test-split** KIMORE subjects. All patient responses are **synthetic**.\n"]
    example_traces = {}
    for cat in cats:
        idx = next(i for i, p in enumerate(test_p) if p.category == cat)
        p = test_p[idx]
        env = RehabEnv(test_p, seed=4242)
        o, _ = env.reset(seed=4242, options={"profile_index": idx})
        expl_md.append(f"\n## {cat} profile ({p.subject}, {p.exercise} - {features.EXERCISE_NAMES[p.exercise]}; "
                       f"real TS_norm {p.score:.2f})\n")
        tr = []
        for t in range(env.horizon):
            e = explain(q_agent, shield, o)
            a = ACTIONS.index(e["executed"])
            o2, r, te, trn, info = env.step(a)
            tr.append(dict(t=t + 1, score=float(o[4]), fatigue=float(o[5]), level=info["level"], target=info["target"]))
            if t < 6 or e["overridden"] or t == env.horizon - 1:
                expl_md.append(f"- **Session {t + 1}.** {e['text']} *(simulated reward {r:+.3f})*")
            o = o2
            if te or trn:
                break
        expl_md.append(f"\nSimulated score {p.score:.2f} -> {env.score:.2f} over {env.t} sessions.\n")
        example_traces[cat] = (p, pd.DataFrame(tr))
    # overrides from an unshielded-trained DQN deployed behind the filter
    expl_md.append("\n## Safety-layer overrides (ablation: shielded DQN trained without the blocked-action update)\n")
    dqn = agents[(ABL, True, SEEDS[0])]
    shown = 0
    for o in states:
        e = explain(dqn, shield, o)
        if e["overridden"]:
            expl_md.append(f"- {e['text']}")
            shown += 1
        if shown == 4:
            break
    if shown == 0:
        expl_md.append("- No overrides occurred on the probe states.")
    (RESULTS / "explanations.md").write_text("\n".join(expl_md) + "\n")

    # 5e reward-weight sensitivity (Q-learning, no shield so that penalties matter) ---------
    sens_w = []
    s_seeds = SEEDS[:3]
    for wd in [0.0, 1.0, 2.0, 4.0]:
        for ws in [0.0, 0.5, 1.0, 2.0]:
            for seed in s_seeds:
                w = RewardWeights(difficulty=wd, safety=ws)
                ag = TabularAgent("q", seed=seed)
                train(ag, RehabEnv(train_p, weights=w, seed=seed), SafetyFilter(enabled=False),
                      EPISODES["Q-learning"] // (2 if not quick else 1))
                df = evaluate(ag, SafetyFilter(enabled=False), test_p, 1)
                sens_w.append(dict(w_difficulty=wd, w_safety=ws, seed=seed, **summarise(df)))
    sens_w = pd.DataFrame(sens_w).groupby(["w_difficulty", "w_safety"]).mean(numeric_only=True).reset_index()
    sens_w.to_csv(RESULTS / "reward_sensitivity.csv", index=False)
    print(f"[sensitivity] done ({time.time() - t0:.0f}s)")

    # 5f fatigue calibration summary + robustness under shifted simulator settings -----------
    calib = calibration_summary(feats)
    robust = robustness(agents, SEEDS, test_p, 1 if quick else 2)
    print(f"[robustness] done ({time.time() - t0:.0f}s)")
    pomdp = partial_observability(agents, SEEDS, train_p, test_p, EPISODES, 1 if quick else 2)
    print(f"[partial observability] done ({time.time() - t0:.0f}s)")

    # 6 figures ---------------------------------------------------------------------
    figures(feats, curves, train_returns, agg, cons, pers, sens, sens_w, agents, example_traces, SEEDS, EPISODES)
    robustness_figures(calib, robust)
    safety_figure(audit)
    pomdp_figure(pomdp)
    faith_summary = faithfulness_figure(faith)

    meta = dict(seeds=SEEDS, episodes=EPISODES, eval_every=EVAL_EVERY, test_rollouts_per_profile=N_ROLL,
                n_profiles={"train": len(train_p), "val": len(val_p), "test": len(test_p)},
                horizon=20, runtime_s=round(time.time() - t0, 1), quick=quick)
    (RESULTS / "run_config.json").write_text(json.dumps(meta, indent=2))
    write_results_md(fv, agg, conv, cons, stats, pers_tab, sens, sens_w, meta, calib, robust, audit, pomdp,
                     faith_summary)
    print(f"[done] {time.time() - t0:.0f}s -> {RESULTS}")


# ---------------------------------------------------------------------------
SCENARIOS = {
    "Nominal (training simulator)": {},
    "Uncalibrated fatigue (m_f = 1)": dict(calibrated_fatigue=False),
    "Fatigue builds 50% slower": dict(fatigue_gain=0.15),
    "Fatigue builds 50% faster": dict(fatigue_gain=0.45),
    "Fatigue lingers longer": dict(fatigue_decay=0.75),
    "Rest recovers less": dict(rest_factor=0.75),
    "Recovery rate x0.5": dict(rate_scale=0.5),
    "Recovery rate x1.5": dict(rate_scale=1.5),
    "Challenge point -0.10 (needs easier work)": dict(target_shift=-0.10),
    "Challenge point +0.10 (needs harder work)": dict(target_shift=0.10),
    "Narrow intensity window (sigma 0.08)": dict(match_sigma=0.08),
    "Wide intensity window (sigma 0.18)": dict(match_sigma=0.18),
    "Transition noise x4": dict(noise_scale=4.0),
    "Combined stress (fatigue+, target -0.1, rate x0.5)": dict(fatigue_gain=0.45, target_shift=-0.10, rate_scale=0.5),
}


def calibration_summary(feats):
    cal = fatigue_calibration(feats)
    order = ["Expert", "NotExpert", "BackPain", "Parkinson", "Stroke"]
    tab = (cal.groupby("category").agg(n=("fatigue_index", "count"), fatigue_index_median=("fatigue_index", "median"),
                                       fatigue_index_mean=("fatigue_index", "mean"),
                                       amp_decline_median=("amp_decline", "median"),
                                       speed_decline_median=("speed_decline", "median"),
                                       fatigue_mult_mean=("fatigue_mult", "mean")).reindex(order).reset_index())
    groups = [g.fatigue_index.dropna() for _, g in cal.groupby("category")]
    kw = kruskal(*groups)
    mw = mannwhitneyu(cal[cal.healthy == 0].fatigue_index.dropna(), cal[cal.healthy == 1].fatigue_index.dropna(),
                      alternative="greater")
    rho = cal[["fatigue_index", "TS_norm"]].dropna().corr(method="spearman").iloc[0, 1]
    tests = pd.DataFrame([
        dict(test="Kruskal-Wallis across 5 groups", statistic=kw.statistic, p_value=kw.pvalue),
        dict(test="Mann-Whitney patients > healthy (one-sided)", statistic=mw.statistic, p_value=mw.pvalue),
        dict(test="Spearman fatigue_index vs TS_norm", statistic=rho, p_value=np.nan)])
    cal[["subject", "category", "exercise", "split", "amp_decline", "speed_decline", "fatigue_index",
         "fatigue_shrunk", "fatigue_mult"]].to_csv(RESULTS / "fatigue_calibration.csv", index=False)
    tab.to_csv(RESULTS / "fatigue_calibration_by_group.csv", index=False)
    tests.to_csv(RESULTS / "fatigue_calibration_tests.csv", index=False)
    return dict(df=cal, table=tab, tests=tests, order=order)


def robustness(agents, SEEDS, test_p, n_roll):
    rows = []
    for scen, kw in SCENARIOS.items():
        sp = SimParams().with_(**kw)
        ref_env = RehabEnv(test_p, params=sp)
        methods = {f"{a}": [agents[(a, True, s)] for s in SEEDS] for a in ("Q-learning", "SARSA", "DQN")}
        methods.update({"Rule-based progression": [RuleBasedAgent()], "Fixed low": [FixedAgent(1, "Fixed low")],
                        "Fixed medium": [FixedAgent(2, "Fixed medium")], "Model-aware oracle": [OracleAgent(ref_env)]})
        for m, ags in methods.items():
            for k, ag in enumerate(ags):
                df = evaluate(ag, SafetyFilter(), test_p, n_roll, seed=70_000, params=sp)
                rows.append(dict(scenario=scen, method=m, seed=k, **summarise(df)))
    long = pd.DataFrame(rows)
    long.to_csv(RESULTS / "robustness_per_seed.csv", index=False)
    mean = long.groupby(["scenario", "method"], sort=False).mean(numeric_only=True).reset_index()
    cols = ["Q-learning", "SARSA", "DQN", "Rule-based progression", "Fixed low", "Fixed medium", "Model-aware oracle"]
    wide = mean.pivot(index="scenario", columns="method", values="return_").reindex(list(SCENARIOS))[cols]
    retention = wide[cols[:-1]].div(wide["Model-aware oracle"], axis=0)
    safety = mean.groupby("method")[["overload_rate", "proposed_violation_rate", "executed_violation_rate",
                                      "adverse_episode_rate"]].mean().reindex(cols)
    mean.to_csv(RESULTS / "robustness.csv", index=False)
    return dict(long=long, mean=mean, wide=wide, retention=retention, safety=safety, cols=cols)


def safety_audit(agents, episode_tables, SEEDS, test_p, n_roll, baselines):
    """Evaluate every learned policy with the filter ON and OFF at deployment, whatever it was trained with."""
    rows, eps = [], {}
    for algo in ["Q-learning", "SARSA", "DQN", ABL]:
        trained = (True,) if algo == ABL else (True, False)
        for tr in trained:
            for dep in (True, False):
                for seed in SEEDS:
                    key = (algo, tr, seed)
                    if tr == dep and key in episode_tables:
                        df = episode_tables[key]
                    else:
                        df = evaluate(agents[key], SafetyFilter(enabled=dep), test_p, n_roll)
                    eps[(algo, tr, dep, seed)] = df
                    rows.append(dict(method=algo, trained_with_filter=tr, deployed_with_filter=dep, seed=seed,
                                     **summarise(df)))
    for name in baselines:
        for dep in (True, False):
            df = episode_tables[(name, dep, 0)]
            eps[(name, None, dep, 0)] = df
            rows.append(dict(method=name, trained_with_filter=None, deployed_with_filter=dep, seed=0, **summarise(df)))
    long = pd.DataFrame(rows)
    long.to_csv(RESULTS / "safety_audit_per_seed.csv", index=False)
    keep = ["return_", "proposed_violation_rate", "proposed_R1_rate", "proposed_R2_rate", "proposed_R3_rate",
            "executed_violation_rate", "overload_rate", "high_fatigue_rate", "mean_max_fatigue",
            "adverse_episode_rate"]
    long["trained_with_filter"] = long.trained_with_filter.map({True: "yes", False: "no", None: "n/a"})
    long["deployed_with_filter"] = long.deployed_with_filter.map({True: "yes", False: "no"})
    table = long.groupby(["method", "trained_with_filter", "deployed_with_filter"], sort=False)[keep].mean().reset_index()
    table.to_csv(RESULTS / "safety_audit.csv", index=False)

    # Paired tests: RL policy (trained with filter, deployed without) vs baselines without filter
    tests = []
    for algo in ["Q-learning", "SARSA", "DQN"]:
        a = np.concatenate([eps[(algo, True, False, s)].proposed_viol.to_numpy() for s in SEEDS])
        for base in ["Rule-based progression", "Fixed medium", "Random"]:
            b = np.tile(eps[(base, None, False, 0)].proposed_viol.to_numpy(), len(SEEDS))
            d = a - b
            p = wilcoxon(a, b).pvalue if np.any(d != 0) else 1.0
            tests.append(dict(comparison=f"{algo} (trained with filter) vs {base}", metric="unsafe proposals / episode",
                              mean_a=a.mean(), mean_b=b.mean(), p_value=p, n=len(a)))
    tests = pd.DataFrame(tests)
    tests.to_csv(RESULTS / "safety_audit_tests.csv", index=False)
    return dict(long=long, table=table, tests=tests)


POMDP_DYNAMICS = {"Nominal": {}, "Fatigue builds 50% faster": dict(fatigue_gain=0.45)}


def partial_observability(agents, SEEDS, train_p, test_p, EPISODES, n_roll):
    """Train with noisy / hidden fatigue and compare with agents that observe fatigue exactly."""
    trained = {}
    for mode in ("noisy", "hidden"):
        for algo in ("Q-learning", "SARSA", "DQN"):
            for seed in SEEDS:
                ag = make_agent(algo, seed)
                train(ag, RehabEnv(train_p, seed=seed, params=SimParams(fatigue_obs=mode)), SafetyFilter(),
                      EPISODES[algo])
                trained[(algo, mode, seed)] = ag
    for algo in ("Q-learning", "SARSA", "DQN"):
        for seed in SEEDS:
            trained[(algo, "exact", seed)] = agents[(algo, True, seed)]
    rows = []
    combos = [("exact", "exact"), ("noisy", "noisy"), ("hidden", "hidden"), ("exact", "noisy"), ("exact", "hidden")]
    for dyn, kw in POMDP_DYNAMICS.items():
        for tr_mode, dep_mode in combos:
            sp = SimParams(fatigue_obs=dep_mode, **kw)
            for algo in ("Q-learning", "SARSA", "DQN"):
                for seed in SEEDS:
                    df = evaluate(trained[(algo, tr_mode, seed)], SafetyFilter(), test_p, n_roll, seed=80_000, params=sp)
                    rows.append(dict(dynamics=dyn, method=algo, trained_on=tr_mode, observed=dep_mode, seed=seed,
                                     **summarise(df)))
            df = evaluate(OracleAgent(RehabEnv(test_p, params=sp)), SafetyFilter(), test_p, n_roll, seed=80_000,
                          params=sp)
            if tr_mode == dep_mode:
                rows.append(dict(dynamics=dyn, method="Model-aware oracle", trained_on="-", observed=dep_mode, seed=0,
                                 **summarise(df)))
    long = pd.DataFrame(rows)
    long.to_csv(RESULTS / "partial_observability_per_seed.csv", index=False)
    keep = ["return_", "improvement", "high_fatigue_rate", "true_violation_rate", "overload_rate",
            "adverse_episode_rate", "mean_max_fatigue"]
    table = (long.groupby(["dynamics", "method", "trained_on", "observed"], sort=False)[keep].mean().reset_index()
             .rename(columns={"true_violation_rate": "R1 broken (true)", "high_fatigue_rate": "true fatigue>=0.6"}))
    table.to_csv(RESULTS / "partial_observability.csv", index=False)
    return dict(long=long, table=table)


def pomdp_figure(pomdp):
    t = pomdp["long"]
    t = t[(t.trained_on == t.observed) | (t.method == "Model-aware oracle")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    modes = ["exact", "noisy", "hidden"]
    for ax, (metric, title) in zip(axes, [("return_", "Mean test return"),
                                          ("true_violation_rate", "Sessions with medium/high at TRUE fatigue >= 0.6")]):
        for j, dyn in enumerate(POMDP_DYNAMICS):
            for i, algo in enumerate(["Q-learning", "SARSA", "DQN"]):
                v = t[(t.dynamics == dyn) & (t.method == algo)].groupby("observed")[metric].agg(["mean", "std"]).reindex(modes)
                x = np.arange(3) + j * 3.6 + (i - 1) * 0.26
                ax.bar(x, v["mean"], width=0.24, yerr=v["std"], color=C[algo], alpha=1.0 if j == 0 else 0.6,
                       label=algo if j == 0 else None, error_kw=dict(ecolor=MUTED, lw=0.8))
        ax.set_xticks(list(np.arange(3)) + list(np.arange(3) + 3.6), modes * 2)
        for j, dyn in enumerate(POMDP_DYNAMICS):
            ax.text(1 + j * 3.6, 1.02, dyn, transform=ax.get_xaxis_transform(), ha="center", fontsize=9, color=MUTED)
        ax.set_title(title, loc="left", fontsize=10, pad=18)
        ax.grid(axis="x", visible=False)
    axes[0].legend(fontsize=8, loc="lower left")
    fig.suptitle("Partial observability: agents trained and evaluated with exact, noisy or hidden fatigue "
                 "(safety layer on; filter sees only the observation)", x=0.06, ha="left", fontsize=10, y=1.06)
    fig.savefig(FIGURES / "fig13_partial_observability.png")
    plt.close(fig)


FAITH_METRICS = ["M1_cf_validity", "M1_monotone_consistency", "M2_spearman_cf_vs_perm", "M2_top2_overlap",
                 "low_margin_share", "M3_flip_rate_low_margin", "M3_flip_rate_high_margin",
                 "M3_seed_disagreement_low_margin", "M3_seed_disagreement_high_margin", "M3_p_value_disagreement",
                 "M4_driver_precision_vs_oracle", "M4_spearman_importance_vs_oracle",
                 "M4_action_agreement_with_oracle", "M5_driver_jaccard_under_noise"]


def faithfulness_figure(faith):
    g = faith.groupby("method", sort=False)[FAITH_METRICS].agg(["mean", "std"])
    summary = pd.DataFrame({m: g[m]["mean"].map("{:.3f}".format) + " ± " + g[m]["std"].fillna(0).map("{:.3f}".format)
                            for m in FAITH_METRICS}).T
    summary.to_csv(RESULTS / "explanation_faithfulness.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.8), gridspec_kw=dict(width_ratios=[1.4, 1]))
    feats = [c[7:] for c in faith.columns if c.startswith("cf_imp_")]
    x = np.arange(len(feats))
    m = faith.groupby("method", sort=False).mean(numeric_only=True)
    for k, (pref, lab, col) in enumerate([("cf_imp_", "explanation (counterfactual)", C["Q-learning"]),
                                          ("perm_imp_", "permutation importance", C["SARSA"]),
                                          ("oracle_imp_", "oracle (ground truth)", INK)]):
        v = m.loc["Q-learning", [pref + f for f in feats]].to_numpy()
        axes[0].bar(x + (k - 1) * 0.27, v, width=0.25, color=col, label=lab)
    axes[0].set_xticks(x, feats)
    axes[0].set_ylabel("Share of decisions changed")
    axes[0].set_title("Q-learning: feature importance by three methods", loc="left", fontsize=10)
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="x", visible=False)
    keys = [("M1_monotone_consistency", "M1 monotone\nclaims"), ("M2_spearman_cf_vs_perm", "M2 agrees with\npermutation"),
            ("M4_driver_precision_vs_oracle", "M4 driver\nprecision"), ("M4_spearman_importance_vs_oracle", "M4 agrees\nwith oracle"),
            ("M5_driver_jaccard_under_noise", "M5 stable\nunder noise")]
    for i, algo in enumerate(["Q-learning", "SARSA", "DQN"]):
        sub = faith[faith.method == algo]
        axes[1].bar(np.arange(len(keys)) + (i - 1) * 0.27, [sub[k].mean() for k, _ in keys], width=0.25,
                    yerr=[sub[k].std() for k, _ in keys], color=C[algo], label=algo, error_kw=dict(ecolor=MUTED, lw=0.8))
    axes[1].set_xticks(range(len(keys)), [l for _, l in keys], fontsize=8)
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title("Faithfulness scores (1 = perfect)", loc="left", fontsize=10)
    axes[1].legend(fontsize=8, loc="lower left")
    axes[1].grid(axis="x", visible=False)
    fig.savefig(FIGURES / "fig14_explanation_faithfulness.png")
    plt.close(fig)
    return summary


def safety_figure(audit):
    t = audit["table"]
    order = ["Q-learning", "SARSA", "DQN", ABL, "Rule-based progression", "Fixed medium", "Fixed high", "Random"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
    # (a) raw unsafe proposals, split by rule, filter removed at deployment
    sub = t[(t.deployed_with_filter == "no") & (t.trained_with_filter != "no")].set_index("method").reindex(order)
    left = np.zeros(len(order))
    for rule, col in zip(["R1", "R2", "R3"], ["#2a78d6", "#eda100", "#e87ba4"]):
        v = sub[f"proposed_{rule}_rate"].fillna(0).to_numpy()
        axes[0].barh(order, v, left=left, color=col, label=rule, edgecolor="white", height=0.6)
        left += v
    axes[0].set_title("Unsafe proposals per session, by rule\n(filter removed at deployment)", loc="left", fontsize=10)
    axes[0].legend(loc="lower right", fontsize=8, title="rule", title_fontsize=8)
    axes[0].invert_yaxis()
    # (b) outcomes without filter, (c) outcomes with filter
    for ax, dep, title in ((axes[1], "no", "Outcomes WITHOUT the filter"), (axes[2], "yes", "Outcomes WITH the filter")):
        s_ = t[(t.deployed_with_filter == dep) & (t.trained_with_filter != "no")].set_index("method").reindex(order)
        y = np.arange(len(order))
        for k, (m, col, lab) in enumerate([("overload_rate", "#eb6834", "overload share"),
                                           ("high_fatigue_rate", "#6250d6", "sessions at fatigue ≥ 0.6"),
                                           ("adverse_episode_rate", "#e34948", "adverse-event episodes")]):
            ax.barh(y + (k - 1) * 0.25, s_[m].fillna(0), height=0.24, color=col, label=lab)
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_xlim(0, 1.05)
        ax.grid(axis="y", visible=False)
    axes[1].legend(loc="lower right", fontsize=8)
    fig.suptitle("Safety audit: rule violations are 0 with the filter by construction, so the evidence is what the "
                 "policy proposes and what happens without the filter", x=0.06, ha="left", fontsize=10, y=1.03)
    fig.savefig(FIGURES / "fig12_safety_audit.png")
    plt.close(fig)


def robustness_figures(calib, robust):
    # F10 fatigue calibration
    cal, order = calib["df"], calib["order"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw=dict(width_ratios=[1.3, 1]))
    data = [cal[cal.category == c].fatigue_index.dropna() * 100 for c in order]
    bp = axes[0].boxplot(data, patch_artist=True, showfliers=False, widths=0.55, medianprops=dict(color=INK, lw=1.5))
    for b, c in zip(bp["boxes"], order):
        b.set(facecolor=C["Q-learning"] if c in ("Expert", "NotExpert") else C["SARSA"], alpha=0.75,
              edgecolor="white")
    axes[0].axhline(0, color=MUTED, lw=0.8)
    axes[0].set_xticks(range(1, 6), order)
    axes[0].set_ylabel("% quality lost per repetition")
    axes[0].set_title("Within-session decline in real KIMORE recordings", loc="left", fontsize=10)
    axes[0].plot([], [], "s", color=C["Q-learning"], label="Healthy (CG)")
    axes[0].plot([], [], "s", color=C["SARSA"], label="Patients (GPP)")
    axes[0].legend(loc="upper left", fontsize=8)
    m = calib["table"].set_index("category").reindex(order).fatigue_mult_mean
    axes[1].bar(range(5), m, color=[C["Q-learning"] if c in ("Expert", "NotExpert") else C["SARSA"] for c in order],
                width=0.6)
    axes[1].axhline(1.0, color=MUTED, lw=0.8, ls="--")
    axes[1].set_xticks(range(5), order)
    axes[1].set_ylim(0.6, 1.4)
    axes[1].set_ylabel("Mean fatigue multiplier m_f")
    axes[1].set_title("Calibrated simulator fatigue susceptibility", loc="left", fontsize=10)
    axes[1].grid(axis="x", visible=False)
    fig.savefig(FIGURES / "fig10_fatigue_calibration.png")
    plt.close(fig)

    # F11 robustness: return per scenario (dot plot)
    wide, cols = robust["wide"], robust["cols"]
    fig, ax = plt.subplots(figsize=(10, 5.2))
    y = np.arange(len(wide))
    style = {"Q-learning": (C["Q-learning"], "o"), "SARSA": (C["SARSA"], "o"), "DQN": (C["DQN"], "o"),
             "Rule-based progression": (GRAY, "s"), "Fixed medium": (GRAY, "^"), "Fixed low": (GRAY, "v"),
             "Model-aware oracle": (INK, "|")}
    for m in cols:
        col, mk = style[m]
        ax.scatter(wide[m], y, color=col, marker=mk, s=60 if mk != "|" else 220, label=m, zorder=3,
                   edgecolors="white" if mk != "|" else None, linewidths=1)
    ax.set_yticks(y, wide.index)
    ax.invert_yaxis()
    ax.set_xlabel("Mean test return (safety layer on)")
    ax.set_title("Robustness: policies trained on the nominal simulator, tested under shifted dynamics",
                 loc="left", fontsize=10)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8)
    ax.grid(axis="y", visible=False)
    fig.savefig(FIGURES / "fig11_robustness.png")
    plt.close(fig)


def smooth(x, k=100):
    k = max(1, min(k, len(x) // 5))
    return np.convolve(x, np.ones(k) / k, mode="valid")


def figures(feats, curves, train_returns, agg, cons, pers, sens, sens_w, agents, example_traces, SEEDS, EPISODES):
    # F1 features: healthy vs patient
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    names = features.FEATURES
    pos = np.arange(len(names))
    for off, (lab, grp, col) in zip((-0.18, 0.18), (("Healthy (CG)", 1, C["Q-learning"]), ("Patients (GPP)", 0, C["SARSA"]))):
        data = [feats[feats.healthy == grp][f + "_pct"] for f in names]
        bp = ax.boxplot(data, positions=pos + off, widths=0.3, patch_artist=True, showfliers=False,
                        medianprops=dict(color=INK, lw=1.5))
        for b in bp["boxes"]:
            b.set(facecolor=col, alpha=0.75, edgecolor="white", lw=1)
        ax.plot([], [], "s", color=col, label=lab, ms=8)
    ax.set_xticks(pos, names)
    ax.set_ylabel("Oriented percentile (train ref.)")
    ax.set_title("KIMORE movement features: healthy vs patient recordings", loc="left", fontsize=11)
    ax.legend(loc="lower right", ncol=2)
    fig.savefig(FIGURES / "fig1_features_healthy_vs_patient.png")
    plt.close(fig)

    # F2 learning curves (training returns) shield on/off
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, shield_on in zip(axes, (True, False)):
        for algo in C:
            R = np.stack([smooth(train_returns[(algo, shield_on, s)]) for s in SEEDS])
            x = np.arange(R.shape[1]) + 1
            ax.plot(x, R.mean(0), color=C[algo], lw=2, label=algo)
            ax.fill_between(x, R.mean(0) - R.std(0), R.mean(0) + R.std(0), color=C[algo], alpha=0.15, lw=0)
        ax.set_title(f"Safety layer {'ON' if shield_on else 'OFF'} during training", loc="left", fontsize=11)
        ax.set_xlabel("Training episode")
    axes[0].set_ylabel("Episode return (100-ep moving avg)")
    axes[0].legend(loc="lower right")
    fig.savefig(FIGURES / "fig2_training_curves.png")
    plt.close(fig)

    # F3 greedy validation curves
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for ax, shield_on in zip(axes, (True, False)):
        for algo in C:
            cs = [curves[(algo, shield_on, s)] for s in SEEDS]
            ep = np.array([c[0] for c in cs[0]])
            V = np.array([[c[1] for c in cc] for cc in cs])
            ax.plot(ep, V.mean(0), color=C[algo], lw=2, marker="o", ms=3, label=algo)
            ax.fill_between(ep, V.mean(0) - V.std(0), V.mean(0) + V.std(0), color=C[algo], alpha=0.15, lw=0)
        ax.set_title(f"Greedy return on validation profiles - shield {'ON' if shield_on else 'OFF'}", loc="left", fontsize=10)
        ax.set_xlabel("Training episode")
    axes[0].set_ylabel("Mean return (val)")
    axes[0].legend(loc="lower right")
    fig.savefig(FIGURES / "fig3_validation_curves.png")
    plt.close(fig)

    # F4 test return by method (shielded) + safety metrics
    order = ["Q-learning", "SARSA", "DQN", ABL, "Rule-based progression", "Fixed low", "Fixed medium", "Fixed high",
             "Random", "Model-aware oracle"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, metric, title in zip(axes, ["return_", "overload_rate", "proposed_violation_rate"],
                                 ["Test return (higher is better)", "Overload sessions (share)",
                                  "Unsafe proposals (share of sessions)"]):
        for j, shield_on in enumerate((True, False)):
            sub = agg[agg.shield == shield_on].set_index("method").reindex(order)
            y = np.arange(len(order)) + (-0.2 if shield_on else 0.2)
            cols = [C.get(m, C["DQN"] if m.startswith("DQN") else GRAY) for m in order]
            ax.barh(y, sub[metric + "_mean"], height=0.38, color=cols, alpha=1.0 if shield_on else 0.45,
                    xerr=sub[metric + "_std"].fillna(0), error_kw=dict(ecolor=MUTED, lw=0.8), edgecolor="white")
        ax.set_yticks(np.arange(len(order)), order if ax is axes[0] else [""] * len(order))
        ax.invert_yaxis()
        ax.set_title(title, loc="left", fontsize=10)
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.grid(axis="y", visible=False)
    axes[0].set_xlim(left=max(axes[0].get_xlim()[0], -4))
    axes[2].plot([], [], "s", color=GRAY, label="solid = shield ON")
    axes[2].plot([], [], "s", color=GRAY, alpha=0.45, label="faded = shield OFF")
    axes[2].legend(loc="lower right", fontsize=8)
    fig.savefig(FIGURES / "fig4_test_comparison.png")
    plt.close(fig)

    # F5 policy maps (Q-learning, SARSA, DQN; shield ON; prev level = low)
    from matplotlib.colors import ListedColormap
    cmap = ListedColormap(["#d9d8d3", "#a9c8ee", "#2a78d6", "#0d3f7f"])  # sequential: rest -> high
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    for ax, algo in zip(axes, C):
        s, f, g = policy_map(agents[(algo, True, SEEDS[0])], SafetyFilter(), prev_level=1)
        im = ax.imshow(g, origin="lower", extent=[s[0], s[-1], f[0], f[-1]], aspect="auto", cmap=cmap, vmin=-0.5, vmax=3.5)
        ax.axhline(0.6, color="white", lw=1.2, ls="--")
        ax.axvline(0.45, color="white", lw=1.2, ls="--")
        ax.set_title(f"{algo} (shield ON)", loc="left", fontsize=10)
        ax.set_xlabel("Performance score")
        ax.grid(False)
    axes[0].set_ylabel("Fatigue")
    cb = fig.colorbar(im, ax=axes, ticks=[0, 1, 2, 3], fraction=0.025)
    cb.ax.set_yticklabels(LEVEL_NAMES)
    fig.suptitle("Recommended intensity after a LOW session (movement features at median); dashed = safety thresholds",
                 x=0.06, ha="left", fontsize=10, y=1.02)
    fig.savefig(FIGURES / "fig5_policy_maps.png")
    plt.close(fig)

    # F6 example trajectories
    fig, axes = plt.subplots(2, len(example_traces), figsize=(12, 5), sharex=True)
    for j, (cat, (p, tr)) in enumerate(example_traces.items()):
        ax = axes[0, j]
        ax.plot(tr.t, tr.score, color=C["Q-learning"], lw=2, label="score")
        ax.plot(tr.t, tr.fatigue, color=C["SARSA"], lw=2, label="fatigue")
        ax.set_ylim(0, 1)
        ax.set_title(f"{cat} ({p.subject}, {p.exercise})", loc="left", fontsize=10)
        ax2 = axes[1, j]
        ax2.step(tr.t, tr.level, where="mid", color=INK, lw=2, label="recommended level")
        ax2.plot(tr.t, tr.target / 0.3, color=GRAY, lw=1.5, ls="--", label="simulator challenge point")
        ax2.set_yticks([0, 1, 2, 3], LEVEL_NAMES)
        ax2.set_xlabel("Session")
    axes[0, 0].legend(loc="lower right")
    axes[1, 0].legend(loc="upper left", fontsize=8)
    fig.suptitle("Simulated programmes under the shielded Q-learning policy (synthetic responses)", x=0.06, ha="left", fontsize=10)
    fig.savefig(FIGURES / "fig6_example_trajectories.png")
    plt.close(fig)

    # F7 personalisation: mean intensity by category
    cats = ["Expert", "NotExpert", "BackPain", "Parkinson", "Stroke"]
    methods = ["Q-learning", "SARSA", "DQN", "Rule-based progression"]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    w = 0.2
    for i, m in enumerate(methods):
        v = pers[pers.method == m].groupby("category").mean_level.mean().reindex(cats)
        ax.bar(np.arange(len(cats)) + (i - 1.5) * w, v, width=w - 0.02, color=C.get(m, GRAY), label=m)
    ax.set_xticks(np.arange(len(cats)), cats)
    ax.set_ylabel("Mean intensity level (0 rest - 3 high)")
    ax.set_title("Personalisation: mean recommended intensity by subject group (test profiles)", loc="left", fontsize=10)
    ax.legend(ncol=4, fontsize=8, loc="upper right")
    ax.grid(axis="x", visible=False)
    fig.savefig(FIGURES / "fig7_personalisation.png")
    plt.close(fig)

    # F8 counterfactual sensitivity
    fig, ax = plt.subplots(figsize=(8, 3.2))
    feats_ = [c for c in sens.columns if c != "method"]
    for i, row in sens.iterrows():
        ax.bar(np.arange(len(feats_)) + (i - 1) * 0.27, row[feats_].astype(float), width=0.25, color=C[row.method], label=row.method)
    ax.set_xticks(np.arange(len(feats_)), feats_)
    ax.set_ylabel("Share of decisions changed")
    ax.set_title("Global explanation: counterfactual sensitivity of the recommendation to each state feature",
                 loc="left", fontsize=10)
    ax.legend()
    ax.grid(axis="x", visible=False)
    fig.savefig(FIGURES / "fig8_counterfactual_sensitivity.png")
    plt.close(fig)

    # F9 reward sensitivity heatmaps
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.3))
    for ax, (metric, title) in zip(axes, [("improvement", "Score improvement / episode"),
                                          ("overload_rate", "Overload share"),
                                          ("proposed_violation_rate", "Unsafe-action share")]):
        piv = sens_w.pivot(index="w_difficulty", columns="w_safety", values=metric)
        im = ax.imshow(piv.values, cmap="Blues", origin="lower", aspect="auto")
        for (i, j), v in np.ndenumerate(piv.values):
            ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=8,
                    color="white" if v > np.nanmean(piv.values) + 0.5 * np.nanstd(piv.values) else INK)
        ax.set_xticks(range(len(piv.columns)), piv.columns)
        ax.set_yticks(range(len(piv.index)), piv.index)
        ax.set_xlabel("Safety-penalty weight")
        ax.set_title(title, loc="left", fontsize=10)
        ax.grid(False)
    axes[0].set_ylabel("Difficulty-penalty weight")
    fig.suptitle("Reward-weight sensitivity (Q-learning, trained and evaluated without the safety layer)",
                 x=0.06, ha="left", fontsize=10, y=1.02)
    fig.savefig(FIGURES / "fig9_reward_sensitivity.png")
    plt.close(fig)


def _fmt(df, cols, nd=3):
    return df[cols].to_markdown(index=False, floatfmt=f".{nd}f")


def write_results_md(fv, agg, conv, cons, stats, pers_tab, sens, sens_w, meta, calib, robust, audit, pomdp,
                     faith_summary):
    a = agg.copy()
    a["shield"] = a.shield.map({True: "on", False: "off"})
    for m in ["return_", "improvement", "proposed_violation_rate", "overload_rate", "adverse_episode_rate"]:
        a[m] = a[m + "_mean"].map("{:.3f}".format) + " ± " + a[m + "_std"].fillna(0).map("{:.3f}".format)
    a["conv_ep"] = a.convergence_episode.map(lambda v: "" if pd.isna(v) else f"{v:.0f}")
    md = ["# Results (auto-generated by run_experiments.py)\n",
          "All RL numbers come from the **simulated** environment. Movement features and initial "
          "scores are real KIMORE data; every transition and reward is synthetic.\n",
          f"Run config: `{json.dumps(meta)}`\n",
          "## 1. Feature validation (subject-level split)\n",
          fv["correlations"].round(3).to_markdown(index=False), "",
          fv["regression"].round(3).to_markdown(index=False), "",
          fv["classification"].round(3).to_markdown(index=False), "",
          "## 2. Test-set comparison (mean ± sd over seeds)\n",
          "`shield` = safety filter used in training and deployment. Executed rule violations are not listed: "
          "with the filter on they are 0 by construction, so they say nothing about the policy. The safety "
          "evidence is in section 2b.\n",
          a[["method", "shield", "return_", "improvement", "proposed_violation_rate", "overload_rate",
             "adverse_episode_rate", "conv_ep"]].to_markdown(index=False), "",
          "## 2b. Safety audit — what the policy itself would do\n",
          "Executed violations with the filter on are 0 **by design**, so they are not evidence of safety. The "
          "meaningful numbers are (a) how often the raw policy *proposes* a rule-breaking action, and (b) what "
          "happens when the filter is **removed at deployment**, including outcomes the rules do not cover "
          "(overload, adverse events, time spent at or above the fatigue limit). All rates are per session "
          "unless marked per episode.\n",
          audit["table"].to_markdown(index=False, floatfmt=".4f"), "",
          "Paired tests on per-episode unsafe-proposal counts (filter removed at deployment, same test episodes):\n",
          audit["tests"].to_markdown(index=False, floatfmt=".4g"), "",
          "## 3. Convergence and stability\n",
          conv.groupby(["algo", "shield"])[["convergence_episode", "final_val_return", "stability_std_last10pct"]]
          .agg(["mean", "std"]).round(3).to_markdown(), "",
          "## 4. Recommendation consistency\n", cons.round(3).to_markdown(index=False), "",
          "## 5. Statistical tests\n", stats.to_markdown(index=False, floatfmt=".4g"), "",
          "## 6. Personalisation by subject group (shield on)\n", pers_tab.to_markdown(), "",
          "## 7. Counterfactual sensitivity (global explanation)\n", sens.round(3).to_markdown(index=False), "",
          "## 8. Reward-weight sensitivity (Q-learning, no shield)\n",
          sens_w[["w_difficulty", "w_safety", "return_", "improvement", "overload_rate", "proposed_violation_rate",
                  "adverse_episode_rate"]].round(4).to_markdown(index=False), "",
          "## 9. Fatigue calibration from KIMORE (within-session decline across repetitions)\n",
          "fatigue_index = fraction of repetition amplitude / peak speed lost per repetition "
          "(positive = movement deteriorates during the set).\n",
          calib["table"].round(4).to_markdown(index=False), "",
          calib["tests"].to_markdown(index=False, floatfmt=".4g"), "",
          "## 10. Robustness: shielded policies evaluated under shifted simulator settings\n",
          "Agents were trained on the nominal simulator only. `retention` = return / oracle return "
          "in the same scenario (the oracle re-plans with the shifted model, so it is an upper reference).\n",
          robust["wide"].to_markdown(floatfmt=".3f"), "",
          "Retention relative to the oracle:\n", robust["retention"].to_markdown(floatfmt=".3f"), "",
          "Safety under shift (share of sessions with overload / unsafe proposals, mean over scenarios):\n",
          robust["safety"].to_markdown(floatfmt=".4f"), "",
          "## 11. Partial observability: what if the agent cannot see fatigue exactly?\n",
          "`exact` = true fatigue observed (main results); `noisy` = self-reported fatigue with N(0, 0.15) error; "
          "`hidden` = fatigue unobservable, the agent and the safety filter see only recent training load. "
          "`trained on` is the observation mode used in training. True-fatigue metrics are measured on the "
          "simulator's real fatigue, which the filter cannot see in the noisy/hidden modes. "
          "`R1 broken (true)` = sessions where medium/high was delivered while TRUE fatigue >= 0.6.\n",
          pomdp["table"].to_markdown(index=False, floatfmt=".4f"), "",
          "## 12. Explanation faithfulness\n",
          "M1 counterfactual claims re-checked (strict, and at a moderate change); M2 agreement of the "
          "explanation's feature importance with permutation importance; M3 whether decisions flagged "
          "low-confidence (value margin < 0.05) are really less stable; M4 alignment with the model-aware "
          "oracle; M5 stability of the named decisive features under small noise. Mean ± sd over seeds; "
          "300 states from test-subject programmes. See rehab_rl/faithfulness.py.\n",
          faith_summary.to_markdown(), ""]
    (RESULTS / "results.md").write_text("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    main(ap.parse_args().quick)
