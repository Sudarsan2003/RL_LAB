"""Interactive dashboard for the Explainable RL Rehabilitation project.

    .venv/bin/streamlit run dashboard/app.py

Reads results/ (from run_experiments.py) and the saved agents in results/models/.
The Patient Simulator tab runs the trained agents live.
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402
from plotly.subplots import make_subplots  # noqa: E402

from rehab_rl import FEATURES_CSV, FIGURES, PROCESSED, RESULTS  # noqa: E402
from rehab_rl.agents import FixedAgent, OracleAgent, RuleBasedAgent  # noqa: E402
from rehab_rl.env import ACTIONS, RehabEnv, fatigue_calibration, load_profiles  # noqa: E402
from rehab_rl.explain import LEVEL_NAMES, explain, policy_map  # noqa: E402
from rehab_rl.features import EXERCISE_NAMES, FEATURES  # noqa: E402
from rehab_rl.models import get_agent  # noqa: E402
from rehab_rl.safety import SafetyFilter  # noqa: E402

st.set_page_config(page_title="Explainable RL Rehabilitation", page_icon="🦾", layout="wide")

COL = {"Q-learning": "#2a78d6", "SARSA": "#eb6834", "DQN": "#1baf7a"}
GRAY = "#8a8985"
GROUP_COL = {"Healthy (CG)": "#2a78d6", "Patients (GPP)": "#eb6834"}
CATS = ["Expert", "NotExpert", "BackPain", "Parkinson", "Stroke"]
RL = ["Q-learning", "SARSA", "DQN"]
BASELINES = ["Rule-based progression", "Fixed low", "Fixed medium", "Fixed high", "Random"]
LAYOUT = dict(margin=dict(l=10, r=10, t=40, b=10), font=dict(size=13), legend_title_text="")


def color_of(m: str) -> str:
    return COL.get(m, COL["DQN"] if m.startswith("DQN") else GRAY)


# ---------------------------------------------------------------- data loaders
@st.cache_data
def csv(name: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS / name)


@st.cache_data
def features_df() -> pd.DataFrame:
    df = fatigue_calibration(pd.read_csv(FEATURES_CSV))
    df["group"] = np.where(df.healthy == 1, "Healthy (CG)", "Patients (GPP)")
    return df


@st.cache_resource
def agent(algo: str, shield: bool):
    return get_agent(algo, shield)


@st.cache_resource
def profiles(split: str):
    return load_profiles(split)


if not (RESULTS / "test_results.csv").exists():
    st.error("No results found. Run `.venv/bin/python run_experiments.py` first.")
    st.stop()

# ---------------------------------------------------------------- header
st.title("Explainable Reinforcement Learning for Personalized Rehabilitation")
st.caption("KIMORE dataset · Q-learning, SARSA, DQN · safety layer · explanations — 24DS742 semester project")
st.warning("Research prototype. Patient profiles start from real KIMORE recordings, but every response to an "
           "exercise intensity is **simulated**. Nothing here is a clinical recommendation.", icon="⚠️")

tabs = st.tabs(["Overview", "Data & features", "Patient simulator", "Results", "Safety audit", "Explainability",
                "Robustness"])

# ================================================================ OVERVIEW
with tabs[0]:
    res = csv("test_results.csv")
    sh = res[res.shield == True]  # noqa: E712
    best_rl = sh[sh.method.isin(RL)].sort_values("return__mean", ascending=False).iloc[0]
    best_base = sh[sh.method.isin(BASELINES)].sort_values("return__mean", ascending=False).iloc[0]
    oracle = sh[sh.method == "Model-aware oracle"].iloc[0]
    rob = csv("robustness.csv")
    w = rob.pivot_table(index="scenario", columns="method", values="return_")
    retention = (w[best_rl.method] / w["Model-aware oracle"]).median()
    feats = features_df()

    c = st.columns(5)
    c[0].metric("Recordings · subjects", f"{len(feats)} · {feats.subject.nunique()}")
    c[1].metric(f"Best RL return ({best_rl.method})", f"{best_rl.return__mean:.2f}",
                f"{best_rl.return__mean - best_base.return__mean:+.2f} vs best baseline")
    c[2].metric("Share of oracle return", f"{best_rl.return__mean / oracle.return__mean:.0%}")
    aud = csv("safety_audit.csv")
    raw = aud[aud.method.isin(RL) & (aud.trained_with_filter == "yes") & (aud.deployed_with_filter == "no")]
    c[3].metric("Unsafe proposals, filter removed", f"{raw.proposed_violation_rate.max():.1%}",
                help="Worst RL agent: share of sessions in which the policy itself proposes a rule-breaking action "
                     "when the safety filter is switched off at deployment. (With the filter on, executed "
                     "violations are 0 by construction, so that number is not shown as evidence.)")
    c[4].metric("Median robustness retention", f"{retention:.0%}",
                help="Return as a share of the oracle, median over 14 shifted simulator settings")

    st.subheader("System pipeline")
    st.graphviz_chart("""
        digraph G { rankdir=TB; nodesep=0.35; ranksep=0.45;
          node [shape=box, style="rounded,filled", fillcolor="#eef4fc", color="#2a78d6", fontname="Helvetica",
                fontsize=16, margin="0.15,0.08"]; edge [color="#8a8985", fontname="Helvetica", fontsize=13];
          K [label="KIMORE\ndata"]; C [label="Cleaning"]; F [label="Features\n+ fatigue"];
          E [label="Simulated\npatient"]; A [label="RL agent\nQ / SARSA / DQN"];
          S [label="Safety\nfilter", fillcolor="#fdeee8", color="#eb6834"];
          X [label="Explanation", fillcolor="#e8f7f1", color="#1baf7a"]; R [label="Recommendation"];
          {rank=same; K; C; F; E;} {rank=same; A; S; X; R;}
          K->C->F->E; E->A [label="state"]; A->S [label="proposal"]; S->X->R; S->E [label="action", constraint=false];
        }""", use_container_width=True)
    st.subheader("State, actions, reward")
    st.markdown("""
- **State:** ROM, speed, smoothness, consistency (percentiles), performance score, fatigue, previous intensity
- **Actions:** rest · low · medium · high · repeat
- **Reward:** 10·Δscore − 2·overload − 1·(safety rules broken) − 2 if adverse event
- **Training:** profiles from 55 train subjects; learning curves on 11 val subjects; all numbers below on **11 unseen test subjects**
- **Fatigue** susceptibility per profile is calibrated from the real within-session decline across repetitions
""")

    st.subheader("Headline comparison (safety layer on, test subjects)")
    order = RL + BASELINES + ["Model-aware oracle"]
    d = sh.set_index("method").reindex(order).reset_index()
    fig = go.Figure(go.Bar(x=d.return__mean, y=d.method, orientation="h", marker_color=[color_of(m) for m in d.method],
                           error_x=dict(type="data", array=d.return__std.fillna(0), color="#52514e"),
                           hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
    fig.update_layout(height=380, yaxis=dict(autorange="reversed"), xaxis_title="Mean episode return", **LAYOUT)
    st.plotly_chart(fig, use_container_width=True)

# ================================================================ DATA
with tabs[1]:
    feats = features_df()
    st.subheader("Dataset")
    c1, c2 = st.columns(2)
    with c1:
        cnt = feats.groupby(["category", "split"]).size().reset_index(name="recordings")
        fig = px.bar(cnt, x="category", y="recordings", color="split", category_orders={"category": CATS},
                     color_discrete_map={"train": "#2a78d6", "val": "#eda100", "test": "#eb6834"},
                     title="Usable recordings by group and subject-level split")
        fig.update_layout(height=340, **LAYOUT)
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        fig = px.box(feats, x="category", y="TS_norm", color="group", category_orders={"category": CATS},
                     color_discrete_map=GROUP_COL, title="Real clinical score (TS, normalised) by group", points=False)
        fig.update_layout(height=340, **LAYOUT)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Movement features")
    c1, c2 = st.columns([1, 3])
    with c1:
        f = st.radio("Feature", FEATURES, format_func=str.capitalize)
        scale = st.radio("Scale", ["Percentile (used by the agent)", "Raw value"])
        st.caption("Percentiles are computed per exercise against training subjects only and oriented so that "
                   "higher = more like high-scoring subjects.")
    with c2:
        col = f + "_pct" if scale.startswith("Percentile") else f
        fig = px.box(feats, x="exercise", y=col, color="group", color_discrete_map=GROUP_COL, points=False,
                     title=f"{f.capitalize()} by exercise",
                     labels={"exercise": "Exercise"}, category_orders={"exercise": list(EXERCISE_NAMES)})
        fig.update_xaxes(ticktext=[f"{k} · {v}" for k, v in EXERCISE_NAMES.items()], tickvals=list(EXERCISE_NAMES))
        fig.update_layout(height=380, **LAYOUT)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Do the features carry clinical information? (subject-level split)")
    c1, c2, c3 = st.columns(3)
    c1.markdown("**Spearman correlation with clinical score**")
    c1.dataframe(csv("feature_validation_correlations.csv").round(3), hide_index=True)
    c2.markdown("**Predicting the clinical score**")
    c2.dataframe(csv("feature_validation_regression.csv").round(3), hide_index=True)
    c3.markdown("**Healthy vs patient classification**")
    c3.dataframe(csv("feature_validation_classification.csv").round(3), hide_index=True)
    st.info("Range of motion is the most informative feature (ρ ≈ 0.39). Overall the features only weakly "
            "predict the clinical score — a stated limitation of the project.")

    st.subheader("Fatigue calibration from real repetitions")
    c1, c2 = st.columns([3, 2])
    with c1:
        d = feats.dropna(subset=["fatigue_index"]).assign(pct=lambda x: x.fatigue_index * 100)
        fig = px.box(d, x="category", y="pct", color="group", color_discrete_map=GROUP_COL, points=False,
                     category_orders={"category": CATS},
                     labels={"pct": "% quality lost per repetition", "category": ""},
                     title="Within-session decline across repetitions (positive = deteriorates)")
        fig.add_hline(y=0, line_color="#52514e", line_width=1)
        fig.update_layout(height=360, **LAYOUT)
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        st.dataframe(csv("fatigue_calibration_by_group.csv").round(4), hide_index=True)
        st.dataframe(csv("fatigue_calibration_tests.csv"), hide_index=True)

# ================================================================ SIMULATOR
with tabs[2]:
    st.subheader("Run a simulated programme with a trained agent")
    test_p = profiles("test")
    c1, c2, c3, c4 = st.columns([1.2, 2.2, 1.4, 1])
    cat = c1.selectbox("Patient group", ["All"] + CATS, index=4)
    idxs = [i for i, p in enumerate(test_p) if cat == "All" or p.category == cat]
    pi = c2.selectbox("Test-subject profile", idxs, format_func=lambda i: (
        f"{test_p[i].subject} · {test_p[i].exercise} {EXERCISE_NAMES[test_p[i].exercise]} · "
        f"real TS {test_p[i].score:.2f} · fatigue ×{test_p[i].fatigue_mult:.2f}"))
    algo = c3.selectbox("Policy", RL + ["Rule-based progression", "Fixed medium", "Model-aware oracle"])
    shield_on = c4.toggle("Safety layer", value=True)
    seed = c4.number_input("Episode seed", 0, 9999, 7, step=1)

    cfg = (pi, algo, shield_on, int(seed))
    S = st.session_state
    if S.get("cfg") != cfg or st.button("Reset programme"):
        env = RehabEnv(test_p, seed=int(seed))
        obs, _ = env.reset(seed=int(seed), options={"profile_index": pi})
        if algo in RL:
            ag = agent(algo, shield_on)
        elif algo == "Rule-based progression":
            ag = RuleBasedAgent()
        elif algo == "Fixed medium":
            ag = FixedAgent(2, "Fixed medium")
        else:
            ag = OracleAgent(env)
        S.cfg, S.env, S.agent, S.obs, S.hist, S.done = cfg, env, ag, obs, [], False

    env, ag, shield = S.env, S.agent, SafetyFilter(enabled=shield_on)

    def explain_now(o):
        a = copy.deepcopy(ag) if isinstance(ag, RuleBasedAgent) else ag  # explanation must not change agent state
        return explain(a, shield, o)

    def step(manual: str | None):
        o = S.obs
        e = explain_now(o)
        if manual and manual != "Agent's choice":
            proposed = ACTIONS.index(manual)
            executed, viol, over = shield(o, proposed, ag.q_values(o))
            note = (f"Manual choice {manual.upper()}" + (f" blocked by {', '.join(viol)} → {ACTIONS[executed]}"
                                                         if over else ""))
            if isinstance(ag, RuleBasedAgent):
                ag.last_score = o[4]
        else:
            proposed = ag.act(o, greedy=True)
            executed, viol, over = shield(o, proposed, ag.q_values(o))
            note = e["text"]
        o2, r, term, trunc, info = env.step(executed)
        S.hist.append(dict(session=env.t, score=float(o[4]), fatigue=float(o[5]), proposed=ACTIONS[proposed],
                           executed=ACTIONS[executed], level=info["level"], intensity=LEVEL_NAMES[info["level"]],
                           blocked=", ".join(viol) if over else "", overload=info["overload"] > 0,
                           reward=r, new_score=env.score, new_fatigue=env.fatigue, target=info["target"],
                           explanation=note))
        S.obs, S.done = o2, term or trunc

    b1, b2, b3, _ = st.columns([1.3, 1.3, 2, 3])
    manual = b3.selectbox("Next session action", ["Agent's choice", "rest", "low", "medium", "high"],
                          help="Override the agent to see how the safety layer reacts.")
    if b1.button("▶ Next session", disabled=S.done, type="primary"):
        step(manual)
    if b2.button("⏩ Run to end", disabled=S.done):
        while not S.done:
            step(None)

    m = st.columns(5)
    m[0].metric("Session", f"{env.t} / {env.horizon}")
    m[1].metric("Performance score", f"{env.score:.3f}", f"{env.score - env.initial_score:+.3f} since start")
    m[2].metric("Fatigue", f"{env.fatigue:.2f}")
    m[3].metric("Cumulative reward", f"{sum(h['reward'] for h in S.hist):.2f}")
    m[4].metric("Safety blocks", sum(bool(h["blocked"]) for h in S.hist))

    if not S.done:
        e = explain_now(S.obs)
        st.markdown(f"**Next recommendation → {e['level'].upper()}**")
        st.info(e["text"])
        if e.get("q"):
            qd = pd.DataFrame({"action": list(e["q"]), "value": list(e["q"].values())})
            allowed = shield.rules.allowed(S.obs)
            qd["status"] = np.where(allowed, "allowed", "blocked by safety rule")
            fig = px.bar(qd, x="action", y="value", color="status", title="Estimated action values (Q)",
                         color_discrete_map={"allowed": color_of(algo), "blocked by safety rule": "#d9d8d3"})
            fig.update_layout(height=260, **LAYOUT)
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.success(f"Programme finished: score {env.initial_score:.3f} → {env.score:.3f}.")

    if S.hist:
        h = pd.DataFrame(S.hist)
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.6, 0.4], vertical_spacing=0.08,
                            subplot_titles=("Score and fatigue after each session", "Delivered intensity"))
        fig.add_trace(go.Scatter(x=h.session, y=h.new_score, name="score", line=dict(color="#2a78d6", width=3)), 1, 1)
        fig.add_trace(go.Scatter(x=h.session, y=h.new_fatigue, name="fatigue", line=dict(color="#eb6834", width=3)),
                      1, 1)
        fig.add_hline(y=0.6, line_dash="dot", line_color="#eb6834", row=1, col=1,
                      annotation_text="R1 fatigue limit", annotation_position="top left")
        fig.add_trace(go.Scatter(x=h.session, y=h.level, name="intensity", mode="lines+markers",
                                 line=dict(color="#0b0b0b", shape="hvh", width=2)), 2, 1)
        fig.add_trace(go.Scatter(x=h.session, y=h.target / 0.3, name="simulator challenge point",
                                 line=dict(color=GRAY, dash="dash")), 2, 1)
        blk = h[h.blocked != ""]
        if len(blk):
            fig.add_trace(go.Scatter(x=blk.session, y=blk.level, mode="markers", name="safety block",
                                     marker=dict(symbol="x", size=12, color="#e34948")), 2, 1)
        fig.update_yaxes(range=[0, 1], row=1, col=1)
        fig.update_yaxes(tickvals=[0, 1, 2, 3], ticktext=LEVEL_NAMES, range=[-0.3, 3.3], row=2, col=1)
        fig.update_xaxes(title_text="Session", row=2, col=1)
        fig.update_layout(height=520, **LAYOUT)
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(h[["session", "score", "fatigue", "proposed", "executed", "intensity", "blocked", "overload",
                        "reward", "explanation"]].round(3), hide_index=True, use_container_width=True)

# ================================================================ RESULTS
with tabs[3]:
    res = csv("test_results.csv")
    c1, c2 = st.columns([1, 3])
    with c1:
        metric = st.radio("Metric", {"return_": "Episode return", "improvement": "Score improvement",
                                     "overload_rate": "Overload share", "proposed_violation_rate": "Unsafe proposals",

                                     "adverse_episode_rate": "Adverse-event episodes"}.items(),
                          format_func=lambda kv: kv[1])[0]
        mode = st.radio("Safety layer", ["On", "Off", "Both"], horizontal=True)
    with c2:
        d = res.copy()
        d["safety"] = d.shield.map({True: "on", False: "off"})
        if mode != "Both":
            d = d[d.safety == mode.lower()]
        order = RL + ["DQN (shield, no blocked-action update)"] + BASELINES + ["Model-aware oracle"]
        fig = px.bar(d, y="method", x=metric + "_mean", error_x=metric + "_std", color="safety", barmode="group",
                     orientation="h", category_orders={"method": order},
                     color_discrete_map={"on": "#2a78d6", "off": "#a9c8ee"}, labels={metric + "_mean": metric})
        fig.update_layout(height=480, **LAYOUT)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Statistical tests")
    st.dataframe(csv("statistical_tests.csv"), hide_index=True, use_container_width=True)
    c1, c2 = st.columns(2)
    c1.subheader("Recommendation consistency")
    c1.dataframe(csv("consistency.csv").round(3), hide_index=True)
    c2.subheader("Convergence")
    conv = csv("convergence.csv").groupby(["algo", "shield"])[["convergence_episode", "final_val_return",
                                                                "stability_std_last10pct"]].mean().round(3)
    c2.dataframe(conv)

    st.subheader("Personalisation: what each policy recommends per patient group")
    pers = csv("personalisation_by_category.csv")
    fig = px.bar(pers, x="category", y="mean_level", color="method", barmode="group",
                 category_orders={"category": CATS}, color_discrete_map={**COL, "Rule-based progression": GRAY},
                 labels={"mean_level": "Mean intensity (0 rest – 3 high)"})
    fig.update_layout(height=340, **LAYOUT)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Learning curves")
    c1, c2 = st.columns(2)
    for c, f in zip((c1, c2), ("fig2_training_curves.png", "fig3_validation_curves.png")):
        if (FIGURES / f).exists():
            c.image(str(FIGURES / f), use_container_width=True)

# ================================================================ SAFETY AUDIT
with tabs[4]:
    st.subheader("Safety audit — what the policy itself would do")
    st.info("With the safety filter on, executed rule violations are **0 by construction**: the filter replaces any "
            "rule-breaking action. That number therefore says nothing about the policy. The evidence shown here is "
            "(1) how often the raw policy **proposes** an unsafe action and (2) what happens when the filter is "
            "**removed at deployment**, including outcomes the rules do not cover.", icon="🛡️")
    aud = csv("safety_audit.csv")
    order = RL + ["DQN (shield, no blocked-action update)", "Rule-based progression", "Fixed medium", "Fixed high",
                  "Random", "Fixed low", "Model-aware oracle"]
    c1, c2 = st.columns([1, 3])
    with c1:
        tr = st.radio("RL agents trained", ["with filter", "without filter"], key="aud_tr")
        dep = st.radio("Deployed", ["without filter", "with filter"], key="aud_dep")
    trv, depv = ("yes" if tr == "with filter" else "no"), ("yes" if dep == "with filter" else "no")
    sel = aud[((aud.trained_with_filter == trv) | (aud.trained_with_filter == "n/a")) & (aud.deployed_with_filter == depv)]
    with c2:
        d = sel.melt(id_vars="method", value_vars=["proposed_R1_rate", "proposed_R2_rate", "proposed_R3_rate"],
                     var_name="rule", value_name="rate")
        d["rule"] = d.rule.str.extract(r"(R\d)")[0].map({"R1": "R1 fatigue limit", "R2": "R2 low-score cap",
                                                          "R3": "R3 gradual progression"})
        fig = px.bar(d, y="method", x="rate", color="rule", orientation="h", category_orders={"method": order},
                     color_discrete_sequence=["#2a78d6", "#eda100", "#e87ba4"],
                     title="Unsafe proposals per session, by rule broken", labels={"rate": "share of sessions"})
        fig.update_layout(height=420, **LAYOUT)
        st.plotly_chart(fig, use_container_width=True)
    d = sel.melt(id_vars="method", value_vars=["overload_rate", "high_fatigue_rate", "adverse_episode_rate"],
                 var_name="outcome", value_name="rate")
    d["outcome"] = d.outcome.map({"overload_rate": "overload (sessions)", "high_fatigue_rate": "fatigue ≥ 0.6 (sessions)",
                                  "adverse_episode_rate": "adverse event (episodes)"})
    fig = px.bar(d, y="method", x="rate", color="outcome", barmode="group", orientation="h",
                 category_orders={"method": order}, color_discrete_sequence=["#eb6834", "#6250d6", "#e34948"],
                 title=f"Outcomes the rules don't directly cover — deployed {dep}", labels={"rate": "share"})
    fig.update_layout(height=460, **LAYOUT)
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("**Full audit table** (rates per session unless noted; seeds averaged)")
    st.dataframe(aud.round(4), hide_index=True, use_container_width=True)
    st.markdown("**Paired tests** — unsafe proposals per episode, filter removed, same test episodes")
    st.dataframe(csv("safety_audit_tests.csv"), hide_index=True, use_container_width=True)
    rob = csv("robustness.csv")
    st.markdown("**Unsafe proposals under the 14 shifted simulators** (filter on; proposals are still the raw policy)")
    piv = rob.pivot(index="scenario", columns="method", values="proposed_violation_rate").reindex(
        list(dict.fromkeys(rob.scenario)))
    fig = px.imshow(piv, text_auto=".3f", aspect="auto", color_continuous_scale="Oranges", zmin=0)
    fig.update_layout(height=480, coloraxis_showscale=False, **LAYOUT)
    st.plotly_chart(fig, use_container_width=True)

# ================================================================ EXPLAINABILITY
with tabs[5]:
    st.subheader("Policy map — what the agent recommends across states")
    c1, c2 = st.columns([1, 3])
    with c1:
        algo_e = st.selectbox("Agent", RL, key="pm_algo")
        sh_e = st.toggle("Safety layer", True, key="pm_shield")
        prev = st.select_slider("Previous session", options=LEVEL_NAMES, value="low")
        feat_v = st.slider("Movement features (all four)", 0.0, 1.0, 0.5, 0.05,
                           help="Percentile of ROM, speed, smoothness and consistency")
    with c2:
        s_, f_, g = policy_map(agent(algo_e, sh_e), SafetyFilter(enabled=sh_e), LEVEL_NAMES.index(prev), feat_v, n=41)
        fig = go.Figure(go.Heatmap(
            z=g, x=s_, y=f_, zmin=-0.5, zmax=3.5,
            colorscale=[[0, "#d9d8d3"], [0.25, "#d9d8d3"], [0.25, "#a9c8ee"], [0.5, "#a9c8ee"], [0.5, "#2a78d6"],
                        [0.75, "#2a78d6"], [0.75, "#0d3f7f"], [1, "#0d3f7f"]],
            colorbar=dict(tickvals=[0, 1, 2, 3], ticktext=LEVEL_NAMES),
            customdata=np.array(LEVEL_NAMES)[g],
            hovertemplate="score %{x:.2f}<br>fatigue %{y:.2f}<br>→ %{customdata}<extra></extra>"))
        fig.add_hline(y=0.6, line_dash="dash", line_color="white", annotation_text="R1")
        fig.add_vline(x=0.45, line_dash="dash", line_color="white", annotation_text="R2")
        fig.update_layout(height=430, xaxis_title="Performance score", yaxis_title="Fatigue", **LAYOUT)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Explain a single state")
    c = st.columns(6)
    vals = [c[i].slider(n, 0.0, 1.0, v, 0.05, key=f"x_{n}") for i, (n, v) in enumerate(
        [("ROM", 0.4), ("speed", 0.5), ("smoothness", 0.5), ("consistency", 0.3), ("score", 0.6), ("fatigue", 0.2)])]
    o = np.array(vals + [LEVEL_NAMES.index(prev) / 3], np.float32)
    e = explain(agent(algo_e, sh_e), SafetyFilter(enabled=sh_e), o)
    st.markdown(f"**{algo_e} recommends → {e['level'].upper()}**")
    st.info(e["text"])
    if e["counterfactuals"]:
        st.dataframe(pd.DataFrame(e["counterfactuals"]).rename(columns={"level": "new recommendation"}),
                     hide_index=True)

    st.subheader("Global explanation — counterfactual sensitivity")
    sens = csv("counterfactual_sensitivity.csv").melt(id_vars="method", var_name="feature", value_name="share")
    fig = px.bar(sens, x="feature", y="share", color="method", barmode="group", color_discrete_map=COL,
                 labels={"share": "Share of decisions that change"})
    fig.update_layout(height=320, **LAYOUT)
    st.plotly_chart(fig, use_container_width=True)
    st.subheader("Are the explanations faithful?")
    st.caption("Quantitative checks of the explanation module on 300 states from test-subject programmes "
               "(mean over 5 seeds). 1 = perfect unless noted.")
    fpath = RESULTS / "explanation_faithfulness_per_seed.csv"
    if fpath.exists():
        ff = pd.read_csv(fpath)
        keys = {"M1_cf_validity": "M1 counterfactual claims hold",
                "M1_monotone_consistency": "M1 claims hold at moderate change",
                "M2_spearman_cf_vs_perm": "M2 agrees with permutation importance",
                "M4_driver_precision_vs_oracle": "M4 named drivers matter to the oracle",
                "M4_spearman_importance_vs_oracle": "M4 importance agrees with oracle",
                "M5_driver_jaccard_under_noise": "M5 drivers stable under noise"}
        d = ff.groupby("method", sort=False)[list(keys)].mean().reset_index().melt(id_vars="method")
        d["check"] = d.variable.map(keys)
        fig = px.bar(d, y="check", x="value", color="method", barmode="group", orientation="h",
                     color_discrete_map=COL, range_x=[0, 1.05], category_orders={"check": list(keys.values())})
        fig.update_layout(height=420, **LAYOUT)
        st.plotly_chart(fig, use_container_width=True)
        m = ff.groupby("method", sort=False)[["M3_seed_disagreement_low_margin", "M3_seed_disagreement_high_margin",
                                             "M3_flip_rate_low_margin", "M3_flip_rate_high_margin",
                                             "low_margin_share"]].mean()
        st.markdown("**M3 — does 'low confidence' mean anything?** Decisions the explanation flags as "
                    "low-confidence (value margin < 0.05) should be less stable.")
        st.dataframe(m.round(3))
        imp = ff.groupby("method", sort=False).mean(numeric_only=True)
        feats_ = [c[7:] for c in ff.columns if c.startswith("cf_imp_")]
        algo_i = st.selectbox("Importance comparison for", RL, key="faith_algo")
        d = pd.DataFrame({"feature": feats_ * 3,
                          "method": ["explanation (counterfactual)"] * len(feats_) + ["permutation"] * len(feats_)
                          + ["oracle (ground truth)"] * len(feats_),
                          "importance": np.r_[[imp.loc[algo_i, "cf_imp_" + f] for f in feats_],
                                              [imp.loc[algo_i, "perm_imp_" + f] for f in feats_],
                                              [imp.loc[algo_i, "oracle_imp_" + f] for f in feats_]]})
        fig = px.bar(d, x="feature", y="importance", color="method", barmode="group",
                     color_discrete_sequence=[COL[algo_i], "#eda100", "#0b0b0b"],
                     labels={"importance": "share of decisions changed"})
        fig.update_layout(height=320, **LAYOUT)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Run run_experiments.py to generate the faithfulness results.")

    with st.expander("Example explained programmes (from run_experiments.py)"):
        st.markdown((RESULTS / "explanations.md").read_text())

# ================================================================ ROBUSTNESS
with tabs[6]:
    rob = csv("robustness.csv")
    cols = RL + ["Rule-based progression", "Fixed low", "Fixed medium", "Model-aware oracle"]
    scen = list(dict.fromkeys(rob.scenario))
    st.subheader("Policies trained on the nominal simulator, tested under shifted dynamics")
    show = st.multiselect("Methods", cols, default=cols)
    d = rob[rob.method.isin(show)]
    fig = px.scatter(d, x="return_", y="scenario", color="method", symbol="method",
                     category_orders={"scenario": scen, "method": cols},
                     color_discrete_map={**COL, "Rule-based progression": GRAY, "Fixed low": "#b5b4ae",
                                         "Fixed medium": "#5f5e5a", "Model-aware oracle": "#0b0b0b"},
                     labels={"return_": "Mean test return (safety on)", "scenario": ""})
    fig.update_traces(marker=dict(size=12, line=dict(width=1, color="white")))
    fig.update_layout(height=560, **LAYOUT)
    st.plotly_chart(fig, use_container_width=True)

    w = rob.pivot(index="scenario", columns="method", values="return_").reindex(scen)
    ret = w[cols[:-1]].div(w["Model-aware oracle"], axis=0)
    fig = px.imshow(ret.clip(-1, 1), text_auto=".0%", aspect="auto", color_continuous_scale="Blues",
                    zmin=0, zmax=1, title="Retention: return as a share of the oracle in the same scenario")
    fig.update_layout(height=520, coloraxis_showscale=False, **LAYOUT)
    st.plotly_chart(fig, use_container_width=True)

    c1, c2 = st.columns(2)
    c1.subheader("Safety under shift (mean over scenarios)")
    c1.dataframe(rob.groupby("method")[["overload_rate", "proposed_violation_rate", "executed_violation_rate",
                                        "adverse_episode_rate"]].mean().reindex(cols).round(4))
    c2.subheader("Reward-weight sensitivity (Q-learning, no shield)")
    rs = csv("reward_sensitivity.csv")
    piv = rs.pivot(index="w_difficulty", columns="w_safety", values="proposed_violation_rate")
    fig = px.imshow(piv, text_auto=".3f", color_continuous_scale="Blues", aspect="auto",
                    labels=dict(x="safety-penalty weight", y="difficulty-penalty weight", color="unsafe share"))
    fig.update_layout(height=300, **LAYOUT)
    c2.plotly_chart(fig, use_container_width=True)

    st.subheader("Partial observability — what if fatigue cannot be seen exactly?")
    st.caption("exact = true fatigue observed · noisy = self-reported fatigue with error (sd 0.15) · hidden = only "
               "recent training load is visible. The safety filter can only use what is observed, so 'R1 broken "
               "(true)' counts medium/high sessions delivered while the TRUE fatigue was at or above 0.6.")
    ppath = RESULTS / "partial_observability.csv"
    if ppath.exists():
        po = pd.read_csv(ppath)
        dyn = st.radio("Dynamics", list(dict.fromkeys(po.dynamics)), horizontal=True, key="po_dyn")
        d = po[(po.dynamics == dyn)].copy()
        d["setting"] = np.where(d.trained_on == "-", d.observed, "trained " + d.trained_on + " → sees " + d.observed)
        c1, c2 = st.columns(2)
        for c, metric, title in ((c1, "return_", "Mean test return"),
                                 (c2, "R1 broken (true)", "Sessions breaking R1 on TRUE fatigue")):
            fig = px.bar(d, x="setting", y=metric, color="method", barmode="group", title=title,
                         color_discrete_map={**COL, "Model-aware oracle": "#0b0b0b"})
            fig.update_layout(height=380, xaxis_title="", **LAYOUT)
            c.plotly_chart(fig, use_container_width=True)
        st.dataframe(d.drop(columns=["setting"]).round(4), hide_index=True, use_container_width=True)
