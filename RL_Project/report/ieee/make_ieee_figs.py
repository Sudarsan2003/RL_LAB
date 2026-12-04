"""Compact, column-width figures for the IEEE-format paper (report/ieee/figs/).

    .venv/bin/python report/ieee/make_ieee_figs.py

Everything is drawn from results/ and data/processed/; the learning curves are recomputed
(greedy validation return during training, 3 algorithms x 5 seeds, safety filter on).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from rehab_rl import RESULTS  # noqa: E402

OUT = Path(__file__).resolve().parent / "figs"
OUT.mkdir(exist_ok=True)
COL, SPAN = 3.45, 7.1  # inches
C = {"Q-learning": "#2a78d6", "SARSA": "#eb6834", "DQN": "#1baf7a"}
GRAY, INK, MUTED = "#8a8985", "#111111", "#555555"
plt.rcParams.update({
    "font.family": "Times New Roman", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.spines.top": False,
    "axes.spines.right": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.grid": True, "grid.color": "#e3e3e3", "grid.linewidth": 0.5, "legend.frameon": False,
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)
    print("wrote", name)


# ------------------------------------------------------------------ 1 pipeline (span)
def pipeline():
    fig, ax = plt.subplots(figsize=(SPAN, 1.55))
    ax.set_xlim(0, 14.2); ax.set_ylim(0, 3); ax.axis("off")
    boxes = [("KIMORE\nrecordings", "#f1f0ed", GRAY), ("Cleaning +\nsplit", "#f1f0ed", GRAY),
             ("Features +\nfatigue index", "#eaf2fc", C["Q-learning"]), ("Simulated\npatient", "#e6f6ef", C["DQN"]),
             ("RL agent", "#eaf2fc", C["Q-learning"]), ("Safety\nfilter", "#fdeee8", C["SARSA"]),
             ("Explanation", "#eeecfb", "#6250d6")]
    xs = [0.1 + i * 2.03 for i in range(7)]
    for (t, fc, ec), x in zip(boxes, xs):
        ax.add_patch(FancyBboxPatch((x, 1.15), 1.75, 1.1, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc,
                                    ec=ec, lw=1))
        ax.text(x + 0.875, 1.7, t, ha="center", va="center", fontsize=7.2)
    for i in range(6):
        ax.add_patch(FancyArrowPatch((xs[i] + 1.77, 1.7), (xs[i + 1] - 0.02, 1.7), arrowstyle="-|>", mutation_scale=8,
                                     color=INK, lw=0.8))
    ax.add_patch(FancyArrowPatch((xs[5] + 0.875, 1.12), (xs[3] + 0.875, 1.12), arrowstyle="-|>", mutation_scale=8,
                                 color=MUTED, lw=0.8, connectionstyle="arc3,rad=-0.45"))
    ax.text(xs[4] + 0.875, 0.12, "executed action → next state and reward (20 sessions)", ha="center", fontsize=6.8,
            color=MUTED)
    ax.text(xs[1] + 0.875, 2.6, "real data", ha="center", fontsize=7, color=MUTED, style="italic")
    ax.text(xs[4] + 0.875, 2.6, "simulation and learning", ha="center", fontsize=7, color=MUTED, style="italic")
    save(fig, "pipeline.png")


# ------------------------------------------------------------------ 2 fatigue index (col)
def fatigue():
    d = pd.read_csv(RESULTS / "fatigue_calibration_by_group.csv").set_index("category")
    order = ["Expert", "NotExpert", "BackPain", "Stroke", "Parkinson"]
    lab = ["Expert", "Non-expert", "Back pain", "Stroke", "Parkinson's"]
    v = 100 * d.loc[order, "fatigue_index_median"]
    mf = d.loc[order, "fatigue_mult_mean"]
    fig, ax = plt.subplots(figsize=(COL, 1.75))
    cols = [C["Q-learning"] if c in ("Expert", "NotExpert") else C["SARSA"] for c in order]
    ax.bar(range(5), v, color=cols, width=0.6)
    ax.axhline(0, color=MUTED, lw=0.6)
    for i, (a, b) in enumerate(zip(v, mf)):
        ax.text(i, a + (0.08 if a >= 0 else -0.08), f"{a:+.1f}%\n$m_f$={b:.2f}", ha="center",
                va="bottom" if a >= 0 else "top", fontsize=6.5)
    ax.set_xticks(range(5), lab)
    ax.set_ylabel("Quality lost per repetition (%)")
    ax.set_ylim(-1.75, 1.3)
    ax.grid(axis="x", visible=False)
    save(fig, "fatigue.png")


# ------------------------------------------------------------------ 3 learning curves (col), recomputed
def learning():
    from rehab_rl.agents import DQNAgent, TabularAgent, run_episode, train
    from rehab_rl.env import RehabEnv, load_profiles
    from rehab_rl.safety import SafetyFilter
    tr, va = load_profiles("train"), load_profiles("val")
    sh = SafetyFilter()

    def ev(agent):
        env = RehabEnv(va, seed=50_000)
        return np.mean([run_episode(env, agent, sh, True, False, {"seed": 50_000 + k, "options": {"profile_index": k}})
                        ["ret"] for k in range(len(va))])

    curves = {}
    for algo, eps in (("Q-learning", 4000), ("SARSA", 4000), ("DQN", 3000)):
        cs = []
        for seed in range(5):
            ag = DQNAgent(seed=seed) if algo == "DQN" else TabularAgent("q" if algo == "Q-learning" else "sarsa", seed=seed)
            _, curve = train(ag, RehabEnv(tr, seed=seed), sh, eps, eval_fn=ev, eval_every=200)
            cs.append(curve)
            print(algo, seed, "done")
        curves[algo] = cs
    fig, ax = plt.subplots(figsize=(COL, 1.9))
    for algo, cs in curves.items():
        ep = np.array([c[0] for c in cs[0]])
        V = np.array([[c[1] for c in cc] for cc in cs])
        ax.plot(ep, V.mean(0), color=C[algo], lw=1.2, label=algo)
        ax.fill_between(ep, V.mean(0) - V.std(0), V.mean(0) + V.std(0), color=C[algo], alpha=0.15, lw=0)
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Greedy validation return")
    ax.legend(loc="lower right", ncol=3)
    save(fig, "learning.png")


# ------------------------------------------------------------------ 4 test performance (col)
def performance():
    d = pd.read_csv(RESULTS / "test_results.csv")
    d = d[d.shield].set_index("method")
    rows = [("Q-learning", "Q-learning"), ("DQN", "DQN"), ("SARSA", "SARSA"), ("Model-aware oracle", "Oracle (reference)"),
            ("Fixed low", "Fixed low"), ("Rule-based progression", "Rule-based"), ("Random", "Random"),
            ("Fixed medium", "Fixed medium")]
    fig, ax = plt.subplots(figsize=(COL, 2.0))
    y = np.arange(len(rows))
    vals = [d.loc[m, "return__mean"] for m, _ in rows]
    errs = [0 if pd.isna(d.loc[m, "return__std"]) else d.loc[m, "return__std"] for m, _ in rows]
    cols = [C.get(m, "#333333" if "oracle" in m else GRAY) for m, _ in rows]
    ax.barh(y, vals, xerr=errs, color=cols, height=0.62, error_kw=dict(lw=0.6, ecolor=MUTED, capsize=1.5))
    for yi, v, e in zip(y, vals, errs):
        ax.text(max(v, 0) + e + 0.03, yi, f"{v:.3f}", va="center", fontsize=6.5)
    ax.set_yticks(y, [l for _, l in rows])
    ax.invert_yaxis()
    ax.axvline(0, color=MUTED, lw=0.6)
    ax.set_xlabel("Mean test return (safety filter on)")
    ax.set_xlim(-0.2, 1.3)
    ax.grid(axis="y", visible=False)
    save(fig, "performance.png")


# ------------------------------------------------------------------ 5 safety audit (col)
def audit():
    d = pd.read_csv(RESULTS / "safety_audit.csv")
    d = d[(d.deployed_with_filter == "no") & (d.trained_with_filter != "no")].set_index("method")
    rows = [("Q-learning", "Q-learning"), ("SARSA", "SARSA"), ("DQN", "DQN"),
            ("DQN (shield, no blocked-action update)", "DQN w/o blocked-action update"),
            ("Fixed medium", "Fixed medium"), ("Rule-based progression", "Rule-based"), ("Random", "Random"),
            ("Fixed high", "Fixed high")]
    fig, ax = plt.subplots(figsize=(COL, 2.0))
    y = np.arange(len(rows))
    left = np.zeros(len(rows))
    for rule, col in (("R1", "#2a78d6"), ("R2", "#eda100"), ("R3", "#e87ba4")):
        v = np.array([100 * d.loc[m, f"proposed_{rule}_rate"] for m, _ in rows])
        ax.barh(y, v, left=left, color=col, height=0.62, label=rule, edgecolor="white", lw=0.3)
        left += v
    for yi, (m, _), v in zip(y, rows, left):
        ax.text(v + 0.8, yi, f"{100 * d.loc[m, 'proposed_violation_rate']:.1f}%", va="center", fontsize=6.5)
    ax.set_yticks(y, [l for _, l in rows])
    ax.invert_yaxis()
    ax.set_xlabel("Unsafe proposals by rule broken (% of sessions), filter removed")
    ax.set_xlim(0, 75)
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.62), title="rule", title_fontsize=7)
    ax.grid(axis="y", visible=False)
    save(fig, "audit.png")


# ------------------------------------------------------------------ 6 policy maps (span)
def policy_maps():
    from rehab_rl.explain import LEVEL_NAMES, policy_map
    from rehab_rl.models import load_agent
    from rehab_rl.safety import SafetyFilter
    cmap = ListedColormap(["#d9d8d3", "#a9c8ee", "#2a78d6", "#0d3f7f"])
    fig, axes = plt.subplots(1, 3, figsize=(SPAN, 1.9), sharey=True)
    for ax, algo in zip(axes, ("Q-learning", "SARSA", "DQN")):
        s, f, g = policy_map(load_agent(algo, True), SafetyFilter(), prev_level=1, n=61)
        im = ax.imshow(g, origin="lower", extent=[s[0], s[-1], f[0], f[-1]], aspect="auto", cmap=cmap, vmin=-0.5,
                       vmax=3.5)
        ax.axhline(0.6, color="white", lw=0.9, ls="--")
        ax.axvline(0.45, color="white", lw=0.9, ls="--")
        ax.set_title(algo)
        ax.set_xlabel("Performance score")
        ax.grid(False)
    axes[0].set_ylabel("Fatigue")
    cb = fig.colorbar(im, ax=axes, ticks=[0, 1, 2, 3], fraction=0.02, pad=0.01)
    cb.ax.set_yticklabels(LEVEL_NAMES)
    cb.ax.tick_params(labelsize=7)
    save(fig, "policy_maps.png")


# ------------------------------------------------------------------ 7 robustness (col)
def robustness():
    rob = pd.read_csv(RESULTS / "robustness.csv")
    scen = list(dict.fromkeys(rob.scenario))
    short = {"Nominal (training simulator)": "Nominal", "Uncalibrated fatigue (m_f = 1)": "Uncalibrated fatigue",
             "Fatigue builds 50% slower": "Fatigue ×0.5", "Fatigue builds 50% faster": "Fatigue ×1.5",
             "Fatigue lingers longer": "Fatigue lingers", "Rest recovers less": "Weaker rest",
             "Recovery rate x0.5": "Recovery ×0.5", "Recovery rate x1.5": "Recovery ×1.5",
             "Challenge point -0.10 (needs easier work)": "Challenge −0.1",
             "Challenge point +0.10 (needs harder work)": "Challenge +0.1",
             "Narrow intensity window (sigma 0.08)": "Narrow window", "Wide intensity window (sigma 0.18)": "Wide window",
             "Transition noise x4": "Noise ×4", "Combined stress (fatigue+, target -0.1, rate x0.5)": "Combined stress"}
    w = rob.pivot(index="scenario", columns="method", values="return_").reindex(scen)
    r = w.div(w["Model-aware oracle"], axis=0)
    fig, ax = plt.subplots(figsize=(COL, 2.75))
    y = np.arange(len(scen))
    for m, mk, col in (("Q-learning", "o", C["Q-learning"]), ("SARSA", "o", C["SARSA"]), ("DQN", "o", C["DQN"]),
                       ("Rule-based progression", "s", GRAY), ("Fixed medium", "^", "#444444")):
        ax.scatter(np.clip(100 * r[m], -50, 105), y, s=14, marker=mk, color=col, label=m.replace(" progression", ""),
                   zorder=3, edgecolors="white", linewidths=0.4)
    ax.set_yticks(y, [short[s] for s in scen])
    ax.invert_yaxis()
    ax.axvline(100, color=MUTED, lw=0.6, ls=":")
    ax.set_xlabel("Return as % of the oracle (clipped at −50%)")
    ax.set_xlim(-55, 108)
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), fontsize=6.5, ncol=3, handletextpad=0.2,
              columnspacing=0.7)
    ax.grid(axis="y", visible=False)
    save(fig, "robustness.png")


# ------------------------------------------------------------------ 8 partial observability (col)
def pomdp():
    d = pd.read_csv(RESULTS / "partial_observability.csv")
    d = d[(d.dynamics != "Nominal") & ((d.trained_on == d.observed) | (d.trained_on == "-"))]
    modes = ["exact", "noisy", "hidden"]
    meths = ["Q-learning", "SARSA", "DQN", "Model-aware oracle"]
    fig, ax = plt.subplots(figsize=(COL, 1.75))
    wdt = 0.2
    for i, m in enumerate(meths):
        v = [100 * d[(d.method == m) & (d.observed == o)]["R1 broken (true)"].mean() for o in modes]
        ax.bar(np.arange(3) + (i - 1.5) * wdt, v, width=wdt - 0.02, color=C.get(m, "#333333"),
               label="Oracle" if "oracle" in m else m)
    ax.set_xticks(range(3), ["Fatigue exact", "Noisy self-report", "Fatigue hidden"])
    ax.set_ylabel("Sessions breaking R1 on\ntrue fatigue (%)")
    ax.legend(ncol=2, loc="upper left")
    ax.grid(axis="x", visible=False)
    save(fig, "pomdp.png")


# ------------------------------------------------------------------ 10 feature distributions (col)
def features():
    from rehab_rl import FEATURES_CSV
    f = pd.read_csv(FEATURES_CSV)
    names = ["rom", "speed", "smoothness", "consistency", "symmetry"]
    labs = ["ROM", "Speed", "Smooth.", "Consist.", "Symmetry"]
    fig, ax = plt.subplots(figsize=(COL, 1.75))
    pos = np.arange(len(names))
    for off, grp, col, lab in ((-0.18, 1, C["Q-learning"], "Healthy (CG)"), (0.18, 0, C["SARSA"], "Patients (GPP)")):
        data = [f[f.healthy == grp][n + "_pct"] for n in names]
        bp = ax.boxplot(data, positions=pos + off, widths=0.3, patch_artist=True, showfliers=False,
                        medianprops=dict(color=INK, lw=1), whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6))
        for b in bp["boxes"]:
            b.set(facecolor=col, alpha=0.8, edgecolor="white", lw=0.5)
        ax.plot([], [], "s", color=col, label=lab, ms=5)
    ax.set_xticks(pos, labs)
    ax.set_ylabel("Oriented percentile")
    ax.set_ylim(0, 1.18)
    ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02))
    ax.grid(axis="x", visible=False)
    save(fig, "features.png")


# ------------------------------------------------------------------ 9 example programme (col)
def trajectory():
    from rehab_rl.agents import run_episode
    from rehab_rl.env import RehabEnv, load_profiles
    from rehab_rl.models import load_agent
    from rehab_rl.safety import SafetyFilter
    test_p = load_profiles("test")
    idx = next(i for i, q in enumerate(test_p) if q.subject == "S_ID1" and q.exercise == "Es1")
    env = RehabEnv(test_p, seed=4242)
    _, tr = run_episode(env, load_agent("Q-learning", True), SafetyFilter(), greedy=True, learn=False,
                        reset_kwargs={"seed": 4242, "options": {"profile_index": idx}}, record=True)
    sc = [float(t["obs"][4]) for t in tr] + [env.score]
    fa = [float(t["obs"][5]) for t in tr] + [env.fatigue]
    lv = [t["level"] for t in tr]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(COL, 2.25), sharex=True, gridspec_kw=dict(height_ratios=[2, 1]))
    x = np.arange(len(sc))
    a1.plot(x, sc, color=C["Q-learning"], lw=1.3, label="score")
    a1.plot(x, fa, color=C["SARSA"], lw=1.3, label="fatigue")
    a1.axhline(0.6, color=C["SARSA"], lw=0.6, ls="--")
    a1.text(20, 0.62, "R1 limit", fontsize=6.5, color=C["SARSA"], ha="right")
    a1.set_ylim(0, 1)
    a1.legend(loc="center right", ncol=2)
    a2.step(np.arange(1, len(lv) + 1), lv, where="mid", color=INK, lw=1.1)
    a2.set_yticks([0, 1, 2, 3], ["rest", "low", "med", "high"])
    a2.set_ylim(-0.3, 3.3)
    a2.set_xlabel("Session")
    a2.set_xticks([0, 5, 10, 15, 20])
    a2.grid(axis="x", visible=False)
    save(fig, "trajectory.png")


if __name__ == "__main__":
    which = sys.argv[1:] or ["pipeline", "fatigue", "performance", "audit", "policy_maps", "robustness", "pomdp",
                             "learning"]
    for name in which:
        globals()[name if name != "policy_maps" else "policy_maps"]()
