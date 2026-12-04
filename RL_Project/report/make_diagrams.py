"""Design diagrams and data illustrations for the project report (report/figures/).

    .venv/bin/python report/make_diagrams.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from scipy.signal import find_peaks, savgol_filter  # noqa: E402

from rehab_rl import PROCESSED  # noqa: E402
from rehab_rl.features import FS, J, _resample, primary_signals  # noqa: E402

OUT = ROOT / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, GREEN, VIOLET, YELLOW, GRAY, INK = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#eda100", "#8a8985", "#0b0b0b"
FILL = {BLUE: "#eaf2fc", ORANGE: "#fdeee8", GREEN: "#e6f6ef", VIOLET: "#eeecfb", YELLOW: "#fdf4e0", GRAY: "#f1f0ed"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "savefig.dpi": 200, "savefig.bbox": "tight"})


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, text, color=BLUE, size=9.5, bold_first=True, align="center"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=FILL.get(color, "#ffffff"), ec=color, lw=1.6))
    lines = text.split("\n")
    if bold_first and len(lines) > 1:
        ax.text(x + w / 2 if align == "center" else x + 0.1, y + h - 0.2, lines[0], ha=align if align == "center" else "left",
                va="top", fontsize=size + 0.5, fontweight="bold", color=INK)
        ax.text(x + w / 2 if align == "center" else x + 0.1, y + h - 0.47, "\n".join(lines[1:]),
                ha=align if align == "center" else "left", va="top", fontsize=size - 0.5, color="#33322f",
                linespacing=1.35)
    else:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size,
                fontweight="bold" if bold_first else "normal", color=INK, linespacing=1.3)
    return (x, y, w, h)


def arrow(ax, p, q, text="", color=GRAY, style="-|>", ls="-", rad=0.0, tpos=0.5, toff=(0, 0.12), size=8.5):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=13, color=color, lw=1.4, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}"))
    if text:
        mx, my = p[0] + (q[0] - p[0]) * tpos + toff[0], p[1] + (q[1] - p[1]) * tpos + toff[1]
        ax.text(mx, my, text, ha="center", va="center", fontsize=size, color="#33322f",
                bbox=dict(fc="white", ec="none", pad=0.6))


def save(fig, name):
    fig.savefig(OUT / name, facecolor="white")
    plt.close(fig)
    print("wrote", name)


# ---------------------------------------------------------------- 4.1 architecture
def architecture():
    fig, ax = canvas(12, 8.2)
    layers = [
        (7.0, "DATA", GRAY, [("KIMORE dataset\n78 subjects, 5 exercises\nskeleton + depth + scores", GRAY),
                                    ("data_pipeline/\nunzip · index · clean\nvalidate · subject split", GRAY)]),
        (5.35, "FEATURES", BLUE, [("features.py\nROM · speed · smoothness\nconsistency · symmetry", BLUE),
                                       ("Fatigue index\nwithin-session decline\nacross repetitions", BLUE),
                                       ("feature_validation.py\nsubject-level\nsupervised check", BLUE)]),
        (3.7, "LEARNING", GREEN, [("env.py — RehabEnv\nsimulated patient (Gymnasium)\nprofiles from real data", GREEN),
                                               ("agents.py\nQ-learning · SARSA · DQN\nbaselines · training loop", GREEN),
                                               ("safety.py\nrules R1–R3\nsafety filter (shield)", ORANGE)]),
        (2.05, "EVALUATION", VIOLET, [("explain.py\nvalues · state summary\ncounterfactuals", VIOLET),
                                                   ("faithfulness.py\nchecks M1–M5", VIOLET),
                                                   ("run_experiments.py\nmetrics · statistics\nrobustness · safety audit", VIOLET)]),
        (0.4, "OUTPUT", YELLOW, [("results/\ntables · figures\nresults.md", YELLOW),
                                       ("dashboard/app.py\nStreamlit dashboard\nlive simulator", YELLOW),
                                       ("tests/\n48 pytest cases", YELLOW)]),
    ]
    for y, title, col, items in layers:
        ax.add_patch(FancyBboxPatch((0.1, y - 0.12), 11.8, 1.44, boxstyle="round,pad=0.02,rounding_size=0.1",
                                    fc="white", ec=col, lw=1.0, ls="--"))
        ax.text(0.3, y + 0.62, title, rotation=90, ha="center", va="center", fontsize=8.5, fontweight="bold", color=col)
        n = len(items)
        w = (11.0 - 0.35 * (n - 1)) / n
        for i, (t, c) in enumerate(items):
            box(ax, 0.75 + i * (w + 0.35), y, w, 1.2, t, c)
    for y in (7.0, 5.35, 3.7, 2.05):
        arrow(ax, (6, y - 0.12), (6, y - 0.33), color=INK)
    ax.set_title("High-level system architecture", fontsize=12, fontweight="bold", loc="left")
    save(fig, "fig_architecture.png")


# ---------------------------------------------------------------- 4.2 agent-environment loop (HLD)
def interaction_loop():
    fig, ax = canvas(11, 5.6)
    box(ax, 0.3, 3.4, 2.6, 1.6, "Patient profile\nreal KIMORE features\nreal clinical score\ncalibrated fatigue m_f", GRAY)
    box(ax, 4.0, 3.4, 3.0, 1.6, "Simulated patient\n(RehabEnv)\nhidden: ceiling, rate,\nfatigue, challenge point", GREEN)
    box(ax, 8.1, 3.4, 2.6, 1.6, "RL agent\nQ-learning / SARSA / DQN\nQ(s, a) estimates", BLUE)
    box(ax, 8.1, 0.5, 2.6, 1.6, "Safety filter\nR1 fatigue ≥ 0.6\nR2 score < 0.45\nR3 max +1 level", ORANGE)
    box(ax, 4.0, 0.5, 3.0, 1.6, "Explanation module\nvalue margin · state bands\ncounterfactuals · safety note", VIOLET)
    box(ax, 0.3, 0.5, 2.6, 1.6, "Recommendation\nintensity for next\nsession + explanation", YELLOW)
    arrow(ax, (2.9, 4.2), (4.0, 4.2), "initial state", INK)
    arrow(ax, (7.0, 4.5), (8.1, 4.5), "state s_t", INK)
    arrow(ax, (8.1, 3.85), (7.0, 3.85), "reward r_t", INK, ls="--")
    arrow(ax, (9.4, 3.4), (9.4, 2.1), "proposed a_t", INK, toff=(0.0, 0))
    arrow(ax, (8.1, 1.65), (5.5, 3.4), "executed a_t", INK, rad=0.0, tpos=0.45, toff=(0.25, 0.1))
    arrow(ax, (8.1, 1.0), (7.0, 1.0), "", INK)
    arrow(ax, (4.0, 1.3), (2.9, 1.3), "", INK)
    ax.set_title("Agent–environment interaction with the safety filter and explanation module", fontsize=12,
                 fontweight="bold", loc="left")
    save(fig, "fig_interaction_loop.png")


# ---------------------------------------------------------------- data flow
def data_flow():
    fig, ax = canvas(12, 3.6)
    steps = [("Raw KIMORE\nzip archives\nCG + GPP groups", GRAY), ("Step 1–2\nunzip, index takes,\nconsolidate scores", GRAY),
             ("Step 3\nclean skeletons,\nselect take, split", GRAY), ("Feature extraction\nresample 30 Hz,\nsegment repetitions", BLUE),
             ("Percentiles\nper exercise vs\nTRAIN subjects", BLUE), ("Patient profiles\ntrain 271 · val 54\ntest 55", GREEN)]
    w = 1.75
    for i, (t, c) in enumerate(steps):
        box(ax, 0.15 + i * (w + 0.25), 1.1, w, 1.6, t, c, size=9)
        if i:
            arrow(ax, (0.15 + i * (w + 0.25) - 0.25, 1.9), (0.15 + i * (w + 0.25), 1.9), color=INK)
    ax.text(6, 0.55, "Subject-level split (70 / 15 / 15 %, seed 42): no subject appears in more than one split.",
            ha="center", fontsize=9, color="#33322f")
    ax.set_title("Data processing pipeline", fontsize=12, fontweight="bold", loc="left")
    save(fig, "fig_data_flow.png")


# ---------------------------------------------------------------- class diagram (LLD)
def class_diagram():
    fig, ax = canvas(12.5, 7.6)
    ax.set_ylim(-0.75, 7.6)
    fig.set_size_inches(12.5, 8.35)

    def cls(x, y, w, name, attrs, methods, color):
        lines_a, lines_m = len(attrs), len(methods)
        h = 0.45 + 0.27 * (lines_a + lines_m) + 0.25
        ax.add_patch(FancyBboxPatch((x, y - h), w, h, boxstyle="round,pad=0.01,rounding_size=0.05",
                                    fc=FILL.get(color, "white"), ec=color, lw=1.5))
        ax.text(x + w / 2, y - 0.22, name, ha="center", va="center", fontsize=10, fontweight="bold")
        ax.plot([x, x + w], [y - 0.42, y - 0.42], color=color, lw=1)
        for i, a in enumerate(attrs):
            ax.text(x + 0.1, y - 0.6 - 0.27 * i, a, fontsize=8, va="center", family="DejaVu Sans Mono")
        yy = y - 0.6 - 0.27 * lines_a + 0.05
        ax.plot([x, x + w], [yy, yy], color=color, lw=1)
        for i, m in enumerate(methods):
            ax.text(x + 0.1, yy - 0.2 - 0.27 * i, m, fontsize=8, va="center", family="DejaVu Sans Mono")
        return (x, y - h, w, h)

    env = cls(0.2, 7.4, 3.9, "RehabEnv (gym.Env)", ["profiles: list[Profile]", "params: SimParams", "w: RewardWeights",
                                                      "rules: SafetyRules", "score, fatigue, load, feat"],
              ["reset(seed, options)", "step(action)", "obs() / true_obs()", "challenge_point(obs)"], GREEN)
    cls(0.2, 3.75, 3.9, "SimParams (frozen)", ["fatigue_gain, fatigue_decay", "rest_factor, rate_scale",
                                               "target_shift, match_sigma", "fatigue_obs: exact|noisy|hidden"],
        ["with_(**kw)"], GREEN)
    cls(0.2, 1.4, 3.9, "Profile", ["subject, category, exercise", "features[4], score", "fatigue_mult"], [], GRAY)
    sr = cls(4.45, 7.4, 3.6, "SafetyRules", ["fatigue_limit = 0.6", "low_score = 0.45", "max_step_up = 1"],
             ["violations(obs, a)", "allowed(obs)", "describe(rule)"], ORANGE)
    cls(4.45, 4.85, 3.6, "SafetyFilter", ["rules: SafetyRules", "enabled: bool"],
        ["__call__(obs, a, q) ->", "  (executed, viol, overridden)"], ORANGE)
    cls(4.45, 2.6, 3.6, "explain / faithfulness", ["(module functions)"],
        ["explain(agent, filter, obs)", "counterfactuals(...)", "policy_map(...)", "evaluate_agent(...)  M1–M5"], VIOLET)
    ta = cls(8.4, 7.4, 3.9, "TabularAgent", ["kind: q | sarsa", "Q[768, 5], alpha, gamma", "epsilon"],
             ["act(obs, greedy)", "q_values(obs)", "update(s, a, r, s2, a2, done)"], BLUE)
    cls(8.4, 4.85, 3.9, "DQNAgent", ["net, target: MLP 7-64-64-5", "replay buffer (50k)", "Adam, Double-DQN target"],
        ["act / q_values", "update(...)  minibatch 64"], BLUE)
    cls(8.4, 2.55, 3.9, "Baselines", ["FixedAgent, RandomAgent", "RuleBasedAgent", "OracleAgent (reference)"],
        ["act(obs)", "q_values -> None"], GRAY)
    arrow(ax, (4.1, 6.6), (4.45, 6.6), "uses", INK)
    arrow(ax, (2.15, 3.75), (2.15, 4.7), "", INK, style="-|>")
    arrow(ax, (6.25, 4.85), (6.25, 5.35), "", INK)
    arrow(ax, (8.4, 4.3), (8.05, 4.3), "values", INK)
    ax.text(6.25, -0.55, "run_episode(env, agent, filter, ...) and train(...) connect all components (agents.py)",
            ha="center", fontsize=9, style="italic")
    ax.set_title("Low-level design: main classes and their relationships", fontsize=12, fontweight="bold", loc="left")
    save(fig, "fig_class_diagram.png")


# ---------------------------------------------------------------- training step flow (LLD)
def training_flow():
    fig, ax = canvas(11, 8.4)
    steps = [
        (4.0, 7.5, "Observe state s_t (7 values)", GRAY),
        (4.0, 6.5, "Agent proposes a_t (ε-greedy on Q)", BLUE),
        (4.0, 5.5, "Safety filter checks R1–R3", ORANGE),
        (4.0, 4.5, "Environment executes action → r_t, s_t+1", GREEN),
        (4.0, 3.5, "Choose next action a_t+1 (for SARSA target)", BLUE),
        (4.0, 2.5, "Update Q(s_t, executed a_t)", BLUE),
        (4.0, 1.5, "Episode over? (adverse event or 20 sessions)", GRAY),
    ]
    for x, y, t, c in steps:
        box(ax, x, y, 4.2, 0.7, t, c, size=9, bold_first=False)
    for i in range(len(steps) - 1):
        arrow(ax, (6.1, steps[i][1]), (6.1, steps[i + 1][1] + 0.7), color=INK)
    box(ax, 8.7, 5.25, 2.2, 1.2, "Blocked?\nreplace by best\nallowed action", ORANGE, size=8.5)
    arrow(ax, (8.2, 5.85), (8.7, 5.85), "", ORANGE)
    box(ax, 8.7, 2.2, 2.2, 1.3, "If blocked:\nalso update the\nproposal with\nr_t − safety penalty", ORANGE, size=8.5)
    arrow(ax, (8.2, 2.85), (8.7, 2.85), "", ORANGE)
    box(ax, 0.1, 0.05, 3.4, 1.75, "Targets\nQ-learning: r + γ·max Q(s′,·)\nSARSA: r + γ·Q(s′, a′)\nDQN: r + γ·Q_tgt(s′, argmax Q(s′,·))\nterminal: r", BLUE, size=8.5)
    arrow(ax, (3.5, 1.6), (4.0, 2.65), "", BLUE)
    ax.add_patch(FancyArrowPatch((4.0, 1.85), (3.6, 7.85), arrowstyle="-|>", mutation_scale=13, color=GRAY, lw=1.2,
                                 connectionstyle="arc3,rad=-0.35", ls="--"))
    ax.text(1.2, 5.6, "no: next session", fontsize=8.5, color="#33322f")
    ax.text(6.1, 1.2, "yes: decay ε, next episode", ha="center", fontsize=8.5, color="#33322f")
    ax.set_title("Low-level design: one training step (shielded learning)", fontsize=12, fontweight="bold", loc="left")
    save(fig, "fig_training_flow.png")


# ---------------------------------------------------------------- DQN network
def dqn_network():
    fig, ax = canvas(10, 4.2)
    layers = [("Input\n7", 7, GRAY), ("Dense 64\nReLU", 8, BLUE), ("Dense 64\nReLU", 8, BLUE), ("Q-values\n5", 5, GREEN)]
    xs = [1.2, 3.8, 6.4, 9.0]
    pos = []
    for (lab, n, c), x in zip(layers, xs):
        ys = np.linspace(0.8, 3.4, n)
        pos.append([(x, y) for y in ys])
        ax.text(x, 3.85, lab, ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    for a, b in zip(pos[:-1], pos[1:]):
        for p in a:
            for q in b:
                ax.plot([p[0], q[0]], [p[1], q[1]], color="#d9d8d3", lw=0.5, zorder=1)
    for (lab, n, c), pts in zip(layers, pos):
        for p in pts:
            ax.add_patch(plt.Circle(p, 0.13, fc=FILL.get(c, "white"), ec=c, lw=1.4, zorder=2))
    names = ["rom", "speed", "smooth.", "consist.", "score", "fatigue", "prev"]
    for (x, y), n in zip(pos[0], names):
        ax.text(x - 0.25, y, n, ha="right", va="center", fontsize=8)
    for (x, y), n in zip(pos[-1], ["rest", "low", "medium", "high", "repeat"]):
        ax.text(x + 0.25, y, n, ha="left", va="center", fontsize=8)
    ax.text(5.1, 0.2, "Hidden layers drawn with 8 of 64 units. Loss: Huber; optimiser: Adam (1e-3); target network "
            "synced every 500 steps", ha="center", fontsize=8.5, color="#33322f")
    ax.set_title("DQN network architecture", fontsize=12, fontweight="bold", loc="left")
    save(fig, "fig_dqn_network.png")


# ---------------------------------------------------------------- skeleton poses per exercise
BONES = [("SpineBase", "SpineMid"), ("SpineMid", "SpineShoulder"), ("SpineShoulder", "Neck"), ("Neck", "Head"),
         ("SpineShoulder", "ShoulderLeft"), ("ShoulderLeft", "ElbowLeft"), ("ElbowLeft", "WristLeft"),
         ("WristLeft", "HandLeft"), ("SpineShoulder", "ShoulderRight"), ("ShoulderRight", "ElbowRight"),
         ("ElbowRight", "WristRight"), ("WristRight", "HandRight"), ("SpineBase", "HipLeft"), ("HipLeft", "KneeLeft"),
         ("KneeLeft", "AnkleLeft"), ("AnkleLeft", "FootLeft"), ("SpineBase", "HipRight"), ("HipRight", "KneeRight"),
         ("KneeRight", "AnkleRight"), ("AnkleRight", "FootRight")]
EX = {"Es1": "Es1 Arm lifting", "Es2": "Es2 Lateral trunk tilt", "Es3": "Es3 Trunk rotation",
      "Es4": "Es4 Pelvis rotation", "Es5": "Es5 Squatting"}


def skeletons():
    fig, axes = plt.subplots(1, 5, figsize=(13, 3.6))
    for ax, ex in zip(axes, EX):
        d = np.load(PROCESSED / "skeleton" / "Expert" / "E_ID1" / f"{ex}.npz", allow_pickle=True)
        p = d["positions"]
        t = d["time_s"]
        pr = _resample(t, p)
        sig, _, _ = primary_signals(ex, pr, _resample(t, d["positions_norm"]))
        c = sig - np.median(sig)
        a_ = np.abs(c)
        k_peak = int(np.argmin(np.abs(a_ - np.percentile(a_, 95))))  # robust "peak": avoids single glitch frames
        for k, alpha, col in ((0, 0.35, GRAY), (k_peak, 1.0, BLUE)):
            q = pr[k]
            for a, b in BONES:
                ax.plot([q[J[a], 0], q[J[b], 0]], [q[J[a], 1], q[J[b], 1]], color=col, lw=2, alpha=alpha)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(EX[ex], fontsize=10)
    fig.suptitle("KIMORE skeletons (Expert E_ID1): start pose (grey) and peak of the movement (blue)", fontsize=11,
                 x=0.02, ha="left")
    save(fig, "fig_skeletons.png")


def repetition_example():
    d = np.load(PROCESSED / "skeleton" / "Stroke" / "S_ID1" / "Es1.npz", allow_pickle=True)
    t = d["time_s"]
    pr, pn = _resample(t, d["positions"]), _resample(t, d["positions_norm"])
    raw, _, _ = primary_signals("Es1", pr, pn)
    sig = savgol_filter(raw, 15, 3)
    tt = np.arange(len(sig)) / FS
    rom = np.ptp(np.percentile(sig, [5, 95]))
    c = sig - np.median(sig)
    peaks, _ = find_peaks(c, prominence=0.35 * rom, distance=int(0.8 * FS))
    troughs, _ = find_peaks(-c, prominence=0.2 * rom, distance=int(0.5 * FS))
    fig, ax = plt.subplots(figsize=(10, 3.3))
    ax.plot(tt, raw, color="#b5b4ae", lw=1, label="raw signal")
    ax.plot(tt, sig, color=BLUE, lw=2, label="Savitzky–Golay smoothed")
    ax.plot(tt[peaks], sig[peaks], "o", color=ORANGE, ms=7, label="repetition peaks")
    ax.plot(tt[troughs], sig[troughs], "v", color=GREEN, ms=7, label="repetition boundaries")
    lo, hi = np.percentile(sig, [5, 95])
    ax.axhspan(lo, hi, color=BLUE, alpha=0.06)
    ax.text(tt[-1], hi, " ROM band (p5–p95)", va="bottom", ha="right", fontsize=8.5, color=BLUE)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Wrist height above shoulders\n(torso lengths)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8, loc="lower right", frameon=False, ncol=2)
    ax.set_title("Repetition segmentation for arm lifting (Stroke patient S_ID1)", loc="left", fontsize=11)
    save(fig, "fig_repetitions.png")


def safety_flow():
    fig, ax = canvas(10, 5.2)
    box(ax, 0.2, 2.1, 2.2, 1.0, "Proposed action a\n+ observed state", BLUE, size=9)
    box(ax, 3.0, 3.6, 2.4, 0.9, "R1: fatigue ≥ 0.6 and\nlevel ≥ medium?", ORANGE, size=8.5, bold_first=False)
    box(ax, 3.0, 2.15, 2.4, 0.9, "R2: score < 0.45 and\nlevel = high?", ORANGE, size=8.5, bold_first=False)
    box(ax, 3.0, 0.7, 2.4, 0.9, "R3: level − previous\nlevel > 1?", ORANGE, size=8.5, bold_first=False)
    box(ax, 6.2, 3.3, 3.5, 1.3, "Any rule broken\nreplace a by argmax Q over\nallowed actions (or low/rest\nwithout values); log rule IDs", ORANGE, size=8.5)
    box(ax, 6.2, 1.0, 3.5, 1.1, "No rule broken\nexecute a unchanged", GREEN, size=8.5)
    for y in (4.05, 2.6, 1.15):
        arrow(ax, (2.4, 2.6), (3.0, y), "", INK)
    arrow(ax, (5.4, 4.05), (6.2, 3.95), "yes", INK, toff=(0, 0.15))
    arrow(ax, (5.4, 2.6), (6.2, 3.6), "yes", INK, toff=(0, 0.15))
    arrow(ax, (5.4, 1.15), (6.2, 3.35), "yes", INK, toff=(-0.1, 0.15))
    arrow(ax, (5.4, 1.0), (6.2, 1.4), "all no", INK, toff=(0, -0.2))
    ax.text(5.0, 0.2, "Level of 'repeat' = previous session's level. Rest is always allowed, so a safe action always exists.",
            ha="center", fontsize=8.5, color="#33322f")
    ax.set_title("Safety filter decision logic", fontsize=12, fontweight="bold", loc="left")
    save(fig, "fig_safety_flow.png")


if __name__ == "__main__":
    architecture()
    interaction_loop()
    data_flow()
    class_diagram()
    training_flow()
    dqn_network()
    skeletons()
    repetition_example()
    safety_flow()
