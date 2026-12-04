"""Animated explainer video of the whole project (1920x1080 MP4, no audio).

    .venv/bin/python presentation/make_video.py            -> presentation/Project_Animation.mp4
    .venv/bin/python presentation/make_video.py --preview  -> one still per scene in presentation/video_preview/

Every number and curve comes from the project's real data and results (results/, data/processed/).
"""
from __future__ import annotations

import argparse
import shutil
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.animation import FFMpegWriter  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402
from scipy.signal import find_peaks, savgol_filter  # noqa: E402

from rehab_rl import PROCESSED, RESULTS  # noqa: E402
from rehab_rl.features import FS, J, _resample, primary_signals  # noqa: E402

OUT = ROOT / "presentation" / "Project_Animation.mp4"
PREVIEW = ROOT / "presentation" / "video_preview"
FPS = 25
W, H = 16, 9

MAROON, INK, MUTED, LIGHT = "#A3133F", "#1F2328", "#5F6670", "#F2F4F7"
GREEN, ORANGE, BLUE, GRAY = "#1A9E6F", "#E2622E", "#2A78D6", "#9AA0A6"
GROUP_COL = {"Expert": BLUE, "NotExpert": "#7FB0EA", "BackPain": "#EDA100", "Parkinson": ORANGE, "Stroke": MAROON}
plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 18})


# ======================================================================= real data
def load_data():
    d = {}
    # skeleton + signal of stroke patient S_ID1, arm lifting
    z = np.load(PROCESSED / "skeleton" / "Stroke" / "S_ID1" / "Es1.npz", allow_pickle=True)
    t = z["time_s"]
    pr, pn = _resample(t, z["positions"]), _resample(t, z["positions_norm"])
    d["skel"] = pr
    raw, _, _ = primary_signals("Es1", pr, pn)
    sig = savgol_filter(raw, 15, 3)
    rom = np.ptp(np.percentile(sig, [5, 95]))
    c = sig - np.median(sig)
    d["sig"], d["sig_t"] = sig, np.arange(len(sig)) / FS
    d["peaks"], _ = find_peaks(c, prominence=0.35 * rom, distance=int(0.8 * FS))
    f = pd.read_csv(PROCESSED / "features.csv")
    r = f[(f.subject == "S_ID1") & (f.exercise == "Es1")].iloc[0]
    d["feat"] = {k: float(getattr(r, k + "_pct")) for k in ("rom", "speed", "smoothness", "consistency")}
    e = f[(f.subject == "E_ID1") & (f.exercise == "Es1")].iloc[0]
    d["feat_exp"] = {k: float(getattr(e, k + "_pct")) for k in ("rom", "speed", "smoothness", "consistency")}
    d["score"] = float(r.TS_norm)
    d["groups"] = f.drop_duplicates("subject").category.value_counts().to_dict()
    fat = pd.read_csv(RESULTS / "fatigue_calibration_by_group.csv").set_index("category")
    d["fatigue"] = (100 * fat.fatigue_index_median).to_dict()
    # real Q-learning training curve (seed 0, safety filter on) — retrained here, deterministic
    from rehab_rl.agents import TabularAgent, run_episode, train
    from rehab_rl.env import RehabEnv, load_profiles
    from rehab_rl.safety import SafetyFilter
    from rehab_rl.models import load_agent
    ag = TabularAgent("q", seed=0)
    R, _ = train(ag, RehabEnv(load_profiles("train"), seed=0), SafetyFilter(), 4000)
    k = 100
    d["curve"] = np.convolve(R, np.ones(k) / k, mode="valid")
    # virtual S_ID1 programme under the trained, saved Q-learning agent
    test_p = load_profiles("test")
    idx = next(i for i, p in enumerate(test_p) if p.subject == "S_ID1" and p.exercise == "Es1")
    q = load_agent("Q-learning", True) or ag
    env = RehabEnv(test_p, seed=4242)
    _, tr = run_episode(env, q, SafetyFilter(), greedy=True, learn=False,
                        reset_kwargs={"seed": 4242, "options": {"profile_index": idx}}, record=True)
    d["traj_score"] = [float(tr[0]["obs"][4])] + [None] * len(tr)
    scores, fats, lv = [float(tr[0]["obs"][4])], [float(tr[0]["obs"][5])], []
    for i, s in enumerate(tr):
        lv.append(s["level"])
        if i + 1 < len(tr):
            scores.append(float(tr[i + 1]["obs"][4])); fats.append(float(tr[i + 1]["obs"][5]))
    scores.append(env.score); fats.append(env.fatigue)
    d["traj"] = (np.array(scores), np.array(fats), np.array(lv))
    res = pd.read_csv(RESULTS / "test_results.csv")
    d["res"] = res[res.shield].set_index("method").return__mean.to_dict()
    aud = pd.read_csv(RESULTS / "safety_audit.csv")
    aud = aud[(aud.deployed_with_filter == "no") & (aud.trained_with_filter != "no")]
    d["audit"] = aud.set_index("method").proposed_violation_rate.to_dict()
    return d


# ======================================================================= drawing helpers
def ease(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def seg(t, a, b):
    """Progress of t through the window [a, b] (0..1, eased)."""
    return ease((t - a) / max(b - a, 1e-6))


def box(ax, x, y, w, h, fc=LIGHT, ec="none", lw=2, alpha=1.0, r=0.18, z=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.02,rounding_size={r}", fc=fc, ec=ec, lw=lw,
                                alpha=alpha, zorder=z))


def txt(ax, x, y, s, size=18, color=INK, weight="normal", ha="left", va="center", alpha=1.0, style="normal", z=5,
        wrap=None):
    if wrap:
        s = "\n".join(textwrap.wrap(s, wrap))
    ax.text(x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha, va=va, alpha=alpha, fontstyle=style,
            zorder=z, linespacing=1.3)


def arrow(ax, p, q, color=INK, alpha=1.0, lw=2.5, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=24, color=color, lw=lw, alpha=alpha,
                                 connectionstyle=f"arc3,rad={rad}", zorder=4))


STEPS = ["Problem", "Data", "Cleaning", "Features", "Fatigue", "Virtual patient", "RL coach", "Safety filter",
         "Learning", "Explanation", "Testing", "Results", "Safety audit"]


def frame_chrome(ax, step, title, caption, a=1.0):
    if step:
        txt(ax, 0.8, 8.35, f"STEP {step} OF {len(STEPS)}  ·  {STEPS[step - 1].upper()}", 15, MAROON, "bold", alpha=a)
    txt(ax, 0.8, 7.75, title, 34, INK, "bold", alpha=a)
    if caption:
        box(ax, 0.8, 0.55, 14.4, 0.95, fc=LIGHT, alpha=a)
        txt(ax, 8.0, 1.02, caption, 19, INK, ha="center", alpha=a)
    if step:  # step progress dots
        n = len(STEPS)
        for i in range(n):
            x = 8 - (n - 1) * 0.3 + i * 0.6
            ax.add_patch(Circle((x, 0.22), 0.075, fc=MAROON if i < step else "#D5D9DF", ec="none", zorder=5,
                                alpha=a))


def person(ax, x, y, s=1.0, color=INK, alpha=1.0, lw=3):
    ax.add_patch(Circle((x, y + 0.55 * s), 0.16 * s, fc=color, ec="none", alpha=alpha, zorder=4))
    for (a, b) in [((0, 0.38), (0, -0.05)), ((0, 0.28), (-0.22, 0.05)), ((0, 0.28), (0.22, 0.05)),
                   ((0, -0.05), (-0.16, -0.45)), ((0, -0.05), (0.16, -0.45))]:
        ax.plot([x + a[0] * s, x + b[0] * s], [y + a[1] * s, y + b[1] * s], color=color, lw=lw, alpha=alpha,
                solid_capstyle="round", zorder=4)


BONES = [("SpineBase", "SpineMid"), ("SpineMid", "SpineShoulder"), ("SpineShoulder", "Neck"), ("Neck", "Head"),
         ("SpineShoulder", "ShoulderLeft"), ("ShoulderLeft", "ElbowLeft"), ("ElbowLeft", "WristLeft"),
         ("WristLeft", "HandLeft"), ("SpineShoulder", "ShoulderRight"), ("ShoulderRight", "ElbowRight"),
         ("ElbowRight", "WristRight"), ("WristRight", "HandRight"), ("SpineBase", "HipLeft"), ("HipLeft", "KneeLeft"),
         ("KneeLeft", "AnkleLeft"), ("AnkleLeft", "FootLeft"), ("SpineBase", "HipRight"), ("HipRight", "KneeRight"),
         ("KneeRight", "AnkleRight"), ("AnkleRight", "FootRight")]


def skeleton(ax, pose, cx, cy, scale, color=MAROON, alpha=1.0, joints=True):
    p = pose[:, :2] - pose[J["SpineBase"], :2]
    for a, b in BONES:
        ax.plot([cx + scale * p[J[a], 0], cx + scale * p[J[b], 0]], [cy + scale * p[J[a], 1], cy + scale * p[J[b], 1]],
                color=color, lw=4, alpha=alpha, solid_capstyle="round", zorder=4)
    if joints:
        ax.scatter(cx + scale * p[:, 0], cy + scale * p[:, 1], s=28, color=INK, zorder=5, alpha=alpha)


# ======================================================================= scenes
def s_title(ax, t, D):
    a = seg(t, 0, 0.25)
    txt(ax, 8, 5.6, "Explainable Reinforcement Learning", 46, INK, "bold", "center", alpha=a)
    txt(ax, 8, 4.8, "for Personalized Rehabilitation", 46, INK, "bold", "center", alpha=a)
    b = seg(t, 0.25, 0.5)
    txt(ax, 8, 3.7, "How an AI coach learns safe, explainable rehab session levels — from start to end", 22, MAROON,
        ha="center", alpha=b)
    c = seg(t, 0.45, 0.7)
    txt(ax, 8, 2.4, "A.L.V.N. Manikantha Sudarshan  ·  Seera Tarun Raj", 20, MUTED, ha="center", alpha=c)
    txt(ax, 8, 1.85, "Guide: Dr. Bharath K P  ·  Amrita School of Computing, Bengaluru", 18, MUTED, ha="center", alpha=c)


def s_problem(ax, t, D):
    frame_chrome(ax, 1, "The right exercise level for each patient",
                 "Too easy gives no progress, too hard causes fatigue or injury — and every patient is different.")
    # gauge
    cx, cy, R = 8, 3.0, 3.2
    zones = [(180, 120, "#9CC3EE", "Too easy"), (120, 60, "#8FD3B5", "Just right"), (60, 0, "#F2A98A", "Too hard")]
    from matplotlib.patches import Wedge
    for a0, a1, col, lab in zones:
        ax.add_patch(Wedge((cx, cy), R, a1, a0, width=0.9, fc=col, ec="white", lw=3, zorder=2))
        mid = np.radians((a0 + a1) / 2)
        txt(ax, cx + (R + 0.55) * np.cos(mid), cy + (R + 0.55) * np.sin(mid), lab, 20, INK, "bold", "center")
    # needle sweeps easy -> hard -> settles just right
    if t < 0.35:
        ang = 170 - 160 * seg(t, 0.05, 0.35)
    else:
        ang = 10 + 80 * seg(t, 0.35, 0.6)
    r = np.radians(ang)
    ax.plot([cx, cx + (R - 0.6) * np.cos(r)], [cy, cy + (R - 0.6) * np.sin(r)], color=INK, lw=6,
            solid_capstyle="round", zorder=5)
    ax.add_patch(Circle((cx, cy), 0.22, fc=INK, zorder=6))
    person(ax, 2.4, 4.0, 1.6, MAROON)
    txt(ax, 2.4, 2.75, "Patient", 18, MUTED, ha="center")
    q = seg(t, 0.65, 0.85)
    box(ax, 11.9, 1.75, 3.6, 1.65, fc="white", ec=MAROON, alpha=q)
    txt(ax, 13.7, 2.57, "Can a computer choose\nthe right level — safely,\nand explain why?", 18, MAROON, "bold",
        "center", alpha=q)


def s_data(ax, t, D):
    frame_chrome(ax, 2, "Real data: the KIMORE dataset",
                 "78 people did 5 rehab exercises in front of a Kinect camera; a doctor scored every recording.")
    groups = [("Expert", 17), ("NotExpert", 27), ("BackPain", 8), ("Parkinson", 16), ("Stroke", 10)]
    names = {"Expert": "Experts", "NotExpert": "Healthy", "BackPain": "Back pain", "Parkinson": "Parkinson's",
             "Stroke": "Stroke"}
    k = 0
    shown = int(78 * seg(t, 0.02, 0.4))
    for gi, (g, n) in enumerate(groups):
        y = 6.6 - gi * 0.95
        txt(ax, 0.8, y, f"{names[g]} ({n})", 17, INK, "bold")
        for j in range(n):
            if k < shown:
                ax.add_patch(Circle((3.35 + j * 0.2, y), 0.08, fc=GROUP_COL[g], ec="none", zorder=4))
            k += 1
    # real skeleton of S_ID1 playing
    a = seg(t, 0.3, 0.45)
    if a > 0:
        sk = D["skel"]
        fi = int((len(sk) - 1) * min(1.0, max(0.0, (t - 0.3) / 0.65)))
        box(ax, 9.3, 1.85, 6.0, 5.35, fc=LIGHT, alpha=a)
        skeleton(ax, sk[fi], 12.3, 4.25, 2.1, MAROON, a)
        txt(ax, 12.3, 6.85, "Real recording: stroke patient S_ID1, arm lifting (Es1)", 15, INK, "bold", "center",
            alpha=a)
        txt(ax, 12.3, 2.15, f"25 body joints · ~30 frames/s · doctor score {D['score'] * 50:.0f}/50", 15, MUTED,
            ha="center", alpha=a)
    b = seg(t, 0.55, 0.75)
    txt(ax, 0.8, 1.9, "Es1 arm lifting · Es2 trunk tilt · Es3 trunk rotation · Es4 pelvis rotation · Es5 squat", 16,
        MUTED, alpha=b)


def s_cleaning(ax, t, D):
    frame_chrome(ax, 3, "Cleaning the camera data",
                 "Messy frames are removed so only reliable movement is kept — 380 good recordings from 77 people.")
    items = ["Empty frames removed (time taken from timestamps)", "Second person in view: keep the patient",
             "Frames where the camera jumped away dropped", "Duplicate recordings removed",
             "Wrong patient IDs in score files fixed", "Bodies scaled by torso length",
             "Split by person: train 55 · check 11 · test 11"]
    for i, s in enumerate(items):
        a = seg(t, 0.05 + i * 0.08, 0.13 + i * 0.08)
        y = 6.6 - i * 0.72
        ax.add_patch(Circle((1.1, y), 0.2, fc=GREEN, ec="none", alpha=a, zorder=4))
        txt(ax, 1.1, y, "✓", 16, "white", "bold", "center", alpha=a)
        txt(ax, 1.55, y, s, 19, INK, alpha=a)
    n = int(round(390 - 10 * seg(t, 0.25, 0.75)))
    box(ax, 10.6, 3.2, 4.6, 3.4, fc=LIGHT)
    txt(ax, 12.9, 5.6, "Recordings", 20, MUTED, ha="center")
    txt(ax, 12.9, 4.55, f"{n}", 64, MAROON, "bold", "center")
    txt(ax, 12.9, 3.6, "of 390 usable", 18, MUTED, ha="center")


def s_features(ax, t, D):
    frame_chrome(ax, 4, "Turning movement into numbers",
                 "From each recording we measure how far, how fast, how smoothly and how consistently the person moves.")
    sig, st = D["sig"], D["sig_t"]
    n = max(2, int(len(sig) * seg(t, 0.03, 0.45)))
    x0, y0, w, h = 0.9, 2.2, 7.6, 4.6
    box(ax, x0 - 0.15, y0 - 0.25, w + 0.3, h + 0.6, fc=LIGHT)
    xs = x0 + w * st / st[-1]
    lo, hi = sig.min(), sig.max()
    ys = y0 + 0.2 + (h - 0.6) * (sig - lo) / (hi - lo)
    ax.plot(xs[:n], ys[:n], color=BLUE, lw=3, zorder=4)
    for p in D["peaks"]:
        if p < n:
            ax.add_patch(Circle((xs[p], ys[p]), 0.12, fc=ORANGE, ec="white", lw=1.5, zorder=5))
    txt(ax, x0, y0 + h + 0.1, "Wrist height while lifting the arms (S_ID1) — orange dots = repetitions", 15, INK,
        "bold")
    names = [("rom", "Range of motion"), ("speed", "Speed"), ("smoothness", "Smoothness"), ("consistency", "Consistency")]
    a0 = seg(t, 0.42, 0.5)
    ax.add_patch(Rectangle((9.3, 6.95), 0.3, 0.22, fc=BLUE, alpha=a0, zorder=4))
    txt(ax, 9.7, 7.06, "Expert E_ID1", 15, INK, alpha=a0)
    ax.add_patch(Rectangle((11.9, 6.95), 0.3, 0.22, fc=MAROON, alpha=a0, zorder=4))
    txt(ax, 12.3, 7.06, "Stroke patient S_ID1", 15, INK, alpha=a0)
    for i, (k_, lab) in enumerate(names):
        a = seg(t, 0.45 + i * 0.07, 0.55 + i * 0.07)
        y = 6.25 - i * 1.05
        txt(ax, 9.3, y + 0.25, lab, 18, INK, "bold", alpha=a)
        for j, (val, col) in enumerate(((D["feat_exp"][k_], BLUE), (D["feat"][k_], MAROON))):
            yy = y - 0.18 - j * 0.32
            ax.add_patch(Rectangle((9.3, yy), 5.3, 0.26, fc="#E3E6EA", ec="none", alpha=a, zorder=3))
            ax.add_patch(Rectangle((9.3, yy), max(5.3 * val * a, 0.05 * a), 0.26, fc=col, ec="none", zorder=4))
            txt(ax, 14.75, yy + 0.13, f"{val:.2f}", 15, INK, alpha=a)
    b = seg(t, 0.8, 0.92)
    txt(ax, 9.3, 1.95, "0 = lowest of all people · 1 = highest", 15, MUTED, alpha=b)


def s_fatigue(ax, t, D):
    frame_chrome(ax, 5, "Measuring tiredness from real repetitions",
                 "Patients get worse from one repetition to the next; healthy people don't. This sets how fast each virtual patient tires.")
    groups = [("Expert", "Experts"), ("NotExpert", "Healthy"), ("BackPain", "Back pain"), ("Stroke", "Stroke"),
              ("Parkinson", "Parkinson's")]
    base = 4.6
    ax.plot([1.5, 14.5], [base, base], color=MUTED, lw=1.5, zorder=3)
    txt(ax, 1.4, base, "0", 15, MUTED, ha="right")
    for i, (g, lab) in enumerate(groups):
        a = seg(t, 0.08 + i * 0.1, 0.25 + i * 0.1)
        v = D["fatigue"][g]  # % quality lost per repetition (median)
        x = 2.6 + i * 2.5
        hgt = v * 1.6 * a
        ax.add_patch(Rectangle((x - 0.6, base), 1.2, hgt, fc=MAROON if v > 0.3 else BLUE, ec="none", zorder=4))
        txt(ax, x, base + hgt + (0.3 if v >= 0 else -0.3), f"{v:+.1f}%", 18, INK, "bold", "center", alpha=a)
        txt(ax, x, 2.15, lab, 18, INK, "bold", ha="center", alpha=a)
    b = seg(t, 0.65, 0.8)
    txt(ax, 1.5, 6.6, "Quality lost per repetition (median)", 18, MUTED, alpha=b)
    txt(ax, 14.5, 6.6, "groups differ: p = 0.0015", 18, MAROON, "bold", ha="right", alpha=b)


def s_virtual(ax, t, D):
    frame_chrome(ax, 6, "Making a virtual patient",
                 "The real patient was recorded once. Their virtual copy starts from the real numbers and responds by documented rules.")
    a = seg(t, 0.02, 0.15)
    box(ax, 0.9, 2.1, 5.4, 4.9, fc=LIGHT, alpha=a)
    person(ax, 2.0, 5.6, 1.1, MAROON, a)
    txt(ax, 3.0, 6.2, "Real S_ID1", 24, MAROON, "bold", alpha=a)
    for i, s in enumerate([f"Score {D['score']:.2f} (doctor)", "Movement: below average", "Tires at measured rate",
                           "Recorded only once"]):
        txt(ax, 1.3, 4.6 - i * 0.6, "• " + s, 18, INK, alpha=a)
    b = seg(t, 0.2, 0.33)
    arrow(ax, (6.5, 4.5), (8.3, 4.5), MAROON, b, lw=4)
    txt(ax, 7.4, 4.95, "copy", 16, MAROON, "bold", "center", alpha=b)
    c = seg(t, 0.3, 0.42)
    box(ax, 8.5, 2.1, 6.7, 4.9, fc="white", ec=MAROON, lw=3, alpha=c)
    person(ax, 9.6, 5.6, 1.1, BLUE, c)
    txt(ax, 10.6, 6.2, "Virtual S_ID1", 24, BLUE, "bold", alpha=c)
    rules = [("Right level", "score goes up", GREEN), ("Too hard", "score drops, fatigue jumps", ORANGE),
             ("Rest", "fatigue goes down", BLUE), ("Too hard when exhausted", "injury, stop", MAROON)]
    for i, (h_, d_, col) in enumerate(rules):
        e = seg(t, 0.45 + i * 0.1, 0.55 + i * 0.1)
        y = 4.7 - i * 0.62
        ax.add_patch(Circle((9.1, y), 0.13, fc=col, alpha=e, zorder=4))
        txt(ax, 9.4, y, f"{h_} → {d_}", 18, INK, alpha=e)


def s_loop(ax, t, D):
    frame_chrome(ax, 7, "The RL coach picks the next session",
                 "Each session: look at the patient, pick a level, check safety, see the result, collect a reward — repeat 20 times.")
    nodes = [("Patient state", "score, fatigue,\nmovement", 2.6, 5.4, BLUE),
             ("RL coach", "rest · low · medium\nhigh · repeat", 8.0, 5.4, MAROON),
             ("Safety filter", "blocks unsafe\nchoices", 13.4, 5.4, ORANGE),
             ("Session done", "patient improves,\ntires or overloads", 10.7, 2.6, GREEN),
             ("Reward", "+ improvement\n− penalties", 5.3, 2.6, "#6250D6")]
    phase = (t * 2.0) % 1.0  # two full cycles
    active = int(phase * 5)
    for i, (h_, d_, x, y, col) in enumerate(nodes):
        on = i == active
        box(ax, x - 1.9, y - 0.85, 3.8, 1.7, fc=col if on else "white", ec=col, lw=3)
        txt(ax, x, y + 0.38, h_, 21, "white" if on else col, "bold", "center")
        txt(ax, x, y - 0.3, d_, 15, "white" if on else INK, ha="center")
    pairs = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)]
    for i, (a_, b_) in enumerate(pairs):
        (x1, y1), (x2, y2) = nodes[a_][2:4], nodes[b_][2:4]
        if y1 == y2:
            p, q = (x1 + 1.95 * np.sign(x2 - x1), y1), (x2 - 1.95 * np.sign(x2 - x1), y2)
        else:
            p, q = (x1 + (0.9 if x2 > x1 else -0.9) * 0 + (-1.0 if x2 < x1 else 1.0) * 0.6, y1 - 0.88 if y2 < y1 else y1 + 0.88), \
                   (x2 + (0.6 if x2 < x1 else -0.6), y2 + 0.88 if y2 < y1 else y2 - 0.88)
        arrow(ax, p, q, MAROON if i == active else GRAY, lw=3)
    txt(ax, 8.0, 3.95, f"session {int(t * 40) % 20 + 1} of 20", 17, MUTED, ha="center")


def s_safety(ax, t, D):
    frame_chrome(ax, 8, "The safety filter checks every choice",
                 "If the coach breaks a rule, the filter swaps in the best safe choice — and the coach is told it was a bad idea.")
    rules = ["R1  Fatigue ≥ 0.6  →  no medium or high", "R2  Score < 0.45  →  no high",
             "R3  Go up at most one level per session"]
    for i, r in enumerate(rules):
        on = i == 2 and 0.35 < t < 0.75
        box(ax, 0.9, 6.1 - i * 1.0, 6.8, 0.8, fc=ORANGE if on else LIGHT)
        txt(ax, 1.2, 6.5 - i * 1.0, r, 19, "white" if on else INK, "bold" if on else "normal")
    txt(ax, 0.9, 2.55, "Example: last session was REST", 18, MUTED)
    # token moves coach -> filter -> out
    box(ax, 8.6, 3.6, 2.6, 1.6, fc="white", ec=MAROON, lw=3)
    txt(ax, 9.9, 4.4, "Safety\nfilter", 20, MAROON, "bold", "center")
    x = 8.0 + 1.9 * seg(t, 0.05, 0.35) if t < 0.5 else 9.9 + 3.9 * seg(t, 0.55, 0.85)
    blocked = t >= 0.5
    lab, col = ("LOW", GREEN) if blocked else ("HIGH", MAROON)
    if t < 0.35 or t >= 0.55:
        box(ax, x - 0.85, 2.3, 1.7, 0.75, fc=col, z=6)
        txt(ax, x, 2.67, lab, 19, "white", "bold", "center", z=7)
    if t < 0.4:
        txt(ax, 8.4, 2.0, "coach proposes →", 16, MUTED, ha="center")
    if 0.35 <= t < 0.75:
        txt(ax, 9.9, 3.05, "✕ blocked by R3", 18, ORANGE, "bold", "center")
    if t >= 0.85:
        txt(ax, 13.8, 3.4, "Executed: LOW ✓", 19, GREEN, "bold", "center")


def s_learning(ax, t, D):
    frame_chrome(ax, 9, "Learning by practice",
                 "The coach practises 4000 twenty-session programmes on virtual patients and keeps what earns the most reward.")
    c = D["curve"]
    n = max(2, int(len(c) * seg(t, 0.05, 0.85)))
    x0, y0, w, h = 1.3, 2.2, 13.6, 4.7
    ax.plot([x0, x0 + w], [y0, y0], color=MUTED, lw=1.5)
    ax.plot([x0, x0], [y0, y0 + h], color=MUTED, lw=1.5)
    lo, hi = c.min(), c.max()
    xs = x0 + w * np.arange(len(c)) / (len(c) - 1)
    ys = y0 + 0.2 + (h - 0.4) * (c - lo) / (hi - lo)
    ax.plot(xs[:n], ys[:n], color=MAROON, lw=4, zorder=4)
    ax.add_patch(Circle((xs[n - 1], ys[n - 1]), 0.13, fc=MAROON, zorder=5))
    txt(ax, x0 + w, y0 - 0.35, f"episode {int(4000 * n / len(c)):,}", 17, MUTED, ha="right")
    txt(ax, x0 + 0.2, y0 + h - 0.1, "reward per programme (Q-learning, real training run)", 17, MUTED)
    txt(ax, x0 + 0.3, y0 + 0.35, "start: random guessing", 16, MUTED, alpha=seg(t, 0.05, 0.15))
    txt(ax, x0 + w, ys.max() + 0.4, "end: learned policy", 17, MAROON, "bold", "right", alpha=seg(t, 0.85, 0.95))


def s_explain(ax, t, D):
    frame_chrome(ax, 10, "The coach explains every choice",
                 "Each recommendation comes with its value, the patient's state, what would change it, and the safety outcome.")
    full = ("MEDIUM.  Clearly better than low (+0.44).  Score is good (0.74), fatigue is low (0.12) — "
            "so step up from low.  Would choose REST if fatigue were high.  Passed all safety rules.")
    n = int(len(full) * seg(t, 0.08, 0.7))
    box(ax, 0.9, 3.0, 14.2, 3.6, fc="white", ec=MAROON, lw=3)
    txt(ax, 1.3, 6.15, "Real explanation — Parkinson's patient, session 2", 17, MAROON, "bold")
    txt(ax, 1.3, 4.6, full[:n] + ("▌" if n < len(full) else ""), 23, INK, wrap=62)
    parts = [("Value", BLUE), ("State", GREEN), ("What would change it", ORANGE), ("Safety", MAROON)]
    for i, (p_, col) in enumerate(parts):
        a = seg(t, 0.72 + i * 0.05, 0.8 + i * 0.05)
        box(ax, 0.9 + i * 3.6, 1.9, 3.3, 0.75, fc=col, alpha=a)
        txt(ax, 2.55 + i * 3.6, 2.27, p_, 17, "white", "bold", "center", alpha=a)


def s_test(ax, t, D):
    frame_chrome(ax, 11, "Testing on people it has never seen",
                 "Virtual S_ID1, trained coach: starts low, steps up as the score improves, rests when tired.")
    sc, fa, lv = D["traj"]
    nS = len(lv)
    k = int(nS * seg(t, 0.05, 0.85))
    x0, y0, w, h = 1.4, 3.6, 13.4, 3.3
    ax.plot([x0, x0 + w], [y0, y0], color=MUTED, lw=1.2)
    xs = x0 + w * np.arange(nS + 1) / nS
    ax.plot(xs[:k + 1], y0 + h * sc[:k + 1], color=BLUE, lw=4, zorder=4, label="score")
    ax.plot(xs[:k + 1], y0 + h * fa[:k + 1], color=ORANGE, lw=4, zorder=4)
    ax.plot([x0, x0 + w], [y0 + h * 0.6] * 2, color=ORANGE, lw=1.5, ls="--", alpha=0.6)
    txt(ax, x0 + w, y0 + h * 0.6 + 0.22, "fatigue limit", 14, ORANGE, ha="right")
    txt(ax, x0, y0 + h + 0.25, "score", 17, BLUE, "bold")
    txt(ax, x0 + 1.0, y0 + h + 0.25, "fatigue", 17, ORANGE, "bold")
    names = ["rest", "low", "med", "high"]
    cols = [GRAY, "#7FB0EA", BLUE, MAROON]
    for i in range(min(k, nS)):
        xw = w / nS
        box(ax, x0 + i * xw + 0.04, 2.05, xw - 0.08, 0.95, fc=cols[lv[i]], r=0.08)
        txt(ax, x0 + i * xw + xw / 2, 2.52, names[lv[i]], 12, "white", "bold", "center")
    txt(ax, x0, 3.25, "session level chosen by the coach", 14, MUTED)
    if t > 0.85:
        a = seg(t, 0.85, 0.95)
        box(ax, 11.4, 7.3, 3.8, 0.8, fc=GREEN, alpha=a)
        txt(ax, 13.3, 7.7, f"score {sc[0]:.2f} → {sc[-1]:.2f}", 20, "white", "bold", "center", alpha=a)


def s_results(ax, t, D):
    frame_chrome(ax, 12, "Results on unseen patients",
                 "All three AI coaches clearly beat fixed routines (p < 0.001); Q-learning reaches 92% of the ideal coach.")
    r = D["res"]
    rows = [("Q-learning", r["Q-learning"], MAROON), ("DQN", r["DQN"], MAROON), ("SARSA", r["SARSA"], MAROON),
            ("Always low", r["Fixed low"], GRAY), ("Simple rule", r["Rule-based progression"], GRAY),
            ("Always medium", r["Fixed medium"], GRAY)]
    zero, scale = 4.9, 6.4
    ax.plot([zero, zero], [1.9, 7.0], color=MUTED, lw=1.5)
    for i, (lab, v, col) in enumerate(rows):
        a = seg(t, 0.05 + i * 0.08, 0.3 + i * 0.08)
        y = 6.6 - i * 0.82
        txt(ax, 4.15, y, lab, 20, INK, "bold" if col == MAROON else "normal", "right")
        wv = v * scale * a
        ax.add_patch(Rectangle((zero, y - 0.27) if wv >= 0 else (zero + wv, y - 0.27), abs(wv), 0.54, fc=col,
                               ec="none", zorder=4))
        txt(ax, zero + max(wv, 0) + 0.15, y, f"{v:.2f}" if a > 0.95 else "", 18, INK, "bold")
    b = seg(t, 0.75, 0.88)
    box(ax, 12.0, 4.6, 3.3, 2.3, fc=LIGHT, alpha=b)
    txt(ax, 13.65, 6.0, "92%", 46, MAROON, "bold", "center", alpha=b)
    txt(ax, 13.65, 5.0, "of the ideal coach", 16, INK, ha="center", alpha=b)
    txt(ax, 8.0, 1.85, "reward per 20-session programme (higher is better)", 15, MUTED, ha="center")


def s_audit(ax, t, D):
    frame_chrome(ax, 13, "Safe even without the safety filter",
                 "With the filter switched off, the AI coaches still propose 0 unsafe sessions — fixed routines propose 8–52%.")
    au = D["audit"]
    rows = [("Q-learning", au["Q-learning"], MAROON), ("SARSA", au["SARSA"], MAROON), ("DQN", au["DQN"], MAROON),
            ("Always medium", au["Fixed medium"], GRAY), ("Simple rule", au["Rule-based progression"], GRAY),
            ("Random", au["Random"], GRAY), ("Always high", au["Fixed high"], GRAY)]
    x0, scale = 4.4, 9.5 / 0.55
    for i, (lab, v, col) in enumerate(rows):
        a = seg(t, 0.05 + i * 0.07, 0.3 + i * 0.07)
        y = 6.75 - i * 0.7
        txt(ax, 4.2, y, lab, 19, INK, "bold" if col == MAROON else "normal", "right")
        ax.add_patch(Rectangle((x0, y - 0.24), max(v * scale * a, 0.04), 0.48, fc=col if v > 0.001 else GREEN,
                               ec="none", zorder=4))
        txt(ax, x0 + v * scale * a + 0.2, y, f"{100 * v:.0f}%" if a > 0.95 else "", 18, INK, "bold")
    txt(ax, x0, 1.85, "share of sessions where the method itself proposes an unsafe action (filter removed)", 15,
        MUTED)


def s_end(ax, t, D):
    txt(ax, 0.8, 7.75, "The whole project in one line", 34, INK, "bold")
    chips = ["Real recordings", "Clean", "Movement numbers", "Virtual patients", "Coach picks a level", "Safety check",
             "Reward → learn", "Explain", "Test on unseen people"]
    for i, c in enumerate(chips):
        a = seg(t, 0.03 + i * 0.06, 0.1 + i * 0.06)
        col, row = i % 3, i // 3
        x, y = 0.9 + col * 5.0, 6.2 - row * 1.35
        box(ax, x, y - 0.45, 4.3, 0.9, fc=MAROON if i in (4, 5, 7) else LIGHT, alpha=a)
        txt(ax, x + 2.15, y, f"{i + 1}. {c}", 20, "white" if i in (4, 5, 7) else INK, "bold", "center", alpha=a)
    b = seg(t, 0.62, 0.75)
    txt(ax, 8, 2.5, "Beats fixed routines · stays safe on its own · explains every decision", 24, MAROON, "bold",
        "center", alpha=b)
    c = seg(t, 0.75, 0.88)
    txt(ax, 8, 1.6, "A simulation-based research prototype — not a clinical treatment.", 19, MUTED, ha="center",
        alpha=c, style="italic")


SCENES = [(s_title, 5), (s_problem, 7), (s_data, 10), (s_cleaning, 7), (s_features, 9), (s_fatigue, 7),
          (s_virtual, 8), (s_loop, 9), (s_safety, 8), (s_learning, 7), (s_explain, 8), (s_test, 9),
          (s_results, 8), (s_audit, 8), (s_end, 9)]


def draw(ax, fn, t, dur, D):
    ax.clear()
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    fn(ax, t, D)
    # fade in / out
    fade_in = 1 - ease(t * dur / 0.45)
    fade_out = ease((t * dur - (dur - 0.35)) / 0.35)
    a = max(fade_in, fade_out)
    if a > 0.001:
        ax.add_patch(Rectangle((0, 0), W, H, fc="white", ec="none", alpha=a, zorder=50))


def main(preview=False):
    D = load_data()
    fig = plt.figure(figsize=(W, H), dpi=120)
    ax = fig.add_axes([0, 0, 1, 1])
    fig.patch.set_facecolor("white")
    if preview:
        PREVIEW.mkdir(exist_ok=True)
        for i, (fn, dur) in enumerate(SCENES):
            for tt in (0.55, 0.92):
                draw(ax, fn, tt, dur, D)
                fig.savefig(PREVIEW / f"scene{i:02d}_{int(tt * 100)}.png", dpi=60)
        print("previews in", PREVIEW)
        return
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        plt.rcParams["animation.ffmpeg_path"] = ffmpeg
    writer = FFMpegWriter(fps=FPS, codec="libx264", bitrate=6000,
                          extra_args=["-pix_fmt", "yuv420p", "-preset", "medium", "-movflags", "+faststart"])
    total = sum(d for _, d in SCENES)
    with writer.saving(fig, str(OUT), dpi=120):
        for fn, dur in SCENES:
            n = int(dur * FPS)
            for k in range(n):
                draw(ax, fn, k / (n - 1), dur, D)
                writer.grab_frame()
    print(f"wrote {OUT} ({total} s)")
    # poster frame for PowerPoint
    draw(ax, s_title, 0.9, 5, D)
    fig.savefig(OUT.with_suffix(".png"), dpi=120)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", action="store_true")
    main(ap.parse_args().preview)
