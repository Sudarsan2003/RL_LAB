"""Build the 30-slide final-review deck from the team's Phase-1 deck (presentation/src/RL_TEAM_6.pptx).

    .venv/bin/python presentation/build_deck.py   -> presentation/RL_TEAM_6_Final.pptx

Keeps the original title slide and THANK YOU slide, and rebuilds every other slide in the
same visual style (Cambria titles, maroon A3133F section heads, Calibri body, Amrita logo
top-right, maroon-header tables) with speaker notes.
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "presentation" / "src" / "RL_TEAM_6.pptx"
OUT = ROOT / "presentation" / "RL_TEAM_6_Final.pptx"
FIG = ROOT / "results" / "figures"
RFIG = ROOT / "report" / "figures"

MAROON, INK, BODY, MUTED, ROWFILL = "A3133F", "000000", "2B2F36", "6B7280", "F2F4F7"
X0, W = 0.6, 12.1          # content left edge and width (inches)
TOP = 1.3                  # content top
BOTTOM = 6.85              # content bottom (slide number sits below)
FIT_WARNINGS = []


def rgb(h):
    return RGBColor.from_string(h)


# =============================================================== deck surgery
prs = Presentation(SRC)
sld_ids = prs.slides._sldIdLst
slides = list(prs.slides)
title_slide, thanks_slide, style_slide = slides[0], slides[-1], slides[1]
LOGO = None
for sh in style_slide.shapes:
    if sh.shape_type == 13:
        LOGO = (sh.image.blob, sh.left, sh.top, sh.width, sh.height)
SLDNUM = next(copy.deepcopy(sh._element) for sh in style_slide.shapes if sh.name.startswith("Slide Number"))
LAYOUT = style_slide.slide_layout

# drop slides 2..n-1 of the original deck
for sid in list(sld_ids)[1:-1]:
    prs.part.drop_rel(sid.get(qn("r:id")))
    sld_ids.remove(sid)
# new slides are named slide3..slide30; move the kept THANK YOU part out of the way
from pptx.opc.packuri import PackURI
thanks_slide.part.partname = PackURI("/ppt/slides/slide999.xml")  # renamed to a free number before saving


def new_slide():
    s = prs.slides.add_slide(LAYOUT)
    for ph in list(s.placeholders):
        ph._element.getparent().remove(ph._element)
    import io
    s.shapes.add_picture(io.BytesIO(LOGO[0]), LOGO[1], LOGO[2], LOGO[3], LOGO[4]).name = "Logo"
    s.shapes._spTree.append(copy.deepcopy(SLDNUM))
    # move the new slide before the THANK YOU slide
    ids = list(sld_ids)
    sld_ids.remove(ids[-1])
    sld_ids.insert(len(ids) - 2, ids[-1])
    return s


# =============================================================== text helpers
def _run(p, text, size, bold=False, color=BODY, font="Calibri", italic=False):
    r = p.add_run()
    r.text = text
    f = r.font
    f.size = Pt(size)
    f.bold = bold
    f.italic = italic
    f.name = font
    f.color.rgb = rgb(color)
    return r


def _bullet(p, level=0):
    pPr = p._p.get_or_add_pPr()
    marL = 256032 + level * 320040
    pPr.set("marL", str(marL))
    pPr.set("indent", "-201168")
    for tag in ("a:buNone", "a:buChar", "a:buAutoNum"):
        for el in pPr.findall(qn(tag)):
            pPr.remove(el)
    bu = etree.SubElement(pPr, qn("a:buChar"))
    bu.set("char", "•" if level == 0 else "–")


def _nobullet(p):
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", "0")
    pPr.set("indent", "0")
    etree.SubElement(pPr, qn("a:buNone"))


def textbox(slide, x, y, w, h, name="TextBox", anchor=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    return tb, tf


def title(slide, text):
    tb, tf = textbox(slide, 0.6, 0.3, 9.9, 0.8, "Title", MSO_ANCHOR.MIDDLE)
    p = tf.paragraphs[0]
    _run(p, text, 28, True, INK, "Cambria")


def body(slide, x, y, w, h, items, size=18, name="Body"):
    """items: list of ('h', text) section head | ('b', text) bullet | ('b2', text) sub-bullet | ('p', text) plain.
    Text may contain 'Label: rest' -> bold label when the item is a bullet and starts with **Label**."""
    tb, tf = textbox(slide, x, y, w, h, name)
    first = True
    lines_used = 0.0
    for kind, text in items:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        if kind == "h":
            _nobullet(p)
            p.space_before = Pt(4)
            p.space_after = Pt(6)
            _run(p, text, size + 2, True, MAROON, "Cambria")
            lines_used += (size + 2) * 1.2 + 10
            continue
        if kind in ("b", "b2"):
            _bullet(p, 0 if kind == "b" else 1)
        else:
            _nobullet(p)
        p.space_after = Pt(6)
        sz = size if kind != "b2" else size - 2
        if text.startswith("**") and "**" in text[2:]:
            lab, rest = text[2:].split("**", 1)
            _run(p, lab, sz, True, INK)
            _run(p, rest, sz)
        elif kind == "p" and text.startswith("_") and text.endswith("_"):
            _run(p, text[1:-1], sz - 1, False, MUTED, italic=True)
        else:
            _run(p, text, sz)
        chars = len(text.replace("**", ""))
        indent = 0.3 if kind == "b" else (0.65 if kind == "b2" else 0)
        cpl = (w - indent) * 72 / (sz * 0.49)
        n = max(1, -(-chars // int(cpl)))
        lines_used += n * sz * 1.2 + 6
    need = lines_used / 72
    if need > h + 0.05:
        FIT_WARNINGS.append(f"slide {len(prs.slides)} '{name}': needs {need:.2f}in, box {h:.2f}in")
    return tb


def picture(slide, path, x, y, w=None, h=None, name="Figure"):
    iw, ih = Image.open(path).size
    if w and not h:
        h = w * ih / iw
    elif h and not w:
        w = h * iw / ih
    else:  # fit into box, centred
        scale = min(w / iw, h / ih)
        nw, nh = iw * scale, ih * scale
        x += (w - nw) / 2
        y += (h - nh) / 2
        w, h = nw, nh
    pic = slide.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w), Inches(h))
    pic.name = name
    if y + h > BOTTOM + 0.05 or x + w > 12.8:
        FIT_WARNINGS.append(f"slide {len(prs.slides)} picture {Path(path).name} ends at x={x + w:.2f}, y={y + h:.2f}")
    return pic


def caption(slide, x, y, w, text):
    tb, tf = textbox(slide, x, y, w, 0.3, "Caption")
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    _run(p, text, 12, False, MUTED, italic=True)


def table(slide, data, x, y, w, col_w, size=14, row_h=0.42, name="Table", bold_first_col=True):
    rows, cols = len(data), len(data[0])
    gf = slide.shapes.add_table(rows, cols, Inches(x), Inches(y), Inches(w), Inches(row_h * rows))
    gf.name = name
    t = gf.table
    tot = sum(col_w)
    for i, cw in enumerate(col_w):
        t.columns[i].width = Inches(w * cw / tot)
    tblPr = t._tbl.tblPr
    tblPr.set("bandRow", "0")
    for r in range(rows):
        t.rows[r].height = Inches(row_h)
        for c in range(cols):
            cell = t.cell(r, c)
            cell.margin_left = cell.margin_right = Emu(54864)
            cell.margin_top = cell.margin_bottom = Emu(27432)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            head = r == 0
            _run(p, str(data[r][c]), size, head or (bold_first_col and c == 0),
                 "FFFFFF" if head else (INK if c == 0 else BODY))
            cell.fill.solid()
            cell.fill.fore_color.rgb = rgb(MAROON if head else (ROWFILL if r % 2 else "FFFFFF"))
            # fit check per cell
            cw = w * col_w[c] / tot - 0.15
            cpl = cw * 72 / (size * 0.49)
            n = max(1, -(-len(str(data[r][c])) // max(1, int(cpl))))
            if n * size * 1.2 / 72 > row_h + 0.02:
                FIT_WARNINGS.append(f"slide {len(prs.slides)} table '{name}' cell ({r},{c}) needs {n} lines: "
                                    f"{str(data[r][c])[:40]}")
    if y + row_h * rows > BOTTOM + 0.05:
        FIT_WARNINGS.append(f"slide {len(prs.slides)} table '{name}' ends at {y + row_h * rows:.2f}in")
    return t


def stat(slide, x, y, w, value, label, color=MAROON):
    tb, tf = textbox(slide, x, y, w, 1.3, "Stat")
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    _run(p, value, 40, True, color, "Cambria")
    p2 = tf.add_paragraph()
    p2.alignment = PP_ALIGN.CENTER
    _run(p2, label, 14, False, BODY)


def card(slide, x, y, w, h, head, text, size=15):
    from pptx.enum.shapes import MSO_SHAPE
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.name = "Card"
    shp.adjustments[0] = 0.08
    shp.fill.solid()
    shp.fill.fore_color.rgb = rgb(ROWFILL)
    shp.line.fill.background()
    shp.shadow.inherit = False
    tf = shp.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.15)
    tf.margin_top = tf.margin_bottom = Inches(0.12)
    tf.vertical_anchor = MSO_ANCHOR.TOP
    p = tf.paragraphs[0]
    _run(p, head, size + 2, True, MAROON, "Cambria")
    p.space_after = Pt(4)
    p2 = tf.add_paragraph()
    _run(p2, text, size, False, BODY)
    cpl = (w - 0.3) * 72 / (size * 0.49)
    need = ((size + 2) * 1.25 + 4 + max(1, -(-len(text) // int(cpl))) * size * 1.2) / 72 + 0.24
    if need > h + 0.02:
        FIT_WARNINGS.append(f"slide {len(prs.slides)} card '{head}' needs {need:.2f}in, has {h:.2f}in")


def notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text.strip()


# =============================================================== slides
# ---- 1: title (original) -- refresh notes
notes(title_slide, """
Good morning everyone. We are Manikantha Sudarshan and Tarun Raj, and our guide is Dr Bharath K P.
Our project is "Explainable Reinforcement Learning for Personalized Rehabilitation".
In simple words: a program that suggests the next exercise level for a patient, keeps it safe, and explains why.
This is our final review. Everything is complete: data pipeline, simulator, three RL agents, safety filter, explanations, evaluation, tests, dashboard and report.
All results come from simulation, not from real patients.
""")

# ---- 2: project animation (video)
VIDEO = ROOT / "presentation" / "Project_Animation.mp4"
if VIDEO.exists():
    s = new_slide(); title(s, "The Project in Two Minutes")
    vw = 10.0
    mv = s.shapes.add_movie(str(VIDEO), Inches((13.333 - vw) / 2), Inches(1.2), Inches(vw), Inches(vw * 9 / 16),
                            poster_frame_image=str(VIDEO.with_suffix(".png")), mime_type="video/mp4")
    mv.name = "Project animation"
    notes(s, """
Before we go into detail, here is the whole project in two minutes. Click the video to play it.
It follows one real stroke patient, S_ID1, from the camera recording, through cleaning and feature extraction, to a virtual patient that our RL coach trains on, the safety filter, the explanations, and finally the results on people the coach never saw.
After the video we will go through each step in detail.
""")

# ---- 3: overview & motivation
s = new_slide(); title(s, "Project Overview and Motivation")
body(s, X0, TOP, 6.6, 5.4, [
    ("h", "What we built"),
    ("b", "**Input: **movement features from real KIMORE skeletons + the real clinical score"),
    ("b", "**RL agent: **chooses the next session — Rest, Low, Medium, High or Repeat"),
    ("b", "**Safety filter: **blocks actions that break three predefined rules"),
    ("b", "**Output: **a recommendation with a plain-language explanation"),
    ("h", "Why it matters"),
    ("b", "Patients differ and change; fixed plans are too easy for some and too hard for others"),
    ("b", "Rehabilitation is a sequence of decisions with delayed effects — what RL is built for [27]"),
    ("p", "_Research prototype in simulation — not a medical system._"),
], 16)
picture(s, RFIG / "fig_interaction_loop.png", 7.4, 1.9, w=5.4)
caption(s, 7.4, 4.95, 5.4, "Agent, safety filter and explanation module in one loop")
notes(s, """
What did we build? The input is movement data from a public dataset called KIMORE, plus the doctor's score for each recording.
An RL agent looks at this and picks the next session level. A safety filter checks the choice and blocks unsafe ones. The output is the final choice and a short reason.
Why does this matter? Every patient is different and changes over time. A fixed plan can be too easy or too hard. Rehabilitation is a step-by-step process where today's choice affects tomorrow, which is exactly what RL is designed for.
The picture on the right shows the loop: the simulated patient, the agent, the safety filter and the explanation.
""")

# ---- 4: problem & objectives
s = new_slide(); title(s, "Problem Statement and Objectives")
body(s, X0, TOP, W, 1.5, [
    ("h", "Problem statement"),
    ("p", "How can an RL agent recommend personalised, sequential rehabilitation actions from movement data, respect safety "
          "constraints and explain each decision — using public data and a transparent simulated patient?"),
], 17)
table(s, [["Objective", "What we delivered", "Status"],
          ["O1 Data", "380 cleaned recordings, 77 subjects, subject-level split", "Done"],
          ["O2 Features", "ROM, speed, smoothness, consistency, symmetry + fatigue index", "Done"],
          ["O3 State / actions", "7-variable state, 5 actions, 768 discrete states", "Done"],
          ["O4 Simulator", "Gymnasium environment seeded from real recordings", "Done"],
          ["O5 Algorithms", "Q-learning, SARSA and DQN (DQN was optional)", "Done"],
          ["O6 Safety + XAI", "Safety filter, explanations, faithfulness checks", "Done"],
          ["O7 Evaluation", "5 seeds, baselines, statistics, robustness, safety audit", "Done"]],
      X0, 3.05, W, [2.2, 7.8, 1.2], size=14, row_h=0.45, name="Objectives")
notes(s, """
Our problem statement: how can an RL agent suggest personalised rehabilitation steps, keep them safe and explain each decision, using public data and a simulated patient?
We set seven objectives in our synopsis, and the table shows that all seven are done.
We cleaned the data, extracted features, designed the state and actions, built the simulator, trained Q-learning and SARSA, and also DQN, which was optional.
We added the safety filter and explanations, and evaluated everything with five random seeds, baselines and statistical tests.
""")

# ---- 5: literature + gap
s = new_slide(); title(s, "Literature Review and Research Gap")
table(s, [["Study", "Method", "What we took from it"],
          ["[1] Pelosi et al., 2024", "Tabular Q-learning, VR reaching", "Small Q-learning can personalise difficulty"],
          ["[2] Liu et al., 2025", "Offline deep RL, knee OA", "Needs longitudinal records KIMORE lacks"],
          ["[3] Ye et al., 2025", "Model-based RL, 150 synthetic patients", "Evaluate on simulated patients first"],
          ["[4] Molle et al., 2025", "Online Q-learning, rehab robot", "Reward design matters — we test it"],
          ["[6] Capecci et al., 2019", "KIMORE dataset", "Our data source"],
          ["[14] Alshiekh et al., 2018", "Shielding for safe RL", "Basis of our safety filter"],
          ["[18] Gottesman et al., 2019", "Guidelines for RL in healthcare", "Inspect drivers, interrogate evaluation"],
          ["[19] Madumal et al., 2020", "Counterfactual explanations", "Basis of our explanations"]],
      X0, TOP, W, [2.8, 4.2, 5.1], size=14, row_h=0.42, name="Literature")
body(s, X0, 5.25, W, 1.5, [
    ("h", "Gap"),
    ("p", "Personalisation, safety and explainability are rarely combined — and rarely evaluated together on real movement "
          "data with a simulator whose assumptions are documented and stress-tested."),
], 17)
notes(s, """
These are the most relevant papers.
Pelosi showed that simple Q-learning can personalise difficulty, which is why we used it.
Liu needed a large hospital database that we do not have. Ye tested on simulated patients, which supports our approach. Molle found that reward design matters, so we tested ours.
KIMORE is our dataset. Alshiekh's idea of a "shield" is the basis of our safety filter, Gottesman gives guidelines we followed, and Madumal's counterfactual explanations inspired ours.
The gap: these pieces are rarely combined in one system and rarely evaluated together honestly. That is our contribution.
""")

# ---- 6: dataset
s = new_slide(); title(s, "Dataset: KIMORE")
table(s, [["Group", "Subjects", "Recordings"],
          ["Expert (healthy)", "17", "79"], ["Non-expert (healthy)", "27", "135"], ["Back pain", "8", "39"],
          ["Parkinson's", "16", "80"], ["Stroke", "10", "50"], ["Total", "78", "380 of 390"]],
      X0, TOP, 5.6, [2.6, 1.3, 1.9], size=15, row_h=0.38, name="Groups")
body(s, 6.6, TOP, 6.1, 2.6, [
    ("b", "**Recordings: **Kinect v2, 25 joints × 3-D at ~30 Hz, depth video"),
    ("b", "**Labels: **clinical total score TS (0–50) per subject and exercise"),
    ("b", "**Split by subject: **train 55, validation 11, test 11 — no leakage"),
    ("b", "**Limitation: **no treatment actions or follow-up outcomes"),
], 16)
picture(s, RFIG / "fig_skeletons.png", (13.333 - 9.4) / 2, 4.0, w=9.4)
notes(s, """
Our data is KIMORE: 78 people, 44 healthy and 34 patients with back pain, Parkinson's disease or stroke.
Each person did five exercises: arm lifting, side trunk tilt, trunk rotation, pelvis rotation and squatting.
The Kinect camera recorded 25 body joints in 3-D, about 30 times per second, and doctors gave each recording a score.
After cleaning we kept 380 of the 390 recordings. We split by person, so nobody appears in both training and testing.
The main limitation: KIMORE records how people move, not how they respond to a treatment plan. That is why we need a simulator.
The pictures show one expert at the start and peak of each exercise.
""")

# ---- 7: architecture
s = new_slide(); title(s, "System Architecture")
picture(s, RFIG / "fig_architecture.png", X0, TOP, w=None, h=5.5)
body(s, 8.6, 1.6, 4.1, 5.0, [
    ("b", "**Data: **raw archives → cleaned skeletons, scores, split"),
    ("b", "**Features: **movement features, fatigue index, validation"),
    ("b", "**Learning: **simulator, agents, safety filter"),
    ("b", "**Evaluation: **explanations, faithfulness, all experiments"),
    ("b", "**Output: **results, dashboard, 48 tests"),
], 16)
notes(s, """
This is the overall architecture, in five layers.
The data layer turns the raw KIMORE files into clean skeletons with scores.
The feature layer computes the movement features and the fatigue index and checks them against the doctor scores.
The learning layer has the simulated patient, the three RL agents and the safety filter.
The evaluation layer explains decisions and runs all the experiments.
The output layer has the results, the interactive dashboard and the automated tests.
Each layer only depends on the one above it, so every part can be tested on its own.
""")

# ---- 8: pipeline
s = new_slide(); title(s, "Data Pipeline and Cleaning")
body(s, X0, TOP, 6.2, 5.4, [
    ("h", "Cleaning rules"),
    ("b", "Blank frames dropped; time taken from timestamps"),
    ("b", "Two bodies in one frame: keep the one nearest the last frame (147 frames)"),
    ("b", "Frames > 0.5 m away from the subject dropped (947 frames)"),
    ("b", "Duplicate takes removed; best-tracked take kept"),
    ("b", "Scores matched by folder — some files carry the wrong ID"),
    ("b", "Positions centred on the spine and scaled by torso length"),
], 17)
for i, (v, l) in enumerate([("380", "usable recordings"), ("77", "subjects with scores"),
                            ("96%", "median joints fully tracked"), ("0", "subjects in two splits")]):
    stat(s, 7.2 + (i % 2) * 2.9, 1.6 + (i // 2) * 2.4, 2.7, v, l)
notes(s, """
Real sensor data is messy, so cleaning took real work.
We dropped empty frames and used timestamps for time. Sometimes the camera saw two people in one frame; we kept the one closest to the previous frame.
We removed frames where the camera jumped to someone else in the room, removed duplicate recordings, and matched doctor scores by folder name, because some score files had the wrong patient ID inside.
Finally we centred every skeleton on the spine and scaled it by torso length, so tall and short people are comparable.
The result: 380 usable recordings from 77 people, with a clean split.
""")

# ---- 9: features
s = new_slide(); title(s, "Movement Feature Extraction")
picture(s, RFIG / "fig_repetitions.png", X0, TOP, w=7.4)
caption(s, X0, TOP + 2.9, 7.4, "Repetitions detected for a stroke patient's arm lifting")
body(s, X0, 4.6, 7.4, 2.2, [
    ("b", "Exercise-specific signal (e.g. wrist height, trunk angle), resampled to 30 Hz and smoothed"),
    ("b", "Repetitions found as peaks — median 5, matching the KIMORE protocol"),
], 16)
table(s, [["Feature", "How it is measured"],
          ["Range of motion", "p95 − p5 of the signal"],
          ["Speed", "mean absolute velocity"],
          ["Smoothness", "log dimensionless jerk [20]"],
          ["Consistency", "1 − variation across reps"],
          ["Symmetry", "left / right excursion ratio"],
          ["Fatigue index", "quality lost per repetition"]],
      8.3, TOP, 4.4, [1.8, 2.6], size=14, row_h=0.55, name="Features")
notes(s, """
How do we turn a skeleton into numbers? For each exercise we pick the body signal that matters: for arm lifting, how high the wrists go; for trunk tilt, the trunk angle; for squats, the hip height.
We smooth the signal and find each repetition as a peak. The plot shows a stroke patient lifting their arms five times; the orange dots are the peaks.
From the repetitions we compute: range of motion, speed, smoothness, consistency between repetitions, left-right symmetry, and a fatigue index — how much worse each repetition gets.
Each feature is converted to a percentile compared with the training subjects, so all exercises are on the same 0 to 1 scale.
""")

# ---- 10: feature validation
s = new_slide(); title(s, "Do the Features Carry Clinical Information?")
picture(s, FIG / "fig1_features_healthy_vs_patient.png", X0, TOP, w=7.0)
body(s, 7.9, TOP, 4.8, 5.4, [
    ("h", "On unseen subjects"),
    ("b", "**Range of motion: **ρ = 0.39 with clinical score"),
    ("b", "**Speed / symmetry: **ρ = 0.24 / 0.23"),
    ("b", "**Smoothness, consistency: **not significant"),
    ("b", "**Ridge regression: **Spearman 0.39, but R² = 0.06"),
    ("h", "Takeaway"),
    ("p", "Real but limited signal — good as a realistic starting state, not as a clinical measure."),
], 16)
notes(s, """
Before using the features, we checked whether they mean anything clinically, always testing on people the model had never seen.
Range of motion is the strongest: it correlates 0.39 with the doctor score. Speed and symmetry also help. Smoothness and consistency do not.
The plot shows patients in orange have lower range of motion, speed and symmetry than healthy people in blue.
But a regression model only explains about 6% of the score's variance. So we are honest: the features are a realistic starting point for the simulated patients, but not a validated clinical measure.
""")

# ---- 11: fatigue
s = new_slide(); title(s, "Fatigue Measured from Real Repetitions")
picture(s, FIG / "fig10_fatigue_calibration.png", X0, TOP, w=W)
body(s, X0, 5.85, W, 1.0, [
    ("b", "Patients lose quality across repetitions, healthy subjects do not (Kruskal–Wallis p = 0.0015; Parkinson's "
          "+0.7% per rep) → each simulated patient's fatigue susceptibility m_f is calibrated from its own recording"),
], 16)
notes(s, """
Here we made the simulator partly data-driven. Within each real recording, we measured how much the movement gets worse from one repetition to the next.
On the left: healthy people stay the same or even improve slightly, like warming up. Parkinson's patients lose about 0.7 percent per repetition. The difference between groups is statistically significant.
We used this to set how quickly each simulated patient gets tired. On the right: Parkinson's profiles tire fastest, healthy non-experts slowest.
So "who tires faster" comes from real data, not from our guesses.
""")

# ---- 12: MDP
s = new_slide(); title(s, "Problem as a Markov Decision Process")
table(s, [["State (all in 0–1)", "Source"],
          ["ROM, speed, smoothness, consistency", "Real, then simulated"],
          ["Performance score", "Real clinical score, then simulated"],
          ["Fatigue", "Simulated (starts at 0)"],
          ["Previous intensity", "Simulated"]],
      X0, TOP, 6.3, [3.6, 2.7], size=15, row_h=0.5, name="State")
table(s, [["Action", "Intensity"], ["Rest", "0.0"], ["Low", "0.3"], ["Medium", "0.6"], ["High", "0.9"],
          ["Repeat", "previous"]],
      7.3, TOP, 5.4, [2.7, 2.7], size=15, row_h=0.42, name="Actions")
body(s, X0, 4.25, W, 2.6, [
    ("h", "Reward"),
    ("p", "rₜ = 10·Δscore − 2·overload − 1·(rules broken) − 2·(adverse event)"),
    ("b", "Episode = 20 simulated sessions; discount γ = 0.95"),
    ("b", "Tabular agents: 768 discrete states — bins aligned with the safety thresholds"),
], 17)
notes(s, """
To use RL we describe the problem as states, actions and rewards.
The state has seven numbers: four movement features, the performance score, fatigue and the previous intensity. The first five start from real data.
The agent has five actions: rest, low, medium, high, or repeat the last session.
The reward is improvement in score, minus a penalty for overloading the patient, minus a penalty for breaking safety rules, minus a big penalty if an adverse event happens.
One episode is a programme of 20 sessions. For Q-learning and SARSA we divide the state into 768 boxes, with box edges exactly at the safety thresholds.
""")

# ---- 13: simulator
s = new_slide(); title(s, "Simulated Patient Environment")
body(s, X0, TOP, 6.4, 5.5, [
    ("h", "Why a simulator"),
    ("b", "RL needs (state, action, reward, next state); KIMORE has no actions or outcomes"),
    ("h", "How a patient responds"),
    ("b", "**Challenge point I*: **best intensity for current ability, fatigue and features"),
    ("b", "**Matched work: **score rises towards a group-specific ceiling"),
    ("b", "**Too hard: **overload lowers score and adds fatigue"),
    ("b", "**Fatigue: **builds with intensity (× calibrated m_f), recovers with rest"),
    ("b", "**Adverse event: **overload at fatigue > 0.85 ends the episode"),
], 16)
card(s, 7.4, TOP + 0.1, 5.3, 1.6, "Real", "Starting features and score from a KIMORE recording; fatigue susceptibility calibrated from data")
card(s, 7.4, TOP + 1.9, 5.3, 1.6, "Simulated", "How the patient responds to each session — documented equations and assumptions")
card(s, 7.4, TOP + 3.7, 5.3, 1.6, "Stress-tested", "All constants in one parameter object; 14 alternative simulators tested later")
notes(s, """
RL learns by trying actions and seeing what happens. KIMORE does not show what happens next, so we built a simulated patient.
The key idea is the challenge point from motor-learning research: the best exercise is slightly harder than what the patient can comfortably do. It depends on their score, their movement features and how tired they are.
If the intensity matches, the score improves. If it is too hard, the patient is overloaded: the score drops and fatigue jumps. Rest reduces fatigue. Overloading a very tired patient is an adverse event and ends the programme.
On the right: the starting point is real, the responses are simulated, and we stress-tested the assumptions later.
""")

# ---- 14: algorithms
s = new_slide(); title(s, "Reinforcement Learning Algorithms")
body(s, X0, TOP, W, 1.9, [
    ("b", "**Q-learning (off-policy): **Q(s,a) ← Q(s,a) + α[r + γ·max Q(s′,·) − Q(s,a)]"),
    ("b", "**SARSA (on-policy): **Q(s,a) ← Q(s,a) + α[r + γ·Q(s′,a′) − Q(s,a)], a′ = action actually taken"),
    ("b", "**Double DQN: **network 7–64–64–5, replay buffer, target network [12], [13]"),
], 17)
table(s, [["", "Q-learning", "SARSA", "DQN"],
          ["State", "768 discrete", "768 discrete", "7 continuous"],
          ["Learning rate", "α = 0.1", "α = 0.1", "Adam 10⁻³"],
          ["Episodes × seeds", "4000 × 5", "4000 × 5", "3000 × 5"],
          ["Exploration", "ε 1.0 → 0.05", "ε 1.0 → 0.05", "ε 1.0 → 0.05"],
          ["Extras", "—", "—", "batch 64, buffer 50k, target sync 500"]],
      X0, 3.4, W, [2.6, 2.6, 2.6, 4.3], size=15, row_h=0.5, name="Algorithms")
notes(s, """
We trained three algorithms.
Q-learning keeps a table of how good each action is in each state and learns by assuming the best next move.
SARSA learns from the move it actually makes next, so it is more careful.
DQN replaces the table with a small neural network, so it does not need the 768 boxes.
Each was trained with five different random seeds, so we can report averages and spreads, and each was trained both with and without the safety filter.
""")

# ---- 15: safety filter
s = new_slide(); title(s, "Safety Filter and Shielded Learning")
table(s, [["Rule", "Condition", "Blocks"],
          ["R1 Fatigue limit", "fatigue ≥ 0.6", "medium, high"],
          ["R2 Low-score cap", "score < 0.45", "high"],
          ["R3 Gradual progress", "any session", "jumps of > 1 level"]],
      X0, TOP, 6.3, [2.4, 1.9, 2.0], size=15, row_h=0.5, name="Rules")
body(s, X0, 3.5, 6.3, 3.3, [
    ("b", "Blocked action → best allowed action by value; rest is always allowed"),
    ("b", "**Shield with punishment: **the blocked proposal is also updated with the penalty, so the agent learns it is bad"),
    ("b", "Without it, DQN kept proposing blocked actions (see safety audit)"),
], 16)
picture(s, RFIG / "fig_safety_flow.png", 7.2, 1.5, w=5.5)
notes(s, """
Safety is enforced by a filter with three rules. If fatigue is 0.6 or more, no medium or high. If the score is below 0.45, no high. And intensity can only go up one level per session.
If the agent proposes something that breaks a rule, the filter replaces it with the best allowed action. Rest is always allowed, so there is always a safe option.
One important detail: we also tell the agent that its blocked proposal was bad, by updating it with a penalty. We call this "shield with punishment". Without it, the DQN kept proposing blocked actions, as we will see in the safety audit.
""")

# ---- 16: explanation module
s = new_slide(); title(s, "Explanation Module")
for i, (h, t) in enumerate([("Values", "Value of the chosen action and margin over the next best; margin < 0.05 flagged low-confidence"),
                            ("State", "Score and fatigue bands; features below or above the median"),
                            ("Counterfactuals", "Which single change would alter the advice, e.g. 'if fatigue were high → rest'"),
                            ("Safety", "Whether the proposal passed or which rule blocked it, and why")]):
    card(s, X0 + i * 3.06, TOP, 2.86, 2.3, h, t, 14)
body(s, X0, 3.85, W, 3.0, [
    ("h", "Real output — Parkinson's profile, session 2 (Q-learning)"),
    ("p", "“Recommendation: MEDIUM. Estimated value 0.81, +0.44 vs the next-best allowed option (low, 0.37). State: score 0.74 "
          "(good); fatigue 0.12 (low) … Intensity is stepped up from low to medium. The recommendation would change if: score were "
          "low → low; fatigue were high → rest. Safety layer: proposal satisfied all constraints.”"),
], 16)
notes(s, """
Every recommendation comes with an explanation in four parts.
First, values: how good the chosen action is compared with the next best. If the difference is tiny, we say it is a low-confidence decision.
Second, the state: is the score good, is fatigue high, which features are below average.
Third, counterfactuals: what single change would make the agent choose differently. For example, "if fatigue were high, it would choose rest".
Fourth, safety: did the choice pass the rules, or which rule blocked it.
At the bottom is a real explanation from our system for a Parkinson's patient.
""")

# ---- 17: setup
s = new_slide(); title(s, "Experimental Setup")
table(s, [["Item", "Setting"],
          ["Training / validation / test", "271 / 54 / 55 profiles from 55 / 11 / 11 subjects"],
          ["Configurations", "3 algorithms × filter on/off × 5 seeds"],
          ["Test evaluation", "220 identical episodes per policy and seed"],
          ["Baselines", "fixed low / medium / high, random, rule-based progression"],
          ["Reference", "model-aware oracle (knows the simulator's equations)"],
          ["Statistics", "paired Wilcoxon on 1100 episodes; Welch t-test on seed means"],
          ["Runtime", "622 s for the full study on a laptop CPU (Apple M5)"]],
      X0, TOP, W, [3.6, 8.5], size=16, row_h=0.55, name="Setup")
body(s, X0, 5.85, W, 0.9, [("p", "_All numbers that follow are simulated outcomes on profiles from test subjects never used in training._")], 16)
notes(s, """
This is how we ran the experiments.
We trained on profiles from 55 people, tracked learning on 11 others, and tested on 11 completely unseen people.
Three algorithms, with and without the filter, five seeds each.
Every method sees exactly the same 220 test episodes, so the comparison is fair.
We compare against simple baselines like always choosing medium, and against an "oracle" that knows the simulator's equations — this tells us the best that is achievable.
The whole study runs in about ten minutes on a laptop.
""")

# ---- 18: learning
s = new_slide(); title(s, "Learning and Convergence")
picture(s, FIG / "fig3_validation_curves.png", (13.333 - 10.2) / 2, TOP, w=10.2)
table(s, [["Episodes to converge", "Q-learning", "SARSA", "DQN"],
          ["With safety filter", "720", "840", "240"],
          ["Without filter", "920", "1720", "480"]],
      X0, 5.55, W, [3.7, 2.8, 2.8, 2.8], size=15, row_h=0.42, name="Convergence")
notes(s, """
These curves show the agents' performance on validation patients during training, averaged over five seeds.
All three agents learn quickly. The table shows how many episodes each needs to converge.
With the safety filter, training is faster for all three: for SARSA, 840 episodes instead of 1720. That is because the filter stops the agent wasting time on dangerous random actions.
DQN converges fastest because the neural network generalises between similar patients.
""")

# ---- 19: performance
s = new_slide(); title(s, "Test Performance")
for i, (v, l) in enumerate([("0.965", "Q-learning return"), ("0.945", "DQN return"), ("0.885", "SARSA return"),
                            ("0.259", "Rule-based return"), ("92%", "of oracle (Q-learning)")]):
    stat(s, X0 + i * 2.42, TOP, 2.3, v, l, MAROON if i < 3 else ("6B7280" if i == 3 else MAROON))
picture(s, FIG / "fig4_test_comparison.png", X0, 2.85, w=W)
notes(s, """
Now the main result, on unseen test patients with the safety filter on.
Q-learning gets an average return of 0.965, DQN 0.945 and SARSA 0.885. The simple rule-based plan gets only 0.259.
The oracle, which knows the simulator's equations, gets 1.047, so Q-learning reaches 92 percent of the best possible.
In the chart, the left panel is return, the middle is how often patients are overloaded, and the right is how often a method proposes an unsafe action. Solid bars are with the filter, faded without.
Fixed medium and the rule-based plan overload patients often; fixed high and random are dangerous without the filter.
""")

# ---- 20: significance & trajectories
s = new_slide(); title(s, "Significance and Example Programmes")
table(s, [["Comparison (filter on)", "Δ return", "p-value"],
          ["Q-learning vs rule-based", "+0.71", "< 10⁻¹³²"],
          ["Q-learning vs fixed medium", "+1.04", "< 10⁻¹³"],
          ["DQN vs fixed medium", "+1.02", "0.0006"],
          ["Q-learning vs SARSA", "+0.08", "0.022"],
          ["Q-learning vs DQN", "+0.02", "0.81 (n.s.)"]],
      X0, TOP, 5.6, [3.0, 1.2, 1.4], size=14, row_h=0.48, name="Stats")
picture(s, FIG / "fig6_example_trajectories.png", 6.5, TOP, w=6.2)
body(s, X0, 4.4, 5.6, 2.4, [
    ("b", "All RL agents beat every baseline (p < 0.001, 1100 paired episodes)"),
    ("b", "Q-learning ≈ DQN; SARSA slightly lower with the filter"),
    ("b", "Policy starts low, steps up as score rises, rests as fatigue builds"),
], 16)
notes(s, """
Are these differences real or luck? We used paired statistical tests on 1100 identical episodes.
All three agents beat every baseline with very small p-values. Q-learning beats SARSA slightly, and Q-learning and DQN are statistically the same.
On the right are three real simulated programmes: a stroke patient, a Parkinson's patient and an expert. The agent starts low, steps up as the score improves, and inserts a rest or low session when fatigue builds. This is exactly what a sensible therapist would do.
""")

# ---- 21: personalisation
s = new_slide(); title(s, "Personalisation by Patient Group")
picture(s, FIG / "fig7_personalisation.png", X0, TOP, w=7.6)
body(s, 8.5, TOP, 4.2, 5.4, [
    ("b", "Lower intensity for stroke (1.41) and Parkinson's (1.44) than experts (1.69) — Q-learning"),
    ("b", "Biggest simulated gains where headroom is largest: +0.19–0.22 for stroke and back pain"),
    ("b", "DQN rests more for healthy subjects already near their ceiling"),
    ("p", "_Differences are modest, consistent with the limited signal in the features._"),
], 16)
notes(s, """
Does the agent really personalise? This chart shows the average intensity it recommends for each patient group.
All agents give lower intensity to stroke and Parkinson's patients than to healthy people and back-pain patients.
The biggest improvements happen for stroke and back-pain patients, who have the most room to improve.
We are honest that the differences are modest. That matches what we saw earlier: the features only carry a limited amount of clinical information.
""")

# ---- 22: safety audit
s = new_slide(); title(s, "Safety Audit: What the Policy Itself Would Do")
body(s, X0, TOP, W, 0.6, [
    ("p", "With the filter on, executed violations are 0 by design — so we removed the filter at deployment and counted unsafe proposals."),
], 16)
for i, (v, l, c) in enumerate([("0%", "Q-learning & SARSA unsafe proposals", MAROON), ("~0%", "DQN (0.0009 per episode)", MAROON),
                               ("8–52%", "baselines (fixed medium → fixed high)", "6B7280"),
                               ("73%", "DQN without blocked-action update", "6B7280")]):
    stat(s, X0 + i * 3.05, 2.05, 2.9, v, l, c)
picture(s, FIG / "fig12_safety_audit.png", (13.333 - 10.4) / 2, 3.55, w=10.4)
notes(s, """
This is one of our most important results. With the filter on, no unsafe action is ever executed — but that is guaranteed by design, so it proves nothing about the agent.
So we removed the filter and asked: what would the agent itself do?
Q-learning and SARSA propose zero unsafe actions, and DQN almost zero. The baselines propose unsafe actions 8 to 52 percent of the time.
The ablation shows why our "shield with punishment" matters: a DQN trained without it proposes unsafe actions 73 percent of the time. The filter hid this problem, and without the filter its return collapses.
So our agents learned the rules themselves.
""")

# ---- 23: policy maps
s = new_slide(); title(s, "Explainability: What Each Agent Recommends")
picture(s, FIG / "fig5_policy_maps.png", X0, TOP, w=W)
body(s, X0, 5.75, W, 1.0, [
    ("b", "All agents rest or go low above the fatigue limit; fatigue drives 93% of Q-learning's decisions, score most of DQN's (81%)"),
], 16)
notes(s, """
These policy maps show what each agent recommends after a low session, depending on the patient's score on the x-axis and fatigue on the y-axis.
Grey means rest, light blue low, dark blue medium.
All three agents switch to rest or low when fatigue goes above 0.6, and give low intensity to weaker patients.
The tabular agents have block shapes because of their boxes; DQN's boundaries are smooth.
Fatigue is the most important input for Q-learning; the score is the most important for DQN.
""")

# ---- 24: faithfulness
s = new_slide(); title(s, "Are the Explanations Faithful?")
picture(s, FIG / "fig14_explanation_faithfulness.png", (13.333 - 10.6) / 2, TOP, w=10.6)
table(s, [["Check", "Q-learning", "SARSA", "DQN"],
          ["M1 Counterfactual claims hold", "100%", "100%", "100%"],
          ["M2 Agrees with permutation importance", "0.90", "0.83", "0.90"],
          ["M4 Named drivers matter to the oracle", "71%", "68%", "63%"],
          ["M5 Stable under small noise", "94%", "93%", "91%"]],
      X0, 5.0, W, [5.6, 2.1, 2.1, 2.3], size=13, row_h=0.34, name="Faithfulness")
notes(s, """
Explanations are only useful if they are true, so we tested them.
M1: every "would change if" claim we make is true when we check it — 100 percent.
M2: our feature importance agrees with an independent method.
M3, not in the table: decisions we flag as low-confidence really are less stable — independently trained agents disagree on them twice as often.
M4: about two thirds of the reasons we give also matter to the ideal policy. So the explanations are faithful to the agent, and they also reveal where the agent takes shortcuts.
M5: explanations stay stable under tiny changes in the input.
""")

# ---- 25: robustness
s = new_slide(); title(s, "Robustness to Simulator Assumptions")
picture(s, FIG / "fig11_robustness.png", X0, TOP, w=8.2)
body(s, 9.1, TOP, 3.6, 5.4, [
    ("b", "Trained once, tested under 14 changed simulators"),
    ("b", "**Q-learning: **74–95% of oracle in 13/14 (median 91%)"),
    ("b", "**Baselines: **rule-based −2.45 to 0.70"),
    ("b", "**Weak spots: **harder work needed; combined stress (55%)"),
], 16)
notes(s, """
Our simulator is built on assumptions, so we tested what happens if they are wrong.
We trained the agents once and tested them under 14 different simulators: faster fatigue, slower recovery, more noise, patients needing easier or harder work, and a combined worst case.
Q-learning keeps 74 to 95 percent of the best possible return in 13 of the 14 cases. The baselines swing wildly.
There are two weak spots: when patients need harder work than in training, always-medium does better; and in the combined worst case Q-learning drops to 55 percent. So in real use the agent would need retraining for very different patients.
""")

# ---- 26: partial observability
s = new_slide(); title(s, "What if Fatigue Cannot Be Measured?")
picture(s, FIG / "fig13_partial_observability.png", X0, TOP, w=8.0)
table(s, [["Fatigue seen", "R1 broken on true fatigue"], ["Exact", "0%"], ["Noisy self-report", "2–2.5%"],
          ["Hidden (load only)", "14–24%"]],
      8.9, TOP + 0.2, 3.8, [2.1, 1.7], size=14, row_h=0.55, name="POMDP")
body(s, X0, 4.75, W, 2.0, [
    ("b", "With fatigue building 50% faster, the filter can only enforce what it can observe"),
    ("b", "**Practical takeaway: **even a noisy fatigue rating (e.g. perceived exertion) prevents most hidden violations"),
], 16)
notes(s, """
In our main experiments the agent can see fatigue exactly. In real life it cannot. So we tested three cases: exact fatigue, a noisy self-report like a patient rating their tiredness, and fatigue completely hidden.
Under normal conditions it barely matters. But when fatigue builds faster, hiding it is dangerous: the agent gives medium or high sessions to truly tired patients in 14 to 24 percent of sessions, because the filter cannot see the real fatigue.
The good news: even a noisy fatigue rating brings this down to about 2 percent. So asking the patient how tired they feel is a simple, valuable safety measure.
""")

# ---- 27: testing & dashboard
s = new_slide(); title(s, "Testing and Interactive Dashboard")
table(s, [["Module", "Tests", "Passed"], ["Safety layer", "11", "11"], ["Simulated environment", "17", "17"],
          ["Feature extraction", "6", "6"], ["Agents & explanations", "14", "14"], ["Total", "48", "48"]],
      X0, TOP, 5.2, [2.8, 1.2, 1.2], size=15, row_h=0.48, name="Tests")
body(s, X0, 4.35, 5.2, 2.5, [
    ("b", "Known-answer, rule-boundary, invariant and Gymnasium-compliance tests"),
    ("b", "Found real bugs: SARSA at the time limit, DQN blocked actions, seeding"),
], 15)
picture(s, RFIG / "fig_dash_simulator.jpg", 6.2, TOP, w=6.5)
caption(s, 6.2, TOP + 4.4, 6.5, "Streamlit dashboard: live patient simulator with explanations")
notes(s, """
We tested the system with 48 automated tests, and all pass. They check the safety rules at their exact thresholds, the simulator's behaviour, the features on synthetic movements with known answers, and the learning updates against hand calculations.
The tests found real bugs, which we fixed.
On the right is our dashboard. You can pick any test patient and any agent, run a 20-session programme live, see every recommendation with its explanation, and even override the agent to see the safety filter react. It also shows all our results interactively.
""")

# ---- 28: conclusion
s = new_slide(); title(s, "Conclusion and Future Work")
body(s, X0, TOP, 6.3, 5.5, [
    ("h", "Conclusion"),
    ("b", "All 7 objectives met — plus DQN, fatigue calibration, robustness and faithfulness studies"),
    ("b", "RL agents beat fixed and rule-based plans and reach 85–92% of the oracle"),
    ("b", "Trained policies are safe on their own — with the blocked-action update"),
    ("b", "Explanations are faithful to the agents"),
    ("p", "_Simulation-based prototype — no clinical benefit claimed._"),
], 16)
body(s, 7.2, TOP, 5.5, 5.5, [
    ("h", "Future work"),
    ("b", "Fit the simulator to longitudinal patient data"),
    ("b", "Richer features (joint angles, compensation)"),
    ("b", "Choose exercise and repetitions, not only intensity"),
    ("b", "Constrained RL with limits on overload"),
    ("b", "User study with physiotherapists; clinical validation"),
], 16)
notes(s, """
To conclude. We met all seven objectives and went further, with DQN, data-based fatigue calibration, robustness tests and explanation checks.
Our RL agents clearly beat fixed and rule-based plans and reach 85 to 92 percent of the best possible.
The trained agents are safe on their own, thanks to the "shield with punishment" update, and their explanations are faithful.
We are honest about the limits: everything is in simulation, and no clinical benefit is claimed.
In the future, we would like real longitudinal patient data, richer features, choosing the exercise as well as the intensity, constrained RL, and feedback from physiotherapists.
""")

# ---- 29: references
s = new_slide(); title(s, "References")
refs = [
    "[1] A. D. Pelosi et al., “Personalized rehabilitation approach for reaching movement using reinforcement learning,” Sci. Rep., vol. 14, 17675, 2024.",
    "[2] S. Liu, J. Luo, C. He, “Optimizing the dynamic treatment regime of outpatient rehabilitation … knee osteoarthritis …,” J. NeuroEng. Rehabil., vol. 22, 107, 2025.",
    "[3] D. Ye et al., “Towards AI-based precision rehabilitation via contextual model-based RL,” J. NeuroEng. Rehabil., vol. 22, 263, 2025.",
    "[4] R. Molle et al., “An online RL method to improve control adaptability in robot-aided rehabilitation,” Eng. Appl. Artif. Intell., 112248, 2025.",
    "[6] M. Capecci et al., “The KIMORE dataset …,” IEEE Trans. Neural Syst. Rehabil. Eng., vol. 27, no. 7, pp. 1436–1448, 2019.",
    "[12] V. Mnih et al., “Human-level control through deep reinforcement learning,” Nature, vol. 518, pp. 529–533, 2015.",
    "[13] H. van Hasselt, A. Guez, D. Silver, “Deep reinforcement learning with double Q-learning,” AAAI, 2016.",
    "[14] M. Alshiekh et al., “Safe reinforcement learning via shielding,” AAAI, 2018.",
    "[18] O. Gottesman et al., “Guidelines for reinforcement learning in healthcare,” Nat. Med., vol. 25, pp. 16–18, 2019.",
    "[19] P. Madumal et al., “Explainable reinforcement learning through a causal lens,” AAAI, 2020.",
    "[20] S. Balasubramanian et al., “On the analysis of movement smoothness,” J. NeuroEng. Rehabil., vol. 12, 112, 2015.",
    "[27] R. S. Sutton and A. G. Barto, Reinforcement Learning: An Introduction, 2nd ed. MIT Press, 2018.",
]
body(s, X0, 1.2, W, 5.65, [("p", r) for r in refs], 13, name="References")
notes(s, """
These are our main references, numbered as in our report, which lists all 27.
We are happy to take questions.
----- FOR US: LIKELY QUESTIONS AND SHORT ANSWERS -----
Why RL and not supervised learning? There are no "correct answer" labels, and each choice affects the next step.
Why a simulator? KIMORE has no treatments or follow-up outcomes, so the agent needs a simulated patient to learn from.
Is the simulator realistic? Only the starting state and fatigue susceptibility come from real data; we stress-tested 14 alternative simulators and report where the agents fail.
Why is zero violations not enough? The filter guarantees it by design; our safety audit removes the filter and shows the agents themselves propose no unsafe actions.
Which algorithm is best? Q-learning: as good as DQN, more consistent across seeds, and fully transparent.
How good are the features? Range of motion, speed and symmetry relate to the clinical score, but R² is only 0.06, so we do not claim clinical outcomes.
What is new? Combining personalisation, safety and explanation in one system and evaluating it honestly, including safety without the filter and explanation faithfulness.
""")

# ---- 30: thank you (original) -- refresh notes
notes(thanks_slide, "Thank you for listening. We are happy to answer your questions, and we can show the live dashboard if there is time.")

used = {pt.partname for pt in prs.part.package.iter_parts()}
free = next(n for n in range(2, 1000) if PackURI(f"/ppt/slides/slide{n}.xml") not in used)
thanks_slide.part.partname = PackURI(f"/ppt/slides/slide{free}.xml")
prs.save(OUT)
print("wrote", OUT, "slides:", len(prs.slides))
for w_ in FIT_WARNINGS:
    print("FIT:", w_)
