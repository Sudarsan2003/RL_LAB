"""Step-by-step project explanation (PDF), following one real patient through the whole project.

    .venv/bin/python presentation/make_steps_pdf.py  -> presentation/Project_Step_by_Step.pdf
"""
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.fonts import addMapping
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (KeepTogether, ListFlowable, ListItem, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

OUT = Path(__file__).resolve().parent / "Project_Step_by_Step.pdf"
FD = "/System/Library/Fonts/Supplemental/"
for name, file in (("Arial", "Arial.ttf"), ("Arial-Bold", "Arial Bold.ttf"), ("Arial-Italic", "Arial Italic.ttf"),
                   ("Arial-BoldItalic", "Arial Bold Italic.ttf")):
    pdfmetrics.registerFont(TTFont(name, FD + file))
addMapping("Arial", 0, 0, "Arial"); addMapping("Arial", 1, 0, "Arial-Bold")
addMapping("Arial", 0, 1, "Arial-Italic"); addMapping("Arial", 1, 1, "Arial-BoldItalic")

MAROON = colors.HexColor("#A3133F")
INK = colors.HexColor("#1F2328")
MUTED = colors.HexColor("#5F6670")
ROW = colors.HexColor("#F2F4F7")
EX = colors.HexColor("#FBEFF3")

S = {
    "title": ParagraphStyle("t", fontName="Arial-Bold", fontSize=20, leading=24, textColor=INK, spaceAfter=4),
    "sub": ParagraphStyle("s", fontName="Arial", fontSize=11, leading=15, textColor=MUTED, spaceAfter=12),
    "h1": ParagraphStyle("h1", fontName="Arial-Bold", fontSize=14, leading=18, textColor=MAROON, spaceBefore=12,
                         spaceAfter=4),
    "body": ParagraphStyle("b", fontName="Arial", fontSize=10.5, leading=14.5, textColor=INK, spaceAfter=5),
    "ex": ParagraphStyle("ex", fontName="Arial", fontSize=10.5, leading=14.5, textColor=INK, spaceAfter=6,
                         spaceBefore=2, backColor=EX, borderPadding=(5, 7, 5, 7), leftIndent=7, rightIndent=7),
    "q": ParagraphStyle("q", fontName="Arial-Bold", fontSize=11, leading=15, textColor=INK, spaceAfter=6,
                        backColor=ROW, borderPadding=(5, 7, 5, 7), leftIndent=7, rightIndent=7, spaceBefore=4),
    "cell": ParagraphStyle("c", fontName="Arial", fontSize=9.8, leading=12.8, textColor=INK),
    "cellh": ParagraphStyle("ch", fontName="Arial-Bold", fontSize=9.8, leading=12.8, textColor=colors.white),
    "line": ParagraphStyle("l", fontName="Arial-Bold", fontSize=11, leading=16, textColor=INK, backColor=ROW,
                           borderPadding=(7, 8, 7, 8), leftIndent=8, rightIndent=8, spaceBefore=6),
}


def P(t, s="body"):
    return Paragraph(t, S[s])


def bullets(items, numbered=False):
    return ListFlowable([ListItem(P(i), leftIndent=16) for i in items], bulletType="1" if numbered else "bullet",
                        leftIndent=16, bulletFontName="Arial", bulletFontSize=10 if numbered else 8,
                        bulletOffsetY=0 if numbered else -1)


def table(rows, widths):
    data = [[P(c, "cellh") for c in rows[0]]] + [[P(c, "cell") for c in r] for r in rows[1:]]
    t = Table(data, colWidths=[w * cm for w in widths], repeatRows=1, hAlign="LEFT")
    st = [("BACKGROUND", (0, 0), (-1, 0), MAROON), ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
          ("TOPPADDING", (0, 0), (-1, -1), 3.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
          ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor("#D5D9DF"))]
    st += [("BACKGROUND", (0, r), (-1, r), ROW) for r in range(2, len(rows), 2)]
    t.setStyle(TableStyle(st))
    return [t, Spacer(1, 6)]


def step(n, name, *content):
    head = P(f"Step {n} – {name}", "h1")
    return [KeepTogether([head, content[0]])] + list(content[1:])


story = [
    P("The Project, Step by Step", "title"),
    P("Explainable Reinforcement Learning for Personalized Rehabilitation · A.L.V.N. Manikantha Sudarshan "
      "(BL.SC.P2CSE25001) and Seera Tarun Raj (BL.SC.P2CSE25017) · Guide: Dr. Bharath K P", "sub"),
    P("This guide follows <b>one real person</b> through the whole project: <b>S_ID1</b>, a stroke patient doing "
      "<b>Es1 (arm lifting)</b>. Shaded boxes show what happens to S_ID1 at each step."),
]

story += step(1, "The problem",
              P("A rehab patient needs the right exercise level each session. Too easy gives no progress; too hard "
                "causes fatigue or injury. Every patient is different and changes over time."),
              P("Question: can a computer learn to choose the right level, safely, and explain why?", "q"))

story += step(2, "Get real data (KIMORE)",
              P("We downloaded <b>KIMORE</b>, a public dataset in which 78 people (healthy people and patients) were "
                "recorded by a Kinect camera doing 5 exercises (Es1–Es5). A doctor scored each recording. From each "
                "recording we use the <b>joint-position CSV</b> (where 25 body points are, about 30 times a second) "
                "and the <b>doctor's score</b>."),
              P("<b>S_ID1:</b> recorded lifting their arms 5 times. Doctor score: 27 out of 50, which is 0.54.", "ex"))

story += step(3, "Clean the data",
              P("Camera data is messy, so we removed empty frames, frames showing other people and duplicate "
                "recordings, and fixed wrong patient IDs. We then <b>split people into 3 groups</b>: 55 for training, "
                "11 for checking during training and 11 for the final test. Nobody is in two groups."),
              P("<b>Result:</b> 380 clean recordings from 77 people. S_ID1's recording is one of them.", "ex"))

story += step(4, "Turn movement into numbers (features)",
              P("From the joint positions we measure how the person moves. Each number is scaled from 0 to 1 by "
                "comparing with the training people."),
              *table([["Feature", "S_ID1 (arm lifting)"],
                      ["Range of motion: how high the arms go", "below average"],
                      ["Speed: how fast", "below average"],
                      ["Smoothness: steady or shaky", "below average"],
                      ["Consistency: are the 5 lifts alike", "below average"]], [9.0, 7.6]),
              P("<b>Check:</b> these numbers really do relate to the doctor's score. Range of motion is the strongest "
                "link (0.39), but the link is weak overall.", "ex"))

story += step(5, "Measure tiredness",
              P("We check whether each repetition gets worse than the one before. Patients, especially those with "
                "Parkinson's, get worse across repetitions; healthy people don't."),
              P("<b>S_ID1's</b> measured decline sets <b>how fast their virtual copy gets tired</b>.", "ex"))

story += step(6, "Make a virtual patient",
              P("The real S_ID1 was recorded only <b>once</b>, so we can't know what would happen after 20 sessions. "
                "So we make a <b>virtual S_ID1</b>:"),
              bullets([
                  "<b>Starts</b> with S_ID1's real numbers: score 0.54, the movement features above, and their fatigue rate.",
                  "<b>Responds</b> to each session by rules we wrote (the simulator): right level → score goes up; "
                  "too hard → overload, the score drops and fatigue jumps; rest → fatigue goes down; too hard while "
                  "exhausted → “adverse event” (injury), and the programme stops.",
              ]),
              P("We made one virtual patient per recording: <b>380 virtual patients</b>."))

story += step(7, "The RL coach makes a choice",
              P("Each session, the coach (the <b>RL agent</b>) looks at <b>7 numbers</b>: the 4 movement features, the "
                "score, fatigue and the previous session's level. It picks one of <b>rest, low, medium, high or "
                "repeat</b>."))

story += step(8, "The safety filter checks the choice",
              P("Three fixed rules:"),
              bullets(["Fatigue at 0.6 or more → no medium or high.", "Score below 0.45 → no high.",
                       "You can only go up one level per session."], numbered=True),
              P("If the coach breaks a rule, the filter <b>swaps in the best safe choice</b>. The coach is also "
                "<b>told it made a bad choice</b> (“shield with punishment”)."))

story += step(9, "Reward and learning",
              P("After each session the coach gets a reward: <b>+ points if the score improved; − points for "
                "overloading, for breaking a rule or for an injury.</b> It practises <b>thousands of 20-session "
                "programmes</b> on the 271 training virtual patients and slowly learns which choice is best in which "
                "situation. We trained <b>three types of coach</b>, each 5 times with different random seeds:"),
              bullets(["<b>Q-learning:</b> a lookup table.", "<b>SARSA:</b> a more cautious lookup table.",
                       "<b>DQN:</b> a small neural network."]))

story += step(10, "The coach explains itself",
              P("For every choice it says why. For a Parkinson's patient in session 2, for example:"),
              P("“<b>Medium.</b> It's clearly better than low. Score is good (0.74), fatigue is low (0.12). Stepped up "
                "from low. Would choose <b>rest</b> if fatigue were high. Passed all safety rules.”", "ex"))

story += step(11, "Test on unseen people",
              P("We run the trained coach on virtual patients made from the <b>11 test people it never saw</b>, 220 "
                "programmes each, and compare it with simple plans: always low, always medium, a simple rule, and "
                "random."),
              P("<b>Virtual S_ID1 under the trained coach:</b> starts low, steps up to medium as the score improves, "
                "rests when tired. Score goes from <b>0.54 to 0.82</b> in 20 sessions.", "ex"))

story += step(12, "Results",
              *table([["Question", "Answer"],
                      ["Does the coach beat simple plans?", "<b>Yes.</b> Reward 0.97 against 0.26 (simple rule) and 0.37 "
                                                            "(always low), and the difference is statistically certain"],
                      ["How close to perfect?", "<b>92%</b> of a “perfect” coach that knows the simulator's rules"],
                      ["Is it safe on its own?", "<b>Yes.</b> With the filter switched off it still proposes <b>0 unsafe "
                                                 "actions</b>, while the simple plans propose 8–52%"],
                      ["Does it treat patients differently?", "<b>Yes, a bit.</b> Lower levels for stroke and Parkinson's "
                                                              "patients than for healthy people"],
                      ["Are the explanations true?", "<b>Yes.</b> Its “would change if” claims are correct 100% of the time"],
                      ["Does it still work if our rules are wrong?", "<b>Mostly.</b> It keeps 74–95% of the best possible in "
                                                                     "13 of 14 changed simulators"],
                      ["What if tiredness can't be measured?", "Safety drops, but even a rough “how tired are you?” rating "
                                                               "fixes most of it"]], [6.0, 10.6]))

story += step(13, "Conclusion",
              P("We built and tested a <b>safe, explainable rehab coach</b> that learns from virtual patients made "
                "from real movement data. It works well <b>in simulation</b>. Using it on real patients would need "
                "real follow-up data and clinical testing."))

story += [KeepTogether([
    P("The whole thing in one line", "h1"),
    P("Real recordings → clean → movement numbers → virtual patients → coach picks a level → safety check → "
      "patient responds → reward → learn → explain → test on unseen people → it beats fixed plans and stays safe.",
      "line")])]


def footer(c, d):
    c.saveState()
    c.setFont("Arial", 8.5)
    c.setFillColor(MUTED)
    c.drawString(2 * cm, 1.2 * cm, "Explainable RL for Personalized Rehabilitation — the project step by step")
    c.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {d.page}")
    c.restoreState()


SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=2.2 * cm, rightMargin=2.2 * cm, topMargin=1.8 * cm,
                  bottomMargin=1.8 * cm, title="The Project, Step by Step",
                  author="A.L.V.N. Manikantha Sudarshan, Seera Tarun Raj").build(story, onFirstPage=footer,
                                                                                 onLaterPages=footer)
print("wrote", OUT)
