"""Presentation flow guide (PDF) for the final review.

    .venv/bin/python presentation/make_flow_pdf.py  -> presentation/Presentation_Flow_Guide.pdf
"""
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (KeepTogether, ListFlowable, ListItem, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

OUT = Path(__file__).resolve().parent / "Presentation_Flow_Guide.pdf"
FD = "/System/Library/Fonts/Supplemental/"
pdfmetrics.registerFont(TTFont("Arial", FD + "Arial.ttf"))
pdfmetrics.registerFont(TTFont("Arial-Bold", FD + "Arial Bold.ttf"))
pdfmetrics.registerFont(TTFont("Arial-Italic", FD + "Arial Italic.ttf"))
pdfmetrics.registerFont(TTFont("Arial-BoldItalic", FD + "Arial Bold Italic.ttf"))
from reportlab.lib.fonts import addMapping  # noqa: E402
addMapping("Arial", 0, 0, "Arial"); addMapping("Arial", 1, 0, "Arial-Bold")
addMapping("Arial", 0, 1, "Arial-Italic"); addMapping("Arial", 1, 1, "Arial-BoldItalic")

MAROON = colors.HexColor("#A3133F")
INK = colors.HexColor("#1F2328")
MUTED = colors.HexColor("#5F6670")
ROW = colors.HexColor("#F2F4F7")

S = {
    "title": ParagraphStyle("t", fontName="Arial-Bold", fontSize=20, leading=24, textColor=INK, spaceAfter=4),
    "sub": ParagraphStyle("s", fontName="Arial", fontSize=11, leading=15, textColor=MUTED, spaceAfter=14),
    "h1": ParagraphStyle("h1", fontName="Arial-Bold", fontSize=14.5, leading=18, textColor=MAROON, spaceBefore=14,
                         spaceAfter=3),
    "meta": ParagraphStyle("m", fontName="Arial-Italic", fontSize=9.5, leading=12, textColor=MUTED, spaceAfter=6),
    "key": ParagraphStyle("k", fontName="Arial-Bold", fontSize=10.5, leading=14.5, textColor=INK, spaceAfter=6,
                          backColor=ROW, borderPadding=(5, 6, 5, 6), leftIndent=6, rightIndent=6, spaceBefore=4),
    "body": ParagraphStyle("b", fontName="Arial", fontSize=10.5, leading=14.5, textColor=INK, spaceAfter=4,
                           alignment=TA_LEFT),
    "cell": ParagraphStyle("c", fontName="Arial", fontSize=9.5, leading=12.5, textColor=INK),
    "cellh": ParagraphStyle("ch", fontName="Arial-Bold", fontSize=9.5, leading=12.5, textColor=colors.white),
}


def P(t, s="body"):
    return Paragraph(t, S[s])


def bullets(items, numbered=False):
    return ListFlowable([ListItem(P(i), leftIndent=14, value=None) for i in items],
                        bulletType="1" if numbered else "bullet", start="1" if numbered else None,
                        bulletFontName="Arial", bulletFontSize=9 if not numbered else 10.5, leftIndent=14,
                        bulletOffsetY=0 if numbered else -1)


def table(rows, widths):
    data = [[P(c, "cellh") for c in rows[0]]] + [[P(c, "cell") for c in r] for r in rows[1:]]
    t = Table(data, colWidths=[w * cm for w in widths], repeatRows=1, hAlign="LEFT")
    style = [("BACKGROUND", (0, 0), (-1, 0), MAROON), ("VALIGN", (0, 0), (-1, -1), "TOP"),
             ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
             ("TOPPADDING", (0, 0), (-1, -1), 3.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
             ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor("#D5D9DF"))]
    for r in range(1, len(rows)):
        if r % 2 == 0:
            style.append(("BACKGROUND", (0, r), (-1, r), ROW))
    t.setStyle(TableStyle(style))
    return t


def section(num, name, slides, minutes, key):
    label = "Slide" if "–" not in slides else "Slides"
    return [KeepTogether([P(f"{num}. {name}", "h1"), P(f"{label} {slides} · about {minutes} min", "meta"),
                          P(f"Main point: {key}", "key")])]


story = [
    P("Presentation Flow Guide"),
]
story = [
    P("Presentation Flow Guide", "title"),
    P("Explainable Reinforcement Learning for Personalized Rehabilitation — final review · "
      "A.L.V.N. Manikantha Sudarshan (BL.SC.P2CSE25001) and Seera Tarun Raj (BL.SC.P2CSE25017) · "
      "Guide: Dr. Bharath K P · Deck: RL_TEAM_6_Final.pptx (30 slides; full spoken text in each slide's speaker notes)", "sub"),
]

# 1
story += section(1, "Problem statement", "1–4", 4,
                 "Rehabilitation needs exercise plans that adapt to each patient, stay safe and can be explained. "
                 "Fixed plans can't do that.")
story.append(bullets([
    "Every patient is different and changes over time, so a fixed plan is too easy for some and too hard for others. "
    "The best difficulty is a moving target, called the <b>challenge point</b>.",
    "Rehabilitation is a series of decisions where today's choice affects tomorrow, which is exactly what "
    "reinforcement learning (RL) is built for.",
    "<b>Problem statement (slide 4):</b> How can an RL agent recommend personalised, step-by-step rehabilitation "
    "actions from movement data, respect safety rules and explain every decision, using public data and a "
    "transparent simulated patient?",
    "<b>Objectives:</b> all 7 from the synopsis are done (show the table on slide 4).",
]))

# 2
story += section(2, "Literature survey and gap", "5", 2,
                 "The pieces exist in separate papers, but no one has combined them and tested them together.")
story.append(table([["Paper", "What we took from it"],
                    ["Pelosi 2024", "Simple Q-learning can personalise difficulty, so we used it"],
                    ["Liu 2025", "Needs long-term hospital records, which KIMORE doesn't have"],
                    ["Ye 2025", "Testing on simulated patients is accepted practice"],
                    ["Molle 2025", "Reward design matters, so we tested ours"],
                    ["Alshiekh 2018", "“Shielding” is the basis of our safety filter"],
                    ["Madumal 2020", "“What would change the decision” explanations, the basis of ours"]], [3.6, 13.0]))
story.append(Spacer(1, 6))
story.append(P("<b>Gap:</b> personalisation, safety and explanation are rarely combined in one system, and rarely "
               "evaluated honestly with a simulator whose assumptions are tested."))

# 3
story += section(3, "Proposed solution", "6–17", 12,
                 "One pipeline from real movement data to a safe recommendation with an explanation.")
story.append(bullets([
    "<b>Data (slides 6, 8):</b> KIMORE has 78 people, 5 exercises and Kinect skeletons with doctor scores. After "
    "cleaning, 380 recordings from 77 people, split by person so nobody appears in both training and testing.",
    "<b>Architecture (slide 7):</b> five layers: data, features, learning, evaluation, output.",
    "<b>Features (slides 9–10):</b> range of motion, speed, smoothness, consistency and symmetry. Be honest here: "
    "range of motion correlates 0.39 with the doctor score, but overall the features explain only about 6% of it.",
    "<b>Fatigue from real data (slide 11):</b> Parkinson's patients get 0.7% worse per repetition, while healthy "
    "people don't (p = 0.0015). This sets how fast each simulated patient tires.",
    "<b>RL formulation (slide 12):</b> state of 7 numbers; actions rest, low, medium, high, repeat; reward is "
    "improvement minus penalties for overloading the patient, for breaking safety rules and for adverse events.",
    "<b>Simulated patient (slide 13):</b> KIMORE has no treatment outcomes, so we built one. The starting point is "
    "real; the responses are simulated and stress-tested.",
    "<b>Algorithms (slide 14):</b> Q-learning, SARSA and DQN, each trained with 5 random seeds, with and without "
    "the filter.",
    "<b>Safety filter (slide 15):</b> fatigue ≥ 0.6 → no medium or high; score < 0.45 → no high; at most one level "
    "up per session. Our addition, “shield with punishment”: the agent is also penalised for the action it proposed "
    "but couldn't execute.",
    "<b>Explanations (slide 16):</b> each one has four parts: action values, a summary of the patient's state, "
    "“what would change my decision”, and the safety outcome. Read the real example on the slide aloud.",
    "<b>Setup (slide 17):</b> 11 unseen test people, the same 220 test episodes for every method, and fair baselines.",
], numbered=True))

# 4
story += section(4, "Results", "18–26", 12,
                 "RL beats fixed plans, is safe on its own, and its explanations can be trusted, within the limits "
                 "of simulation.")
story.append(table([
    ["Slide", "Result to say aloud"],
    ["18 Learning", "The safety filter speeds up training (SARSA converges in 840 episodes instead of 1720)"],
    ["19 Performance", "Q-learning 0.965, DQN 0.945, SARSA 0.885, against 0.259 for the rule-based plan; Q-learning "
                       "reaches <b>92% of the best achievable</b>"],
    ["20 Significance", "All three agents beat every baseline (p < 0.001); Q-learning and DQN are statistically tied"],
    ["21 Personalisation", "Stroke and Parkinson's patients get lower intensity than healthy people"],
    ["22 <b>Safety audit</b>", "With the filter removed, the agents propose <b>0% unsafe actions</b>, against 8–52% for "
                              "the baselines; without “shield with punishment”, DQN proposes 73%"],
    ["23 Policy maps", "All agents rest when fatigued; fatigue drives most of Q-learning's decisions"],
    ["24 Faithfulness", "The explanations' “would change if” claims are true 100% of the time and stable under small "
                        "input changes"],
    ["25 Robustness", "Under 14 changed simulators, Q-learning keeps 74–95% of the best achievable in 13 of them; be "
                      "open about the two weak cases"],
    ["26 Hidden fatigue", "Hiding fatigue lets 14–24% of sessions break the fatigue rule; even a noisy fatigue rating "
                          "brings it down to about 2%; practical advice: ask patients how tired they feel"],
], [3.6, 13.0]))

# 5
story += section(5, "Wrap-up", "27–30", 4,
                 "All objectives met, with honest limits.")
story.append(bullets([
    "<b>Testing (slide 27):</b> 48 automated tests, all passing, and they found real bugs. Then demo the dashboard "
    "if time allows.",
    "<b>Conclusion (slide 28):</b> all objectives met, RL beats fixed plans, the trained agents are safe on their "
    "own, and the explanations are faithful. No clinical benefit is claimed.",
    "<b>Future work:</b> real long-term patient data, better features, physiotherapist feedback.",
]))

# tips
tips = [P("Presenting tips", "h1"), bullets([
    "<b>Split the talk:</b> one person takes sections 1–3 (slides 1–17), the other takes 4–5 (slides 18–30).",
    "<b>Timing:</b> about 35 minutes. If you need to cut, skip slides 8, 17, 20 and 26.",
    "<b>Three lines to deliver word for word:</b>",
])]
story += tips
quote = ParagraphStyle("q", parent=S["body"], leftIndent=42, firstLineIndent=-14, fontName="Arial-Italic")
for i, t in enumerate([
        "“Zero violations with the filter is guaranteed by design, so we removed it, and the agents still proposed "
        "nothing unsafe.”",
        "“Q-learning reaches 92% of the best possible without knowing the simulator's equations.”",
        "“Everything is in simulation; we don't claim clinical benefit.”"], 1):
    story.append(Paragraph(f"{i}.&nbsp;&nbsp;{t}", quote))
story.append(bullets([
    "<b>Likely questions:</b> short answers are in the speaker notes of slide 29. The two to rehearse are "
    "“Is your simulator realistic?” and “Why are your features weak?”",
]))

# Q&A appendix
story += [Spacer(1, 4), P("Likely questions — short answers", "h1")]
story.append(table([
    ["Question", "Answer"],
    ["Why RL and not supervised learning?", "There are no “correct answer” labels, and each choice affects the next step."],
    ["Why a simulator?", "KIMORE has no treatments or follow-up outcomes, so the agent needs a simulated patient to learn from."],
    ["Is the simulator realistic?", "Only the starting state and fatigue susceptibility come from real data; we stress-tested "
                                    "14 alternative simulators and report where the agents fail."],
    ["Why is zero violations not enough?", "The filter guarantees it by design; our safety audit removes the filter and shows "
                                           "the agents themselves propose no unsafe actions."],
    ["Which algorithm is best?", "Q-learning: as good as DQN, more consistent across seeds, and fully transparent."],
    ["How good are the features?", "Range of motion, speed and symmetry relate to the clinical score, but R² is only 0.06, "
                                   "so we do not claim clinical outcomes."],
    ["What is new?", "Combining personalisation, safety and explanation in one system and evaluating it honestly, including "
                     "safety without the filter and explanation faithfulness."],
], [5.0, 11.6]))


def footer(c, d):
    c.saveState()
    c.setFont("Arial", 8.5)
    c.setFillColor(MUTED)
    c.drawString(2 * cm, 1.2 * cm, "Explainable RL for Personalized Rehabilitation — presentation flow")
    c.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {d.page}")
    c.restoreState()


doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=2.2 * cm, rightMargin=2.2 * cm, topMargin=1.8 * cm,
                        bottomMargin=1.8 * cm, title="Presentation Flow Guide",
                        author="A.L.V.N. Manikantha Sudarshan, Seera Tarun Raj")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print("wrote", OUT)
