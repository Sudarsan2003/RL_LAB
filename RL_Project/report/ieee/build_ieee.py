"""IEEE conference-format paper (two columns, Times, US Letter) -> report/ieee/RL_Project_IEEE.pdf

    .venv/bin/python report/ieee/make_ieee_figs.py   # figures (once)
    .venv/bin/python report/ieee/build_ieee.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.lib.fonts import addMapping
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (ActionFlowable, BaseDocTemplate, CondPageBreak, Flowable, Frame, Image, KeepTogether,
                                PageTemplate, Paragraph, Spacer, Table, TableStyle)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RES = ROOT / "results"
FIGS = HERE / "figs"
OUT = HERE / "RL_Project_IEEE.pdf"

FD = "/System/Library/Fonts/Supplemental/"
for n, f in (("TNR", "Times New Roman.ttf"), ("TNR-B", "Times New Roman Bold.ttf"),
             ("TNR-I", "Times New Roman Italic.ttf"), ("TNR-BI", "Times New Roman Bold Italic.ttf")):
    pdfmetrics.registerFont(TTFont(n, FD + f))
addMapping("TNR", 0, 0, "TNR"); addMapping("TNR", 1, 0, "TNR-B"); addMapping("TNR", 0, 1, "TNR-I")
addMapping("TNR", 1, 1, "TNR-BI")

PW, PH = letter
LM, TM, BM, GAP = 0.625 * inch, 0.75 * inch, 1.0 * inch, 0.25 * inch
CW = (PW - 2 * LM - GAP) / 2           # column width (3.5 in)
FW = PW - 2 * LM                       # full width (7.25 in)
BODY_H = PH - TM - BM

S = {
    "body": ParagraphStyle("body", fontName="TNR", fontSize=10, leading=11.6, alignment=TA_JUSTIFY,
                           firstLineIndent=10, spaceAfter=0),
    "body0": ParagraphStyle("body0", fontName="TNR", fontSize=10, leading=11.6, alignment=TA_JUSTIFY),
    "h1": ParagraphStyle("h1", fontName="TNR", fontSize=10, leading=12, alignment=TA_CENTER, spaceBefore=8,
                         spaceAfter=4),
    "h2": ParagraphStyle("h2", fontName="TNR-I", fontSize=10, leading=12, alignment=TA_LEFT, spaceBefore=5,
                         spaceAfter=2),
    "abs": ParagraphStyle("abs", fontName="TNR-B", fontSize=9, leading=10.4, alignment=TA_JUSTIFY, spaceAfter=5),
    "cap": ParagraphStyle("cap", fontName="TNR", fontSize=8, leading=9.4, alignment=TA_JUSTIFY, spaceBefore=3,
                          spaceAfter=8),
    "tcap": ParagraphStyle("tcap", fontName="TNR", fontSize=8, leading=9.6, alignment=TA_CENTER, spaceBefore=6,
                           spaceAfter=3),
    "cell": ParagraphStyle("cell", fontName="TNR", fontSize=7.6, leading=8.8, alignment=TA_LEFT),
    "cellc": ParagraphStyle("cellc", fontName="TNR", fontSize=7.6, leading=8.8, alignment=TA_CENTER),
    "eq": ParagraphStyle("eq", fontName="TNR-I", fontSize=9.6, leading=11.5, alignment=TA_CENTER),
    "eqn": ParagraphStyle("eqn", fontName="TNR", fontSize=10, leading=11.5, alignment=TA_RIGHT),
    "ref": ParagraphStyle("ref", fontName="TNR", fontSize=8, leading=9.4, alignment=TA_JUSTIFY, leftIndent=17,
                          firstLineIndent=-17, spaceAfter=1),
    "title": ParagraphStyle("title", fontName="TNR", fontSize=22, leading=26, alignment=TA_CENTER),
    "auth": ParagraphStyle("auth", fontName="TNR", fontSize=10, leading=11.6, alignment=TA_CENTER),
    "authi": ParagraphStyle("authi", fontName="TNR-I", fontSize=9, leading=10.6, alignment=TA_CENTER),
}

counters = {"fig": 0, "tab": 0, "eq": 0, "sec": 0, "sub": 0}
ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII", "XIV", "XV"]


def p(t, st="body"):
    return Paragraph(t, S[st])


def sec(title):
    counters["sec"] += 1
    counters["sub"] = 0
    return [CondPageBreak(1.2 * inch), p(f"{ROMAN[counters['sec'] - 1]}. {title.upper()}", "h1")]


def sub(title):
    counters["sub"] += 1
    return [CondPageBreak(1.1 * inch), p(f"{chr(64 + counters['sub'])}. {title}", "h2")]


def eq(text):
    counters["eq"] += 1
    t = Table([[Paragraph(text, S["eq"]), Paragraph(f"({counters['eq']})", S["eqn"])]],
              colWidths=[CW - 0.35 * inch, 0.35 * inch])
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                           ("RIGHTPADDING", (0, 0), (-1, -1), 0), ("TOPPADDING", (0, 0), (-1, -1), 2),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
    return t


DOC = {"doc": None}


class Float(Flowable):
    """A figure/table block that floats: if it does not fit in the space left in the column, the text after it
    continues there and the block is placed at the top of the next column (IEEE-style float)."""

    def __init__(self, items):
        Flowable.__init__(self)
        self.items = items
        self.block = None

    def _make(self, aw):
        if self.block is None or self._aw != aw:
            self._aw = aw
            self.block = Table([[self.items]], colWidths=[aw])
            self.block.setStyle(TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                                            ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 0)]))
        return self.block

    def wrap(self, aw, ah):
        self._w, self._h = self._make(aw).wrap(aw, ah)
        return self._w, self._h

    def split(self, aw, ah):
        doc = DOC["doc"]
        if doc is not None and not getattr(doc.frame, "_atTop", 1):
            doc.float_queue.append(self)
            doc._queued_in = (doc.page, id(doc.frame))
            return [Spacer(1, 0)]
        return []

    def draw(self):
        self.block.drawOn(self.canv, 0, 0)


def fig(name, caption, width=CW):
    counters["fig"] += 1
    path = FIGS / name
    w, h = PILImage.open(path).size
    img = Image(str(path), width=width, height=width * h / w)
    return Float([Spacer(1, 4), img, p(f"Fig. {counters['fig']}. {caption}", "cap")])


def table(caption, rows, widths, center_from=1):
    counters["tab"] += 1
    head = [p(f"TABLE {ROMAN[counters['tab'] - 1]}", "tcap"), p(caption.upper(), "tcap")]
    data = [[Paragraph(f"<b>{c}</b>" if r == 0 else c, S["cellc"] if (j >= center_from) else S["cell"])
             for j, c in enumerate(row)] for r, row in enumerate(rows)]
    t = Table(data, colWidths=[w * inch for w in widths], repeatRows=1)
    t.setStyle(TableStyle([("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black),
                           ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black),
                           ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black),
                           ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 2.5),
                           ("RIGHTPADDING", (0, 0), (-1, -1), 2.5), ("TOPPADDING", (0, 0), (-1, -1), 1.6),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 1.6)]))
    head[1].style = S["tcap"]
    return Float(head[:1] + [Paragraph(caption, ParagraphStyle("tc2", parent=S["tcap"], spaceBefore=0,
                                                                      fontSize=8))] + [t, Spacer(1, 6)])


# ------------------------------------------------------------ spanning figures at page tops
class SpanFigure(ActionFlowable):
    """Queue a full-width figure; it is drawn at the top of the next page."""

    def __init__(self, name, caption):
        ActionFlowable.__init__(self)
        counters["fig"] += 1
        self.num = counters["fig"]
        path = FIGS / name
        w, h = PILImage.open(path).size
        self.path, self.w, self.h = str(path), FW, FW * h / w
        self.cap = Paragraph(f"Fig. {self.num}. {caption}", S["cap"])
        _, self.ch = self.cap.wrap(FW, 200)

    def apply(self, doc):
        doc.span_queue.append(self)


class Paper(BaseDocTemplate):
    def __init__(self, *a, **k):
        BaseDocTemplate.__init__(self, *a, **k)
        self.span_queue, self.current_span = [], None
        self.float_queue, self._queued_in = [], None
        DOC["doc"] = self
        title_h = 2.62 * inch
        self.title_h = title_h
        self.addPageTemplates([
            PageTemplate("first", frames=self.columns(title_h), onPage=self.draw_title),
            PageTemplate("two", frames=self.columns(0)),
        ])

    @staticmethod
    def columns(top_reserved):
        h = BODY_H - top_reserved
        return [Frame(LM, BM, CW, h, id="L", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0),
                Frame(LM + CW + GAP, BM, CW, h, id="R", leftPadding=0, rightPadding=0, topPadding=0,
                      bottomPadding=0)]

    def handle_flowable(self, flowables):
        if self.float_queue and getattr(self, "frame", None) is not None and \
                (self.page, id(self.frame)) != self._queued_in:
            flowables[0:0] = self.float_queue      # deferred floats go to the top of the next column
            self.float_queue = []
        BaseDocTemplate.handle_flowable(self, flowables)

    def handle_pageEnd(self):
        if self.span_queue:
            f = self.span_queue.pop(0)
            name = f"span{f.num}"
            if name not in self.pageTemplates_by_name():
                reserved = f.h + f.ch + 0.18 * inch
                self.addPageTemplates([PageTemplate(name, frames=self.columns(reserved),
                                                    onPage=lambda c, d, f=f: self.draw_span(c, f))])
            self.handle_nextPageTemplate(name)
        else:
            self.handle_nextPageTemplate("two")
        BaseDocTemplate.handle_pageEnd(self)

    def pageTemplates_by_name(self):
        return {t.id for t in self.pageTemplates}

    @staticmethod
    def draw_span(c, f):
        top = PH - TM
        c.drawImage(f.path, LM, top - f.h, width=f.w, height=f.h, preserveAspectRatio=True, mask="auto")
        f.cap.drawOn(c, LM, top - f.h - f.ch - 2)

    def draw_title(self, c, d):
        top = PH - TM
        t = Paragraph(TITLE, S["title"])
        _, th = t.wrap(FW, 200)
        t.drawOn(c, LM, top - th)
        y = top - th - 16
        colw = FW / 3
        for i, (name, extra) in enumerate(AUTHORS):
            block = [Paragraph(name, S["auth"])] + [Paragraph(x, S["authi"]) for x in extra]
            yy = y
            for b in block:
                _, bh = b.wrap(colw - 10, 100)
                b.drawOn(c, LM + i * colw + 5, yy - bh)
                yy -= bh


TITLE = "Explainable and Safety-Constrained Reinforcement Learning for Personalized Rehabilitation Using KIMORE-Based Patient Simulation"
AFF = ["Dept. of Computer Science and Engineering", "Amrita School of Computing, Bengaluru",
       "Amrita Vishwa Vidyapeetham, India"]
AUTHORS = [("A.L.V.N. Manikantha Sudarshan", ["BL.SC.P2CSE25001"] + AFF),
           ("Seera Tarun Raj", ["BL.SC.P2CSE25017"] + AFF),
           ("Dr. Bharath K P", ["Project Guide, Assistant Professor", "Amrita School of Artificial Intelligence",
                                "Amrita Vishwa Vidyapeetham, Bengaluru", "India"])]


# ------------------------------------------------------------ data for tables
res = pd.read_csv(RES / "test_results.csv")
conv = pd.read_csv(RES / "convergence.csv").groupby(["algo", "shield"]).convergence_episode.mean()
faith = pd.read_csv(RES / "explanation_faithfulness.csv", index_col=0)


def r(method, shield, col):
    x = res[(res.method == method) & (res.shield == shield)].iloc[0]
    return x[col]


def fmt_ret(m, sh):
    v, s_ = r(m, sh, "return__mean"), r(m, sh, "return__std")
    return f"{v:.3f}" + ("" if pd.isna(s_) else f" ± {s_:.3f}")


story = []
A = story.append


def para(text):
    A(p(text))


# ------------------------------------------------------------ abstract
A(Paragraph("<i>Abstract</i>—Choosing an exercise intensity that challenges a rehabilitation patient without "
            "overloading them is a sequential, patient-specific decision. We study whether reinforcement learning (RL) "
            "can learn such decisions safely and explainably from real movement data. From the KIMORE dataset "
            "(Kinect skeletons and clinical scores of 78 subjects performing five exercises) we extract range of motion, "
            "speed, smoothness, consistency and symmetry, and a within-session fatigue index from the decline of quality "
            "across repetitions. Because KIMORE has no treatment trajectories, we build a Gymnasium patient simulator "
            "whose episodes start from real recordings and whose fatigue susceptibility is calibrated from the data. "
            "Q-learning, SARSA and Double DQN choose among rest, low, medium, high and repeat; a rule-based shield "
            "enforces three safety rules and penalizes blocked proposals, and an explanation module reports action values, "
            "counterfactuals and safety overrides. On profiles of unseen test subjects the learned policies reach 85–92% "
            "of a model-aware reference and outperform fixed-intensity and rule-based baselines (paired Wilcoxon "
            "p &lt; 0.001). With the shield removed, the trained policies propose no rule-breaking action, whereas "
            "baselines do in 8–52% of sessions. Robustness tests under 14 shifted simulators, a partial-observability "
            "study and quantitative faithfulness checks of the explanations expose both strengths and limits. No "
            "clinical benefit is claimed.", S["abs"]))
A(Paragraph("<i>Index Terms</i>—reinforcement learning, personalized rehabilitation, safe RL, shielding, explainable AI, "
            "KIMORE, Q-learning, DQN.", S["abs"]))

# ------------------------------------------------------------ I
story += sec("Introduction")
para("Physical rehabilitation consists of repeated exercise sessions whose type and intensity are set by a "
     "physiotherapist. Patients with the same diagnosis respond differently to the same load, and each patient changes "
     "during a programme as ability improves or fatigue accumulates. Motor-learning research describes the most "
     "effective difficulty as a <i>challenge point</i> slightly above current ability [21]; because it moves as the "
     "patient changes, a programme must be adapted continuously, which is costly to do by hand and difficult in remote "
     "rehabilitation.")
para("Reinforcement learning (RL) [27] optimizes sequences of decisions with delayed effects and has been applied to "
     "adaptive reaching exercises [1], robot-aided rehabilitation [4], treatment regimes for knee osteoarthritis [2] and "
     "precision rehabilitation with simulated patients [3]. Surveys of RL in healthcare [7], [8], [18] warn that "
     "reward-maximizing agents can exploit unsafe shortcuts, that their decisions are opaque, and that evaluation without "
     "exposing patients is hard. Safety and explanation are therefore preconditions for clinical use.")
para("Public movement datasets such as KIMORE [6] record how people move but not how they respond to sequences of "
     "treatment decisions, so a policy cannot be learned offline from them. We therefore combine real movement data with "
     "a documented simulator and evaluate the result conservatively. We address four research questions: "
     "(RQ1) Do RL agents learn intensity policies that outperform fixed and rule-based schedules on unseen patients? "
     "(RQ2) Are the learned policies safe on their own, or only because a shield blocks their unsafe proposals? "
     "(RQ3) Are their explanations faithful to the agents and to the underlying decision problem? "
     "(RQ4) How sensitive are the conclusions to the simulator's assumptions and to imperfect observation of fatigue? "
     "Our contributions are:")
for b in ["a reproducible pipeline from raw KIMORE recordings to movement features, a within-session fatigue index and "
          "subject-level splits;",
          "a Gymnasium patient simulator seeded from real recordings, with data-calibrated fatigue and configurable dynamics "
          "and observability;",
          "a comparison of Q-learning, SARSA and Double DQN with and without a rule-based shield, including a "
          "<i>shield-with-punishment</i> update that teaches agents not to propose blocked actions;",
          "an explanation module with quantitative faithfulness checks, plus a safety audit, a robustness study and a "
          "partial-observability study."]:
    A(Paragraph("• " + b, ParagraphStyle("bl", parent=S["body0"], leftIndent=12, firstLineIndent=-8, spaceAfter=1)))

# ------------------------------------------------------------ II
story += sec("Related Work")
para("<i>RL for rehabilitation.</i> Pelosi et al. [1] used tabular Q-learning to adapt reaching targets in virtual reality "
     "to kinematic performance, showing that small discrete Q-learning can personalize difficulty. Liu et al. [2] compared "
     "DDPG, DQN and batch-constrained Q-learning on retrospective knee-osteoarthritis records; such longitudinal data are "
     "unavailable in KIMORE. Ye et al. [3] evaluated contextual model-based RL on 150 synthetic patients, and Meier et al. "
     "[9] evaluated an online exercise-recommendation agent in simulated N-of-1 trials, both supporting simulation before "
     "deployment. Molle et al. [4] showed that reward design strongly affects online Q-learning in robot-aided therapy.")
para("<i>RL in healthcare.</i> Komorowski et al. [17] learned sepsis treatment from intensive-care records, and Gottesman "
     "et al. [18] responded with guidelines: interrogate evaluations, inspect the features that drive decisions and beware "
     "of policies exploiting artefacts. Yu et al. [7] and Liu et al. [8] identify scarce data, reward design, safe "
     "exploration and evaluation as recurring challenges.")
para("<i>Safe and explainable RL.</i> García and Fernández [15] distinguish safety by modified objectives from safety by "
     "modified exploration. Shielding [14] replaces unsafe proposed actions with safe ones so that a specification is never "
     "violated. Explainable RL surveys [16] separate local and global, intrinsic and post-hoc explanations; Madumal et al. "
     "[19] answer “why” and “why not” questions with counterfactuals. Few works combine personalization, a safety shield "
     "and explanations on real movement data and test whether the shielded policy is safe on its own and whether its "
     "explanations are faithful — the gap addressed here.")

A(table("Summary of closely related work",
        [["Ref.", "Method", "Data / evaluation", "Gap w.r.t. this work"],
         ["[1]", "Tabular Q-learning", "VR reaching, simulated", "No safety shield or explanations"],
         ["[2]", "BCQ, DQN, DDPG", "Retrospective knee-OA records", "Needs longitudinal clinical data"],
         ["[3]", "Contextual model-based RL", "150 synthetic patients", "Not seeded from movement data"],
         ["[4]", "Online Q-learning", "Rehabilitation robot", "Low-level control, no explanations"],
         ["[9]", "Contextual bandit", "Simulated N-of-1 trials", "No sequential safety constraints"],
         ["[14]", "Shielding", "Formal specifications", "Not applied to rehabilitation"],
         ["[19]", "Causal counterfactuals", "User study (games)", "Faithfulness not quantified"]],
        [0.32, 0.95, 1.13, 1.1], center_from=9))
# ------------------------------------------------------------ III
story += sec("Data and Movement Features")
story += sub("KIMORE Dataset and Cleaning")
para("KIMORE [6] contains Kinect v2 recordings of five low-back-pain exercises (Es1 arm lifting, Es2 lateral trunk tilt, "
     "Es3 trunk rotation, Es4 pelvis rotation, Es5 squatting) by 78 subjects: 44 healthy controls (17 experts, 27 "
     "non-experts) and 34 patients (8 back pain, 16 Parkinson's disease, 10 stroke), each scored by clinicians "
     "(total score TS, 0–50; we use TS/50). We use the 25-joint skeleton CSVs; depth videos are not processed. Cleaning "
     "drops untracked frames, resolves frames with two bodies by keeping the body nearest the previous frame (147 frames), "
     "removes frames more than 0.5 m from the subject's main floor position (947 frames), removes duplicate takes and "
     "matches scores by folder because several spreadsheets carry wrong IDs. This yields 380 of 390 recordings from 77 "
     "subjects, split by subject (seed 42) into 55 training, 11 validation and 11 test subjects so that no person appears "
     "in two splits.")
A(table("KIMORE data used in this work",
        [["Group", "Subjects", "Usable recordings", "Median TS/50"],
         ["Expert (healthy)", "17", "79", "0.89"], ["Non-expert (healthy)", "27", "135", "0.88"],
         ["Back pain", "8", "39", "0.73"], ["Parkinson's disease", "16", "80", "0.60"], ["Stroke", "10", "50", "0.56"],
         ["Total", "78", "380 of 390", "—"]], [1.25, 0.6, 0.95, 0.7]))
story += sub("Movement Features")
para("Each recording is resampled to 30 Hz and reduced to an exercise-specific primary signal: wrist height above the "
     "shoulders (Es1), frontal trunk angle (Es2), unwrapped transverse angle of the shoulder (Es3) or hip line (Es4), and "
     "pelvis height above the ankles (Es5). After Savitzky–Golay smoothing [22], repetitions are detected as prominent "
     "peaks (median 5 per recording, matching the protocol). We compute range of motion (95th minus 5th percentile), "
     "speed (mean absolute velocity), smoothness as the mean log dimensionless jerk [20] per repetition,")
A(eq("LDLJ = −ln[ (T<super>3</super> / v<sub>peak</sub><super>2</super>) ∫ j(t)<super>2</super> dt ]"))
A(p("where T is the repetition duration, v<sub>peak</sub> its peak speed and j the jerk; consistency (one minus the mean "
    "coefficient of variation of repetition amplitude and duration); and left–right symmetry. Features are converted to "
    "per-exercise percentiles relative to training subjects only and oriented so that higher means “more like "
    "high-scoring subjects” (5 of 25 feature–exercise pairs were inverted).", "body0"))
story += sub("Within-Session Fatigue Index")
para("For recordings with at least three repetitions, lines are fitted to normalized repetition amplitude and peak speed; "
     "the averaged negative slope is the fraction of quality lost per repetition. Shrunk halfway to its group mean and "
     "ranked against training recordings, it sets each simulated patient's fatigue susceptibility")
A(eq("m<sub>f</sub> = 0.6 + 0.8 · rank(½ index + ½ group mean)"))
A(p("giving m<sub>f</sub> between 0.6 and 1.4: the data decide who tires faster, while the range is an assumption "
    "(Fig. 1).", "body0"))
A(fig("fatigue.png", "Median within-session decline per repetition and mean calibrated fatigue multiplier m<sub>f</sub> "
      "by group. Patients, especially with Parkinson's disease, decline across repetitions; healthy subjects do not "
      "(Kruskal–Wallis p = 0.0015)."))

# ------------------------------------------------------------ IV
A(SpanFigure("pipeline.png", "System overview. Real KIMORE recordings are cleaned and converted to features that seed "
             "simulated patients; an RL agent proposes a session intensity, the safety filter passes or replaces it, the "
             "simulator returns the next state and reward, and the explanation module justifies each recommendation."))
story += sec("Method")
story += sub("Problem Formulation")
para("An episode is a programme of 20 sessions for one patient profile (Fig. 2). The observed state has seven components "
     "in [0, 1]: the four movement-feature percentiles (range of motion, speed, smoothness, consistency), the performance "
     "score (initialized with the real TS/50), fatigue (initially 0) and the previous intensity level. The five actions "
     "are rest, low, medium, high (intensities I = 0, 0.3, 0.6, 0.9) and repeat. The reward is")
A(eq("r<sub>t</sub> = 10 Δscore<sub>t</sub> − 2 overload<sub>t</sub> − n<sub>viol,t</sub> − 2 · 1[adverse]"))
A(p("with discount γ = 0.95, where n<sub>viol</sub> counts safety rules broken by the executed action. Table III lists "
    "the state variables and which of them come from real data.", "body0"))
A(table("State variables observed by the agent",
        [["Variable", "Source", "Meaning"],
         ["rom, speed, smoothness, consistency", "real, then simulated", "movement-feature percentiles"],
         ["score", "real TS/50, then simulated", "performance score"],
         ["fatigue", "simulated (starts at 0)", "accumulated fatigue"],
         ["prev. level", "simulated", "last intensity / 3"]], [1.35, 1.1, 1.0], center_from=9))
story += sub("Simulated Patient")
para("Hidden parameters are sampled per episode: a ceiling equal to the real score plus a group-dependent headroom (e.g. "
     "0.05 for experts, 0.30 for stroke, times U(0.6, 1.4)), a group recovery rate times U(0.7, 1.3), and per-feature "
     "rates. Each session computes the challenge point [21]")
A(eq("I* = 0.1 + 0.85 (0.6 s + 0.4 x̄ − 0.3 f)"))
A(p("with score s, mean feature percentile x̄ and fatigue f; a match m = exp(−(I − I*)<super>2</super>/(2 · 0.12<super>2</super>)) and overload o = max(0, I − I* − 0.2). The score "
    "rises by rate · (ceiling − score) · m · (1 − fatigue) − 0.5o plus small noise; features move toward their ceilings; "
    "and fatigue evolves as", "body0"))
A(eq("f<sub>t+1</sub> = 0.6 f<sub>t</sub> + 0.3 m<sub>f</sub> I + 0.6 o   (rest: 0.5 f<sub>t</sub>)"))
A(p("Overloading a patient whose fatigue exceeds 0.85 is an adverse event that ends the episode. These dynamics are "
    "assumptions; all constants are exposed for the robustness study.", "body0"))
story += sub("Learning Agents")
para("Q-learning [10] and SARSA [11] use a 768-state table: features split at the median, score at 0.45/0.65/0.85, fatigue "
     "at 0.3/0.6 and the previous level kept, so bin edges coincide with the safety thresholds. Double DQN [12], [13] uses "
     "the continuous state with a 7–64–64–5 ReLU network, Huber loss, Adam (10<super>−3</super>), a 50 000-transition "
     "replay buffer, batches of 64 and a target network synced every 500 steps. Tabular agents use α = 0.1. Exploration "
     "is ε-greedy with ε decaying linearly from 1.0 to 0.05 over 70% of training (4000 episodes tabular, 3000 DQN). Time-limit "
     "truncation bootstraps; only adverse events are terminal.")
A(table("Learning hyperparameters",
        [["Parameter", "Q-learning / SARSA", "Double DQN"],
         ["State", "768 discrete", "7 continuous"], ["Training episodes", "4000", "3000"],
         ["Discount γ", "0.95", "0.95"], ["Learning rate", "α = 0.1", "Adam 10<super>−3</super>"],
         ["Exploration", "ε: 1.0 → 0.05", "ε: 1.0 → 0.05"], ["Network", "—", "7–64–64–5, ReLU"],
         ["Replay / batch", "—", "50 000 / 64"], ["Target sync", "—", "every 500 steps"], ["Seeds", "0–4", "0–4"]],
        [1.15, 1.15, 1.15]))
story += sub("Safety Shield With Punishment")
A(table("Safety rules enforced by the shield",
        [["Rule", "Condition (observed state)", "Forbidden"],
         ["R1 Fatigue limit", "fatigue ≥ 0.6", "medium, high"],
         ["R2 Low-score cap", "score &lt; 0.45", "high"],
         ["R3 Gradual progress", "always", "rise of &gt; 1 level"]], [1.05, 1.35, 1.05]))
para("Every proposed action passes a shield [14] implementing the rules of Table V. A violating proposal is replaced by the "
     "allowed action with the highest value (rest is always allowed). Learning uses the executed action; in addition, the "
     "blocked proposal is updated with the observed outcome minus the safety penalty. Without this update the values of "
     "blocked actions are never corrected — harmless for zero-initialized tables, but a network extrapolates arbitrary "
     "values and keeps proposing them (Section VI-D). Algorithm 1 summarizes one training episode.")
alg_lines = [
    "<b>Algorithm 1</b> Shielded training with punishment (one episode)",
    "1: <i>s</i> ← reset(profile from a training recording)",
    "2: <b>for</b> <i>t</i> = 1 … 20 <b>do</b>",
    "3: &nbsp;&nbsp;&nbsp;<i>a<sub>p</sub></i> ← ε-greedy(<i>Q</i>(<i>s</i>, ·))   // proposal",
    "4: &nbsp;&nbsp;&nbsp;<i>a<sub>e</sub></i>, <i>V</i> ← shield(<i>s</i>, <i>a<sub>p</sub></i>, <i>Q</i>)   // executed action, rules broken",
    "5: &nbsp;&nbsp;&nbsp;<i>r</i>, <i>s′</i>, done ← simulator.step(<i>a<sub>e</sub></i>)",
    "6: &nbsp;&nbsp;&nbsp;<i>a′</i> ← next proposal (SARSA target)",
    "7: &nbsp;&nbsp;&nbsp;update(<i>s</i>, <i>a<sub>e</sub></i>, <i>r</i>, <i>s′</i>, <i>a′</i>)",
    "8: &nbsp;&nbsp;&nbsp;<b>if</b> <i>a<sub>p</sub></i> ≠ <i>a<sub>e</sub></i> <b>then</b> update(<i>s</i>, <i>a<sub>p</sub></i>, <i>r</i> − |<i>V</i>|, <i>s′</i>, <i>a′</i>)",
    "9: &nbsp;&nbsp;&nbsp;<b>if</b> adverse event <b>then break</b>; <i>s</i> ← <i>s′</i>",
    "10: <b>end for</b>; decay ε",
]
alg_st = ParagraphStyle("alg", fontName="TNR", fontSize=8.6, leading=10.6)
alg = Table([[Paragraph(x, alg_st)] for x in alg_lines], colWidths=[CW])
alg.setStyle(TableStyle([("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black), ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black),
                         ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black), ("LEFTPADDING", (0, 0), (-1, -1), 2),
                         ("TOPPADDING", (0, 0), (-1, -1), 0.6), ("BOTTOMPADDING", (0, 0), (-1, -1), 0.6)]))
A(Float([Spacer(1, 4), alg, Spacer(1, 8)]))
story += sub("Explanation Module")
para("Each recommendation is explained by (i) the value of the chosen action and its margin over the best allowed "
     "alternative, flagged as low-confidence below 0.05; (ii) a summary of score and fatigue bands and below/above-median "
     "features; (iii) counterfactuals, obtained by setting each variable to 0.1 and 0.9 and reporting changes of the "
     "recommendation (e.g. “if fatigue were high → rest”); and (iv) the safety outcome. Policy maps and counterfactual "
     "sensitivity give global views.")

# ------------------------------------------------------------ V
story += sec("Experimental Setup")
story += sub("Protocol")
para("Each algorithm is trained with and without the shield for five seeds on the 271 training profiles; greedy returns "
     "on the 54 validation profiles are recorded every 200 episodes. All policies are evaluated on the same 220 test "
     "episodes per seed (four per test profile). Baselines are fixed low, fixed medium, fixed high, random and a rule-based "
     "progression (rest if fatigue &gt; 0.5, step down if the score dropped, step up if fatigue &lt; 0.3). A model-aware "
     "oracle that reads the challenge-point formula and selects the closest safe intensity serves as an attainable "
     "reference, not a competitor. Learned policies are compared with baselines by the Wilcoxon signed-rank test [23] on "
     "1100 paired episodes, and algorithms by Welch's t-test on seed means. The full study runs in 622 s on a laptop CPU.")

story += sub("Implementation and Reproducibility")
para("The system is implemented in Python with NumPy, pandas, SciPy, scikit-learn [26], Gymnasium [24] and PyTorch [25]. "
     "All random processes are seeded, so reruns reproduce every number; feature percentiles, orientation, fatigue "
     "calibration and supervised models use training subjects only. Forty-eight automated pytest cases cover the safety "
     "rules at their thresholds, simulator invariants (determinism, bounded observations, the reward formula, Gymnasium "
     "API compliance), feature extraction on synthetic movements with known answers, the learning updates against "
     "hand-computed targets, and the truth of every counterfactual in explanations. Testing exposed and fixed four "
     "defects, including SARSA failing to bootstrap at the time limit and the DQN blocked-action problem analyzed in "
     "Section VI-D. A Streamlit dashboard runs the trained agents live with their explanations.")
# ------------------------------------------------------------ VI
story += sec("Results")
story += sub("Features and Fatigue")
para("On all recordings, range of motion is most related to the clinical score (Spearman ρ = 0.39, p &lt; 0.001), followed "
     "by speed (0.24) and symmetry (0.23); smoothness (0.01) and consistency (0.09) are not significant. On unseen test "
     "subjects a ridge regression reaches ρ = 0.39 and MAE 0.140 (mean predictor 0.151) but only R<super>2</super> = 0.06, "
     "and a logistic classifier separates healthy subjects from patients with AUC ≈ 0.59. The features thus carry real "
     "but limited clinical information, so simulated scores are not presented as clinical outcomes. The fatigue index "
     "differs between groups (Fig. 1): patients decline more than healthy subjects (one-sided Mann–Whitney p &lt; 0.001), "
     "and Parkinson profiles receive the highest m<sub>f</sub> (1.24).")
corr = pd.read_csv(RES / "feature_validation_correlations.csv")
A(table("Rank correlation of each feature with the clinical score (380 recordings)",
        [["Feature", "Spearman ρ", "p", "Healthy median", "Patient median"]] +
        [[x.feature.capitalize(), f"{x.spearman_rho:.3f}", "&lt; 0.001" if x.p_value < 1e-3 else f"{x.p_value:.3f}",
          f"{x.healthy_median:.2f}", f"{x.patient_median:.2f}"] for x in corr.itertuples()],
        [0.85, 0.62, 0.55, 0.72, 0.72]))
A(fig("features.png", "Oriented feature percentiles of healthy subjects and patients. Range of motion, speed and "
      "symmetry separate the groups; smoothness and consistency do not."))
para("Table VI and Fig. 3 detail the feature analysis. The orientation step matters for interpretation: for pelvis "
     "rotation, raw range of motion and speed are negatively related to the score because noisy hip tracking inflates "
     "patients' apparent movement, so their percentiles were inverted on training data only. Because smoothness and "
     "consistency carry little clinical signal, the agents' decisions are driven mainly by the score and fatigue "
     "(Section VI-F), which is consistent with their limited role in the simulated challenge point.")
story += sub("Learning and Convergence")
para("All agents learn quickly (Fig. 4). The shield accelerates convergence (first evaluation reaching 95% of the final "
     "validation return): Q-learning after "
     f"{conv[('Q-learning', True)]:.0f} episodes with the shield versus {conv[('Q-learning', False)]:.0f} without, "
     f"SARSA {conv[('SARSA', True)]:.0f} versus {conv[('SARSA', False)]:.0f}, and DQN {conv[('DQN', True)]:.0f} versus "
     f"{conv[('DQN', False)]:.0f}, because unsafe exploration is prevented; DQN converges fastest by generalizing across "
     "states.")
A(fig("learning.png", "Greedy return on validation profiles during training with the shield (mean ± SD over five seeds)."))
story += sub("Performance on Unseen Subjects")
rows = [["Method", "Return", "Improv.", "Overload", "Adverse"]]
for m, lab in [("Q-learning", "Q-learning"), ("DQN", "Double DQN"), ("SARSA", "SARSA"),
               ("Rule-based progression", "Rule-based"), ("Fixed low", "Fixed low"), ("Fixed medium", "Fixed medium"),
               ("Random", "Random"), ("Model-aware oracle", "Oracle (ref.)")]:
    rows.append([lab, fmt_ret(m, True), f"{r(m, True, 'improvement_mean'):.3f}",
                 f"{100 * r(m, True, 'overload_rate_mean'):.1f}%", f"{100 * r(m, True, 'adverse_episode_rate_mean'):.1f}%"])
A(table("Test results with the shield (mean ± SD over seeds)", rows, [0.95, 0.95, 0.52, 0.55, 0.5]))
para("Table VII and Fig. 5 summarize test performance. Q-learning achieves a mean return of 0.965 and a simulated score "
     "improvement of 0.097 per programme, DQN 0.945 and SARSA 0.885, i.e., 85–92% of the oracle (1.047). Fixed low is safe "
     "but too easy (0.369); fixed medium overloads weaker patients (8.0% of sessions, return −0.076); the rule-based "
     "progression progresses too fast (0.259). All learned policies beat every baseline (p &lt; 0.001). Q-learning beats "
     "SARSA (Δ = 0.081, p = 0.022) and is statistically indistinguishable from DQN (p = 0.81). Policies personalize "
     "modestly: Q-learning's mean level is 1.41 for stroke and 1.44 for Parkinson's profiles versus 1.69 for experts, and "
     "no learned policy recommends high intensity.")
A(fig("performance.png", "Mean test return of all methods with the shield (error bars: SD over seeds)."))
st_ = pd.read_csv(RES / "statistical_tests.csv")
def pv(x):
    return "&lt; 10<super>−%d</super>" % (int(f"{x:.0e}".split("e")[1].lstrip("-")) - 1) if x < 1e-3 else f"{x:.3f}"
srows = [["Comparison (shield on)", "Test", "Δ return", "p"]]
for x in st_.itertuples():
    lab = x.comparison.replace(" (shielded, all seeds)", "").replace(" (shielded)", "").replace("Rule-based progression", "rule-based").replace("Fixed ", "fixed ")
    srows.append([lab, "Wilcoxon" if "Wilcoxon" in x.test else "Welch t", f"{x.mean_diff:+.3f}", pv(x.p_value)])
A(table("Statistical comparison of test returns", srows, [1.75, 0.6, 0.55, 0.6]))
story += sub("Personalization and Consistency")
pers = pd.read_csv(RES / "personalisation_by_category.csv")
lv = pers.pivot(index="category", columns="method", values="mean_level")
im = pers.pivot(index="category", columns="method", values="improvement")
prow = [["Group", "Q-learn.", "SARSA", "DQN", "Rule-based", "Gain (Q)"]]
for c_, lab in (("Expert", "Expert"), ("NotExpert", "Non-expert"), ("BackPain", "Back pain"), ("Parkinson", "Parkinson's"),
                ("Stroke", "Stroke")):
    prow.append([lab] + [f"{lv.loc[c_, m]:.2f}" for m in ("Q-learning", "SARSA", "DQN", "Rule-based progression")]
                + [f"{im.loc[c_, 'Q-learning']:.3f}"])
A(table("Mean recommended intensity level (0 rest – 3 high) and Q-learning score gain by group", prow,
        [0.85, 0.52, 0.5, 0.45, 0.62, 0.55]))
cons = pd.read_csv(RES / "consistency.csv").set_index(["method", "shield"])
para("Table IX shows that every learned policy assigns lower intensities to stroke and Parkinson's profiles than to "
     "healthy and back-pain profiles, and that simulated gains are largest where headroom is largest (0.19–0.22 for "
     "stroke and back pain versus about 0.04 for healthy subjects). DQN additionally rests more for healthy subjects "
     "already near their ceiling. Recommendations are consistent: with the shield, the five independently trained agents "
     f"agree with the seed majority in {100 * cons.loc[('Q-learning', True), 'cross_seed_agreement']:.0f}% (Q-learning), "
     f"{100 * cons.loc[('SARSA', True), 'cross_seed_agreement']:.0f}% (SARSA) and "
     f"{100 * cons.loc[('DQN', True), 'cross_seed_agreement']:.0f}% (DQN) of 1500 test states, and Gaussian input noise "
     "(σ = 0.02) leaves 93–95% of recommendations unchanged.")
A(fig("trajectory.png", "Simulated 20-session programme for the test profile of stroke patient S_ID1 (arm lifting) under "
      "the shielded Q-learning policy: the score rises from 0.54 to 0.82 while fatigue stays below the R1 limit."))
para("Fig. 6 illustrates a single programme. The policy starts with low sessions, alternates low and medium as the score "
     "improves, and inserts a rest session whenever fatigue approaches about 0.27, so the R1 limit is never reached — "
     "a loading-and-recovery cycle that emerges purely from the simulated dynamics and reward.")
story += sub("Safety Audit")
para("With the shield, zero executed violations is guaranteed by construction and is not evidence of safety. We therefore "
     "remove the shield at deployment and count unsafe <i>proposals</i> (Fig. 7). Q-learning and SARSA propose no "
     "rule-breaking action in 1100 test episodes and DQN 0.0009 per episode; their returns are unchanged and no adverse "
     "event occurs, so the policies have internalized the rules. Baselines propose unsafe actions in 7.8% (fixed medium), "
     "11.8% (rule-based), 22.4% (random) and 51.8% (fixed high) of sessions (paired Wilcoxon p &lt; 10<super>−180</super>). "
     "In an ablation, a DQN trained behind the shield <i>without</i> the blocked-action update proposes violations — "
     "almost all R3 jumps — in 73% of sessions with the shield and 18.9% without it; its return collapses from 0.354 to "
     "−2.73 when the shield is removed. Agents trained without any shield also become safe through the reward penalty "
     "(at most 0.06% unsafe proposals). The audit also exposes a limit: the rules do not cover overload, so fixed medium "
     "still causes adverse events in 3.2% of episodes with the shield.")
A(fig("audit.png", "Safety audit with the shield removed at deployment: unsafe proposals by rule broken. Labels give the "
      "share of sessions with at least one violation."))
story += sub("Explanations and Their Faithfulness")
A(SpanFigure("policy_maps.png", "Policy maps of the shielded agents after a low session (movement features at the "
             "median). Dashed lines mark the safety thresholds R1 (fatigue 0.6) and R2 (score 0.45)."))
para("Policy maps (Fig. 8) show that all agents rest or choose low intensity above the fatigue limit, give low intensity "
     "to weak patients and medium to stronger ones; DQN's boundaries are smooth while the tabular policies follow their "
     "bins. Counterfactual sensitivity confirms that fatigue drives most decisions (93% of Q-learning's change when "
     "fatigue is set low or high), DQN relies most on the score (81%), and each movement feature changes 24–40% of "
     "decisions (Table X).")
cs = pd.read_csv(RES / "counterfactual_sensitivity.csv").set_index("method")
A(table("Counterfactual sensitivity: share of decisions changed by setting one variable low or high",
        [["Agent", "ROM", "speed", "smooth.", "consist.", "score", "fatigue"]] +
        [[m] + [f"{100 * cs.loc[m, k]:.0f}%" for k in ("rom", "speed", "smoothness", "consistency", "score", "fatigue")]
         for m in ("Q-learning", "SARSA", "DQN")], [0.75, 0.45, 0.45, 0.47, 0.5, 0.45, 0.48]))
frow = lambda k: list(faith.loc[k, ["Q-learning", "SARSA", "DQN"]].str.split(" ± ").str[0])  # noqa: E731
A(table("Faithfulness of explanations (mean over five seeds, 300 test states)",
        [["Check", "Q-learn.", "SARSA", "DQN"],
         ["M1 counterfactual claims hold"] + frow("M1_cf_validity"),
         ["M1 hold at moderate change"] + frow("M1_monotone_consistency"),
         ["M2 Spearman vs. permutation"] + frow("M2_spearman_cf_vs_perm"),
         ["M3 seed disagreement, low conf."] + frow("M3_seed_disagreement_low_margin"),
         ["M3 seed disagreement, other"] + frow("M3_seed_disagreement_high_margin"),
         ["M4 driver precision vs. oracle"] + frow("M4_driver_precision_vs_oracle"),
         ["M5 driver stability (Jaccard)"] + frow("M5_driver_jaccard_under_noise")],
        [1.55, 0.62, 0.62, 0.62]))
para("Table XI reports five faithfulness checks. Every counterfactual claim holds when re-applied (M1) and, at a "
     "moderate change, still yields the original or the claimed action in 94–99% of cases. Feature importance from the "
     "explanations agrees with permutation importance (M2). Decisions flagged as low-confidence are genuinely less stable: "
     "independently trained agents disagree on them more often (M3, p ≤ 0.023), although the fixed 0.05 threshold flags "
     "73% of DQN's decisions and should be set per algorithm. Only 63–71% of the variables named as decisive also change "
     "the oracle's decision (M4): the explanations are faithful to the agents and reveal where the agents rely on shortcuts "
     "the ideal policy does not use. Named drivers are stable under small noise (M5).")
story += sub("Robustness and Partial Observability")
para("Policies trained on the nominal simulator were evaluated, without retraining, under 14 altered simulators (Fig. 9). "
     "Q-learning retains 74–95% of the oracle's return in 13 of 14 scenarios (median 91%), DQN 63–97% (median 88%) and "
     "SARSA 62–91% (median 85%), while the rule-based progression ranges from −2.45 to 0.70 in return. Two scenarios "
     "expose weaknesses: when patients need harder work (challenge point +0.1) fixed medium (94%) beats all learned "
     "policies (62–79%), and under combined stress Q-learning retains only 55%.")
A(fig("robustness.png", "Return as a percentage of the oracle under 14 shifted simulators (policies trained on the nominal "
      "simulator, shield on)."))
para("Finally, agents were trained and evaluated with noisy self-reported fatigue (σ = 0.15) or hidden fatigue, where the "
     "agent and the shield observe only recent training load. Under nominal dynamics this barely matters. When fatigue "
     "builds 50% faster (Fig. 10), shielded agents never break R1 on the true fatigue when it is observed, break it in about "
     "2–2.5% of sessions with noisy reports, but in 14–24% when it is hidden (adverse events in up to 1.3% of episodes); "
     "even the oracle breaks it in 40%. A shield is only as good as what it observes, yet a coarse fatigue rating restores "
     "most of the protection.")
A(fig("pomdp.png", "Sessions with medium/high intensity at true fatigue ≥ 0.6 when fatigue builds 50% faster, for agents "
      "trained and evaluated with exact, noisy or hidden fatigue."))

story += sub("Reward-Weight Sensitivity")
rs = pd.read_csv(RES / "reward_sensitivity.csv")
pv_ = rs.pivot(index="w_difficulty", columns="w_safety", values="proposed_violation_rate")
im_ = rs.pivot(index="w_difficulty", columns="w_safety", values="improvement")
para("Following [4], we varied the difficulty and safety weights of (3) for Q-learning trained and evaluated without a "
     "shield (three seeds), so that the reward is the only source of safety (Table XII). The safety weight is decisive: "
     "with w<sub>safe</sub> = 0 the agent proposes rule-breaking actions in 13–16% of sessions, while any weight from 0.5 "
     "upward reduces this to at most 0.2%. The simulated improvement barely changes (0.100–0.107), so in this simulator "
     "safety costs little performance; the difficulty weight matters little because overload already lowers the score.")
A(table("Unsafe proposals (%) of Q-learning without a shield for different reward weights",
        [["w<sub>diff</sub> \\ w<sub>safe</sub>"] + [f"{c:g}" for c in pv_.columns]] +
        [[f"{i:g}"] + [f"{100 * pv_.loc[i, c]:.1f}" for c in pv_.columns] for i in pv_.index],
        [0.95, 0.6, 0.6, 0.6, 0.6]))

# ------------------------------------------------------------ VII
story += sec("Discussion and Limitations")
para("RL learned personalized intensity policies that clearly beat fixed and rule-based alternatives and approach a "
     "model-aware reference. Q-learning is the most suitable at this scale: it matches DQN, is more consistent across "
     "seeds (83% versus 78% agreement with the seed majority) and is fully transparent. The shield speeds up and stabilizes "
     "training, but the evidence of safety is that trained policies stop proposing unsafe actions — which, for function "
     "approximators, requires updating blocked proposals. The explanations are faithful to the agents and indicate where "
     "they diverge from the ideal policy, which is what a clinician needs to judge a recommendation.")
para("Relative to prior work, our results support the finding of [1] that small tabular Q-learning suffices to "
     "personalize exercise difficulty, and extend it with a sequential safety layer and audited explanations. As in [3] "
     "and [9], evaluation relies on simulated patients; unlike them, every simulated patient here starts from a real "
     "recording and its fatigue susceptibility is measured from that recording. The safety audit illustrates a general "
     "point about shielding [14]: a shield hides, rather than repairs, an unsafe policy unless the learner receives "
     "feedback on blocked proposals.")
para("<i>Algorithm choice and cost.</i> The three learners trade off differently. The tabular agents need no "
     "hyperparameter search beyond α and ε, train in seconds on a laptop CPU and can be inspected cell by cell, but their "
     "768-state discretization produces the block-shaped policies of Fig. 8 and cannot exploit similarities between "
     "neighbouring states. DQN generalizes across states and converges in the fewest episodes, but its seeds disagree "
     "more, its value margins are smaller, and it only became safe once blocked proposals were penalized. SARSA's "
     "on-policy updates make it the most cautious learner, which costs some return behind a shield. For a small, "
     "safety-critical decision problem such as this one, the transparency and stability of Q-learning outweigh the "
     "flexibility of a neural network.")
para("<i>Ethics and deployment.</i> The system is intended as decision support for a physiotherapist, never as an "
     "autonomous prescriber. Every recommendation is accompanied by its explanation and safety outcome so that a "
     "clinician can accept, modify or reject it, and the dashboard allows manual overrides that are themselves checked by "
     "the shield. Before any use with patients, the simulator would have to be validated against longitudinal outcome "
     "data, the safety rules would have to be defined with clinicians, and the system would require ethical approval "
     "and prospective evaluation; KIMORE recordings are de-identified and were used only as published.")
para("The main threats to validity are that all patient responses are synthetic, with only the initial state and fatigue "
     "susceptibility taken from data; the features explain little of the clinical score (R<super>2</super> ≈ 0.06); the "
     "test set has 11 subjects; the actions and safety thresholds are abstract; and the oracle uses the simulator's own "
     "equations, so it is a reference for simulation, not a clinical gold standard.")

# ------------------------------------------------------------ VIII
story += sec("Conclusion")
para("We presented an integrated, reproducible framework for safe and explainable RL-based rehabilitation decision support "
     "built on real KIMORE movement data and a documented patient simulator. Learned policies reach 85–92% of a model-aware "
     "reference, propose no unsafe actions even without their shield, and provide explanations whose faithfulness was "
     "verified quantitatively. Future work will address the limitations identified above:")
for b in ["<i>Validated dynamics:</i> fit the simulator to longitudinal rehabilitation outcomes, or learn directly from "
          "logged treatments with offline RL [2], so that simulated responses are grounded in observed recovery;",
          "<i>Richer state and actions:</i> joint-angle and compensation features, KIMORE's published features [6], and "
          "actions that also select the exercise, repetitions and rest periods;",
          "<i>Stronger safety:</i> constrained RL with explicit limits on overload, which the current rules do not cover, "
          "and patient-reported exertion as an observation;",
          "<i>Human evaluation:</i> per-algorithm confidence thresholds and user studies with physiotherapists on the "
          "clarity and usefulness of explanations, followed by ethically approved clinical evaluation."]:
    A(Paragraph("• " + b, ParagraphStyle("bl2", parent=S["body0"], leftIndent=12, firstLineIndent=-8, spaceAfter=1)))

# ------------------------------------------------------------ references
story += [CondPageBreak(0.8 * inch), p("REFERENCES", "h1")]
refs = [l.strip() for l in (ROOT / "report" / "content" / "09_references.md").read_text().splitlines()[1:] if l.strip()]
for ref in refs:
    num, rest = ref.split("]", 1)
    rest = rest.strip().replace("*", "")
    import re
    rest = re.sub(r"\*(.+?)\*", r"<i>\1</i>", rest)
    A(Paragraph(f"{num}]&nbsp;&nbsp;{rest}", S["ref"]))

doc = Paper(str(OUT), pagesize=letter, leftMargin=LM, rightMargin=LM, topMargin=TM, bottomMargin=BM,
            title="Explainable and Safety-Constrained RL for Personalized Rehabilitation",
            author="A.L.V.N. Manikantha Sudarshan, Seera Tarun Raj, Bharath K P")
doc.build(story)
print("wrote", OUT)
