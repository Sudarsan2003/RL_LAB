"""Glossary of technical terms + project flow following the 30-slide deck (PDF).

    .venv/bin/python presentation/make_glossary_pdf.py  -> presentation/Glossary_and_Project_Flow.pdf
"""
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.fonts import addMapping
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import CondPageBreak, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

OUT = Path(__file__).resolve().parent / "Glossary_and_Project_Flow.pdf"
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

S = {
    "title": ParagraphStyle("t", fontName="Arial-Bold", fontSize=20, leading=24, textColor=INK, spaceAfter=4),
    "sub": ParagraphStyle("s", fontName="Arial", fontSize=11, leading=15, textColor=MUTED, spaceAfter=10),
    "part": ParagraphStyle("p", fontName="Arial-Bold", fontSize=16, leading=20, textColor=INK, spaceBefore=6,
                           spaceAfter=6),
    "h1": ParagraphStyle("h1", fontName="Arial-Bold", fontSize=13, leading=17, textColor=MAROON, spaceBefore=10,
                         spaceAfter=4),
    "body": ParagraphStyle("b", fontName="Arial", fontSize=10.5, leading=14.5, textColor=INK, spaceAfter=5),
    "cell": ParagraphStyle("c", fontName="Arial", fontSize=9.6, leading=12.6, textColor=INK),
    "cellb": ParagraphStyle("cb", fontName="Arial-Bold", fontSize=9.6, leading=12.6, textColor=INK),
    "cellh": ParagraphStyle("ch", fontName="Arial-Bold", fontSize=9.6, leading=12.6, textColor=colors.white),
    "line": ParagraphStyle("l", fontName="Arial-Bold", fontSize=11, leading=16, textColor=INK, backColor=ROW,
                           borderPadding=(7, 8, 7, 8), leftIndent=8, rightIndent=8, spaceBefore=6),
}


def P(t, s="body"):
    return Paragraph(t, S[s])


def table(rows, widths, bold_first=True):
    data = [[P(c, "cellh") for c in rows[0]]]
    data += [[P(c, "cellb" if (j == 0 and bold_first) else "cell") for j, c in enumerate(r)] for r in rows[1:]]
    t = Table(data, colWidths=[w * cm for w in widths], repeatRows=1, hAlign="LEFT")
    st = [("BACKGROUND", (0, 0), (-1, 0), MAROON), ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
          ("TOPPADDING", (0, 0), (-1, -1), 3.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
          ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor("#D5D9DF"))]
    st += [("BACKGROUND", (0, r), (-1, r), ROW) for r in range(2, len(rows), 2)]
    t.setStyle(TableStyle(st))
    return t


def group(title, rows):
    head = P(title, "h1")
    return [CondPageBreak(3.2 * cm), head, table([["Term", "What it means in this project"]] + rows, [4.4, 12.2]),
            Spacer(1, 4)]


story = [
    P("Glossary and Project Flow", "title"),
    P("Explainable Reinforcement Learning for Personalized Rehabilitation · A.L.V.N. Manikantha Sudarshan "
      "(BL.SC.P2CSE25001) and Seera Tarun Raj (BL.SC.P2CSE25017) · Guide: Dr. Bharath K P · "
      "Part A explains every technical term; Part B follows the 30-slide presentation.", "sub"),
    P("Part A – Technical terms", "part"),
]

story += group("1. Rehabilitation and the problem", [
    ["Rehabilitation", "Exercise therapy that helps people recover or keep movement ability after illness or injury."],
    ["Session intensity", "How hard one exercise session is. In this project: rest, low, medium or high."],
    ["Personalisation", "Choosing the intensity for each patient's own state instead of one plan for everyone."],
    ["Challenge point", "The difficulty that suits a patient best right now — slightly above what they can do "
                        "comfortably. It moves as the patient improves or tires."],
    ["Overload", "A session harder than the patient can handle: the score drops and fatigue jumps."],
    ["Adverse event", "Overloading a patient who is already very tired (fatigue above 0.85) — treated like an injury; "
                      "the simulated programme stops."],
    ["Fatigue", "How tired the patient is, from 0 (fresh) to 1 (exhausted). Rises with hard sessions, falls with rest."],
])

story += group("2. Data", [
    ["KIMORE", "Public rehabilitation dataset: 78 people (44 healthy, 34 patients with back pain, Parkinson's or "
               "stroke) recorded doing 5 exercises, with a doctor's score for each recording."],
    ["Kinect", "Microsoft's depth camera (from the Xbox) that tracks 25 body joints in 3-D, about 30 times per second."],
    ["Skeleton recording", "The joint positions over time, stored in JointPosition CSV files — the data we use."],
    ["Depth video", "A grey 'distance' video in the dataset. Available but not used; the skeleton already captures the movement."],
    ["Es1–Es5", "The five exercises (Italian 'esercizio'): arm lifting, lateral trunk tilt, trunk rotation, "
                "pelvis rotation, squatting. Es6 is excluded."],
    ["CG / GPP", "KIMORE's two groups: Control Group (healthy: Experts, NotExperts) and patients (BackPain, Parkinson, Stroke)."],
    ["Clinical score (TS)", "The doctor's total score, 0–50. We use it divided by 50 (TS_norm, 0–1)."],
    ["Data cleaning", "Removing empty frames, frames showing other people, duplicates and wrong IDs: 380 of 390 recordings kept."],
    ["Subject-level split", "Dividing people (not recordings) into training (55), validation (11) and test (11) groups, "
                            "so the test is always on unseen people."],
    ["Data leakage", "When test information accidentally influences training. Avoided by the subject-level split and "
                     "by computing percentiles only from training people."],
])

story += group("3. Features", [
    ["Feature", "A number that describes the movement, computed from the skeleton."],
    ["Primary signal", "The one movement curve that matters for an exercise, e.g. wrist height for arm lifting."],
    ["Repetition", "One full movement (e.g. one arm lift); found as a peak in the signal. Median 5 per recording."],
    ["Range of motion (ROM)", "How far the person moves (95th minus 5th percentile of the signal). The strongest "
                              "link to the doctor's score (correlation 0.39)."],
    ["Speed", "Average velocity of the movement."],
    ["Smoothness / LDLJ", "How steady the movement is, measured by the log dimensionless jerk (jerk = rate of "
                          "change of acceleration). Higher means smoother."],
    ["Consistency", "How similar the repetitions are (1 minus their variation)."],
    ["Symmetry", "Left side compared with right side (smaller ÷ larger)."],
    ["Fatigue index", "How much movement quality drops per repetition within one recording. Patients decline; "
                      "healthy people don't."],
    ["Percentile", "A feature rescaled to 0–1 by comparing with the training people: 0.2 means lower than 80% of them."],
    ["Savitzky–Golay filter", "Smoothing method that removes sensor jitter while keeping the shape of peaks."],
    ["Correlation (Spearman ρ)", "How strongly two quantities move together, from −1 to 1."],
    ["R²", "Share of the doctor's score that the features can explain. Ours is 0.06 — the features are a weak signal."],
])

story += group("4. Reinforcement learning", [
    ["Reinforcement learning (RL)", "Learning by trial and error: try actions, receive rewards, and gradually prefer "
                                    "actions that lead to more reward over time."],
    ["Agent / coach", "The learner that chooses the next session. We trained three kinds."],
    ["Environment", "What the agent acts on — here, the simulated patient."],
    ["State", "What the agent sees before deciding: 4 movement features, score, fatigue and previous level (7 numbers)."],
    ["Action", "The agent's choice: rest, low, medium, high or repeat."],
    ["Reward", "Points after each session: +10 × improvement − 2 × overload − 1 per broken rule − 2 for an adverse event."],
    ["Episode", "One complete simulated programme of 20 sessions for one patient."],
    ["Policy", "The agent's strategy: which action it takes in each state."],
    ["Q-value Q(s, a)", "The agent's estimate of how much future reward action a brings in state s."],
    ["Discount factor γ", "How much future rewards count compared with immediate ones (0.95 here)."],
    ["Learning rate α", "How big a step the agent takes when updating its estimates (0.1 for the table agents)."],
    ["Exploration / ε-greedy", "Sometimes trying a random action (probability ε) to discover better ones; ε shrinks "
                               "from 1.0 to 0.05 during training."],
    ["MDP", "Markov decision process — the formal description of the problem as states, actions, rewards and transitions."],
    ["Q-learning", "Table-based RL that learns assuming its next move will be the best one (off-policy). Our best coach."],
    ["SARSA", "Table-based RL that learns from the move it actually makes next (on-policy), so it is more cautious."],
    ["DQN / Double DQN", "Deep Q-Network: a small neural network replaces the table. 'Double' reduces over-optimistic estimates."],
    ["Replay buffer / target network", "DQN tools: store past experiences and re-learn from random batches; keep a "
                                       "slowly updated copy of the network for stable targets."],
    ["Discretisation (768 states)", "Splitting continuous values into boxes so a table can be used: 2 × 2 × 2 × 2 × 4 × 3 × 4 = 768."],
    ["Seed", "A number that fixes randomness. Each coach was trained with 5 seeds to check results are not luck."],
    ["Convergence", "The point where learning stops improving (e.g. Q-learning after 720 episodes with the filter)."],
])

story += group("5. Simulation", [
    ["Simulator / Gymnasium", "Our program that plays the patient's response to each session, built on the "
                              "standard Gymnasium RL interface."],
    ["Real patient", "An actual KIMORE participant, recorded once."],
    ["Virtual patient (profile)", "A copy of one real recording that starts from its real features, score and fatigue "
                                  "rate and then responds by our rules. 380 in total."],
    ["Ceiling / recovery rate", "Hidden simulator settings: the best score a virtual patient can reach and how fast "
                                "they improve (group-dependent assumptions)."],
    ["Fatigue multiplier m_f", "How quickly a virtual patient tires, calibrated from that person's real fatigue index (0.6–1.4)."],
    ["SimParams", "The simulator's adjustable constants, changed in the robustness study."],
    ["Partial observability", "When the agent cannot see everything — tested with fatigue exact, noisy (self-report) or hidden."],
])

story += group("6. Safety", [
    ["Safety filter / shield", "Checks every chosen session against the rules and swaps unsafe ones for the best safe choice."],
    ["R1 Fatigue limit", "Fatigue ≥ 0.6 → no medium or high."],
    ["R2 Low-score cap", "Score < 0.45 → no high."],
    ["R3 Gradual progression", "Never go up more than one level from the previous session."],
    ["Shield with punishment", "Our addition: the agent is also penalised for the unsafe action it proposed, so it learns not to propose it."],
    ["Unsafe proposal", "A rule-breaking action the agent itself wanted, before the filter acted."],
    ["Safety audit", "Removing the filter at test time to see whether the agent is safe on its own (ours: 0% unsafe proposals)."],
    ["Ablation", "Removing one part to show its effect: DQN without the punishment update proposed 73% unsafe actions."],
])

story += group("7. Explainability", [
    ["Explainable AI (XAI / XRL)", "Making an AI's decisions understandable to people."],
    ["Explanation (4 parts)", "Value margin, state summary, counterfactuals and safety outcome for every recommendation."],
    ["Value margin / low confidence", "How much better the chosen action is than the next best; below 0.05 it is flagged as an unsure decision."],
    ["Counterfactual", "'What would change my decision': e.g. 'if fatigue were high → rest'."],
    ["Policy map", "A colour chart of the agent's choice for every combination of score and fatigue."],
    ["Counterfactual sensitivity", "How often changing one feature changes the decision — which inputs matter most."],
    ["Permutation importance", "An independent way to measure feature importance by shuffling one feature."],
    ["Faithfulness (M1–M5)", "Checks that explanations are true: claims hold (100%), agree with other methods, "
                             "match the ideal policy, and stay stable."],
])

story += group("8. Evaluation and statistics", [
    ["Baseline / fixed plan", "Simple non-learning strategies: always low, always medium, always high, random."],
    ["Rule-based progression", "Hand-written therapist rule: rest if tired, step down if the score dropped, step up if fresh."],
    ["Model-aware oracle", "A hand-written 'perfect coach' that reads the simulator's formula — a yardstick, not a competitor."],
    ["Return", "Total reward over a 20-session programme (Q-learning 0.97, oracle 1.05)."],
    ["Retention", "Return as a share of the oracle's (Q-learning 92%)."],
    ["Wilcoxon signed-rank test", "Statistical test comparing two methods on the same paired episodes."],
    ["Welch's t-test", "Statistical test comparing the average results of two methods across seeds."],
    ["p-value", "Chance the difference is just luck; p < 0.001 means essentially certain."],
    ["Kruskal–Wallis / Mann–Whitney", "Tests showing the fatigue index differs between patient groups."],
    ["Robustness", "Performance when the simulator's assumptions are changed (14 scenarios)."],
    ["Cross-seed agreement", "How often independently trained agents give the same advice."],
    ["Unit test / pytest", "Automated checks of individual functions; 48 tests, all passing."],
    ["Streamlit dashboard", "The interactive web app with seven tabs and a live patient simulator."],
])

# ---------------------------------------------------------------- Part B
story += [PageBreak(), P("Part B – Project flow, following the presentation", "part"),
          P("Each row is one slide of RL_TEAM_6_Final.pptx: what it covers and the key point to say.")]

flow = [
    ["1", "Title", "Project, team and guide."],
    ["2", "The Project in Two Minutes", "The animated video previews every step, following stroke patient S_ID1."],
    ["3", "Overview and Motivation", "Input movement data → RL coach → safety filter → recommendation with a reason. "
                                     "Fixed plans don't fit everyone."],
    ["4", "Problem and Objectives", "How can RL personalise sessions safely and explainably? All 7 objectives are done."],
    ["5", "Literature and Gap", "Q-learning, simulation, shielding and counterfactual explanations exist separately; "
                                "rarely combined and tested together."],
    ["6", "Dataset: KIMORE", "78 people, 5 exercises, skeleton CSVs and doctor scores; 380 usable recordings."],
    ["7", "System Architecture", "Five layers: data, features, learning, evaluation, output."],
    ["8", "Data Pipeline and Cleaning", "Empty frames, other people, duplicates and wrong IDs removed; split by person."],
    ["9", "Feature Extraction", "Repetitions found as peaks; ROM, speed, smoothness, consistency, symmetry, fatigue index."],
    ["10", "Feature Validation", "ROM relates best to the score (ρ 0.39); overall the signal is weak (R² 0.06)."],
    ["11", "Fatigue from Real Repetitions", "Patients decline per repetition, healthy people don't (p = 0.0015) → sets m_f."],
    ["12", "Problem as an MDP", "7-number state, 5 actions, reward = improvement − penalties, 20-session episodes."],
    ["13", "Simulated Patient", "Starts real, responds by documented rules: right level improves, too hard overloads."],
    ["14", "RL Algorithms", "Q-learning, SARSA and DQN; 5 seeds each; with and without the filter."],
    ["15", "Safety Filter", "Rules R1–R3; unsafe choices swapped; shield with punishment."],
    ["16", "Explanation Module", "Value margin, state, counterfactuals, safety — shown with a real example."],
    ["17", "Experimental Setup", "Train 55 people, test 11 unseen; same 220 programmes for every method; baselines and oracle."],
    ["18", "Learning and Convergence", "The filter speeds learning (SARSA 840 vs 1720 episodes)."],
    ["19", "Test Performance", "Q-learning 0.97, DQN 0.95, SARSA 0.89 vs simple rule 0.26 — 92% of the oracle."],
    ["20", "Significance and Examples", "All coaches beat every baseline (p < 0.001); example programmes look like a careful therapist."],
    ["21", "Personalisation", "Gentler sessions for stroke (1.41) and Parkinson's (1.44) than experts (1.69)."],
    ["22", "Safety Audit", "With the filter removed: 0% unsafe proposals vs 8–52% for fixed plans; 73% without the punishment update."],
    ["23", "Policy Maps", "Rest above the fatigue limit, low for weak patients, medium for stronger ones."],
    ["24", "Explanation Faithfulness", "Counterfactual claims true 100%; agree with independent checks; stable."],
    ["25", "Robustness", "74–95% of the oracle in 13 of 14 changed simulators; weak when harder work is needed."],
    ["26", "Fatigue Not Measurable", "Hidden fatigue → 14–24% unsafe; a rough self-report brings it to about 2%."],
    ["27", "Testing and Dashboard", "48 tests pass; live simulator with explanations and overrides."],
    ["28", "Conclusion and Future Work", "Good, safe, explainable in simulation; next: real patient data and clinical testing."],
    ["29", "References", "Main papers; speaker notes hold answers to likely questions."],
    ["30", "Thank You", "Questions; offer the live dashboard."],
]
story.append(table([["Slide", "Topic", "Key point"]] + flow, [1.3, 4.3, 11.0]))
story.append(Spacer(1, 8))
story.append(KeepTogether([P("The flow in one line", "h1"), P(
    "Problem → real KIMORE data → clean → movement features + fatigue → virtual patients → RL coach chooses a "
    "session → safety filter checks it → reward → learn → explain → test on unseen people → better than fixed "
    "plans, safe on its own, explanations true → future: real clinical testing.", "line")]))


def footer(c, d):
    c.saveState()
    c.setFont("Arial", 8.5)
    c.setFillColor(MUTED)
    c.drawString(2 * cm, 1.2 * cm, "Explainable RL for Personalized Rehabilitation — glossary and project flow")
    c.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {d.page}")
    c.restoreState()


SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=2.2 * cm, rightMargin=2.2 * cm, topMargin=1.8 * cm,
                  bottomMargin=1.8 * cm, title="Glossary and Project Flow",
                  author="A.L.V.N. Manikantha Sudarshan, Seera Tarun Raj").build(story, onFirstPage=footer,
                                                                                 onLaterPages=footer)
print("wrote", OUT)
