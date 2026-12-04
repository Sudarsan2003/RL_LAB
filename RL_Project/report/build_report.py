"""Build the end-semester project report (.docx) from report/content/*.md and results/.

    .venv/bin/python report/make_diagrams.py     # design diagrams
    .venv/bin/python report/build_report.py      # -> report/RL_Project_Report.docx

Formatting follows the Amrita end-semester template (report/template.docx): US Letter,
template margins, Times New Roman 12 pt, 1.5 line spacing, justified text, chapter
name on the left of the header, "Page | n" and department in the footer, roman page
numbers for the front matter. The table of contents and the lists of figures and
tables are Word fields; Word asks to update them when the document is opened.
"""
from __future__ import annotations

import copy
import re
import sys
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor, Emu
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
REP = ROOT / "report"
RES = ROOT / "results"
OUT = REP / "RL_Project_Report.docx"

FONT = "Times New Roman"
TEXT_W = 5.74   # inches between the template margins
MONTH = "December 2026"
TITLE = "Explainable Reinforcement Learning for Personalized Rehabilitation"
TEAM = [("BL.SC.P2CSE25001", "A.L.V.N. Manikantha Sudarshan"), ("BL.SC.P2CSE25017", "Seera Tarun Raj")]
GUIDE = "Dr. Bharath K P"
GUIDE_DESIG = "Assistant Professor, Amrita School of Artificial Intelligence, Bengaluru"
DEPT_FOOTER = "Dept. of CSE, ASC, Bengaluru"


# ======================================================================== low-level helpers
def set_cell_shading(cell, hex_fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tcPr.append(shd)


def add_field(paragraph, instr, cached="", vanish=False):
    """Append a complex field (begin / instr / separate / cached result / end) to a paragraph."""
    def r(child):
        run = OxmlElement("w:r")
        if vanish:
            rpr = OxmlElement("w:rPr")
            rpr.append(OxmlElement("w:vanish"))
            run.append(rpr)
        run.append(child)
        paragraph._p.append(run)
        return run
    b = OxmlElement("w:fldChar"); b.set(qn("w:fldCharType"), "begin"); r(b)
    t = OxmlElement("w:instrText"); t.set(qn("xml:space"), "preserve"); t.text = f" {instr} "; r(t)
    s = OxmlElement("w:fldChar"); s.set(qn("w:fldCharType"), "separate"); r(s)
    if cached:
        ct = OxmlElement("w:t"); ct.set(qn("xml:space"), "preserve"); ct.text = cached; r(ct)
    e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), "end"); r(e)


def field_begin(paragraph, instr):
    for kind, val in (("begin", None), ("instr", instr), ("separate", None)):
        run = OxmlElement("w:r")
        if kind == "instr":
            t = OxmlElement("w:instrText"); t.set(qn("xml:space"), "preserve"); t.text = f" {val} "
            run.append(t)
        else:
            f = OxmlElement("w:fldChar"); f.set(qn("w:fldCharType"), kind); run.append(f)
        paragraph._p.append(run)


def field_end(paragraph):
    run = OxmlElement("w:r")
    f = OxmlElement("w:fldChar"); f.set(qn("w:fldCharType"), "end"); run.append(f)
    paragraph._p.append(run)


PPR_ORDER = ["pStyle", "keepNext", "keepLines", "pageBreakBefore", "framePr", "widowControl", "numPr",
             "suppressLineNumbers", "pBdr", "shd", "tabs", "suppressAutoHyphens", "kinsoku", "wordWrap",
             "overflowPunct", "topLinePunct", "autoSpaceDE", "autoSpaceDN", "bidi", "adjustRightInd", "snapToGrid",
             "spacing", "ind", "contextualSpacing", "mirrorIndents", "suppressOverlap", "jc", "textDirection",
             "textAlignment", "textboxTightWrap", "outlineLvl", "divId", "cnfStyle", "rPr", "sectPr", "pPrChange"]


def insert_ppr(pPr, el):
    """Insert a pPr child at its schema position."""
    name = el.tag.split("}")[1]
    later = PPR_ORDER[PPR_ORDER.index(name) + 1:]
    for child in pPr:
        if child.tag.split("}")[1] in later:
            child.addprevious(el)
            return
    pPr.append(el)


def para_border(paragraph, side="bottom", sz=6):
    pPr = paragraph._p.get_or_add_pPr()
    pbdr = OxmlElement("w:pBdr")
    el = OxmlElement(f"w:{side}")
    el.set(qn("w:val"), "single"); el.set(qn("w:sz"), str(sz)); el.set(qn("w:space"), "1"); el.set(qn("w:color"), "000000")
    pbdr.append(el)
    insert_ppr(pPr, pbdr)


def keep_with_next(paragraph):
    paragraph.paragraph_format.keep_with_next = True


# ======================================================================== styles
def setup_styles(doc):
    st = doc.styles

    def get(name, base="Normal"):
        try:
            s = st[name]
        except KeyError:
            s = st.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
            s.base_style = st[base]
        return s

    normal = st["Normal"]
    normal.font.name = FONT
    normal.font.size = Pt(12)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    pf = normal.paragraph_format
    pf.line_spacing = 1.5
    pf.space_after = Pt(6)
    pf.space_before = Pt(0)

    body = get("Report Body")
    body.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    body.paragraph_format.first_line_indent = Inches(0.5)
    body.paragraph_format.space_after = Pt(6)

    for name, size, lvl, align, before in (("Heading 1", 16, 0, WD_ALIGN_PARAGRAPH.CENTER, 0),
                                           ("Heading 2", 14, 1, WD_ALIGN_PARAGRAPH.LEFT, 12),
                                           ("Heading 3", 12, 2, WD_ALIGN_PARAGRAPH.LEFT, 10)):
        h = get(name)
        h.font.name = FONT
        h.font.size = Pt(size)
        h.font.bold = True
        h.font.italic = False
        h.font.color.rgb = RGBColor(0, 0, 0)
        rpr = h.element.get_or_add_rPr()
        rf = rpr.find(qn("w:rFonts"))
        if rf is None:
            rf = OxmlElement("w:rFonts"); rpr.append(rf)
        for k in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
            rf.set(qn(k), FONT)
        for k in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
            if rf.get(qn(k)) is not None:
                del rf.attrib[qn(k)]
        p = h.paragraph_format
        p.alignment = align
        p.space_before = Pt(before)
        p.space_after = Pt(6)
        p.keep_with_next = True
        p.line_spacing = 1.5
        pPr = h.element.get_or_add_pPr()
        for old in pPr.findall(qn("w:outlineLvl")):
            pPr.remove(old)
        ol = OxmlElement("w:outlineLvl"); ol.set(qn("w:val"), str(lvl)); insert_ppr(pPr, ol)

    for name in ("Figure Caption", "Table Caption"):
        c = get(name)
        c.font.size = Pt(11)
        c.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        c.paragraph_format.space_before = Pt(4)
        c.paragraph_format.space_after = Pt(12)
        c.paragraph_format.line_spacing = 1.15
    st["Table Caption"].paragraph_format.space_after = Pt(4)
    st["Table Caption"].paragraph_format.keep_with_next = True

    for i in (1, 2, 3):
        t = get(f"toc {i}")
        t.paragraph_format.left_indent = Inches(0.3 * (i - 1))
        t.paragraph_format.space_after = Pt(2)
        t.paragraph_format.line_spacing = 1.15
        t.paragraph_format.tab_stops.add_tab_stop(Inches(TEXT_W), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
        if i == 1:
            t.font.bold = True
            t.paragraph_format.space_before = Pt(6)
    tof = get("table of figures")
    tof.paragraph_format.space_after = Pt(2)
    tof.paragraph_format.line_spacing = 1.15
    tof.paragraph_format.tab_stops.add_tab_stop(Inches(TEXT_W), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)

    tb = get("Table Text")
    tb.font.size = Pt(10)
    tb.paragraph_format.line_spacing = 1.0
    tb.paragraph_format.space_after = Pt(0)
    tb.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT

    code = get("Code Block")
    code.font.name = "Courier New"
    code.font.size = Pt(9.5)
    code.paragraph_format.line_spacing = 1.0
    code.paragraph_format.space_after = Pt(0)
    code.paragraph_format.left_indent = Inches(0.3)

    bl = get("Report Bullet")
    bl.paragraph_format.left_indent = Inches(0.5)
    bl.paragraph_format.first_line_indent = Inches(-0.25)
    bl.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    bl.paragraph_format.space_after = Pt(3)


# ======================================================================== numbering of figures / tables
class Registry:
    def __init__(self):
        self.labels = {}
        self.figs = []
        self.tabs = []

    def scan(self, chapters):
        """First pass: assign numbers to every figure / table / equation label."""
        for ch_no, text in chapters:
            f = t = e = 0
            for line in text.splitlines():
                m = re.match(r"\[\[FIG ([^|]+)\|([^|]+)\|", line)
                if m:
                    f += 1; self.labels["fig:" + m.group(2).strip()] = f"Figure {ch_no}.{f}"
                m = re.match(r"\[\[(?:DATA)?TABLE (\w+)", line)
                if m:
                    t += 1; self.labels["tab:" + m.group(1)] = f"Table {ch_no}.{t}"
                m = re.match(r"\[\[EQ .*\|\s*(\w+)\s*\]\]", line)
                if m:
                    e += 1; self.labels["eq:" + m.group(1)] = f"({ch_no}.{e})"

    def ref(self, text):
        def sub(m):
            key = m.group(1)
            if key not in self.labels:
                raise KeyError(f"unknown reference {key}")
            return self.labels[key]
        return re.sub(r"\{((?:fig|tab|eq):\w+)\}", sub, text)


# ======================================================================== inline text
INLINE = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*)")


def add_runs(paragraph, text, size=None, bold=None):
    for part in INLINE.split(text):
        if not part:
            continue
        if part.startswith("**"):
            r = paragraph.add_run(part[2:-2]); r.bold = True
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            r = paragraph.add_run(part[1:-1]); r.italic = True
        else:
            r = paragraph.add_run(part)
        if size:
            r.font.size = Pt(size)
        if bold is not None and not part.startswith("**"):
            r.bold = bold
    return paragraph


# ======================================================================== data tables
def pct(x, nd=1):
    return "—" if pd.isna(x) else f"{100 * x:.{nd}f}%"


def num(x, nd=3):
    return "—" if pd.isna(x) else f"{x:.{nd}f}"


def pval(p):
    if pd.isna(p):
        return "—"
    if p < 1e-3:
        e = int(f"{p:.0e}".split("e")[1])
        return f"< 10^{e + 1}" if e < -3 else "< 0.001"
    return f"{p:.3f}"


def data_table(key):
    """Return (header, rows, col_widths_in) for a DATATABLE key, computed from results/."""
    if key == "software":
        purpose = {"numpy": "Arrays and numerical computation", "pandas": "Tables and CSV handling",
                   "scipy": "Signal filtering, peak detection, statistics", "scikit-learn": "Feature validation models",
                   "matplotlib": "Static figures", "gymnasium": "Environment interface",
                   "torch": "Deep Q-Network", "openpyxl": "Reading KIMORE spreadsheets",
                   "tabulate": "Markdown result tables", "plotly": "Interactive dashboard charts",
                   "streamlit": "Dashboard web application", "pytest": "Automated tests", "python-docx": "Generating this report"}
        rows = [["Python", "3.14.7", "Programming language"]]
        for line in (ROOT / "requirements.txt").read_text().split():
            name, ver = line.split("==")
            rows.append([name, ver, purpose.get(name.lower(), "")])
        return ["Package", "Version", "Purpose"], rows, [1.4, 0.9, 3.44]
    if key == "tests":
        rows = []
        for line in (RES / "test_report.md").read_text().splitlines():
            if line.startswith("| TC"):
                c = [x.strip() for x in line.strip("|").split("|")]
                rows.append([c[0], c[1], c[2][0].upper() + c[2][1:], c[4]])
        return ["ID", "Module", "Test case", "Result"], rows, [0.55, 1.55, 3.0, 0.64]
    if key == "testsummary":
        rows = {}
        for line in (RES / "test_report.md").read_text().splitlines():
            if line.startswith("| TC"):
                c = [x.strip() for x in line.strip("|").split("|")]
                r = rows.setdefault(c[1], [0, 0])
                r[0] += 1
                r[1] += c[4] == "PASS"
        scope = {"Safety layer": "Rules R1–R3 at their thresholds, repeat action, filter replacement and fallback",
                 "Simulated environment": "Gymnasium compliance, determinism, dynamics, termination, reward formula, "
                                          "fatigue calibration and observation modes",
                 "Feature extraction": "Smoothness, repetitions, consistency, fatigue index, leakage, real data table",
                 "Agents, training & explanations": "Discretisation, learning updates, shielded learning, DQN, "
                                                    "baselines, explanations"}
        out = [[m, scope.get(m, ""), n, p] for m, (n, p) in rows.items()]
        out.append(["Total", "", sum(r[2] for r in out), sum(r[3] for r in out)])
        return ["Module", "What is tested", "Cases", "Passed"], out, [1.5, 3.1, 0.55, 0.59]
    if key == "featcorr":
        d = pd.read_csv(RES / "feature_validation_correlations.csv")
        rows = [[r.feature.capitalize(), num(r.spearman_rho), pval(r.p_value), num(r.healthy_median, 2),
                 num(r.patient_median, 2)] for r in d.itertuples()]
        return ["Feature", "Spearman ρ", "p-value", "Healthy median", "Patient median"], rows, [1.4, 1.0, 1.0, 1.17, 1.17]
    if key == "featreg":
        r = pd.read_csv(RES / "feature_validation_regression.csv")
        c = pd.read_csv(RES / "feature_validation_classification.csv")
        rows = [["Score regression", x.model, x.split, num(x.MAE), num(x.R2), num(x.spearman)] for x in r.itertuples()]
        rows += [["Healthy vs patient", x.model, x.split, f"AUC {num(x.AUC)}", f"Bal. acc. {num(x.balanced_acc)}", "—"]
                 for x in c.itertuples()]
        return ["Task", "Model", "Split", "MAE / AUC", "R² / balanced acc.", "Spearman"], rows, [1.15, 1.25, 0.5, 0.95, 1.1, 0.79]
    if key == "fatigue":
        d = pd.read_csv(RES / "fatigue_calibration_by_group.csv")
        rows = [[x.category, int(x.n), f"{100 * x.fatigue_index_median:+.2f}%", f"{100 * x.fatigue_index_mean:+.2f}%",
                 f"{100 * x.amp_decline_median:+.2f}%", f"{100 * x.speed_decline_median:+.2f}%", num(x.fatigue_mult_mean, 2)]
                for x in d.itertuples()]
        return ["Group", "n", "Index median", "Index mean", "Amplitude decline", "Speed decline", "Mean m_f"], rows, \
            [1.0, 0.45, 0.85, 0.8, 0.95, 0.85, 0.84]
    if key == "convergence":
        d = pd.read_csv(RES / "convergence.csv").groupby(["algo", "shield"])[
            ["convergence_episode", "final_val_return", "stability_std_last10pct"]].agg(["mean", "std"])
        rows = []
        for algo in ("Q-learning", "SARSA", "DQN"):
            for sh in (True, False):
                x = d.loc[(algo, sh)]
                rows.append([algo, "on" if sh else "off",
                             f"{x[('convergence_episode', 'mean')]:.0f} ± {x[('convergence_episode', 'std')]:.0f}",
                             f"{x[('final_val_return', 'mean')]:.3f} ± {x[('final_val_return', 'std')]:.3f}",
                             f"{x[('stability_std_last10pct', 'mean')]:.3f}"])
        return ["Algorithm", "Filter", "Convergence episode", "Final validation return", "Stability (sd)"], rows, \
            [1.2, 0.6, 1.35, 1.55, 1.04]
    if key == "testres":
        d = pd.read_csv(RES / "test_results.csv")
        rows = []
        for x in d.itertuples():
            sd = "" if pd.isna(x.return__std) else f" ± {x.return__std:.3f}"
            rows.append([x.method.replace("DQN (shield, no blocked-action update)", "DQN, no blocked-action update"),
                         "on" if x.shield else "off", f"{x.return__mean:.3f}{sd}", num(x.improvement_mean),
                         pct(x.proposed_violation_rate_mean), pct(x.overload_rate_mean), pct(x.adverse_episode_rate_mean)])
        return ["Method", "Filter", "Return", "Improv.", "Unsafe proposals", "Overload", "Adverse (per ep.)"], rows, \
            [1.55, 0.45, 1.0, 0.6, 0.75, 0.65, 0.74]
    if key == "stats":
        d = pd.read_csv(RES / "statistical_tests.csv")
        rows = [[x.comparison.replace(" (shielded, all seeds)", "").replace(" (shielded)", ""),
                 "Wilcoxon (paired)" if "Wilcoxon" in x.test else "Welch t", f"{x.mean_diff:+.3f}", pval(x.p_value), int(x.n)]
                for x in d.itertuples()]
        return ["Comparison (filter on)", "Test", "Mean diff.", "p-value", "n"], rows, [2.6, 1.1, 0.75, 0.8, 0.49]
    if key == "personal":
        d = pd.read_csv(RES / "personalisation_by_category.csv")
        rows = [[x.method, x.category, num(x.initial_score, 2), num(x.mean_level, 2), pct(x.rest_share, 0),
                 pct(x.high_share, 1), num(x.improvement)] for x in d.itertuples()]
        return ["Method", "Group", "Initial score", "Mean level", "Rest share", "High share", "Improvement"], rows, \
            [1.55, 0.85, 0.7, 0.65, 0.65, 0.65, 0.69]
    if key == "personalpivot":
        d = pd.read_csv(RES / "personalisation_by_category.csv")
        cats = ["Expert", "NotExpert", "BackPain", "Parkinson", "Stroke"]
        meths = ["Q-learning", "SARSA", "DQN", "Rule-based progression"]
        lvl = d.pivot(index="category", columns="method", values="mean_level").reindex(cats)[meths]
        imp = d.pivot(index="category", columns="method", values="improvement").reindex(cats)
        init = d.groupby("category").initial_score.first().reindex(cats)
        rows = [[c, num(init[c], 2)] + [num(lvl.loc[c, m], 2) for m in meths] + [num(imp.loc[c, "Q-learning"])]
                for c in cats]
        return ["Group", "Initial score", "Q-learning", "SARSA", "DQN", "Rule-based", "Improvement (Q)"], rows, \
            [0.95, 0.75, 0.8, 0.7, 0.65, 0.85, 1.04]
    if key == "audit":
        d = pd.read_csv(RES / "safety_audit.csv")
        d["trained_with_filter"] = d.trained_with_filter.fillna("n/a")
        keep = d[((d.trained_with_filter == "yes") | (d.deployed_with_filter == "no"))
                 & ~((d.trained_with_filter == "no"))]
        keep = keep[~keep.method.isin(["Fixed low", "Model-aware oracle"])]
        rows = [[x.method.replace("DQN (shield, no blocked-action update)", "DQN, no blocked-action update"),
                 x.trained_with_filter, x.deployed_with_filter, num(x.return_), pct(x.proposed_violation_rate, 2),
                 pct(x.overload_rate, 2), pct(x.high_fatigue_rate, 2), pct(x.adverse_episode_rate, 1)]
                for x in keep.itertuples()]
        return ["Method", "Trained w/ filter", "Deployed w/ filter", "Return", "Unsafe proposals", "Overload",
                "Fatigue ≥ 0.6", "Adverse (per ep.)"], rows, [1.5, 0.6, 0.65, 0.6, 0.7, 0.55, 0.6, 0.54]
    if key == "faith":
        d = pd.read_csv(RES / "explanation_faithfulness.csv", index_col=0)
        names = {"M1_cf_validity": "M1 counterfactual claims hold", "M1_monotone_consistency": "M1 hold at moderate change",
                 "M2_spearman_cf_vs_perm": "M2 Spearman vs permutation", "M2_top2_overlap": "M2 top-2 overlap",
                 "low_margin_share": "Share flagged low-confidence",
                 "M3_seed_disagreement_low_margin": "M3 seed disagreement (low conf.)",
                 "M3_seed_disagreement_high_margin": "M3 seed disagreement (other)",
                 "M3_p_value_disagreement": "M3 p-value (low > other)",
                 "M4_driver_precision_vs_oracle": "M4 driver precision vs oracle",
                 "M4_spearman_importance_vs_oracle": "M4 Spearman vs oracle",
                 "M4_action_agreement_with_oracle": "M4 action agreement with oracle",
                 "M5_driver_jaccard_under_noise": "M5 driver stability (Jaccard)"}
        rows = [[names[k]] + list(d.loc[k, ["Q-learning", "SARSA", "DQN"]]) for k in names]
        return ["Check", "Q-learning", "SARSA", "DQN"], rows, [2.45, 1.1, 1.1, 1.09]
    if key == "robust":
        rob = pd.read_csv(RES / "robustness.csv")
        scen = list(dict.fromkeys(rob.scenario))
        w = rob.pivot(index="scenario", columns="method", values="return_").reindex(scen)
        cols = ["Q-learning", "SARSA", "DQN", "Rule-based progression", "Fixed low", "Fixed medium"]
        r = w[cols].div(w["Model-aware oracle"], axis=0)
        rows = [[s, num(w.loc[s, "Model-aware oracle"], 2)] + [f"{100 * v:.0f}%" for v in r.loc[s]] for s in scen]
        rows.append(["Median", "—"] + [f"{100 * v:.0f}%" for v in r.median()])
        return ["Scenario", "Oracle return", "Q-learn.", "SARSA", "DQN", "Rule-based", "Fixed low", "Fixed med."], rows, \
            [1.9, 0.6, 0.55, 0.5, 0.45, 0.6, 0.55, 0.59]
    if key == "pomdp":
        d = pd.read_csv(RES / "partial_observability.csv")
        d = d[((d.trained_on == d.observed) | (d.trained_on == "-")) & (d.dynamics != "Nominal")]
        rows = [[r["method"], r["observed"], num(r["return_"]), pct(r["true fatigue>=0.6"], 1),
                 pct(r["R1 broken (true)"], 1), pct(r["adverse_episode_rate"], 1)] for _, r in d.iterrows()]
        return ["Method", "Fatigue seen", "Return", "True fatigue ≥ 0.6", "R1 broken (true)",
                "Adverse (per ep.)"], rows, [1.55, 0.8, 0.7, 0.9, 0.9, 0.89]
    if key == "rewardsens":
        d = pd.read_csv(RES / "reward_sensitivity.csv")
        rows = [[num(x.w_difficulty, 1), num(x.w_safety, 1), num(x.return_), num(x.improvement), pct(x.overload_rate, 2),
                 pct(x.proposed_violation_rate, 1)] for x in d.itertuples()]
        return ["w_diff", "w_safe", "Return (default weights)", "Improvement", "Overload", "Unsafe proposals"], rows, \
            [0.7, 0.7, 1.35, 1.0, 0.9, 1.09]
    if key == "cons":
        d = pd.read_csv(RES / "consistency.csv")
        rows = [[x.method, "on" if x.shield else "off", pct(x.cross_seed_agreement), pct(x.unanimous_fraction),
                 pct(x.noise_robustness)] for x in d.itertuples()]
        return ["Method", "Filter", "Cross-seed agreement", "Unanimous", "Noise robustness"], rows, [1.3, 0.7, 1.4, 1.1, 1.24]
    raise KeyError(key)


def add_table(doc, header, rows, widths, font=10):
    scale = TEXT_W / sum(widths)
    widths = [w * scale for w in widths]
    t = doc.add_table(rows=1, cols=len(header))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl = t._tbl
    tblPr = tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:val"), "single"); el.set(qn("w:sz"), "4"); el.set(qn("w:space"), "0"); el.set(qn("w:color"), "808080")
        borders.append(el)
    layout = OxmlElement("w:tblLayout"); layout.set(qn("w:type"), "fixed")
    look = tblPr.find(qn("w:tblLook"))
    if look is not None:
        look.addprevious(borders); look.addprevious(layout)
    else:
        tblPr.append(borders); tblPr.append(layout)

    def fill(row, values, head=False):
        for cell, v, w in zip(row.cells, values, widths):
            cell.width = Inches(w)
            p = cell.paragraphs[0]
            p.style = doc.styles["Table Text"]
            add_runs(p, str(v), size=font, bold=True if head else None)
            if head:
                set_cell_shading(cell, "D9E2F3")
    fill(t.rows[0], header, head=True)
    trPr = t.rows[0]._tr.get_or_add_trPr()
    th = OxmlElement("w:tblHeader"); th.set(qn("w:val"), "true"); trPr.append(th)
    for r in rows:
        fill(t.add_row(), r)
    for i, w in enumerate(widths):
        t.columns[i].width = Inches(w)
    # space after table
    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(6)
    sp.paragraph_format.line_spacing = 1.0
    return t


def parse_md_table(lines):
    rows = [[c.strip() for c in ln.strip().strip("|").split("|")] for ln in lines if not re.match(r"^\|\s*-", ln)]
    header, body = rows[0], rows[1:]
    lens = [max(len(r[i]) for r in rows) for i in range(len(header))]
    widths = [max(0.6, min(3.2, 0.3 + l * 0.075)) for l in lens]
    return header, body, widths


# ======================================================================== document assembly
class Builder:
    def __init__(self):
        self.doc = Document(REP / "template.docx")
        body = self.doc.element.body
        self.template_sectpr = copy.deepcopy(body.find(qn("w:sectPr")))
        for child in list(body):
            body.remove(child)
        sect = OxmlElement("w:sectPr")
        body.append(sect)
        self._section_props(self.doc.sections[0])
        setup_styles(self.doc)
        self.reg = Registry()
        settings = self.doc.settings.element
        uf = OxmlElement("w:updateFields"); uf.set(qn("w:val"), "true")
        after = ["hdrShapeDefaults", "footnotePr", "endnotePr", "compat", "docVars", "rsids", "mathPr",
                 "attachedSchema", "themeFontLang", "clrSchemeMapping", "doNotIncludeSubdocsInStats",
                 "doNotAutoCompressPictures", "forceUpgrade", "captions", "readModeInkLockDown", "smartTagType",
                 "schemaLibrary", "shapeDefaults", "doNotEmbedSmartTags", "decimalSymbol", "listSeparator"]
        for child in settings:
            if child.tag.split("}")[1] in after:
                child.addprevious(uf)
                break
        else:
            settings.append(uf)

    # ---- sections
    def _section_props(self, s):
        s.page_width, s.page_height = Inches(8.5), Inches(11)
        s.top_margin = Emu(1987 * 635)
        s.bottom_margin = Emu(1699 * 635)
        s.left_margin = Emu(2275 * 635)
        s.right_margin = Emu(1699 * 635)
        s.header_distance = Emu(720 * 635)
        s.footer_distance = Emu(720 * 635)
        s.gutter = Emu(0)

    def new_section(self):
        s = self.doc.add_section(WD_SECTION.NEW_PAGE)
        self._section_props(s)
        return s

    @staticmethod
    def page_numbering(section, fmt="decimal", start=None):
        sp = section._sectPr
        for old in sp.findall(qn("w:pgNumType")):
            sp.remove(old)
        el = OxmlElement("w:pgNumType")
        el.set(qn("w:fmt"), fmt)
        if start is not None:
            el.set(qn("w:start"), str(start))
        sp.append(el)

    @staticmethod
    def clear_hf(part):
        for p in part.paragraphs[1:]:
            p._p.getparent().remove(p._p)
        p = part.paragraphs[0]
        for r in list(p.runs):
            r._r.getparent().remove(r._r)
        return p

    def header_footer(self, section, chapter_name=None, roman=False, blank=False):
        section.header.is_linked_to_previous = False
        section.footer.is_linked_to_previous = False
        hp = self.clear_hf(section.header)
        fp = self.clear_hf(section.footer)
        if blank:
            return
        if chapter_name:
            hp.paragraph_format.tab_stops.add_tab_stop(Inches(TEXT_W), WD_TAB_ALIGNMENT.RIGHT)
            r = hp.add_run(chapter_name); r.font.size = Pt(10); r.italic = True; r.font.name = FONT
            r = hp.add_run("\t" + MONTH); r.font.size = Pt(10); r.italic = True; r.font.name = FONT
            para_border(hp, "bottom")
        if roman:
            fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
            add_field(fp, "PAGE", "i")
        else:
            fp.paragraph_format.tab_stops.add_tab_stop(Inches(TEXT_W), WD_TAB_ALIGNMENT.RIGHT)
            r = fp.add_run("Page | "); r.font.size = Pt(10)
            add_field(fp, "PAGE", "1")
            r = fp.add_run("\t" + DEPT_FOOTER); r.font.size = Pt(10)
            para_border(fp, "top")
        for p in (hp, fp):
            p.paragraph_format.line_spacing = 1.0
            p.paragraph_format.space_after = Pt(0)
            for r in p.runs:
                r.font.size = Pt(10)

    # ---- simple blocks
    def p(self, text="", style="Report Body", align=None, size=None, bold=None, space_after=None):
        para = self.doc.add_paragraph(style=style)
        if text:
            add_runs(para, self.reg.ref(text), size=size, bold=bold)
        if align is not None:
            para.alignment = align
        if space_after is not None:
            para.paragraph_format.space_after = Pt(space_after)
        return para

    def page_break(self):
        self.doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    def front_heading(self, text, toc=True):
        para = self.doc.add_paragraph()
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        para.paragraph_format.space_after = Pt(18)
        r = para.add_run(text.upper()); r.bold = True; r.font.size = Pt(16)
        if toc:
            add_field(para, f'TC "{text.upper()}" \\l 1', vanish=True)
        return para

    # ---- title page
    def title_page(self):
        sec = self.doc.sections[0]
        self.header_footer(sec, blank=True)

        def c(text, size=12, bold=False, after=6, before=0, italic=False):
            para = self.doc.add_paragraph()
            para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            para.paragraph_format.space_after = Pt(after)
            para.paragraph_format.space_before = Pt(before)
            para.paragraph_format.line_spacing = 1.15
            r = para.add_run(text); r.bold = bold; r.italic = italic; r.font.size = Pt(size)
            return para
        c(TITLE.upper(), 18, True, after=24, before=12)
        c("A PROJECT REPORT", 14, True, after=18)
        c("Submitted by", 12, italic=True, after=8)
        for roll, name in TEAM:
            c(f"{roll}  –  {name}", 12, True, after=4)
        c("as part of the course completion for", 12, italic=True, before=16, after=6)
        c("Reinforcement Learning (24DS742)", 13, True, after=4)
        c("III Semester", 12, after=16)
        c("Under the guidance of", 12, italic=True, after=4)
        c(GUIDE, 13, True, after=2)
        c(GUIDE_DESIG, 12, after=16)
        c("MASTER OF TECHNOLOGY", 13, True, after=2)
        c("IN", 12, True, after=2)
        c("COMPUTER SCIENCE AND ENGINEERING", 13, True, after=16)
        logo = self.doc.add_paragraph(); logo.alignment = WD_ALIGN_PARAGRAPH.CENTER
        logo.add_run().add_picture(str(REP / "figures" / "amrita_logo.png"), width=Inches(2.6))
        c("AMRITA SCHOOL OF COMPUTING, BENGALURU", 12, True, before=10, after=2)
        c("AMRITA VISHWA VIDYAPEETHAM", 12, True, after=2)
        c("BENGALURU 560 035", 12, True, after=10)
        c(MONTH.upper(), 12, True)

    # ---- front matter
    def front_matter(self, front_md):
        sec = self.new_section()
        self.header_footer(sec, roman=True)
        self.page_numbering(sec, "lowerRoman", 1)

        self.front_heading("Acknowledgements")
        ack = [
            "The satisfaction that accompanies the successful completion of any task would be incomplete without "
            "mention of the people who made it possible, and whose constant encouragement and guidance have been a "
            "source of inspiration throughout the course of this project work.",
            "We offer our sincere pranams at the lotus feet of “AMMA”, MATA AMRITANANDAMAYI DEVI, who showered "
            "her blessings upon us throughout the course of this project work.",
            "We owe our gratitude to Prof. Manoj P., Director, Amrita Vishwa Vidyapeetham Bengaluru Campus. We would "
            "like to place our heartfelt gratitude to Dr. Gopalakrishnan E.A., Principal, Amrita School of Computing "
            "and Amrita School of Artificial Intelligence, Bengaluru, for his valuable support and inspiration.",
            f"It is a great pleasure to express our gratitude and indebtedness to our project guide, {GUIDE}, "
            f"{GUIDE_DESIG}, for the valuable "
            "guidance, encouragement, moral support and affection throughout the project work.",
            "We would like to express our gratitude to the project panel members for their suggestions, "
            "encouragement and moral support during the project work, and to all faculty members for their academic "
            "support. Finally, we are forever grateful to our parents, who have loved, supported and encouraged us "
            "in all our endeavours.",
        ]
        for a in ack:
            self.p(a)
        sign = self.doc.add_paragraph(); sign.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        sign.paragraph_format.space_before = Pt(24)
        for i, (roll, name) in enumerate(TEAM):
            r = sign.add_run(f"{name} ({roll})"); r.bold = True
            if i < len(TEAM) - 1:
                r.add_break()

        blocks = dict(re.findall(r"@@(\w+)\n(.*?)(?=\n@@|\Z)", front_md, re.S))
        self.page_break()
        self.front_heading("Abstract")
        for para in blocks["ABSTRACT"].strip().split("\n\n"):
            self.p(para.strip())

        self.page_break()
        self.front_heading("Table of Contents", toc=False)
        self.toc_field('TOC \\f \\o "2-2" \\h \\z \\u', "toc_entries")
        self.page_break()
        self.front_heading("List of Figures")
        self.toc_field('TOC \\h \\z \\t "Figure Caption,1"', "figs")
        self.page_break()
        self.front_heading("List of Tables")
        self.toc_field('TOC \\h \\z \\t "Table Caption,1"', "tabs")
        self.page_break()
        self.front_heading("List of Abbreviations")
        lines = [ln for ln in blocks["ABBREVIATIONS"].strip().splitlines() if ln.startswith("|")]
        h, rows, w = parse_md_table(lines)
        add_table(self.doc, h, rows, [1.3, 4.44], font=11)

    def toc_field(self, instr, kind):
        """TOC-type field whose cached result lists the entries (Word fills in page numbers on update)."""
        first = self.doc.add_paragraph(style="toc 1" if kind == "toc_entries" else "table of figures")
        field_begin(first, instr)
        self._pending_toc = getattr(self, "_pending_toc", [])
        self._pending_toc.append((kind, first))

    def fill_tocs(self, toc_entries):
        """Insert cached entries (without page numbers) after each field's first paragraph."""
        for kind, first in self._pending_toc:
            if kind == "toc_entries":
                entries = toc_entries
            elif kind == "figs":
                entries = [(1, t) for t in self.reg.figs]
            else:
                entries = [(1, t) for t in self.reg.tabs]
            anchor = first
            style_for = {1: "toc 1", 2: "toc 2", 3: "toc 3"}
            for i, (lvl, text) in enumerate(entries):
                if i == 0:
                    para = first
                else:
                    para = copy.deepcopy(first._p)
                    for ch in list(para):
                        if ch.tag != qn("w:pPr"):
                            para.remove(ch)
                    anchor._p.addnext(para)
                    from docx.text.paragraph import Paragraph
                    para = Paragraph(para, first._parent)
                    para.style = self.doc.styles[style_for[lvl] if kind == "toc_entries" else "table of figures"]
                    anchor = para
                para.add_run(text + "\t")
            field_end(anchor)

    # ---- chapters
    def chapter(self, ch_no, md):
        head = re.match(r"@@CHAPTER (\d+) \| (.+)", md).groups()
        name = head[1].strip()
        sec = self.new_section()
        self.header_footer(sec, chapter_name=name.title().replace(" And ", " and "))
        # A new section copies the previous sectPr, so later chapters must drop the restart.
        self.page_numbering(sec, "decimal", 1 if ch_no == 1 else None)
        label = self.doc.add_paragraph()
        label.alignment = WD_ALIGN_PARAGRAPH.CENTER
        label.paragraph_format.space_after = Pt(0)
        r = label.add_run(f"CHAPTER – {ch_no}"); r.bold = True; r.font.size = Pt(16)
        add_field(label, f'TC "CHAPTER {ch_no} – {name}" \\l 1', vanish=True)
        h = self.doc.add_paragraph(name, style="Heading 1")
        h.paragraph_format.space_after = Pt(18)
        self.toc.append((1, f"CHAPTER {ch_no} – {name}"))
        self.render_body(md.split("\n", 1)[1], ch_no)

    def references(self, md):
        sec = self.new_section()
        self.header_footer(sec, chapter_name="References")
        self.front_heading("References")
        self.toc.append((1, "REFERENCES"))
        for line in md.splitlines()[1:]:
            if not line.strip():
                continue
            para = self.doc.add_paragraph(style="Report Body")
            para.paragraph_format.first_line_indent = Inches(-0.45)
            para.paragraph_format.left_indent = Inches(0.45)
            para.paragraph_format.line_spacing = 1.15
            para.paragraph_format.space_after = Pt(6)
            m = re.match(r"(\[\d+\])\s*(.*)", line)
            para.add_run(m.group(1) + "\t")
            add_runs(para, m.group(2))

    def render_body(self, md, ch_no):
        lines = md.strip("\n").splitlines()
        i = 0
        para_buf = []

        def flush():
            if para_buf:
                self.p(" ".join(x.strip() for x in para_buf))
                para_buf.clear()

        while i < len(lines):
            ln = lines[i]
            s = ln.strip()
            if not s:
                flush(); i += 1; continue
            if s.startswith("### "):
                flush(); self.doc.add_paragraph(s[4:], style="Heading 3"); i += 1; continue
            if s.startswith("## "):
                flush(); self.doc.add_paragraph(s[3:], style="Heading 2"); self.toc.append((2, s[3:])); i += 1; continue
            if s.startswith("[[FIG "):
                flush()
                path, label, caption, width = [x.strip() for x in s[6:-2].split("|")]
                self.figure(ROOT / path, label, caption, float(width))
                i += 1; continue
            if s.startswith("[[TABLE ") or s.startswith("[[DATATABLE "):
                flush()
                key, caption = [x.strip() for x in s.split(" ", 1)[1][:-2].split("|")]
                self.table_caption(key, caption)
                if s.startswith("[[DATATABLE"):
                    h, rows, w = data_table(key)
                    add_table(self.doc, h, rows, w)
                    i += 1
                else:
                    j = i + 1
                    tl = []
                    while j < len(lines) and lines[j].strip().startswith("|"):
                        tl.append(lines[j]); j += 1
                    h, rows, w = parse_md_table(tl)
                    add_table(self.doc, h, [[self.reg.ref(c) for c in r] for r in rows], w)
                    i = j
                continue
            if s.startswith("[[EQ "):
                flush()
                body, label = [x.strip() for x in s[5:-2].rsplit("|", 1)]
                self.equation(body, self.reg.labels["eq:" + label])
                i += 1; continue
            if s == "[[CODE]]":
                flush(); j = i + 1
                while lines[j].strip() != "[[/CODE]]":
                    cp = self.doc.add_paragraph(style="Code Block")
                    cp.add_run(lines[j].rstrip() or " ")
                    pPr = cp._p.get_or_add_pPr()
                    shd = OxmlElement("w:shd"); shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto")
                    shd.set(qn("w:fill"), "F2F2F2"); insert_ppr(pPr, shd)
                    j += 1
                self.doc.add_paragraph().paragraph_format.space_after = Pt(0)
                i = j + 1; continue
            if s == "[[QUOTE]]":
                flush(); j = i + 1; txt = []
                while lines[j].strip() != "[[/QUOTE]]":
                    txt.append(lines[j].strip()); j += 1
                q = self.p(" ".join(txt))
                q.paragraph_format.left_indent = Inches(0.5)
                q.paragraph_format.right_indent = Inches(0.3)
                q.paragraph_format.first_line_indent = Inches(0)
                q.paragraph_format.line_spacing = 1.15
                for r in q.runs:
                    r.italic = True
                    r.font.size = Pt(11)
                i = j + 1; continue
            if s.startswith("- "):
                flush()
                bp = self.doc.add_paragraph(style="Report Bullet")
                bp.add_run("•\t")
                bp.paragraph_format.tab_stops.add_tab_stop(Inches(0.5))
                add_runs(bp, self.reg.ref(s[2:]))
                i += 1; continue
            m = re.match(r"^(\d+)\.\s+(.*)", s)
            if m:
                flush()
                bp = self.doc.add_paragraph(style="Report Bullet")
                bp.paragraph_format.tab_stops.add_tab_stop(Inches(0.5))
                bp.add_run(f"{m.group(1)}.\t")
                add_runs(bp, self.reg.ref(m.group(2)))
                i += 1; continue
            if ln.startswith("  ") and not para_buf and i > 0 and lines[i - 1].strip().startswith("[[EQ"):
                cont = self.p(s); cont.paragraph_format.first_line_indent = Inches(0)
                i += 1; continue
            para_buf.append(ln); i += 1
        flush()

    def figure(self, path, label, caption, width):
        im = Image.open(path)
        w_px, h_px = im.size
        width = min(width, TEXT_W)
        height = width * h_px / w_px
        if height > 7.2:
            width = width * 7.2 / height
        para = self.doc.add_paragraph()
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        para.paragraph_format.space_before = Pt(6)
        para.paragraph_format.space_after = Pt(0)
        para.paragraph_format.line_spacing = 1.0
        keep_with_next(para)
        para.add_run().add_picture(str(path), width=Inches(width))
        num = self.reg.labels["fig:" + label]
        cap = self.doc.add_paragraph(style="Figure Caption")
        r = cap.add_run(num + ": "); r.bold = True
        cap.add_run(caption)
        self.reg.figs.append(f"{num}: {caption}")

    def table_caption(self, key, caption):
        num = self.reg.labels["tab:" + key]
        cap = self.doc.add_paragraph(style="Table Caption")
        r = cap.add_run(num + ": "); r.bold = True
        cap.add_run(caption)
        self.reg.tabs.append(f"{num}: {caption}")

    def equation(self, body, number):
        para = self.doc.add_paragraph()
        pf = para.paragraph_format
        pf.tab_stops.add_tab_stop(Inches(TEXT_W / 2), WD_TAB_ALIGNMENT.CENTER)
        pf.tab_stops.add_tab_stop(Inches(TEXT_W), WD_TAB_ALIGNMENT.RIGHT)
        pf.space_before = Pt(4)
        pf.space_after = Pt(8)
        para.add_run("\t")
        r = para.add_run(body); r.italic = True; r.font.size = Pt(11)
        para.add_run("\t" + number)

    def build(self):
        files = sorted((REP / "content").glob("*.md"))
        texts = {f.name[:2]: f.read_text() for f in files}
        chapters = [(int(k), texts[k]) for k in sorted(texts) if k not in ("00", "09")]
        self.reg.scan(chapters)
        self.toc = [(1, "ACKNOWLEDGEMENTS"), (1, "ABSTRACT"), (1, "LIST OF FIGURES"), (1, "LIST OF TABLES"),
                    (1, "LIST OF ABBREVIATIONS")]
        self.title_page()
        self.front_matter(texts["00"])
        for no, md in chapters:
            self.chapter(no, md)
        self.references(texts["09"])
        self.fill_tocs(self.toc)
        self.doc.core_properties.title = TITLE
        self.doc.core_properties.author = ", ".join(n for _, n in TEAM)
        self.doc.core_properties.subject = "Reinforcement Learning (24DS742) end-semester project report"
        self.doc.save(OUT)
        return OUT


if __name__ == "__main__":
    out = Builder().build()
    print("wrote", out)
