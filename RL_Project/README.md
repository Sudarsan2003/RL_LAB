# Explainable RL for Personalized Rehabilitation

Semester project, Reinforcement Learning (24DS742), Amrita School of Computing, Bengaluru.
Team: A.L.V.N. Manikantha Sudarshan (BL.SC.P2CSE25001), Seera Tarun Raj (BL.SC.P2CSE25017).
Guide: Dr. Bharath K P.

Q-learning, SARSA and DQN agents recommend rehabilitation session intensities for simulated
patients seeded from real KIMORE movement recordings, with a safety filter and explanations.
All patient responses are simulated; this is a research prototype, not a clinical tool.

## 1. Set up (once)

Needs Python 3.11 or newer.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## 2. Add the KIMORE data

Download KIMORE (Capecci et al., 2019) and put its zip archives in `KiMoRe/`
(for example `CG-…-001.zip`, `CG-…-002.zip`, `CG-…-003.zip`, `GPP-…-001.zip`). Then build the dataset:

```bash
.venv/bin/python data_pipeline/run_pipeline.py
```

This extracts the archives to `data/raw/KIMORE/`, cleans the skeleton recordings and writes
`data/processed/` (one `.npz` per subject and exercise, `manifest.csv`, the subject split and a
cleaning report). Only the joint-position, timestamp and orientation CSVs and the score spreadsheets
are read; the depth videos are not used.

## 3. Run everything

```bash
.venv/bin/python run_experiments.py          # all experiments, about 10 minutes; add --quick for a 1-minute smoke test
.venv/bin/python run_tests.py                # 48 automated tests -> results/test_report.md
.venv/bin/streamlit run dashboard/app.py     # dashboard at http://localhost:8501
```

`run_experiments.py` writes all tables, figures and trained models to `results/`
(`results/results.md` summarises every result). The dashboard reads `results/`.

## 4. Optional: rebuild the report and presentation

```bash
.venv/bin/python report/make_diagrams.py       # design diagrams -> report/figures/
.venv/bin/python report/build_report.py        # -> report/RL_Project_Report.docx
.venv/bin/python presentation/build_deck.py    # -> presentation/RL_TEAM_6_Final.pptx
.venv/bin/python presentation/make_flow_pdf.py # -> presentation/Presentation_Flow_Guide.pdf (macOS fonts)
.venv/bin/python presentation/make_steps_pdf.py
```

These need `results/` from step 3. The two PDF scripts use Arial from `/System/Library/Fonts/Supplemental/`
(macOS); change the font path on other systems.

## Code layout

| Path | What it does |
|---|---|
| `data_pipeline/` | Steps 1–4: unzip, index, clean and validate the KIMORE recordings |
| `rehab_rl/features.py` | Movement features (ROM, speed, smoothness, consistency, symmetry) and fatigue index |
| `rehab_rl/feature_validation.py` | Checks the features against clinical scores on unseen subjects |
| `rehab_rl/env.py` | Gymnasium simulated-patient environment and fatigue calibration |
| `rehab_rl/safety.py` | Safety rules R1–R3 and the safety filter |
| `rehab_rl/agents.py` | Q-learning, SARSA, DQN, baselines and the training loop |
| `rehab_rl/explain.py` | Per-decision explanations, counterfactuals and policy maps |
| `rehab_rl/faithfulness.py` | Faithfulness checks M1–M5 of the explanations |
| `rehab_rl/models.py` | Saves and loads trained agents for the dashboard |
| `run_experiments.py` | Training, evaluation, statistics, safety audit, robustness, figures, tables |
| `run_tests.py`, `tests/` | 48 pytest tests and the test report |
| `dashboard/app.py` | Seven-tab Streamlit dashboard with a live patient simulator |
| `report/`, `presentation/` | Scripts and sources for the report and slides |

## Data cleaning rules

- Blank lines (nothing tracked) are dropped; time comes from timestamps, not frame indices.
- Two bodies in one frame: the body nearest the previous frame is kept.
- Frames more than 0.5 m across the floor from the subject's main position are dropped, as are unstable runs under 30 frames at either end.
- Exact duplicate takes are removed; when several genuine takes exist, the best-tracked one is kept.
- Scores are matched by folder name, because some score files carry the wrong subject ID.
- Excluded: the `Es6` folders and recordings without position data or clinical scores (380 of 390 recordings are usable).
