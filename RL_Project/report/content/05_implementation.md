@@CHAPTER 5 | SYSTEM IMPLEMENTATION

## 5.1 Modules used with description

{tab:modules} lists the modules. All except the data pipeline belong to the rehab_rl package or the top-level scripts.

[[TABLE modules | Modules and their responsibilities]]
| Module | Responsibility |
|---|---|
| data_pipeline/ | Extract archives, index takes and scores, clean skeletons, split subjects, write a cleaning report |
| features.py | Movement signals, repetition segmentation, features, fatigue index, percentiles |
| feature_validation.py | Correlation, regression and classification against clinical scores |
| env.py | RehabEnv simulator, SimParams, profiles, fatigue calibration |
| safety.py | Safety rules R1–R3 and the safety filter |
| agents.py | Discretisation, Q-learning, SARSA, DQN, baselines, training loop |
| explain.py, faithfulness.py | Explanations, policy maps, faithfulness checks M1–M5 |
| run_experiments.py | All training, evaluation, statistics, robustness studies, figures and tables |
| tests/, run_tests.py | 48 automated tests and the test report |
| dashboard/app.py | Seven-tab Streamlit dashboard with a live simulator |

## 5.2 Data pipeline and feature extraction

### 5.2.1 Data cleaning

The pipeline extracts the KIMORE archives, indexes every recording with its clinical-score and demographic spreadsheets, cleans the skeletons and validates the output. Scores are matched by folder name because several spreadsheets carry a wrong subject identifier (for example, NE_ID2's files state E_ID1). Lines with no tracked joints are dropped, so time comes from timestamps. Where one line holds two skeletons (147 frames in 3 recordings), the body nearest the previous frame is kept; frames more than 0.5 m across the floor from the subject's main position and unstable runs under 30 frames at either end are dropped (947 frames in 13 recordings). Duplicate takes are removed and, where several genuine takes exist, the best-tracked one is kept. Positions are also stored centred on SpineBase and scaled by torso length.

### 5.2.2 Movement signals and repetitions

Each recording is resampled to 30 Hz, and an exercise-specific *primary signal* is built: wrist height above the shoulders (Es1), frontal trunk angle (Es2), transverse angle of the shoulder line (Es3) and of the hip line (Es4), unwrapped to avoid ±180° jumps, and pelvis height above the ankles (Es5). {fig:skel} shows an expert at the start and peak of each exercise.

[[FIG report/figures/fig_skeletons.png | skel | KIMORE skeletons of an expert at the start (grey) and peak (blue) of each exercise | 5.7]]

The signal is smoothed with a Savitzky–Golay filter (window 15, order 3) [22]. Repetitions are peaks on the side of the signal furthest from its median, with a prominence of at least 35% of the range of motion and at least 0.8 s apart; boundaries are troughs with at least 20% prominence ({fig:reps}). The median number of repetitions found is 5, matching the KIMORE protocol.

[[FIG report/figures/fig_repetitions.png | reps | Repetition segmentation for the arm-lifting exercise of stroke patient S_ID1 | 5.4]]

### 5.2.3 Features and fatigue index

Five features are computed: **range of motion** (95th minus 5th percentile of the signal), **speed** (mean absolute velocity), **smoothness** (mean log dimensionless jerk over repetitions [20], Equation {eq:ldlj}, where T is the duration, v_peak the peak speed and j the jerk), **consistency** (one minus the mean coefficient of variation of repetition amplitude and duration) and **symmetry** (the ratio of the smaller to the larger of the left/right or positive/negative excursions).

[[EQ LDLJ = −ln( (T³ / v_peak²) · ∫ j(t)² dt ) | ldlj]]

Each feature becomes a percentile within its exercise relative to training subjects. Percentiles are oriented: where a feature is clearly negatively correlated with the clinical score on training subjects (ρ < −0.1), it is inverted, so a higher percentile always means "more like high-scoring subjects"; this applied to 5 of 25 feature–exercise pairs, such as range of motion in pelvis rotation, where noisy hip tracking inflates patients' movement.

The fatigue index measures the decline *within* a real session: straight lines are fitted to the normalised amplitudes and peak speeds of successive repetitions, and their negative slopes are averaged. The index is shrunk halfway towards its group mean (five-repetition slopes are noisy), ranked against training recordings and mapped to the simulator's fatigue susceptibility:

[[EQ m_f = 0.6 + 0.8 · percentile(0.5 · own index + 0.5 · group mean) | mf]]

The data decide who fatigues faster; the range 0.6–1.4 is an assumption.

## 5.3 Simulated environment

RehabEnv subclasses gymnasium.Env with a seven-dimensional Box observation space and a Discrete(5) action space. reset samples a profile and the hidden parameters; step applies the equations of Section 4.3.1 and returns the observation, reward, a termination flag for adverse events, a truncation flag after 20 sessions and diagnostic information. Dynamics always use the true state, while the safety rules use only what is observable. Fatigue can be observed *exactly* (default), as a *noisy* self-report (Gaussian error, sd 0.15, from a separate random stream so dynamics are unchanged) or not at all (*hidden*, where only the recent training load is visible); these modes are used in Section 7.8.

## 5.4 Agents and shielded learning

The tabular agents store a 768 × 5 value table; DQN stores transitions in a 50 000-entry replay buffer and trains every second step on mini-batches of 64 towards the Double DQN target. Six baselines share the interface: fixed low, medium and high; random; a rule-based progression (rest when fatigue exceeds 0.5, step down if the score dropped, step up when fatigue is below 0.3); and a model-aware oracle that reads the simulator's challenge-point formula and is used only as a reference. Every proposed action passes through the safety filter; learning uses the executed action, and blocked proposals receive a penalised update:

[[CODE]]
proposed ← agent.act(s, ε)
executed, violated, overridden ← filter(s, proposed, Q(s))
r, s' ← env.step(executed)
agent.update(s, executed, r, s')                       # Q-learning, SARSA or DQN target
if overridden:
    agent.update(s, proposed, r − w_safe·|violated|, s')   # shield with punishment
[[/CODE]]

Without the last update, blocked actions' values are never corrected: harmless for tabular agents, whose untouched values stay at zero, but a neural network extrapolates arbitrary values and keeps proposing them. This was discovered through the safety audit and is reported as an ablation (Section 7.6).

## 5.5 Explanation module

The explain function returns the proposed and executed actions, the values, the margin, the counterfactuals and a text explanation. An actual output for the second session of Parkinson profile P_ID16 (shielded Q-learning):

[[QUOTE]]
Recommendation: MEDIUM. Estimated value 0.81, +0.44 vs the next-best allowed option (low, 0.37). State: score 0.74 (good); fatigue 0.12 (low); below-median speed, smoothness; above-median rom, consistency; previous session low. Intensity is stepped up from low to medium. The recommendation would change if: score were low → low; fatigue were high → rest. Safety layer: proposal satisfied all constraints.
[[/QUOTE]]

When the filter overrides a proposal, the explanation names the rule, for example "the agent proposed HIGH, which was blocked because intensity may increase by at most one level per session."

## 5.6 Experiment pipeline and metrics

run_experiments.py runs the complete study in 622 s: feature extraction and validation; training of the three agents with and without the filter over seeds 0–4, with greedy evaluation on validation profiles every 200 episodes; evaluation of every policy and baseline on the 55 test profiles (4 episodes each, identical for all methods); and the safety audit, faithfulness, robustness, partial-observability and reward-sensitivity studies. {tab:metrics} defines the main metrics. Learned policies are compared with baselines by the Wilcoxon signed-rank test [23] on 1100 paired episodes (220 per seed), and algorithms with each other by Welch's t-test on the five seed means.

[[TABLE metrics | Evaluation metrics]]
| Metric | Definition |
|---|---|
| Return / improvement | Episode reward sum / final minus initial simulated score |
| Convergence episode | First point where validation return reaches 95% of the way to its final value |
| Cross-seed agreement | Mean share of the 5 seeds recommending the modal intensity, over 1500 test states |
| Unsafe proposals | Share of sessions where the raw policy proposes a rule-breaking action |
| Overload / adverse rate | Share of sessions with overload / of episodes ending in an adverse event |
| Retention | Return as a share of the oracle's return in the same scenario |

## 5.7 Dashboard

The Streamlit dashboard has seven tabs (Overview, Data & features, Patient simulator, Results, Safety audit, Explainability, Robustness) and runs the saved agents live. In the Patient simulator ({fig:dash}), the user picks a test profile, a policy and whether the safety layer is on, then steps through the 20 sessions; each recommendation is shown with its explanation and action values, and the user can override the agent to see the safety layer react. The Explainability tab draws policy maps and explains any state set with sliders.

[[FIG report/figures/fig_dash_simulator.jpg | dash | Dashboard patient simulator after a completed 20-session programme | 5.3]]

The whole project is reproduced with:

[[CODE]]
.venv/bin/pip install -r requirements.txt
.venv/bin/python run_experiments.py        # all experiments
.venv/bin/python run_tests.py              # 48 tests and the test report
.venv/bin/streamlit run dashboard/app.py   # dashboard
[[/CODE]]
