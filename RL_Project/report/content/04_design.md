@@CHAPTER 4 | SYSTEM DESIGN

## 4.1 System architecture

The system is organised in five layers ({fig:arch}), each depending only on the layers above it, so that every part can be developed and tested on its own. The **data layer** turns the raw KIMORE archives into cleaned skeletons, a manifest with clinical scores and a subject-level split. The **feature layer** computes and validates movement features and the fatigue index. The **learning layer** contains the simulator, the safety rules and filter, and the agents. The **evaluation layer** explains decisions, measures explanation faithfulness and runs all experiments. The **output layer** holds the results, the dashboard and the tests.

[[FIG report/figures/fig_architecture.png | arch | High-level system architecture | 4.6]]

## 4.2 High-level design

### 4.2.1 Agent–environment interaction

{fig:loop} shows one episode. A patient profile from a real recording provides the initial state. In each session the agent proposes an action, the safety filter passes or replaces it, and the environment executes it, updates the hidden patient state and returns a reward and the next state. The explanation module combines the action values, the state and the filter's decision into the recommendation shown to the user.

[[FIG report/figures/fig_interaction_loop.png | loop | Agent–environment interaction with the safety filter and the explanation module | 5.0]]

### 4.2.2 MDP formulation

One episode is a simulated programme of 20 sessions for one profile. The agent observes the seven state variables in {tab:state}, all scaled to [0, 1], and chooses one of the five actions in {tab:actions}, which are abstract intensity levels rather than clinical prescriptions.

[[TABLE state | State variables]]
| Variable | Source | Meaning |
|---|---|---|
| rom, speed, smoothness, consistency | Real, then simulated | Movement-feature percentiles |
| score | Real TS_norm, then simulated | Performance score |
| fatigue | Simulated (0 at start) | Accumulated fatigue |
| prev_level | Simulated | Previous session's intensity / 3 |

[[TABLE actions | Action space]]
| Action | rest | low | medium | high | repeat |
|---|---|---|---|---|---|
| Intensity I | 0.0 | 0.3 | 0.6 | 0.9 | previous session's |

The reward follows the synopsis — improvement minus difficulty and safety penalties — with a penalty for adverse events:

[[EQ r_t = 10 · Δscore_t − 2 · overload_t − 1 · n_violations,t − 2 · 1[adverse event] | reward]]

where overload is defined in Equation {eq:overload}. The discount factor is γ = 0.95; the sensitivity to the weights is analysed in Section 7.9.

## 4.3 Low-level design

### 4.3.1 Simulator transition model

At the start of an episode the simulator samples hidden parameters: a ceiling (the real score plus a group-dependent headroom, for example 0.05 for experts and 0.30 for stroke, times a random factor 0.6–1.4), a recovery rate (a group base rate times 0.7–1.3), per-feature rates and ceilings, and a fatigue susceptibility m_f calibrated from the recording (Section 5.2.3). These priors are assumptions. Each session it computes the patient's readiness and the challenge point I* [21], the intensity that best matches current ability:

[[EQ I* = 0.1 + 0.85 · (0.6 · score + 0.4 · mean(features) − 0.3 · fatigue) | challenge]]

[[EQ match = exp(−(I − I*)² / (2 · 0.12²)),   overload = max(0, I − I* − 0.2) | overload]]

[[EQ score_t+1 = score_t + rate · (ceiling − score_t) · match · (1 − fatigue_t) − 0.5 · overload + ε | score]]

[[EQ fatigue_t+1 = 0.6 · fatigue_t + 0.3 · m_f · I + 0.6 · overload   (rest: 0.5 · fatigue_t) | fatigue]]

with ε ~ N(0, 0.005²) and all values clipped to [0, 1]. The movement features move towards their ceilings with the gain and drop with overload. Overloading a patient whose fatigue exceeds 0.85 is an *adverse event* that ends the episode. The model thus rewards matching intensity to the patient, progressing as the patient improves and resting when fatigue builds. All constants are held in one parameter object so that they can be changed in the robustness study.

### 4.3.2 Class design

{fig:classes} shows the main classes. RehabEnv implements the Gymnasium interface and holds the profiles, the simulator parameters (SimParams), the reward weights and the safety rules. SafetyFilter wraps SafetyRules and replaces rule-breaking actions using the agent's values. TabularAgent implements Q-learning and SARSA; DQNAgent implements Double DQN; the baselines share the same interface without values. The explanation and faithfulness functions work with any agent.

[[FIG report/figures/fig_class_diagram.png | classes | Main classes and their relationships | 4.9]]

The tabular agents need a finite state: each movement feature is split at the median (2 bins), the score at 0.45, 0.65 and 0.85 (4 bins), fatigue at 0.3 and 0.6 (3 bins) and the previous level kept (4 values), giving 768 states. The score and fatigue boundaries coincide with the safety thresholds, so states the rules treat differently are never merged. DQN uses the continuous state directly.

### 4.3.3 Training step and safety filter

{fig:train} shows one training step. The agent proposes an ε-greedy action, the filter may replace it, the environment executes it and the agent updates the value of the executed action. When a proposal was blocked, the proposed action also receives an update with the same outcome minus the safety penalty ("shield with punishment"), so that the agent learns that blocked actions are bad; Section 7.6 shows why this matters. ε decreases linearly from 1.0 to 0.05 over the first 70% of episodes, and the target still bootstraps when the 20-session limit is reached, because the time limit is not part of the state.

[[FIG report/figures/fig_training_flow.png | train | One training step with the safety filter | 4.0]]

The safety rules are listed in {tab:rules} and the filter's logic in {fig:safety}. A blocked proposal is replaced by the allowed action with the highest value (low or rest for baselines without values); rest is always allowed. The thresholds are illustrative.

[[TABLE rules | Safety rules]]
| Rule | Condition on the observed state | Forbidden actions |
|---|---|---|
| R1 Fatigue limit | fatigue ≥ 0.6 | medium, high |
| R2 Low-score cap | score < 0.45 | high |
| R3 Gradual progression | — | increasing by more than one level |

[[FIG report/figures/fig_safety_flow.png | safety | Decision logic of the safety filter | 4.8]]

### 4.3.4 DQN and hyperparameters

The DQN maps the seven state values through two hidden layers of 64 ReLU units to five action values and is trained with the Huber loss, Adam and the Double DQN target [13]. {tab:hyper} lists the hyperparameters.

[[TABLE hyper | Hyperparameters]]
| Parameter | Q-learning / SARSA | DQN |
|---|---|---|
| Episodes | 4000 | 3000 |
| γ / learning rate | 0.95 / α = 0.1 | 0.95 / 10⁻³ (Adam) |
| Exploration | ε 1.0 → 0.05 over 70% | same |
| State | 768 discrete states | 7 continuous values, network 7–64–64–5 |
| Replay / batch | — | 50 000 / 64, start after 1000 transitions |
| Updates | every step | every 2 steps, target synced every 500 |
| Seeds | 0–4 | 0–4 |

### 4.3.5 Explanation module

Each recommendation is explained in four parts: (1) the value of the chosen action and its margin over the best allowed alternative, with margins below 0.05 flagged as low confidence; (2) a state summary with score and fatigue bands and features below or above the median; (3) counterfactuals, obtained by setting each variable to 0.1 and 0.9 and reporting every change that alters the recommendation; and (4) the safety outcome. Two global views summarise the policy: a policy map over score and fatigue, and the counterfactual sensitivity of each variable.

## 4.4 Design decisions

Simulation was chosen because KIMORE has no treatment trajectories for offline RL. Percentile features put exercises with different units on one scale without leaking test data. Tabular agents are transparent on a small state space, while DQN tests whether generalisation helps. A shield guarantees that no unsafe action is executed, and the penalty plus blocked-action update teaches the policy to be safe on its own. Model-agnostic explanations allow the three agents to be compared directly.
