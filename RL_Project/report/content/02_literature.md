@@CHAPTER 2 | LITERATURE REVIEW

This chapter reviews the RL methods used (Section 2.1), RL for rehabilitation and healthcare (Sections 2.2–2.3), safe and explainable RL (Sections 2.4–2.5) and movement-quality measurement (Section 2.6), and ends with a summary and the research gap.

## 2.1 Reinforcement learning methods

RL problems are formalised as Markov decision processes (MDPs) with states, actions, a transition function, a reward function and a discount factor γ [27]. The action-value function Q(s, a) is the expected discounted return of taking action a in state s and following the policy afterwards. **Q-learning** [10] moves Q(s, a) towards r + γ·max Q(s′, ·) and is *off-policy*: it learns the optimal policy while exploring. **SARSA** [11] uses r + γ·Q(s′, a′) with the action actually taken next and is *on-policy*, which makes it more cautious when exploration is costly. **Deep Q-Networks** [12] approximate Q with a neural network, stabilised by experience replay and a target network; **Double DQN** [13] reduces over-estimation by selecting the next action with the online network and evaluating it with the target network. All three are used here.

## 2.2 Reinforcement learning for rehabilitation

**Pelosi et al. (2024)** [1] used Q-learning to adapt the position of reaching targets in virtual-reality rehabilitation to the patient's kinematics, showing in simulation that tabular RL can keep difficulty appropriate for different patients. **Liu, Luo and He (2025)** [2] compared DDPG, DQN and batch-constrained Q-learning for knee-osteoarthritis rehabilitation using retrospective records — longitudinal data that KIMORE lacks. **Ye et al. (2025)** [3] proposed contextual model-based RL that adapts the timing, dosage and intensity of therapy and evaluated it on 150 synthetic patients, an approach close to this project's simulated population. **Molle et al. (2025)** [4] showed for robot-aided rehabilitation that reward design and exploration strongly affect online Q-learning, motivating the reward-sensitivity analysis in Section 7.9. **Berman et al. (2024)** [5] used RL to personalise EMG-driven musculoskeletal models, analogous to calibrating the simulator per patient here. **Meier, Ensari and Konigorski (2023)** [9] evaluated an online RL agent for exercise recommendations in simulated N-of-1 trials and argued that simulation must precede deployment.

## 2.3 Reinforcement learning in healthcare

**Yu et al. (2022)** [7] and **Liu et al. (2020)** [8] reviewed RL in healthcare and critical care and identified the same challenges: scarce interaction data, rewards that may not reflect clinical goals, safety during exploration and the difficulty of evaluating policies. **Komorowski et al. (2018)** [17] trained an "AI Clinician" for sepsis treatment from intensive-care records, and **Gottesman et al. (2019)** [18] responded with guidelines: policies can exploit artefacts of the data, evaluations must be interrogated and the features driving decisions must be inspected. This project follows these guidelines by documenting the simulator's assumptions, comparing with baselines and a model-aware reference, inspecting decision drivers and testing under changed conditions.

## 2.4 Safe reinforcement learning

**García and Fernández (2015)** [15] distinguished safe-RL methods that change the optimisation criterion (for example penalties) from methods that change exploration with external knowledge. **Alshiekh et al. (2018)** [14] introduced *shielding*: a monitor replaces unsafe actions proposed by the learner with safe ones, so the specification is never violated. This project uses both a reward penalty and a rule-based shield, plus a penalised update for blocked proposals. A consequence of shielding that motivated the safety audit in Section 7.6 is that zero executed violations is guaranteed by construction and says nothing about whether the policy itself is safe.

## 2.5 Explainable reinforcement learning

**Puiutta and Veith (2020)** [16] classified explainable RL by scope (one decision or the whole policy) and timing (intrinsic or post-hoc). **Madumal et al. (2020)** [19] generated "why" and "why not" explanations from counterfactuals and found that they improved users' understanding. This project combines local post-hoc explanations (action values, a state summary and counterfactuals) with global policy maps, and — following [18] — measures how faithful the explanations are.

## 2.6 Movement-quality measurement

**Capecci et al. (2019)** [6] released KIMORE: Kinect v2 RGB-D and skeleton recordings of five low-back-pain exercises (arm lifting, lateral trunk tilt, trunk rotation, pelvis rotation and squatting) for 78 subjects — 44 healthy controls (17 experts and 27 non-experts in the released folders) and 34 patients (8 low-back pain, 16 Parkinson's disease, 10 stroke) — with clinical total scores (0–50). **Balasubramanian et al. (2015)** [20] recommended the log dimensionless jerk (LDLJ) as a robust smoothness measure, and the Savitzky–Golay filter [22] smooths signals while preserving peaks; both are used here.

## 2.7 Summary and research gap

{tab:lit} summarises the most relevant studies.

[[TABLE lit | Summary of the reviewed literature]]
| Ref. | Study | Method | Relevance to this project |
|---|---|---|---|
| [1] | Pelosi et al., 2024 | Q-learning | Tabular RL adapts exercise difficulty |
| [2] | Liu, Luo & He, 2025 | DDPG, DQN, BCQ | Sequential rehabilitation decisions |
| [3] | Ye et al., 2025 | Model-based RL | Evaluation on synthetic patients |
| [4] | Molle et al., 2025 | Online Q-learning | Reward design matters |
| [6] | Capecci et al., 2019 | Dataset | Primary data source (KIMORE) |
| [9] | Meier et al., 2023 | Contextual bandit | Simulation before deployment |
| [14] | Alshiekh et al., 2018 | Shielding | Basis of the safety filter |
| [18] | Gottesman et al., 2019 | Guidelines | Inspect features, interrogate evaluation |
| [19] | Madumal et al., 2020 | Causal explanations | Counterfactual explanations |
| [20] | Balasubramanian et al., 2015 | Smoothness metrics | LDLJ feature |

The literature shows that RL can adapt rehabilitation difficulty [1], [4], optimise treatment sequences [2], [3] and be evaluated on simulated patients [3], [9], and it provides mechanisms for safety [14] and explanation [19]. Missing is a compact, reproducible framework that combines these elements on real movement data: a simulator seeded and partly calibrated from real recordings, tabular and deep RL compared under identical conditions, a safety layer whose effect is audited rather than assumed, and explanations whose faithfulness is measured. This project addresses that gap, with the limitation that patient responses are simulated.
