@@ABSTRACT
Physical rehabilitation depends on choosing an exercise intensity that challenges a patient without overloading them, and on adjusting that choice as the patient changes. This project investigates whether reinforcement learning (RL) can learn such personalised intensity decisions in a way that is safe and explainable. Movement data come from the KIMORE dataset, which contains Kinect skeleton recordings and clinical scores for 78 subjects (healthy controls and people with back pain, Parkinson's disease or stroke) performing five rehabilitation exercises. After cleaning, 380 recordings from 77 subjects were used with a subject-level train/validation/test split. For each recording we extract range of motion, speed, smoothness, repetition consistency and symmetry, together with a within-session fatigue index measured from the decline of movement quality across repetitions. Because KIMORE contains no longitudinal treatment trajectories, a simulated patient environment was built in Gymnasium: every episode starts from a real recording and its real clinical score, the patient's fatigue susceptibility is calibrated from the data, and the response to each session is synthetic. Q-learning, SARSA and a Double DQN choose among rest, low, medium, high and repeat; a safety filter enforces three rules (fatigue limit, low-score cap, gradual progression), and an explanation module reports action values, the state features that drive each decision, counterfactuals and safety overrides. On profiles from unseen test subjects, the learned policies reach 85–92% of the return of a model-aware reference and clearly outperform fixed-intensity and rule-based baselines (paired Wilcoxon p < 0.001). A safety audit shows that the learned policies propose no rule-breaking actions even when the filter is removed, whereas the baselines do; robustness tests under 14 shifted simulators, a partial-observability study and quantitative faithfulness checks of the explanations expose both strengths and limits. The work is a simulation-based research prototype; no clinical benefit is claimed.

**Keywords:** reinforcement learning, personalised rehabilitation, explainable AI, safe RL, KIMORE, Q-learning, SARSA, DQN.

@@ABBREVIATIONS
| Abbreviation | Meaning |
|---|---|
| AUC | Area under the ROC curve |
| CG | Control group (healthy subjects in KIMORE) |
| DQN | Deep Q-Network |
| GPP | Group with pain and postural disorders (patients in KIMORE) |
| KIMORE | KInematic assessment of MOvement and clinical scores for Remote monitoring of physical rEhabilitation |
| LDLJ | Log dimensionless jerk |
| MAE | Mean absolute error |
| MDP | Markov decision process |
| POMDP | Partially observable Markov decision process |
| RL | Reinforcement learning |
| ROM | Range of motion |
| SARSA | State–action–reward–state–action |
| TS | Total clinical score in KIMORE |
| XAI / XRL | Explainable AI / explainable reinforcement learning |
