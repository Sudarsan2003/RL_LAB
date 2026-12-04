@@CHAPTER 1 | INTRODUCTION

## 1.1 Background

Physical rehabilitation restores or maintains movement ability through repeated exercise sessions whose type and intensity are set by a physiotherapist. The central difficulty is that patients differ: people with the same diagnosis respond differently to the same load, and each person changes during a programme as ability improves or fatigue accumulates. A programme that is too easy gives little benefit; one that is too hard causes fatigue, poor movement quality and risk of injury or drop-out.

Motor-learning research calls the best level of difficulty the *challenge point*: practice is most effective when it is slightly above what the learner can do comfortably [21]. Because the challenge point moves as the patient improves, a programme must be adapted continuously. Today this is done manually by therapists with limited time, and remote or home-based rehabilitation makes it harder still. Low-cost depth sensors such as the Microsoft Kinect can record body movement as three-dimensional joint positions (a *skeleton*); the KIMORE dataset [6] used here provides such recordings with expert clinical scores, which makes computer-supported decisions about a programme possible.

## 1.2 Reinforcement learning for sequential decisions

Reinforcement learning (RL) learns sequential decisions [27]. An *agent* observes the *state* of an environment, takes an *action*, receives a *reward* and learns a *policy* that maximises cumulative reward. Because it optimises long-term reward, RL can learn strategies such as "rest now so that a harder session is possible later" — the kind of decision a rehabilitation programme needs. RL has been applied to adaptive reaching exercises [1], robot-aided rehabilitation [4], treatment regimes for knee osteoarthritis [2], precision rehabilitation [3] and intensive care [17]. Surveys of RL in healthcare [7], [8], [18] warn, however, that reward-maximising agents can find unsafe shortcuts, that their decisions are hard to interpret and that evaluating them without exposing patients is difficult. Safety and explanation are therefore preconditions for clinical use.

## 1.3 Motivation and problem statement

Three observations motivate the project. Personalisation is needed but hard to do by hand, while differences between patients can be measured from movement data. Public datasets such as KIMORE record how people move, not how they respond to a sequence of treatment decisions, so learning a policy requires a simulator grounded in the data and honest about its assumptions. And a clinician will only trust a recommendation that respects explicit safety rules and can be explained.

The problem addressed is therefore: *to design, implement and evaluate a framework that derives patient-state features from real KIMORE skeleton data, uses them to seed a documented simulated patient environment, learns personalised exercise-intensity policies with Q-learning, SARSA and DQN, constrains them with predefined safety rules and explains each recommendation.* The system is a research prototype for decision support; it does not diagnose, prescribe or interact with patients.

## 1.4 Objectives

The seven objectives of the project synopsis, all of which were met, are:

1. **Dataset analysis:** load, clean and inspect the KIMORE skeleton, depth and clinical-score data.
2. **Feature extraction:** compute range of motion, speed, smoothness, consistency and symmetry.
3. **State and action design:** formulate a discrete-action RL problem over movement characteristics.
4. **Simulation:** build a simulated patient environment that keeps synthetic outcomes separate from real data.
5. **Algorithm comparison:** implement Q-learning and SARSA and compare them with DQN.
6. **Safety and explainability:** apply action constraints and explain decisions with state features and action values.
7. **Evaluation:** compare reward, convergence, consistency and safety against non-adaptive baselines.

Beyond these, the project calibrates the simulator's fatigue model from the data, audits safety with the filter removed, tests robustness under 14 alternative simulators and under partial observability, measures the faithfulness of the explanations, and provides 48 automated tests and an interactive dashboard.

## 1.5 Scope and limitations

All patient responses are simulated; only the starting state (movement features and clinical score) and each patient's relative fatigue susceptibility come from real data. The actions are abstract intensity levels and the safety rules are illustrative, not clinical guidelines. The features carry only modest clinical information (Section 7.2), the test set has 11 subjects, and no clinical validation was performed, so no clinical benefit is claimed.

## 1.6 Organisation of the report

Chapter 2 reviews the literature. Chapter 3 lists the requirements. Chapter 4 presents the system design and Chapter 5 its implementation. Chapter 6 describes testing, Chapter 7 the results, and Chapter 8 concludes with future work.
