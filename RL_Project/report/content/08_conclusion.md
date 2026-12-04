@@CHAPTER 8 | CONCLUSION AND FUTURE SCOPE

## 8.1 Conclusion

This project investigated whether reinforcement learning can learn personalised, safe and explainable exercise-intensity decisions for rehabilitation using the KIMORE dataset. Because KIMORE records movement rather than responses to treatment sequences, a simulated patient environment was built whose starting states come from real recordings and clinical scores and whose fatigue model is calibrated from the data. All seven objectives of the synopsis were achieved.

The pipeline produced 380 cleaned recordings from 77 subjects with a subject-level split. Range of motion, speed and symmetry are significantly related to the clinical score, though together they predict it only weakly, and a within-session fatigue index showed that patients, particularly those with Parkinson's disease, lose movement quality across repetitions while healthy subjects do not. Q-learning, SARSA and Double DQN all clearly outperformed fixed and rule-based baselines on test-subject profiles and reached 85–92% of the return of a model-aware reference, with Q-learning offering the best balance of performance, consistency and transparency. The safety filter made training faster and more stable, and the trained policies proposed no rule-breaking actions even with the filter removed — provided that blocked proposals receive a learning signal, which proved essential for DQN. The explanations were shown to be faithful to the agents and stable.

The studies also exposed limits: the policies are robust to most single changes of the simulator but not to all combined ones, they become unsafe when fatigue cannot be observed (although a noisy fatigue rating restores most safety), and their personalisation is modest. The project demonstrates the feasibility of safe and explainable RL decision support for rehabilitation in simulation; no clinical benefit is claimed.

## 8.2 Future scope

- **Validated patient-response models:** longitudinal rehabilitation data would allow the simulator to be fitted rather than assumed, or offline RL [2] to be applied directly.
- **Better features:** joint angles, trunk-compensation measures, exercise-specific models and KIMORE's published features [6] could make the state more informative.
- **Richer actions and observations:** choosing the exercise, repetitions and rest as well as intensity, and adding exertion ratings or heart rate with agents designed for partial observability.
- **Constrained RL and adaptation:** Lagrangian constrained methods with constraints on overload, and online adaptation to patients who differ from the training population.
- **Clinical evaluation:** per-algorithm confidence thresholds, user studies of the explanations with physiotherapists and, eventually, ethically approved prospective evaluation with the system acting only as decision support.
