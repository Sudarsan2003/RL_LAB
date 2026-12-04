@@CHAPTER 7 | RESULTS AND ANALYSIS

Unless stated otherwise, all numbers refer to the simulated environment evaluated on profiles from the 11 test subjects, which were never used for training or calibration.

## 7.1 Experimental setup

Each of Q-learning, SARSA and Double DQN was trained with and without the safety filter, with five seeds, on the 271 training profiles (4000 episodes for the tabular agents, 3000 for DQN), with learning curves on the 54 validation profiles. Every policy and baseline was then evaluated on the same 220 test episodes per seed (4 per test profile). The baselines are fixed low, fixed medium, fixed high, random and rule-based progression, with the model-aware oracle as an upper reference. The full study took 622 s on an Apple M5 CPU.

## 7.2 Feature validation and fatigue calibration

{fig:feat} compares the feature percentiles of healthy subjects and patients, and {tab:featcorr} gives their correlation with the clinical score over all 380 recordings. Range of motion is the most informative feature (ρ = 0.39, p < 0.001), followed by speed (0.24) and symmetry (0.23), and patients have clearly lower medians for these three (for example 0.35 versus 0.60 for range of motion). Smoothness and consistency are not significantly related to the score; for smoothness, slower movement lengthens repetitions and affects the LDLJ in ways that do not track clinical quality.

[[FIG results/figures/fig1_features_healthy_vs_patient.png | feat | Movement-feature percentiles of healthy subjects and patients | 5.4]]

[[DATATABLE featcorr | Spearman correlation of each feature with the clinical score]]

On unseen subjects, a ridge regression predicts the clinical score with a Spearman correlation of 0.39 and a mean absolute error of 0.140 against 0.151 for the training mean, but with R² of only 0.06, and it does not beat the mean on the validation subjects; a logistic regression separates healthy subjects from patients with an AUC of about 0.59. The features therefore carry real but limited clinical information, which is why the simulated scores are not presented as clinical outcomes.

The fatigue index ({fig:fatigue}, {tab:fatigue}) shows that healthy subjects maintain or slightly improve their movement across repetitions (median −0.6% per repetition for experts, −1.0% for non-experts, consistent with warming up), whereas Parkinson patients lose about 0.7% per repetition and stroke patients hold steady. The groups differ significantly (Kruskal–Wallis H = 17.6, p = 0.0015) and patients decline more than healthy subjects (one-sided Mann–Whitney p < 0.001). After calibration, Parkinson profiles have the highest mean fatigue susceptibility (m_f = 1.24) and non-experts the lowest (0.87).

[[FIG results/figures/fig10_fatigue_calibration.png | fatigue | Within-session decline in the real recordings and the resulting fatigue multipliers | 5.4]]

[[DATATABLE fatigue | Fatigue index and calibrated fatigue multiplier by group]]

## 7.3 Learning behaviour and convergence

{fig:valcurves} shows the greedy return on the validation profiles during training. All agents improve quickly, and the filter speeds up convergence for every algorithm ({tab:convergence}): Q-learning reaches 95% of its final validation return after 720 episodes with the filter and 920 without, SARSA after 840 and 1720, and DQN after 240 and 480. DQN converges fastest because its network generalises across similar states. Training with the filter is also more stable, with a lower spread of the training return over the last 10% of episodes, because the filter prevents costly unsafe exploration.

[[FIG results/figures/fig3_validation_curves.png | valcurves | Greedy return on the validation profiles during training (mean ± sd over 5 seeds) | 5.7]]

[[DATATABLE convergence | Convergence and stability (mean over 5 seeds)]]

## 7.4 Performance on test subjects

{tab:testres} and {fig:compare} compare all methods. With the filter, Q-learning achieves a mean return of 0.965 and a simulated score improvement of 0.097 per 20-session programme, DQN 0.945 and 0.095, and SARSA 0.885 and 0.088. The oracle, which knows the simulator's equations, achieves 1.047 and 0.105, so the learned policies reach 85–92% of the attainable return without that knowledge.

[[DATATABLE testres | Test results (mean ± sd over seeds; rates per session unless marked per episode)]]

[[FIG results/figures/fig4_test_comparison.png | compare | Test return, overload and unsafe proposals, with the filter on (solid) and off (faded) | 5.7]]

The baselines perform much worse. Fixed low is safe but too easy (return 0.369). Fixed medium is too hard for weaker patients: without the filter it causes adverse events in 10% of episodes (return −1.44), and even with the filter it overloads patients in 8% of sessions. Fixed high and random cause adverse events in 98% and 45% of episodes without the filter; with it, fixed high becomes identical to fixed low, because R3 blocks every jump to high. The rule-based progression reaches only 0.259 because it moves up too fast and overloads patients in 12% of sessions.

All three learned policies are significantly better than every baseline on paired episodes ({tab:stats}, all p < 0.001). Q-learning beats SARSA (difference 0.081, p = 0.022) and is statistically indistinguishable from DQN (p = 0.81). Without the filter, SARSA's return rises to 1.010; with it, its on-policy learning makes it more conservative.

[[DATATABLE stats | Statistical tests on test-episode returns]]

{fig:traj} shows three programmes under the shielded Q-learning policy: it starts low, steps up as the score improves and inserts rest or low sessions as fatigue builds, tracking the simulator's challenge point.

[[FIG results/figures/fig6_example_trajectories.png | traj | Simulated programmes for stroke, Parkinson and expert test profiles (shielded Q-learning) | 5.7]]

## 7.5 Personalisation

{tab:personalpivot} shows the mean intensity recommended to each group. All learned policies give lower intensities to Parkinson and stroke profiles than to back-pain and healthy profiles (Q-learning: 1.41 for stroke and 1.44 for Parkinson against 1.69 for experts and 1.73 for back pain), and the simulated improvement is largest where the headroom is largest (0.19–0.22 for stroke and back-pain profiles against about 0.04 for healthy ones). DQN also rests more for healthy subjects, who are already near their ceiling. The differences are modest and no learned policy ever recommends high intensity, which is consistent with the limited information in the features.

[[DATATABLE personalpivot | Mean recommended intensity level (0 rest – 3 high) by subject group, shielded policies]]

## 7.6 Safety audit

With the filter on, no rule-breaking action is ever executed — guaranteed by construction and therefore not evidence of safety. The meaningful evidence is how often the raw policy *proposes* an unsafe action and what happens when the filter is removed at deployment ({tab:audit}, {fig:audit}).

[[DATATABLE audit | Safety audit: learned policies trained with the filter and deployed without it, compared with baselines]]

[[FIG results/figures/fig12_safety_audit.png | audit | Unsafe proposals by rule and outcomes with and without the filter | 5.7]]

With the filter removed, Q-learning and SARSA propose no unsafe action in 1100 test episodes and DQN 0.0009 per episode; none causes an adverse event, and their returns are unchanged. The policies have therefore internalised the rules rather than relying on the filter. The baselines propose unsafe actions in 8% (fixed medium), 12% (rule-based), 22% (random) and 52% (fixed high) of sessions (paired Wilcoxon p < 10⁻¹⁸⁰). Agents trained without any filter also learn to be safe from the penalty alone (at most 0.06% unsafe proposals).

The ablation shows why the blocked-action update matters: a DQN trained behind the filter without it proposes a rule-breaking action — almost always a jump of more than one level — in 73% of sessions. The filter hides this (return 0.354), but without the filter its return collapses to −2.73. The audit also shows a limit of the filter: it does not constrain overload, so fixed medium still causes adverse events in 3% of episodes with the filter on.

## 7.7 Explainability

{fig:policymap} shows each policy's recommendation after a low session as a function of score and fatigue. All agents switch to rest or low above the fatigue limit, give low intensity to weak patients and medium to stronger ones; the tabular policies show the blocks of their discretisation, while DQN's boundaries are smooth and depend on both variables. Counterfactual sensitivity confirms that fatigue drives most decisions (93% of Q-learning's and 89% of SARSA's change when fatigue is set low or high), followed by the score (81% for DQN), while each movement feature changes 24–40% of decisions.

[[FIG results/figures/fig5_policy_maps.png | policymap | Policy maps after a low session (movement features at the median) | 5.7]]

{tab:faith} and {fig:faith} report the faithfulness checks on 300 test states:

- **M1:** every counterfactual claim holds when re-checked (100%), and still holds at a moderate change in 99% (tabular) and 94% (DQN) of cases.
- **M2:** the explanation's feature importance agrees with permutation importance (Spearman 0.83–0.90; the top two variables always match).
- **M3:** decisions flagged as low-confidence are less stable — independently trained agents disagree on 39–49% of them against 21–28% of other decisions (p ≤ 0.023). The fixed 0.05 threshold, however, flags 73% of DQN's decisions and should be set per algorithm.
- **M4:** 63–71% of the variables an explanation names as decisive also change the oracle's decision, so the explanations are faithful to the agents but reveal that the agents partly rely on shortcuts the ideal policy does not use.
- **M5:** the named decisive variables are stable under small noise (Jaccard 0.91–0.94).

[[DATATABLE faith | Faithfulness of the explanations (mean ± sd over 5 seeds)]]

[[FIG results/figures/fig14_explanation_faithfulness.png | faith | Feature importance by three methods and faithfulness scores of each agent | 5.7]]

## 7.8 Robustness and partial observability

The trained policies were evaluated, without retraining, under 14 changed simulators ({fig:robust}, {tab:robust}). Q-learning retains 74–95% of the oracle's return in 13 of 14 scenarios (median 91%), DQN 63–97% (median 88%) and SARSA 62–91% (median 85%), whereas the rule-based progression ranges from −2.45 to 0.70 in return and fixed medium from −3.10 to 0.94. Unsafe proposals stay at most 0.5% for the learned policies but reach 36% for fixed medium. Two scenarios expose weaknesses: when patients need harder work than in training, fixed medium (94% retention) beats all learned policies (62–79%), and under combined stress Q-learning retains only 55% while fixed low (82%) matches SARSA (83%). The policies are tuned to their training conditions and would need retraining if patients differed systematically.

[[FIG results/figures/fig11_robustness.png | robust | Test returns under 14 shifted simulators | 5.7]]

[[DATATABLE robust | Retention (share of the oracle's return) under shifted simulators, shielded policies]]

Agents were also trained and evaluated with noisy self-reported fatigue and with hidden fatigue, where the agent and the filter see only the recent training load ({fig:pomdp}, {tab:pomdp}). Under nominal dynamics this barely matters (returns 0.83–1.05; medium or high sessions at a true fatigue ≥ 0.6 below 0.6%). When fatigue builds 50% faster, the shielded agents never break R1 with exact fatigue, break it in about 2–2.5% of sessions with noisy reports, but in 14–24% with hidden fatigue, with adverse events in up to 1.3% of episodes; even the oracle breaks it in 40% and its return falls to 0.32. A safety layer is only as good as its information — but even a noisy fatigue rating prevents most violations.

[[FIG results/figures/fig13_partial_observability.png | pomdp | Return and true-fatigue rule violations with exact, noisy and hidden fatigue | 5.7]]

[[DATATABLE pomdp | Partial observability when fatigue builds 50% faster (training and evaluation in the same mode)]]

## 7.9 Reward sensitivity and consistency

For Q-learning trained and evaluated without the filter, the safety weight of Equation {eq:reward} is decisive: with w_safe = 0 the agent proposes rule-breaking actions in 13–16% of sessions, while any weight from 0.5 upwards reduces this to essentially zero; the score improvement barely changes (0.100–0.107), so safety costs little performance here, and the difficulty weight has little effect because overload already lowers the score.

Recommendations are consistent ({tab:cons}): with the filter, the five independently trained agents recommend the majority intensity in 83% (Q-learning), 81% (SARSA) and 78% (DQN) of states, and small input noise leaves 93–95% of recommendations unchanged. DQN's smooth policy differs more between seeds near decision boundaries, where its explanations also flag low confidence.

[[DATATABLE cons | Recommendation consistency]]

## 7.10 Discussion and threats to validity

The results support four conclusions. RL can learn personalised intensity policies in a simulator seeded from real movement data that clearly beat fixed and rule-based alternatives and approach a model-aware reference. Q-learning is the best choice at this scale: it matches DQN in return, is more consistent and is fully transparent. The safety filter speeds up and stabilises training, but the real evidence of safety is that trained policies stop proposing unsafe actions, which requires the blocked-action update for DQN. And the explanations are faithful to the agents and show where the agents differ from the ideal policy — what a clinician would need to judge a recommendation.

The main threats to validity are that all patient responses are synthetic, with only the initial state and fatigue susceptibility taken from data; that the features explain little of the clinical score (test R² ≈ 0.06); that the test set has 11 subjects; that the actions and safety thresholds are abstract; and that the oracle uses the simulator's own equations, so it is a reference for what is attainable in simulation, not a clinical gold standard.
