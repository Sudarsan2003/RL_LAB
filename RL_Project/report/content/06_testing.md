@@CHAPTER 6 | SYSTEM TESTING

## 6.1 Testing strategy

Because an RL system's output depends on random training, the deterministic building blocks were tested precisely and learning was tested only through properties that hold for any seed. Four kinds of tests were used: *known-answer tests* (features on synthetic movements with known range, repetitions and decline; learning updates against hand calculations), *rule tests* at and around every safety threshold, *invariant tests* over many random episodes (observations stay in [0, 1], equal seeds give equal trajectories, the filter never passes a rule-breaking action, the reward equals its formula) and *data tests* (completeness of the feature table and no leakage between splits). The simulator is also checked with the official Gymnasium environment checker. The tests use pytest; run_tests.py runs them and writes a test report.

## 6.2 Unit test results

All 48 test cases pass and the suite runs in under three seconds. {tab:testsummary} summarises them by module and {tab:keytests} lists representative cases; the full list (TC01–TC48) is in results/test_report.md.

[[DATATABLE testsummary | Automated tests by module]]

[[TABLE keytests | Representative test cases]]
| Test case | Expected behaviour | Result |
|---|---|---|
| R1 boundary | fatigue 0.60 blocks medium/high; 0.59 does not | Pass |
| Repeat while fatigued | repeating high at fatigue 0.7 breaks R1 | Pass |
| Filter replacement | blocked high from low is replaced by medium, the best allowed action | Pass |
| Gymnasium compliance | environment passes the official checker | Pass |
| Determinism | the same seed gives the same trajectory and rewards | Pass |
| Reward formula | reward equals 10·Δscore − 2·overload − violations − adverse penalty | Pass |
| Fatigue observation | noisy observation leaves the dynamics unchanged | Pass |
| Repetition detection | five synthetic repetitions found with correct range of motion | Pass |
| Fatigue index | declining amplitudes give a positive index | Pass |
| No leakage | changing a test value changes no other percentile; no subject in two splits | Pass |
| Q-learning / SARSA update | updates match hand-calculated targets | Pass |
| Shield guarantee | random proposals never produce an executed violation | Pass |
| Explanations | every stated counterfactual is true | Pass |

## 6.3 Integration and system testing

run_experiments.py has a quick mode that runs every stage in under a minute; it was run after every change to confirm that all stages connect and all outputs are produced. The full study was rerun after each change to the simulator or agents; because all randomness is seeded, changes that should not affect behaviour (such as the Gymnasium seeding fix) produced identical numbers, confirming reproducibility. The data were validated independently: the median of five detected repetitions matches the KIMORE protocol, and the features were compared with clinical scores on unseen subjects (Section 7.2). The dashboard was tested by opening every tab, running full programmes for several profiles and policies, and manually choosing a high session right after rest: the filter blocked it under R3, executed low and recorded the block.

## 6.4 Defects found through testing and inspection

Four defects were found and fixed:

1. **SARSA crashed at the time limit**, because no next action was chosen when an episode was truncated. The next action is now chosen unless an adverse event ends the episode, so the learner also bootstraps correctly.
2. **DQN proposed blocked actions** in 73% of sessions behind the filter, because blocked actions never received a learning signal. The blocked-action update fixed this (Section 7.6).
3. **Angle wrapping:** the shoulder and hip lines lie near ±180° in camera coordinates and could jump by 360°; the rotation signals are now unwrapped.
4. **Gymnasium seeding:** the checker found that reset did not call the base-class reset with the seed; this was fixed without changing any result.
