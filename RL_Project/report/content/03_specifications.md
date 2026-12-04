@@CHAPTER 3 | SYSTEM SPECIFICATIONS

## 3.1 Software requirements

The system is written in Python and runs on any operating system that supports the packages in {tab:software}; the exact versions used for the results are pinned in requirements.txt. The key libraries are Gymnasium [24] for the environment interface, PyTorch [25] for the DQN and scikit-learn [26] for feature validation.

[[DATATABLE software | Software packages and versions]]

## 3.2 Hardware requirements

No GPU, depth camera or rehabilitation device is needed, because the system works with recorded data and simulation. A Kinect v2 sensor [6] would be needed only to record new patients.

[[TABLE hardware | Hardware used and minimum requirements]]
| Component | Machine used for the results | Minimum recommended |
|---|---|---|
| Processor | Apple M5, 10 cores | Any 64-bit dual-core CPU |
| Memory | 16 GB | 8 GB |
| GPU | Not used | Not required |
| Storage | About 16 GB (7 GB archives, 7.5 GB extracted data incl. depth video, 1.4 GB Python environment) | 20 GB free |
| Operating system | macOS 27 | macOS, Linux or Windows with Python 3.11+ |
| Full experiment run | 622 s | Under 30 minutes |

## 3.3 Data requirements

The system needs the KIMORE dataset in its original zip archives. {tab:kimore} summarises the data after cleaning. Ten recordings were excluded: seven had no clinical score (all five exercises of E_ID17, plus B_ID8 Es4 and E_ID8 Es2, which also lack position data) and three had no position data. The split is made by subject, so no person appears in more than one split.

[[TABLE kimore | KIMORE data used in this project]]
| Item | Value |
|---|---|
| Subjects | 78 (Expert 17, NotExpert 27, BackPain 8, Parkinson 16, Stroke 10) |
| Exercises | Es1 arm lifting, Es2 lateral trunk tilt, Es3 trunk rotation, Es4 pelvis rotation, Es5 squatting |
| Usable recordings | 380 of 390, from 77 subjects |
| Skeleton format | 25 joints × (x, y, z) at about 30 Hz |
| Label | Clinical total score TS (0–50), used as TS_norm = TS / 50 |
| Subject-level split | train 55, validation 11, test 11 subjects |
| Simulated patient profiles | train 271, validation 54, test 55 recordings |

## 3.4 Functional requirements

- **FR1 Data preparation:** extract, clean and split the KIMORE recordings and attach clinical scores.
- **FR2 Features:** compute five movement features and a fatigue index per recording as training-referenced percentiles.
- **FR3 Simulation:** provide a Gymnasium environment whose episodes start from real recordings and simulate 20 sessions.
- **FR4 Learning:** train Q-learning, SARSA and DQN with and without the safety filter over several seeds.
- **FR5 Safety:** check every proposed action against the rules and replace rule-breaking actions.
- **FR6 Explanation:** report action values, a state summary, counterfactuals and any safety override for every recommendation.
- **FR7 Evaluation:** evaluate all policies and baselines on test subjects with statistical tests.
- **FR8 Presentation:** write all results to disk and provide an interactive dashboard with a live simulator.

## 3.5 Non-functional requirements

- **Reproducibility:** every random process is seeded and all versions are pinned; reruns give identical numbers.
- **Separation of real and synthetic data:** simulated outcomes are labelled as such in every output.
- **No leakage:** percentiles, feature orientation, fatigue calibration and supervised models use only training subjects.
- **Performance:** the full study runs in about ten minutes on a laptop CPU.
- **Testability and interpretability:** core behaviour is covered by automated tests, and every recommendation can be explained.
