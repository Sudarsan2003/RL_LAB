# Reinforcement Learning Laboratory

**Name:** ALVN Manikantha Sudarshan
**Roll No:** BL.SC.P2CSE25001

---

# Lab 1 — Exploring Reinforcement Learning Environments using Gymnasium

## Questions / Tasks

1. How do you set up Gymnasium and verify the installation?
2. How do you create and initialize the `CartPole-v1` environment?
3. What are the observation and action spaces?
4. How does a random agent interact with the environment?

The submitted Lab 1 focuses on environment setup, `CartPole-v1`, observation/action spaces, and execution of a random agent.

## Results

* Environment: **CartPole-v1**
* Action Space: **2 actions**
* Agent: **Random Agent**
* Total Steps: **29**
* Cumulative Reward: **29.0**
* Episode Status: **Finished**

The random agent selected an action at every step until the episode terminated.

## Conclusion

The experiment demonstrated how to configure Gymnasium, create an RL environment, examine observation and action spaces, and execute a random agent. The random agent completed one episode in **29 steps with a cumulative reward of 29.0**.

---

# Lab 2 — Interactive Tic-Tac-Toe using Reinforcement Learning

## Questions

1. Who is the learning agent?
2. What is the environment?
3. How is the game state represented?
4. What actions are available?
5. When does the agent receive a positive reward?
6. Which RL approach is used?
7. Is the agent trained using labelled data?
8. How does RL differ from supervised learning in this example?
9. How does play quality change with more training?
10. At approximately how many episodes does intelligent decision-making begin?
11. When does learning appear to converge?
12. Why does the win percentage improve with additional training?
13. Why do most games become draws after sufficient training?
14. What happens when the number of training episodes is too small?

The submitted document identifies the agents as X and O, the 3×3 board as the environment, and value-function-based self-play as the learning approach.

## Results

| Episodes |     Win |   Loss |   Draw | Observation                                 |
| -------: | ------: | -----: | -----: | ------------------------------------------- |
|      100 |     30% |    55% |    15% | Random moves and frequent losses            |
|      500 |     45% |    35% |    20% | Begins blocking and making better decisions |
|    1,000 |     60% |    20% |    20% | More strategic centre/corner selection      |
|    5,000 |     80% |     8% |    12% | Confident play and consistent blocking      |
|   10,000 | **90%** | **3%** | **7%** | Near-optimal gameplay                       |

The submitted observations state that intelligent decisions begin around **500–1,000 episodes**, while learning appears to converge around **5,000–10,000 episodes**.

## Conclusion

The agents learned through repeated self-play without labelled data. As the number of training episodes increased, the agents made better strategic decisions, blocked the opponent more effectively, and reduced mistakes. At **10,000 episodes**, the recorded performance reached **90% wins and 3% losses**, demonstrating near-optimal gameplay.

---

# Lab 3 — GridWorld: Policy Evaluation and Value Iteration

## Questions

1. What is a state in GridWorld?
2. What actions can the agent perform?
3. What is the purpose of Policy Evaluation?
4. How does Value Iteration differ from Policy Evaluation?
5. What is the Bellman Optimality Equation?
6. Which policy reached the goal using the fewest steps?
7. Why is the optimal policy superior to a random policy?
8. How would obstacles affect the optimal path?

These are the analysis questions included in the submitted GridWorld document.

## Results

### Policy Evaluation

| Iteration | Maximum Change | Status        |
| --------: | -------------: | ------------- |
|         1 |           1.00 | Not Converged |
|         2 |           0.90 | Not Converged |
|         3 |           0.00 | **Converged** |
|         4 |           0.00 | Converged     |
|         5 |           0.00 | Converged     |

Policy Evaluation converged by the **3rd iteration**.

### Value Iteration

| State | Optimal Action | State Value |
| ----- | -------------- | ----------: |
| S1    | DOWN           |        -1.9 |
| S2    | DOWN           |        -1.0 |
| S3    | LEFT           |        -1.9 |
| S4    | RIGHT          |        -1.0 |
| S5    | Terminal       |         0.0 |

### Policy Comparison

| Policy    | Path                 | Steps | Reward | Goal |
| --------- | -------------------- | ----: | -----: | ---- |
| Random    | Recorded random path |     9 |     -9 | Yes  |
| Evaluated | S1 → S2 → S5         |     2 |     -2 | Yes  |
| Optimal   | S1 → S4 → S5         |     2 |     -2 | Yes  |

## Conclusion

Policy Evaluation determined state values for a fixed policy and converged by the **third iteration**. Value Iteration considered available actions to determine the optimal values and policy. The Random Policy required **9 steps and a reward of -9**, while both the Evaluated and Optimal Policies reached the goal in **2 steps with a reward of -2**. This shows that goal-directed policies are more efficient than random action selection.
