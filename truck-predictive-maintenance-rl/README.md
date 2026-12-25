# Predictive Maintenance of Heavy Trucks with Reinforcement Learning

Decide **when to stop a truck** (operate / preventive maintenance / overhaul) by formulating fleet maintenance as a Markov Decision Process and solving it with **Value Iteration, Q-Learning and a Deep Q-Network written from scratch in NumPy**, then calibrating the model with **real telemetry from 1,500 Scania trucks**.

> Course project: *Selected Topics in Computer Science: Reinforcement Learning*.

![Policy comparison](images/fig_4.png)

## Why this matters
A roadside failure costs far more than the repair (towing, delays, customer penalties), while stopping trucks too often loses revenue. Reactive and calendar-based maintenance ignore the truck's actual condition and the upcoming route. Supervised "failure prediction" tells you *how likely* a failure is, but not *what to do about it*. RL optimizes the **sequence of decisions**.

## Key results
| Setting | Result |
|---|---|
| Tabular MDP (10 states) | Q-Learning (model-free) recovers **100%** of the optimal policy found by Value/Policy Iteration |
| Tabular MDP vs. reactive policy | Annual profit per truck **128 → 402 k MXN**, failures **3.98 → 1.28 / year** |
| Continuous sensors (DQN) | **467 k** vs **390 k** MXN for the best vibration-threshold rule (3 seeds, ±2.5) |
| Real Scania data | Risk model AUC **0.77** on unseen vehicles; failure probability grows monotonically with health level (Critical fails **30×** more than Healthy: 0.90% vs 0.03% per period) |
| Real Scania data, decisions | RL policy **808 k** vs **776 k** for a threshold rule on the supervised model; failures per 100 truck-years **5.9 vs 11.6** |

![Real-data comparison](images/fig_14.png)

## What is inside
- **Part 1–2 – MDP + Dynamic Programming:** Gymnasium-style environment, Value Iteration (398 iters) and Policy Iteration (4 iters), cross-validated.
- **Part 3–5 – Q-Learning:** ε-greedy with decay, Robbins–Monro learning rate, exploring starts, `terminated` vs `truncated`; comparison with industry policies and sensitivity to failure cost.
- **Part 6 – DQN from scratch:** MLP with manual backpropagation, Adam, Huber loss, gradient clipping, Experience Replay, target network, Double DQN; partially observable sensor environment.
- **Part 7 – Real telemetry:** survival-style data with censoring, importance weights for a balanced sample, logistic-regression health index (vehicle-level split), weighted-quantile health levels, bootstrap CIs, **trace-driven simulator**.

![Failure probability per health level](images/fig_11.png)

## Run it
```bash
git clone https://github.com/ValeriaHdzGcia/truck-predictive-maintenance-rl.git
cd truck-predictive-maintenance-rl
pip install -r requirements.txt
jupyter notebook notebooks/predictive_maintenance_rl.ipynb
```
Parts 1–6 need only NumPy and Matplotlib. Part 7 needs the Scania files (see [`data/README.md`](data/README.md)); set `DATA_DIR = "../data/"` in the configuration cell. Everything is seeded (`SEED = 42`). Number of trucks is configurable with `N_TRUCKS`.

## Limitations (honest)
- The dataset records **no maintenance events**, so the effect of preventive/overhaul is **assumed**.
- Costs and revenues are **illustrative**; compare policy ordering, not absolute values.
- Time and features are **anonymized**; one "period" is interpreted as one week.
- The simulator replays trajectories without intervention; after a maintenance action it jumps to another real truck at the resulting health level.
- Single-vehicle MDP; fleets with limited workshop capacity are future work.
- On real data the DQN (790 k) beats fixed rules but not tabular Value Iteration (808 k): with rare failures, sample efficiency matters more than representation power.

## Future work
Offline RL from maintenance logs, survival models (Weibull/Cox) for failure probability, recurrent/stacked observations, Prioritized/Dueling DQN, PPO for continuous actions, multi-truck fleet optimization.

## References
- Sutton & Barto, *Reinforcement Learning: An Introduction* (2018)
- Mnih et al., *Human-level control through deep RL*, Nature (2015)
- van Hasselt et al., *Deep RL with Double Q-learning* (2016)
- Lindgren et al., *SCANIA Component X Dataset*, arXiv:2401.15199 (2024)

## License
MIT
