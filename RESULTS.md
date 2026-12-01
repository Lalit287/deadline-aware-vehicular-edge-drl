# Paper experiment results

All numbers are read from `drl-edge-tasks/results/paper/data/`, produced by `code/paper.py`.

**Setup:**
- **Tasks:** the 75 held-out test tasks.
- **Episodes:** 10 episodes of 60 s per arrival rate.
- **Learned agents:** 5 training seeds each; each test episode is averaged over the seeds.
- **Statistics:** 95% bootstrap confidence intervals. "Paired" means a difference on the same arrivals.
- **Headline load:** 50 tasks/s.

## A. Other DRL agents

The new agents use the same features, reward, per-task credit and training budget as ours.

| Agent | 10 | 25 | 50 | 75 | 100 tasks/s |
|---|---|---|---|---|---|
| Double DQN, server scoring (ours) | 82.1 | 79.1 | **72.9** | 65.9 | 57.1 |
| DQN, server scoring | 82.1 | 79.2 | **73.4** | 66.0 | 57.5 |
| DQN, one output per server (layout of Paknejad et al.) | 82.2 | 79.3 | 72.6 | 64.2 | 54.5 |
| PPO, server scoring | 81.7 | 77.3 | 70.0 | 63.3 | 55.6 |
| Earliest finish (best rule) | 80.8 | 74.8 | 66.1 | 58.7 | 50.0 |

**Paired differences at 50 tasks/s, Double DQN minus each:**

| Compared with | Difference (points) | 95% CI |
|---|---|---|
| DQN | −0.4 | [−0.5, −0.3] |
| One-output DQN | +0.3 | [+0.2, +0.4] |
| PPO | +3.0 | [+2.8, +3.1] |
| Earliest finish | +6.9 | [+6.7, +7.1] |

**Important for the paper's framing.** The "double" part of Double DQN does not matter here: plain DQN
is equal or very slightly better. The gain over the rules comes from the **formulation**:

- server scoring,
- deadline-aware features,
- per-task credit.

The same formulation also works with the other learners:
- **Every learned agent beats the best rule** at every load.
- **Server scoring vs one output per server:** server scoring is clearly better at high load (+1.7 points at
  75 tasks/s, +2.6 at 100). It also works for any number of servers without retraining the network shape.
- **PPO** trails the DQN agents by 1.5–3 points, but still beats every rule.

## B. Feature ablation (Double DQN, 5 seeds each, 50 tasks/s)

| Model | On time | Loss vs full model |
|---|---|---|
| Full model | 72.9% [72.4, 73.5] | — |
| Without load features | 72.6% [72.0, 73.2] | −0.3 [−0.5, −0.2] |
| Without finish-time estimates | 71.4% [70.8, 72.0] | −1.5 [−1.8, −1.4] |
| Without deadline features | **59.1%** [58.6, 59.7] | **−13.8** [−14.1, −13.5] |
| Earliest finish (rule) | 66.1% | |

- **Deadline features are essential.** These are the on-time flag, slack, remaining time and the
  siblings' progress. Without them the agent falls 7 points *below* the simple rule.
- **Finish-time estimates help a little.** The agent can partly rebuild them from raw quantities.
- **Load summaries add almost nothing.**

## C. Delayed server status (50 tasks/s)

On-time % when servers report their state only every T ms:

| Report period | 0 ms | 50 ms | 100 ms | 250 ms | 500 ms |
|---|---|---|---|---|---|
| Double DQN, trained on exact state | 72.9 | 72.9 | 72.4 | 69.9 | 63.8 |
| Double DQN, trained with 100 ms reports | 73.6 | 73.6 | 73.3 | 71.7 | 68.2 |
| Earliest finish | 66.1 | 66.5 | 66.9 | 65.0 | 58.7 |
| Earliest finish + triage | 66.0 | 66.4 | 66.8 | 65.0 | 58.8 |

- **The gain survives delay.** The DDQN's lead over earliest finish stays at +4.9 to +6.9 points even
  with 500 ms reports.
- **Training with delayed reports helps.** It adds +0.7 points at 0 ms and up to +4.4 points at 500 ms.

## D. Decision time per subtask

Median microseconds on one CPU core, Python/NumPy, at 50 tasks/s:

| Policy | Total (median) | Building features | Choosing | p99 |
|---|---|---|---|---|
| Earliest finish | 50 µs | 48 | 2 | 68 |
| Double DQN (ours) | 63 µs | 48 | 15 | 88 |
| DQN, one output per server | 57 µs | 48 | 9 | 72 |
| PPO | 62 µs | 47 | 15 | 82 |

The network adds about 13 µs per decision. Most of the time goes into building the server estimates,
which the rule needs too. Both are far below the 10–500 ms task deadlines.

**Training cost:** about 2–3 minutes per seed on one core (120 episodes of 30 s each).

## E. Reproducibility

Seeds 1–3 of the Double DQN, retrained in this copy, give **bit-identical** weights to the three
models reported in the UROP study.

## F. Five-fold cross-validation (proposed Double DQN against the rules)

`code/crossval.py`, with results in `drl-edge-tasks/results/crossval/data/`.

**Setup:**
- **Folds:** the 500 tasks are split into 5 folds of 100, and each fold is the test set once.
- **Training:** 325 tasks train the agent (5 seeds per fold), and 75 tasks choose the checkpoint.
- **Testing:** every task is tested exactly once.

On-time % pooled over all 500 tasks:

| Arrival rate | 10 | 25 | 50 | 75 | 100 tasks/s |
|---|---|---|---|---|---|
| Double DQN (ours) | 77.2 | 74.9 | **69.6** | 63.8 | 56.8 |
| Earliest finish | 76.1 | 71.3 | **63.4** | 57.2 | 50.6 |
| Paired gain (points) | +1.1 | +3.6 | **+6.1** [5.8, 6.5] | +6.6 | +6.2 |

- **Significance:** the gain is significant at every rate.
- **Per fold, at 50 tasks/s:** the gain ranges from +4.8 to +7.6 points, and each fold is significant on its own.
- **Fold difficulty:** the folds differ, with 73–84% of their tasks feasible on an idle system.

## G. Dataset statistics and feasibility check

- **Dataset statistics:** `code/dataset_stats.py` writes `results/paper/data/dataset-stats.csv`, which feeds Table I of the paper.
- **Feasibility ceiling:** `code/check_feasibility_bound.py` enumerates every placement of every task. It confirms that the greedy feasibility label is exact: 78.8% of all tasks and 84.0% of the original test split can meet their deadline at all.
