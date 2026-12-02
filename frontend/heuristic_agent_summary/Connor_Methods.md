# Connor Tran — Methods: V1 Baseline, RL League Integration & Controlled Evaluation Suite

## 1. V1 Wheat Baseline & "Occam's Razor" Market Resistance (`evaluation/v1_wheat_baseline.py`)
- **Deterministic Priority Hierarchy:** Operates in the starting $5 \times 5$ NW quadrant (capped at 10 plots, 0 hired hands) using horizontal-first Manhattan routing and strict survival-first task ordering:
  $$\text{Rescue-Water } (0.0) \succ \text{Routine Water } (1.0) \succ \text{Shed Drop } (1.5) \succ \text{Harvest } (2.0) \succ \text{Dig Weeds } (3.0) \succ \text{Plant } (4.0)$$
- **Why Wheat-Spamming Works (Market Curve Analysis):** Under the Kaggriculture price formula, premium goods (Melon, Strawberry, Milk, Wool) use steep `linear`/`sq` glut penalties (`above_target` $1.6\text{--}3.6$) that crash prices to the $\$1$ floor under oversupply. In contrast, **Wheat** uses a shallow logarithmic glut curve (`above_func = log`, `above_target = 0.20`, $T=400$), holding price at $\$20\text{--}\$25$ even under heavy dumping while 5 of 8 town shop types continuously drain Wheat inventory.
- **RL Teacher & League Integration (`_INTENT`):** Exposes per-step goal coordinates and task labels (`_INTENT = {"target": (tx, ty), "task": task_name}`) for exact goal supervision in Behavior Cloning / DAgger, and serves as the `connor` stress-test opponent in the `v2.7` PPO self-play league (holding the RL agent to harder margins than `key`, `starter`, and `random` due to early Wheat market compression).

---

## 2. Multi-Seed Seat-Swapped Tournament Benchmark (`evaluation/tournament_benchmark.py`)
- **Controlled Ablation Design:** Kaggle leaderboard scores suffer from opponent and town-shop seed variance. To isolate true policy improvements, we built a round-robin evaluation runner across fixed seeds (`0, 1, 2`) and full 720-turn seasons with **swapped seats (P0/P1)** (36 games total), wrapping agents in `TimedAgent` to profile per-step execution latency.
- **Full-Season Results (720 turns, seat-swapped):**

| Agent | Mean Final Coins ($\pm$ SD) | Win Rate vs. Lower Tiers | Mean Step Latency |
| :--- | :---: | :---: | :---: |
| **Utility V2 (`main.py`)** | **$\$8,971 \pm \$694$** | **100%** (18–0–0) | `2.95 ms / step` |
| **V1 Wheat Baseline (`connor`)** | **$\$6,249 \pm \$682$** | **100%** vs. Starter & Random (12–0–0) | `0.20 ms / step` |
| **Kaggle Starter** | $\$3,566 \pm \$131$ | 100% vs. Random (6–0–0) | `0.01 ms / step` |
| **Random** | $\$8 \pm \$18$ | 0% (0–18–0) | `0.05 ms / step` |

- **Chart:** `evaluation/benchmark_comparison.png` (Mean Final Coins $\pm$ 1 SD, Pairwise Win-Rate Heatmap, and Decision Latency).

---

## 3. Episode Replay Telemetry & Failure-Mode Diagnosis (`evaluation/replay_analyzer.py`)
- **Time-Series Telemetry Extraction:** Parses 720-step episode replays into turn-level trajectories of bank balances, log-scaled market prices (`WHEAT`, `CARROT`, `MELON`, `EGG`), active crop/livestock counts, and town shop unlocks (`evaluation/episode_trajectory.png`).
- **Key Diagnostic Findings:**
  1. **Sawtooth vs. Staggered Utilization:** Telemetry reveals *why* Utility V2 beats V1 by $+\$2,653$: V1 harvests in synchronized waves, dropping to **0 active crops** every ~5 days, whereas V2 staggers planting to maintain **10–15 active plots continuously** and liquidates cleanly on Day 28.
  2. **Unexploited Scarcity Curves:** Log-price trajectories show Egg and Melon prices drifting upward all season due to town consumption without player supply, motivating our V2.2–V2.7 expansion into livestock and diversified crops.

---

## 4. Agile Workflow & Repository Integration
- Maintained the team's **GitHub Projects Kanban Board** across all sprints (`Backlog`, `In Progress`, `In Review`, `Done`), branch/PR workflow integration, and root + `evaluation/` documentation.