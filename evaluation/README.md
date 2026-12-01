# Evaluation, Baseline & Telemetry Suite

This directory provides a standardized, reproducible evaluation pipeline for **Kaggriculture** agents, including a deterministic single-farmer V1 baseline with goal-intent telemetry for RL/DAgger integration, a multi-seed round-robin tournament runner, and a per-turn episode replay analyzer.

## Contents

| File | Purpose |
| :--- | :--- |
| [`v1_wheat_baseline.py`](v1_wheat_baseline.py) | Self-contained V1 Wheat baseline (`agent(obs, config=None)`) with `5×5` NW restriction and `_INTENT` goal logging |
| [`tournament_benchmark.py`](tournament_benchmark.py) | Multi-seed pairwise round-robin CLI benchmark exporting CSV metrics and 3-panel comparison plots |
| [`replay_analyzer.py`](replay_analyzer.py) | Live/saved replay JSON telemetry extractor producing NeurIPS-style 3-panel trajectory figures |
| [`benchmark_comparison.png`](benchmark_comparison.png) | Full-season (720-step, 36-game) Colab tournament benchmark comparison across 4 agents |
| [`episode_trajectory.png`](episode_trajectory.png) | Full-season `Utility V2 (main.py)` vs. `V1 Wheat Baseline` per-turn trajectory figure |

---

## 1. Agent Architecture (`v1_wheat_baseline.py`)

`v1_wheat_baseline.py` is a standard-library-only, deterministic single-farmer agent designed as both an interpretable crops-first benchmark and an instrumentation-ready teacher/opponent for our RL pipeline.

### Observation Parsing (`StateView`)
- **Defensive Dual-Mode Access:** `_get(obj, key, default)`, `_as_dict`, and `_as_pos` handle both `dict`-based observations and `kaggle_environments` `Struct`/attribute objects without raising.
- **Extracted State:** Reads `player`, `step`, `day`, `hour`, `farms[player]` (`tiles`, `board_size`, `money`, `farmer`, `hands`), and `private` (`shed`, `seeds`, `inventories[0]`).
- **Crash Shield:** The entry point `agent(obs, config=None)` wraps execution in `try/except`, resetting `_INTENT` to `pass` and returning `{"farmer": ["PASS"], "hands": [], "market": []}` if an observation is invalid or malformed.

### `5×5` NW Quadrant Constraint
- `nw_tiles(state)` yields `(x, y, tile)` strictly within `0 <= x < half` and `0 <= y < half` (`half = board_size // 2`, i.e., `(0, 0)` to `(4, 4)` on the `10×10` board), skipping `"LOCKED"` tiles. Even if additional quadrants are unlocked externally, the agent remains localized to NW.
- **Sustainable Plot Cap (`MAX_WHEAT_PLOTS = 10`):** Caps active plantings at 10 tiles so a single farmer can walk to and water every crop within the `24`-turn daily budget.
- **Same-Day Watering Guard (`PLANT_CUTOFF_HOUR = 20`):** Because newly planted seeds start with `consecutive_unwatered = 1` and turn to weeds if unwatered at end-of-day refresh, planting stops after hour 20 and when `day + WHEAT_FIRST_YIELD_DAY >= 30`.

### Task Priority Hierarchy
`select_farmer_task(state)` evaluates all candidate NW tiles and picks the minimum under the deterministic key `(priority, dist_farmer, dist_shed, y, x, name)`:

| Priority | Task Label (`_INTENT["task"]`) | Action | Trigger Condition |
| :---: | :--- | :--- | :--- |
| `0.0` | `rescue-water` | `["WATER"]` | Unwatered NW plant with `consecutive_unwatered >= 1` (at risk of becoming a weed at day-end) |
| `1.0` | `water` | `["WATER"]` | Unwatered NW plant with `consecutive_unwatered == 0` |
| `1.5` | `drop` | `["DROP"]` | Farmer carries `>= 20` units (`DROP_CARRY_THRESHOLD`), or `day >= 29` and `hour >= 18` with non-empty inventory |
| `2.0` | `harvest` | `["HARVEST"]` | NW plant with `yield_units > 0` and `age >= 4` (`age >= 2` during the final two days, `day >= 28`) |
| `3.0` | `dig` | `["DIG"]` | `WEED` tile in the NW quadrant |
| `4.0` | `plant` | `["PLANT", "WHEAT"]` | Empty NW tile when `plant_count < 10`, wheat seed in inventory, `hour <= 20`, and `day + 2 < 30` |

### Manhattan Routing
- `manhattan_step(source, target)` generates a deterministic one-step move (`["EAST"]`, `["WEST"]`, `["SOUTH"]`, `["NORTH"]`) using horizontal-first tie-breaking (`dx` resolved before `dy`). If `state.farmer == task.position`, the farmer executes `task.action` directly; otherwise it steps one cell toward `task.position`. Hired `hands` (if any) receive `["PASS"]`.

### Market Seed & Sell Policy (`build_market_orders`)
1. **Automatic Shed Selling:** Iterates over `sorted(state.shed.keys())` and emits `["SELL", item, qty]` for every item with `qty > 0`, converting produce to cash immediately and preventing `shedCapacity` (`100`) overflow.
2. **Wheat Seed Replenishment:** While `day + 2 < 30`, buys `n_buy = min(target_room, slot_room, affordable)` wheat seeds at `WHEAT_SEED_COST = 10` (`target_room = max(0, 10 - plants - seeds)`).
3. Caps market output at `MAX_MARKET_ORDERS = 10` orders per turn.

### RL / DAgger / BC Integration (`agent` & `_INTENT`)
On every call to `agent(obs, config=None)`, the module-level dictionary `_INTENT` is mutated **in-place** via `_INTENT.update(...)`:

```python
_INTENT = {"target": (tx, ty), "task": task_name}
```

- When a task is selected, `_INTENT["target"]` is `(int(x), int(y))` and `_INTENT["task"]` is one of `"rescue-water"`, `"water"`, `"drop"`, `"harvest"`, `"dig"`, or `"plant"`.
- When idle or on fallback, `_INTENT` is updated to `{"target": None, "task": "pass"}`.
- Because `_INTENT` is updated in-place rather than rebound, importing both symbols once keeps references live across all episode steps:

```python
from evaluation.v1_wheat_baseline import agent as v1_teacher, _INTENT

# Inside a BC / DAgger rollout or league evaluation loop:
action_dict = v1_teacher(obs)
goal_xy = _INTENT["target"]    # Tuple[int, int] or None
goal_task = _INTENT["task"]    # "rescue-water" | "water" | "drop" | "harvest" | "dig" | "plant" | "pass"
```

---

## 2. Benchmark & Telemetry Suite (`tournament_benchmark.py` & `replay_analyzer.py`)

### Multi-Seed Tournament Benchmark (`tournament_benchmark.py`)
`tournament_benchmark.py` runs an all-pairs, seat-swapped round-robin tournament via `kaggle_environments`, wrapping custom agents in `TimedAgent` to measure wall-clock decision latency alongside final cash and pairwise win rates.

#### Full-Season Colab Tournament Summary (36 Games, 720 Steps, 3 Seeds × 2 Seat Orders)

| Agent | Games | W–L–T | Win Rate | Final Coins (Mean ± SD) | Avg Step Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Utility V2 (`main.py`)** | 18 | 18–0–0 | 100.0% | `$8,971 ± $694` | `2.95 ms/step` |
| **V1 Wheat Baseline (`v1_wheat_baseline.py`)** | 18 | 12–6–0 | 66.7% | `$6,249 ± $682` | `0.20 ms/step` |
| **Starter (built-in)** | 18 | 6–12–0 | 33.3% | `$3,566` | `0.01 ms/step` |
| **Random (built-in)** | 18 | 0–18–0 | 0.0% | `$8` | `0.05 ms/step` |

#### Pairwise Win-Loss-Tie Results (6 Games per Matchup)

| Matchup (`Agent A` vs. `Agent B`) | A W–L–T | A Win Rate | Overall Mean Diff (`Mean A − Mean B`) |
| :--- | :---: | :---: | :---: |
| **Utility V2 (`main.py`)** vs. **V1 Wheat Baseline** | 6–0–0 | 100% | `+$2,722` |
| **Utility V2 (`main.py`)** vs. **Starter** | 6–0–0 | 100% | `+$5,405` |
| **Utility V2 (`main.py`)** vs. **Random** | 6–0–0 | 100% | `+$8,963` |
| **V1 Wheat Baseline** vs. **Starter** | 6–0–0 | 100% | `+$2,683` |
| **V1 Wheat Baseline** vs. **Random** | 6–0–0 | 100% | `+$6,241` |
| **Starter** vs. **Random** | 6–0–0 | 100% | `+$3,558` |

> *Note: Overall Mean Diff values above reflect the difference between each agent's 18-game tournament mean final bank balance reported in [`benchmark_comparison.png`](benchmark_comparison.png).*

**Reproduce:**
```bash
python evaluation/tournament_benchmark.py --seeds 0,1,2 --steps 720
```

[![Benchmark Comparison](benchmark_comparison.png)](benchmark_comparison.png)

---

### Episode Trajectory & Replay Analytics (`replay_analyzer.py`)
`replay_analyzer.py` extracts per-turn bank balances, market prices, crop/animal counts, hired hands, town shop unlocks, and land-unlock events from either a live simulation or a saved Kaggle replay JSON (handling sparse seat-1 replay frames automatically).

In the featured 720-step head-to-head episode ([`episode_trajectory.png`](episode_trajectory.png)) comparing **Utility V2 (`main.py`)** (`P0`) against **V1 Wheat Baseline** (`P1`):
- **Cumulative Bank Balance:** `Utility V2` finishes at **`$7,539`** vs. **`$6,004`** for `V1 Wheat Baseline` (**margin `+$1,535`**). After early hiring/seed outlays, `Utility V2` overtakes `V1 Wheat Baseline` around Day 4.5 and steadily widens the gap.
- **Market Price Dynamics:** `WHEAT` (base `$25`) and `CARROT` (base `$35`) soften modestly under active supply before recovering late-season toward `~$30–$35`, while untapped `MELON` (base `$250`) and `EGG` (base `$50`) drift upward monotonically under town consumption.
- **Farm Capacity Profile:** `Utility V2` sustains `10–17` staggered crop plots using two hired hands and continuous replanting, whereas `V1 Wheat Baseline` exhibits clean 4-day sawtooth harvest/replant cycles (`0 → 10 → 0`) bounded by single-farmer capacity.

**Reproduce:**
```bash
# Run a live 720-turn match and generate the trajectory plot
python evaluation/replay_analyzer.py --agent0 main.py --agent1 evaluation/v1_wheat_baseline.py --seed 42 --steps 720

# Or analyze a saved Kaggle replay JSON
python evaluation/replay_analyzer.py --replay path/to/replay.json --output evaluation/episode_trajectory.png
```

[![Episode Trajectory](episode_trajectory.png)](episode_trajectory.png)
