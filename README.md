# Kaggriculture — Advanced Farmers

**CSC 8850: Graduate Advanced Machine Learning Final Project**  
Competition: [Kaggle Kaggriculture](https://www.kaggle.com/competitions/kaggriculture)

---

## 1. Project Overview & Problem Formulation

**Kaggriculture** is a two-player competitive farming simulation implemented in `kaggle-environments`. Over a 30-day season (`720` turns at `24` turns per day), two agents compete on a `10 × 10` grid divided into four `5 × 5` quadrants (`NW`, `NE`, `SW`, `SE`). Both players start with `$3,000` cash, one main farmer, and only the `NW` quadrant unlocked; remaining quadrants can be unlocked via `BUY_LAND` for `$1,000`, `$2,000`, and `$4,000`. The player with the highest bank balance at turn `720` wins—unsold items remaining in the shed or unit inventories at the end of the season have zero value.

### Problem Formulation
- **State / Observation Space:** Partially observable multi-agent state containing:
  - **Public state (`farms`, `market`, `town`):** Both players' tile maps (`None`, `"LOCKED"`, `PLANT`, `WEED`, `COOP`, `PASTURE`), unit coordinates, bank balances, daily hire counts, shared dynamic market inventories and prices across 9 products (`WHEAT`, `CARROT`, `TOMATO`, `STRAWBERRY`, `MELON`, `EGG`, `MILK`, `WOOL`, `FERTILIZER`), and unlocked town shops (up to `8` shop instances unlocking every `3` days with replacement, draining market inventory).
  - **Private state (`private`):** Agent-only `shed` inventory (capped at `100` non-seed items), `seeds`, and per-unit carried `inventories`.
- **Action Space:** Each turn, an agent outputs simultaneous actions for the main `farmer`, every daily-hired `hand` (Fibonacci daily hire cost `1, 1, 2, 3, 5, 8, ...`, dismissed nightly), and up to `10` ordered `market` transactions:
  - **Unit actions:** Movement (`NORTH`, `SOUTH`, `EAST`, `WEST`, `PASS`), crops (`PLANT`, `WATER`, `HARVEST`, `FERTILIZE`, `DIG`), livestock (`BUILD_COOP`, `BUILD_PASTURE`, `PLACE`, `FEED`, `CARE`, `COLLECT_FERTILIZER`), and shed transfers (`PICKUP`, `DROP`).
  - **Market orders:** `BUY_SEED`, `BUY_ANIMAL`, `BUY_PRODUCT`, `SELL`, `HIRE`, `BUY_LAND`.
- **Core Challenges:**
  - **Shared non-linear market dynamics:** Prices anchor at `base` when market inventory equals `I0 = 10,000` and shift via asymmetric resource-specific curves (`linear`, `sq`, `sqrt`, `log`, `hinge`); oversupply crashes high-value goods (`STRAWBERRY`, `MELON`, `MILK`, `WOOL`) toward `$1`.
  - **Strict survival deadlines:** Plants unwatered for two consecutive days turn into weeds (with newly planted seeds starting at `consecutive_unwatered = 1`), and animals unfed for two consecutive days escape permanently.
  - **Joint labor & capital allocation:** Agents must coordinate multi-worker routing without collisions or wasted travel while balancing cash across land expansion, labor, fast/slow crop cycles, and livestock infrastructure.

---

## 2. Repository Structure

```text
Kaggriculture_AdvancedFarmer/
├── README.md                                  # Project overview, methods, and reproduction guide
├── main.py                                    # Standalone Kaggle submission agent (Advanced Farmers V2)
├── .gitignore                                 # Excludes replay JSONs, checkpoints/, *.pt/*.pth, HTML replays, and build artifacts
├── Key_google_colabs/
│   ├── Kaggriculture_V1_Colab.ipynb           # Baseline V1 notebook (fixed-priority crops-first agent + .tar.gz export)
│   ├── Kaggriculture_V2_Colab.ipynb           # Utility Scheduler V2 notebook (generates the same code as root main.py)
│   └── README.md                              # Brief folder note
├── Economic_Orchestrator/
│   ├── Kavya_Economic_Orchestrator.ipynb      # Original Economic Orchestrator V1 + 6-game local evaluation gate (test.py)
│   ├── Economic_Orchestrator_Ver2.ipynb       # Penalty-Aware Economic Orchestrator V2 + A/B benchmark vs. V1 & starter
│   └── README.md                              # Design and ablation documentation for Advanced Farmers V2 (main.py)
├── behavior_clone_RL/
│   ├── Kaggriculture_RL_v2_1.ipynb            # Masked multi-unit FarmPolicy, starter-bot BC, and 2-phase PPO self-play
│   ├── Kaggriculture_RL_v2_2.ipynb            # Combined Expert BC (crops + animals + economics) & stabilized PPO self-play
│   ├── kaggriculture_RL_v3.ipynb              # Offline BC from top-agent episode JSON replays + PPO self-play
│   └── V2_2_RL_STRUCTURE.md                   # Architecture, Colab run post-mortems, merge provenance, and v3 addendum
├── evaluation/
│   ├── v1_wheat_baseline.py                   # Standalone V1 Wheat baseline (5x5 NW quadrant, Water > Harvest > Dig > Plant)
│   ├── tournament_benchmark.py                # Multi-seed pairwise tournament CLI (CSV results + 3-panel comparison plot)
│   └── replay_analyzer.py                     # Live/saved replay telemetry extractor + NeurIPS-style trajectory plot
└── kaggriculture_starterlib/
    ├── README.md                              # Official Kaggriculture rules, crop/animal/shop tables, and price equations
    ├── AGENTS.md                              # Official local testing and Kaggle CLI submission/replay instructions
    └── kaggriculture-getting-started.ipynb    # Official tutorial notebook with environment setup and Melon Maxxer example
```

---

## 3. Summary of Key Approaches

| Approach | Primary Files | Core Mechanism | Economic Scope | Key Highlights |
| :--- | :--- | :--- | :--- | :--- |
| **Baseline V1** | [`evaluation/v1_wheat_baseline.py`](evaluation/v1_wheat_baseline.py), [`Key_google_colabs/Kaggriculture_V1_Colab.ipynb`](Key_google_colabs/Kaggriculture_V1_Colab.ipynb) | Fixed-priority greedy worker assignment + Manhattan routing | Single-quadrant Wheat baseline (`v1_wheat_baseline.py`) & 40/60 Wheat/Carrot (`V1_Colab`) | Clean stdlib-only baseline isolating crop loop & automatic shed selling |
| **Utility Scheduler V2** | [`main.py`](main.py), [`Key_google_colabs/Kaggriculture_V2_Colab.ipynb`](Key_google_colabs/Kaggriculture_V2_Colab.ipynb) | Global exact search over worker–task utility (`UtilityTaskScheduler`) | Same V1 crop/market policy (controlled scheduler ablation) | Joint multi-worker matching, seed/tile reservation, continuity & rescue-water deadlines |
| **Penalty-Aware Economic Orchestrator V2** | [`Economic_Orchestrator/Economic_Orchestrator_Ver2.ipynb`](Economic_Orchestrator/Economic_Orchestrator_Ver2.ipynb), [`Kavya_Economic_Orchestrator.ipynb`](Economic_Orchestrator/Kavya_Economic_Orchestrator.ipynb) | Engine-faithful `price_at` model + state-dependent risk/cost penalties | Multi-crop scoring, metered selling, land payback, ROI livestock, dynamic hiring | Adds liquidity/concentration, storage-pressure, monoculture, livestock-workload, and distance penalties |
| **Behavior Cloning (Animals & Crops / Replays)** | [`behavior_clone_RL/Kaggriculture_RL_v2_2.ipynb`](behavior_clone_RL/Kaggriculture_RL_v2_2.ipynb), [`kaggriculture_RL_v3.ipynb`](behavior_clone_RL/kaggriculture_RL_v3.ipynb) | Imitation warm start via weighted CE, logit-prior adjustment & DAgger | Merged Key V2 + Orchestrator expert (`v2.2`) or top-agent JSONs (`v3`) | `combined_expert` reaches `$33,870` vs. `$3,611` starter (`v2.2`); `v3` clones `$109k–$126k` replays |
| **PPO RL + League Self-Play** | [`behavior_clone_RL/Kaggriculture_RL_v2_1.ipynb`](behavior_clone_RL/Kaggriculture_RL_v2_1.ipynb), [`v2_2`](behavior_clone_RL/Kaggriculture_RL_v2_2.ipynb), [`v3`](behavior_clone_RL/kaggriculture_RL_v3.ipynb) | Masked factorized actor-critic (`FarmPolicy`, 3.36M params) + GAE PPO | Unit-perspective crops, hired hands, animals, & learned phase-2 selling | Exact `action_masks2` legality, temperature calibration, KL anchor, collapse alarm & `SnapshotLeague` |

### 3.1 Baseline V1 — Crops-First Fixed-Priority Agent
Implemented in [`evaluation/v1_wheat_baseline.py`](evaluation/v1_wheat_baseline.py) and [`Key_google_colabs/Kaggriculture_V1_Colab.ipynb`](Key_google_colabs/Kaggriculture_V1_Colab.ipynb), V1 establishes self-contained, standard-library-only baselines:
- **Standalone V1 Wheat Baseline (`evaluation/v1_wheat_baseline.py`):** Operates strictly on the starting `5 × 5` NW quadrant (`MAX_WHEAT_PLOTS = 10`) using deterministic Manhattan routing, strict priority ordering (`Water [endangered -> routine] > Harvest > Dig Weeds > Plant`), and automatic shed selling each turn.
- **V1 Crops-First Colab Agent (`Kaggriculture_V1_Colab.ipynb`):** Separates `StateView`, `CropPlanner`, `MarketStrategy`, `ManhattanRouter`, and `TaskScheduler`, maintaining a 40% `WHEAT` / 60% `CARROT` field layout up to `TARGET_PLOTS = 20` with `TARGET_HANDS = 2` daily hands and floor/late-season liquidation (`price >= 0.60 * base` or `day >= 26` / `shed_total >= 70`).
- **Evaluation & Replay Analytics (`evaluation/`):** [`tournament_benchmark.py`](evaluation/tournament_benchmark.py) and [`replay_analyzer.py`](evaluation/replay_analyzer.py) provide reproducible round-robin multi-seed evaluation (seat-swapped W/L/T, mean ± SD coins, per-step latency) and per-turn market/farm trajectory plots across any pair of agents or saved replay JSONs.

### 3.2 Utility Scheduler V2 — Global Multi-Worker Assignment
Implemented in [`main.py`](main.py) (and identical to the output of [`Key_google_colabs/Kaggriculture_V2_Colab.ipynb`](Key_google_colabs/Kaggriculture_V2_Colab.ipynb); documented in [`Economic_Orchestrator/README.md`](Economic_Orchestrator/README.md)), V2 intentionally preserves V1's crop mix and market policy to isolate the impact of global multi-worker scheduling.
- **Cost-Aware Utility Scoring (`UtilityTaskScheduler`):** Scores each worker–task pair using `base_value - TRAVEL_COST * dist - ACTION_COST + chain_value + _local_chain_bonus + CONTINUITY_BONUS + on_tile_bonus + water_slack_urgency` (`TRAVEL_COST = 6.0`, `ACTION_COST = 4.0`, `CONTINUITY_BONUS = 18.0`, `MAX_LOCAL_CHAIN_BONUS = 12.0`).
- **Exact Joint Search & Reservations (`_best_assignment`):** Evaluates the top `12` candidates per worker via exact recursive search, preventing duplicate tile targets, over-committed seeds, or exceeding `TARGET_PLOTS` on simultaneous turns.
- **Deadline & Continuity Awareness:** Filters out `must_finish_today` rescue-water tasks that cannot be reached before day end (`turns_to_complete > turns_left_today`), while `PlannerMemory` encourages local `HARVEST → PLANT → WATER` task chains without worker ping-pong.

### 3.3 Kavya's Penalty-Aware Economic Orchestrator V2
Developed in [`Economic_Orchestrator/Economic_Orchestrator_Ver2.ipynb`](Economic_Orchestrator/Economic_Orchestrator_Ver2.ipynb) on top of [`Kavya_Economic_Orchestrator.ipynb`](Economic_Orchestrator/Kavya_Economic_Orchestrator.ipynb), this line expands beyond wheat/carrots into full-economy heuristic optimization across crops, land, labor, and livestock.
- **Original Orchestrator Core:** Uses the engine's exact non-linear `price_at` curves, opponent-aware standing-crop inventory forecasting across both farms, metered selling (`<= 3` premium / `<= 8` bulk per turn while reserving wheat for feed), Fibonacci workload-scaled hiring (up to `MAX_HANDS = 8`), payback-gated `BUY_LAND`, and ROI-ranked livestock (`COW`, `GOOSE`, `SHEEP`, up to `MAX_ANIMALS = 10`) with automated feed procurement (`BUY_PRODUCT WHEAT`).
- **Penalty-Aware V2 Regularization (`economic_orchestrator_penalty.py`):** Introduces interpretable state-dependent penalties to prevent over-extension and inventory bottlenecks:
  - **Capital & Liquidity Risk (`capital_penalty`):** Penalizes cash reserve shortfalls (`LIQUIDITY_WEIGHT = 0.75`) and single-turn outlays exceeding 50% of cash (`CAPITAL_CONCENTRATION_WEIGHT = 70.0`) across land, seed, and livestock decisions, and bounds speculative seed buys.
  - **Storage Pressure & Early Deposits:** Discounts sell thresholds by up to 35% once shed usage exceeds `65` items (`storage_pressure`) and triggers earlier worker `DROP` tasks (`goods >= 5` or `carried_total >= 8` or `hour >= 20`).
  - **Crop & Livestock Workload Penalties:** Penalizes monoculture concentration (`CROP_CONCENTRATION_WEIGHT = 0.12`), slow labor-heavy crop cycles (`CROP_LABOR_WEIGHT = 0.65`), and per-animal maintenance load (`LIVESTOCK_WORKLOAD_WEIGHT = 0.08`), while aligning planting to `best_crop`.
  - **Unified Dispatch Cost (`task_cost`):** Balances urgency (`WORKER_PRIORITY_WEIGHT = 7.0`), Manhattan travel (`1.0`), local clustering (`-0.5 * min(4, nearby)`), and late-day watering urgency (`-3.0` for `WATER` at `hour >= 18`).
- **Controlled A/B Benchmark:** Evaluates `Penalty vs Original`, `Penalty vs Starter`, and `Original vs Starter` across matched seeds in both seats (`orchestrator_benchmark_results.csv`).

### 3.4 Key's Behavior Cloning with Animals & Crops
Documented in [`behavior_clone_RL/V2_2_RL_STRUCTURE.md`](behavior_clone_RL/V2_2_RL_STRUCTURE.md) and implemented across [`Kaggriculture_RL_v2_2.ipynb`](behavior_clone_RL/Kaggriculture_RL_v2_2.ipynb) and [`kaggriculture_RL_v3.ipynb`](behavior_clone_RL/kaggriculture_RL_v3.ipynb), this stage solves the exploration ceiling of cloning the single-farmer carrot starter bot.
- **Combined Expert Teacher (`v2.2` §6c):** Merges Key's V2 utility scheduler (`StateView`, Manhattan routing, global assignment, continuity, rescue deadlines) with Orchestrator economics under a strict **one-owner-per-decision** architecture:
  - **Livestock Relay Loop (`choose_animal`):** Evaluates animal ROI against shop-demand-projected prices (`SHOP_DEMAND`), builds coops/pastures adjacent to shed-access tiles to minimize relay travel, protects wheat reserves, and schedules `FEED` as a `must_finish_today` rescue task alongside rescue watering.
  - **Price- & Cycle-Aware Crop Selection (`choose_crop`):** Scores all 5 crops by projected market price (accounting for town shop demand and both farms' standing crops), remaining growth cycles, regrowth multipliers (`STRAWBERRY`, `TOMATO`), finish-in-time gating, and labor-scaled plot caps (`min(22, 5 * units + 2)`).
  - **Verified Teacher Performance:** In local full-season evaluation reported in `V2_2_RL_STRUCTURE.md`, `combined_expert` reaches **`$33,870` vs. starter `$3,611`** with zero illegal actions.
- **Class-Imbalance-Aware BC Recipe (`v2.1` → `v2.2`):** Trains on full multi-unit (`U = 5`) and market labels using weighted market cross-entropy (`bc_w_buy = 20.0`, `bc_w_noop = 50.0`), deep-supervision logit-prior calibration (`bc_tau_farmer = 1.5`, `bc_tau_market = 0.3`), and 1 round of DAgger relabeling.
- **Offline Top-Agent Replay BC (`v3` §6d):** [`kaggriculture_RL_v3.ipynb`](behavior_clone_RL/kaggriculture_RL_v3.ipynb) replaces the scripted expert with recorded episodes of top competition agents (`top_performers/*.json`, episode rewards `$109k–$126k`), aligning `steps[t].action` with pre-action `steps[t-1].observation` and filtering illegal recorded moves (`3,570` verified env-steps kept locally).

### 3.5 Jean's PPO RL with League Self-Play
Implemented across [`behavior_clone_RL/Kaggriculture_RL_v2_1.ipynb`](behavior_clone_RL/Kaggriculture_RL_v2_1.ipynb), [`Kaggriculture_RL_v2_2.ipynb`](behavior_clone_RL/Kaggriculture_RL_v2_2.ipynb), and [`kaggriculture_RL_v3.ipynb`](behavior_clone_RL/kaggriculture_RL_v3.ipynb):
- **Shared-Weight Multi-Unit Architecture (`FarmPolicy`, `3,364,818` parameters):**
  - `24 → 32 → 64` (`3 × 3`) convolutional trunk encoding a `10 × 10` unit-perspective board (crops, animals, watering/feeding/care status, structures, and active unit marker).
  - `56 → 64` globals MLP concatenated into a `512`-unit ReLU torso feeding `farmer_head` (`27` unit actions, shared across farmer and up to `4` hired hands, `U = 5` slots), `market_head` (`22` market actions, evaluated on unit `0`), and `value_head` (`1` scalar value on unit `0`).
- **Exact Legality Masking:** `action_masks2` mirrors `kaggriculture.py` rules and fills illegal logits with `-1e9`, guaranteeing 100% legal actions during rollouts and deployment.
- **Vectorized Training & Two-Phase Curriculum (`VecKag21`):** Trains across `16` parallel `kaggle-environments` instances on dense `Δmoney × 0.01` rewards with GAE (`γ = 0.999`, `λ = 0.95`), value-head warm-up, and post-BC temperature calibration (in `v2.1`, the starter-BC warm start achieves **`$3,834` greedy vs. `$3,586` starter**).
  - **Phase 1 (`epoch < 60`):** Scripted auto-sell (`wheat_reserve = 4`) against `starter` and `random` opponents so the policy masters board and buy mechanics.
  - **Phase 2 (`epoch >= 60`):** Enables learned `SELL_*` market actions and admits up to `8` frozen `SnapshotOpponent` checkpoints into `SnapshotLeague` self-play.
- **Collapse Prevention & Packaging (`v2.2` / `v3`):** Incorporates a BC-KL anchor (`0.05 → 0.0` over `50` epochs) that outlives early exploration, a persistent greedy-eval mode-collapse alarm (`< 50%` of best across `3` checks), convergence early stopping (`conv_min_delta = 0.005`, `conv_patience = 3` after epoch `60`), interactive checkpoint HTML replays (`trained_vs_starter_ep{N}.html`), and submission packaging with day-29 forced liquidation.

---

## 4. How to Run & Reproduce

### Prerequisites
- Python 3.9+ and Kaggle's simulation environment:
  ```bash
  pip install -U kaggle-environments
  ```
  *(Note: `Key_google_colabs/Kaggriculture_V1_Colab.ipynb` and `V2_Colab.ipynb` pin `kaggle-environments==1.32.7`.)*
- For plotting evaluation benchmarks and replay trajectories (`evaluation/`): `pip install matplotlib`.
- For Kaggle CLI submissions: `pip install kaggle` (with API credentials configured under `~/.kaggle/access_token`).
- For `behavior_clone_RL/` training: PyTorch with a CUDA GPU runtime (e.g., Google Colab L4/T4).

### 1) Test the Root Agent (`main.py`) & Evaluation Suite Locally
```bash
# Quick 720-turn test of Utility Scheduler V2 vs. starter
python -c "
from kaggle_environments import make
env = make('kaggriculture', configuration={'episodeSteps': 720}, debug=True)
env.run(['main.py', 'starter'])
print([(i, s.reward, s.status) for i, s in enumerate(env.steps[-1])])
"

# Multi-seed round-robin tournament (seat-swapped, exports evaluation/results.csv + evaluation/benchmark_comparison.png)
python evaluation/tournament_benchmark.py --seeds 0,1,2,3,4 --steps 720

# Extract per-turn telemetry and plot a NeurIPS-style trajectory figure (live match or saved replay JSON)
python evaluation/replay_analyzer.py --agent0 main.py --agent1 evaluation/v1_wheat_baseline.py --seed 42 --steps 720
python evaluation/replay_analyzer.py --replay path/to/replay.json --output evaluation/episode_trajectory.png
```

### 2) Reproduce Heuristic Colab Notebooks
- **Baseline V1 & Utility Scheduler V2:** Open [`Key_google_colabs/Kaggriculture_V1_Colab.ipynb`](Key_google_colabs/Kaggriculture_V1_Colab.ipynb) or [`Key_google_colabs/Kaggriculture_V2_Colab.ipynb`](Key_google_colabs/Kaggriculture_V2_Colab.ipynb) in Google Colab and select **Runtime → Run all** to generate `/content/main.py`, verify syntax/fallback safety, optionally run 48- or 720-turn matches against `starter`, and export `kaggriculture_v1_submission.tar.gz` or `kaggriculture_v2_submission.tar.gz`.
- **Economic Orchestrator (V1 & Penalty-Aware V2):**
  - Open [`Economic_Orchestrator/Kavya_Economic_Orchestrator.ipynb`](Economic_Orchestrator/Kavya_Economic_Orchestrator.ipynb) to generate `/content/economic_orchestrator.py` and run the 6-game local gate (`test.py`, seeds `31–33` in both seats vs. `starter`).
  - Open [`Economic_Orchestrator/Economic_Orchestrator_Ver2.ipynb`](Economic_Orchestrator/Economic_Orchestrator_Ver2.ipynb) and run **Runtime → Run all** to benchmark `economic_orchestrator_penalty.py` vs. `economic_orchestrator_original.py` and `starter` (adjust `SEEDS` in Cell 8, e.g., `tuple(range(31, 41))` for 10 seeds), exporting `orchestrator_benchmark_results.csv` and an optional `main.py`.

### 3) Reproduce Behavior Cloning + PPO RL Notebooks
1. Open [`behavior_clone_RL/Kaggriculture_RL_v2_1.ipynb`](behavior_clone_RL/Kaggriculture_RL_v2_1.ipynb), [`Kaggriculture_RL_v2_2.ipynb`](behavior_clone_RL/Kaggriculture_RL_v2_2.ipynb), or [`kaggriculture_RL_v3.ipynb`](behavior_clone_RL/kaggriculture_RL_v3.ipynb) on a GPU Colab runtime.
2. Set `SMOKE` in **Cell 3**:
   - `SMOKE = True`: fast plumbing test (`4` envs, `96` steps, `3` epochs). *(Default in `kaggriculture_RL_v3.ipynb`.)*
   - `SMOKE = False`: full training run (`16` envs, `720` steps, up to `300` epochs with early stopping). *(Default in `v2_1` and `v2_2`.)*
3. **Additional requirement for `kaggriculture_RL_v3.ipynb`:** `bc_source = "top"` has no scripted fallback. Place downloaded Kaggle episode replay files (`*.json` / `*.JSON`, ignored by `.gitignore`) into `./top_performers/` or point `CONFIG["top_dir"]` to your Google Drive folder before running.
4. Outputs generated at runtime include `checkpoints/`, interactive replay HTMLs (`replay_vs_starter.html`), and `submission.tar.gz` (`submission.py` + `model.pth`).

### 4) Kaggle Submission
Submit the standalone root agent directly or upload a packaged archive:
```bash
# Single-file submission (Advanced Farmers V2)
kaggle competitions submit kaggriculture -f main.py -m "Advanced Farmers V2"

# Archive submission (e.g., from Key V1/V2 Colab export)
kaggle competitions submit kaggriculture -f kaggriculture_v2_submission.tar.gz -m "Advanced Farmers V2"
```
> **Note:** Per [`kaggriculture_starterlib/AGENTS.md`](kaggriculture_starterlib/AGENTS.md), Kaggle multi-file `.tar.gz` submissions expect `main.py` at the archive root. Section 11 of the `behavior_clone_RL` notebooks packages `submission.py` + `model.pth` inside `submission.tar.gz`; rename `submission.py` to `main.py` inside the archive if submitting directly under Kaggle's `main.py` entrypoint requirement.

---

## 5. Team Contributors

| Contributor | Role & Contributions |
| :--- | :--- |
| **Key Tran** | Baseline V1, Utility Scheduler V2 (`main.py`), Colab agent pipelines (`Key_google_colabs/`), and Behavior Cloning integration with animal & crop selection (`v2.2`) |
| **Connor Tran** | V1 Wheat Baseline (`evaluation/v1_wheat_baseline.py`), Multi-Seed Tournament Benchmark Suite (`evaluation/tournament_benchmark.py`), Replay Analytics Pipeline (`evaluation/replay_analyzer.py`), project collaboration, and repository support |
| **Jean Guo** | Multi-unit `FarmPolicy`, exact legality masking, `VecKag21` vectorized runner, `SnapshotLeague` PPO self-play, stability fixes, and offline replay BC (`behavior_clone_RL/`) |
| **Kavya Bharadwaj** | Market price modeling, livestock/land/metered-selling economics, and Penalty-Aware Economic Orchestrator V2 (`Economic_Orchestrator/`) |
