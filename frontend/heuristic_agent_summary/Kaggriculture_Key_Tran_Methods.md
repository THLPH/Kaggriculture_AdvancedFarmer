# Kaggriculture — Early Methods and Experiments

**CSC 8850: Advanced Machine Learning | Fall 2026**  
**Contributor: Key Tran**

## Scope

This summary describes my individual early development experiments for Kaggriculture in September 2026. It is intended for integration into the final group presentation, not as a description of the entire group's final agent. All results below are local evaluations, not official Kaggle leaderboard results.

## 1. Advanced Farmers V1 — Rule-Based Baseline (September 19)

**Objective:** Establish a reliable, interpretable farming policy before experimenting with more advanced methods.

**Methods:**
- Normalize and defensively parse game observations.
- Use a crops-first strategy targeting 20 plots, approximately 40% wheat and 60% carrots, with two low-cost hired workers per day.
- Assign tasks greedily by fixed priority: emergency watering, harvesting, routine watering, planting/depositing, and weed removal.
- Route workers using Manhattan distance and reserve distinct task targets.
- Manage seed inventory, sell produce continuously, and liquidate remaining stock near the end of the season.
- Exclude animals, fertilizer optimization, land expansion and speculative market strategies to keep the baseline interpretable.

**Rationale:** A simple deterministic policy reduces implementation risk, provides predictable cash flow, and establishes a reference for subsequent experiments.

**Evaluation:** Official local `kaggle-environments` 1.32.7 simulator; 720 turns per match; ten deterministic seasons per opponent with alternating player positions.

| Opponent | Wins | Mean V1 final coins | Mean opponent final coins |
|---|---:|---:|---:|
| Passive | 10/10 | 7,302.0 | 3,000.0 |
| Random | 10/10 | 7,197.9 | 0.0 |
| Official starter | 10/10 | 7,170.2 | 3,445.5 |

V1 passed 7/7 automated tests and won 4/4 additional stress-test matches against the starter with ten times the default weed spawn probability. This established a dependable baseline, not competitive superiority over other Kaggle submissions.

## 2. Advanced Farmers V2 — Utility-Based Worker Scheduling (September 20)

**Objective:** Improve worker coordination without changing the underlying farming and market strategies.

**Methods:** Replace sequential greedy task assignment with a global multi-worker utility maximization approach:

```text
Utility(worker, task) = task value
                      - travel cost
                      - action cost
                      + urgency bonus
                      + continuity bonus
                      + local chain bonus
```

- Jointly select worker-task assignments to maximize total utility.
- Reserve task targets, seeds and available planting capacity to avoid conflicts.
- Prioritize reachable, urgent watering tasks before daily deadlines.
- Encourage workers to continue productive tasks locally rather than repeatedly crossing the farm (e.g., harvest → plant → water).
- Keep the V1 crop mix, worker count, routing and market strategy largely unchanged to isolate scheduling changes.

**Rationale:** Individually optimal greedy decisions may be inefficient for the workforce as a whole. Coordinated assignment reduces avoidable travel and conflicting tasks.

**Evaluation:** 5,000 deterministic synthetic scenarios with three workers and eight equally valuable task locations, designed to isolate assignment distance. V2 passed 8/8 automated tests.

| Metric | V1 greedy | V2 global |
|---|---:|---:|
| Mean assignment distance | 9.6726 tiles | 9.4178 tiles |

- Mean distance reduction: approximately 2.63%.
- Improved: 678 scenarios; tied: 4,322; worse: 0.
- A concrete unit-test example reduced total assignment distance from 9 to 7 tiles.

**Limitation:** The synthetic results demonstrate improved assignment efficiency, not improved final game scores. A full-season V2-vs-V1 benchmark was prepared but was not verified at this stage because the required simulator package was unavailable in the build environment.


## Suggested presentation integration

| Stage | Method | Main finding |
|---|---|---|
| V1 | Rule-based farming and greedy scheduling | 10/10 wins against official starter; 7,170 vs. 3,446 mean coins |
| V2 | Global utility-based worker assignment | 2.63% less mean travel in synthetic tests |

