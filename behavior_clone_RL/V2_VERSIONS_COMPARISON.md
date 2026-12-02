# Kaggriculture RL v2.1 → v2.7: approaches compared

Every version uses the same recipe: **behavior cloning (BC) for a warm start, then PPO self-play against a league.** What changes from version to version is:
- the **teacher** that BC copies;
- **how BC data is gathered**;
- **how PPO is kept stable**.

For the full v2.2 design, see [`V2_2_RL_STRUCTURE.md`](./V2_2_RL_STRUCTURE.md).

## At a glance

| Ver | BC teacher(s) | Primary teacher | BC data | Model / action design | Main new idea |
|---|---|---|---|---|---|
| **2.1** | Starter bot (carrots only) | starter | Fixed set of expert games + 1 DAgger round | `FarmPolicy`: flat 27 farmer / 22 market actions, 4 hands | Animals, hired hands, learned selling, self-play league |
| **2.2** | "Combined expert": Key V2 scheduler + Orchestrator economics + starter crop core, merged by hand | combined | Same as 2.1 | Same as 2.1 | One expert that owns every decision; exploration phase |
| **2.3** | Key V2 vs KB (Orchestrator V1), the original agents run unchanged | KB | **Unlimited**: fresh teacher-vs-teacher games + real DAgger | v3 base: **goal head** (move = target tile), teacher flag, GPU ring buffer | Treat scripted agents as an unlimited source of labeled data |
| **2.4** | Key V2 vs **KB V2** | KB V2 | Same as 2.3 | Same as 2.3 | Stronger teacher (KB V2 beat KB V1 4/4) |
| **2.5** | **Key V2 only** (self-play) | Key | Same as 2.3 | Same as 2.3 | Single-teacher control run |
| **2.6** | **KB V1 vs KB V2** | KB V2 | Same as 2.3 | Same as 2.3 | Two strong teachers from the same family |
| **2.7** | **Connor (wheat baseline) vs Key V2 vs KB V2** | KB V2 | Same as 2.3, 3-teacher mix | Same as 2.3, teacher flag 0/1/2 | Three different strategies; KB V2 leads |

Teacher strength, measured in-game:

| Teacher | Final $ in testing |
|---|---|
| KB V2 | $45–68k |
| KB V1 | $50–61k vs Key |
| Key V2 | $8–15k |
| Connor | $6–8k |
| Masked random play | $0 |

## How each version builds on the last

### v2.1: the baseline
- **Where it started.** v2.1 introduced the full game contract: animals, hired hands, and learned selling. Its 75/75 legality test means the masks never allow an illegal action.
- **BC.** Plain BC on the starter bot failed: 93% of its labels are PASS and 98% are NOOP. Weighted cross-entropy, one DAgger round and a logit-prior calibration fixed this. The clone reached **$3.8k**, slightly above the starter's $3.6k.
- **PPO.** Temperature calibration (entropy target 0.4), an entropy schedule, value warm-up and a fading KL anchor to the BC model.
- **Curriculum.** Phase 1 sells by script. Phase 2 learns selling and adds frozen snapshots of itself to the league.

### v2.2: a better teacher by hand-merging agents
- **Teacher.** Three agents merged, with one owner per decision:
  - Key V2: routing and assigning tasks to units.
  - Orchestrator: selling, buying animals and land.
  - Starter: crop core.
- **Labels.** Hands now get real labels instead of PASS-only.
- **PPO changes.** Entropy target 0.55, an anchor lasting 50 epochs, and an exploration temperature for the first 3 epochs.
- **Limitation.** The merged expert is new code that nobody has proven, and data is still a fixed batch.

### v2.3: unlimited BC data from unmodified agents
- **Base.** Rebuilt on the **v3 base**:
  - **Goal head.** The agent picks a target tile, and a router turns it into moves.
  - **Teacher flag.** Records which agent produced each training example.
  - **Buffer.** fp16 ring buffer on the GPU.
  - **Goal commitment.** Keeps the same target for 12 steps, so the goal head stops oscillating.
- **Teachers.** Key and KB run unchanged. Each one's intended target is read out of the agent and used as the goal label.
- **Data.** Fresh teacher-vs-teacher games on demand. **Real DAgger:** a shadow teacher labels the states the clone itself visits, with the clone's share of moves rising over rounds (teacher share 0.5, halved each round).
- **Market assist.** The teacher scripts SELL orders and order sizes while the network learns BUY/HIRE.
- **PPO stability**, added after the first v2.3 run collapsed at epoch 44:

  | Fix | What it does |
  |---|---|
  | KL early stop | Ends the update once the policy has moved too far from the previous one |
  | Anchor floor | KL anchor to the BC model never reaches 0 |
  | Best-checkpoint restore | Saves `ppo_best.pt` and falls back to it on early stop |
  | Sampled-mode selection | Picks checkpoints by sampled score, not greedy |
  | HTML replay per checkpoint | Saves a replay of the best model next to its weights |

- **Result.** PPO reached $13.9k (greedy) / $15.2k (sampled) at epoch 44 before collapsing. That is about **4× the v2.1 clone**.

### v2.4 / v2.5: teacher swaps, same machinery
- **v2.4** swaps KB V1 for **KB V2** as the primary teacher.
- **v2.5** uses **Key V2 alone** as a single-strategy comparison. Key is much weaker but more consistent ($8–9k against itself).

### v2.6: KB vs KB V2
- **Teachers.** Two strong agents from the same family, with KB V2 as primary.
- **First run.** Peaked at $8.6k (sampled) at epoch 14, then collapsed with entropy at 0.38. The policy became **too certain**, the opposite of v2.3's failure.

### v2.7: three teachers
- **Teachers.** Connor's wheat baseline (`evaluation/v1_wheat_baseline.py`), Key V2 and KB V2, with **KB V2 as primary** (teacher flag 0 at inference).
- **Goal labels.** Connor's target is read out the same way as KB's.
- **Why.** Gives the most varied set of states to learn from.

## Shared change across v2.3–v2.7: adaptive entropy

v2.3 collapsed by being too random and v2.6 by being too certain. To guard against both, all of v2.3–v2.7 now have an **adaptive entropy bonus**:

| Measured entropy | Action on the entropy coefficient | Limit |
|---|---|---|
| Below 0.6 | ×1.5 per epoch | at most 0.03 |
| Above 0.8 | ÷1.5 per epoch | at least 0.001 |

The coefficient starts at 0.003. Setting `adaptive_entropy = False` restores the fixed schedule.

## What we've learned

1. **Teacher quality caps the data, but not the clone.** More data improves per-step accuracy (20 games: farmer 82.5%, goal 44.7%, market 93%). Yet a pure clone still only reaches about **$2.8k**, around 7% of the teacher, because small errors add up and it drifts off the teacher's path. BC is a good starting point, not a finished policy.
2. **PPO does the real work, and stability is the bottleneck.** The gains from BC to PPO are real (v2.3: $2.8k → $14k), but every long run has collapsed so far. The collapse fixes and the adaptive entropy band are aimed at keeping the peak.
3. **Pure self-play from random moves is not viable.** Masked random play scored $0 in 9/9 games, so the BC warm start is still needed.

## Which notebook to run

| Goal | Notebook |
|---|---|
| Strongest single teacher | v2.4 or v2.6 (KB V2 primary) |
| Most varied training states | v2.7 |
| Baseline / control | v2.3 (original KB) or v2.5 (Key only) |
