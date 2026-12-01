# Kaggriculture RL v2.2 — Structure & Agent Merge

Companion documentation for [`Kaggriculture_RL_v2_2.ipynb`](./Kaggriculture_RL_v2_2.ipynb)
(built on this branch from v2.1). Two halves: **(1)** the main RL structure — what
trains, on what signal, in what order; **(2)** the agent merge — which pieces of
which source agent became the v2.2 BC starter ("combined expert"), what is new,
and how conflicts between the merged agents are prevented.

---

## 1. The main RL structure of v2.2

v2.2 is **PPO with a behavior-cloned warm start**, trained by self-play against a
league. Nothing about the *learner* changed from v2.1 — same model, action tables,
vectorized runner, and PPO update. What changed is the **teacher** (the expert being
cloned) and the **exploration schedule**.

### 1.1 Pipeline (run order in the notebook)

```
real env ──> COMBINED EXPERT (section 6c)
                 │  plays full seasons vs starter; every state labeled
                 ▼
        BC DATA  (S, G, farmer-mask, farmer-label, market-mask, market-label)
                 │
                 ▼
   [7] BEHAVIOR CLONE ─ weighted CE ─> logit-prior adjust ─> 1 DAgger round
                 │
                 ▼
   [8] TEMPERATURE CALIBRATION ─ divide actor heads by T until sampled
                 │                     entropy ≈ target (0.55 nats)
                 ▼
   [9] PPO ─ self-play league (starter / random / frozen snapshots of itself)
                 │         phase 1: scripted auto-sell ── phase 2: learned selling
                 │         exploration phase: logits/T for the first epochs
                 ▼
  [10] EVAL vs starter / random / snapshots ─ [11] package submission.py
```

### 1.2 The model — `FarmPolicy`

One shared policy network for every unit and the market, unchanged from v2.1:

| Piece | Shape | Notes |
|---|---|---|
| conv trunk | 24→32→64 channels, 3×3 | encodes a 10×10 unit-perspective board |
| globals MLP | 56→64 | money, seeds, shed, prices, units, animals… |
| torso | (64·10·10 + 64)→512, ReLU | single 512-wide hidden layer |
| `farmer_head` | 512→27 | per-unit action, one head reused for farmer *and* every hand |
| `market_head` | 512→22 | evaluated on **unit 0 (the farmer) only** |
| `value_head` | 512→1 | state value from unit 0's view |

Actions are **flat tables** (frozen since v2.1): `FARMER_ACTIONS[27]` (moves, PASS,
WATER, HARVEST, DIG, PLANT_×5, FERTILIZE, PICKUP_FERTILIZER, BUILD_×2, PLACE_×3,
FEED, CARE, COLLECT_FERTILIZER, PICKUP_×4) and `MARKET_ACTIONS[22]` (NOOP, BUY_SEED_×5,
BUY_FERTILIZER, BUY_LAND, BUY_WHEAT, BUY_ANIMAL_×3, HIRE, SELL_×9). Every sample is
drawn from a `Categorical` over `logits.masked_fill(~legal_mask, -1e9)`, so **the
network can never choose an illegal action** — legality comes from
`action_masks2(obs, unit)`, an exact mirror of the engine's rules.

### 1.3 The training loop — `VecKag21` + `train_ppo`

- **Vectorized envs** (`VecKag21`, `n_envs=16` full / `4` smoke): each env pairs the
  policy against a league-sampled opponent. Per step it stores `(S, G, FM, MM)` for
  **every unit slot** (`U = 1 + max_hands = 5`).
- **Reward**: `Δmoney × reward_scale` per step (dense proxy for season earnings), plus
  episode-final money logged for the league's per-opponent scores.
- **GAE(λ)** advantages, PPO clip, value warm-up epochs (value-head-only), grad clip.
- **Curriculum** (two phases):
  - *Phase 1* (epoch < `phase2_epoch`): `auto_sell=True` — SELL actions are masked
    **off** for the learner; scripted metered selling appends the SELL orders. The
    learner concentrates on board actions + BUY decisions.
  - *Phase 2*: SELL classes go live (`auto_sell=False`) and the league starts
    admitting **frozen snapshots** of earlier selves (`SnapshotLeague`) — self-play.
- **KL anchor**: for the first `anchor_epochs` PPO epochs, a KL term to the frozen
  BC model pulls the policy back toward the expert; it anneals to 0 and disappears.

### 1.4 What is *new* in v2.2 (the learner-side changes)

| Change | v2.1 | v2.2 | Why |
|---|---|---|---|
| BC teacher | starter bot (carrot-only) | **combined expert** (6c) | richer labels: hands, animals, hiring, price-aware crops |
| `target_entropy` | 0.4 nats | **0.55 nats** | v2.1 init was too peaked → PPO had nothing to explore |
| `ent_coef` decay | 0.01 → 0.005 | **0.01 → 0.003** | v2.2.1: 0.02 was too hot (see post-mortem below) |
| KL anchor | 0.05 → 0 over 15 ep | **0.05 → 0 over 50 ep** | v2.2.1: the anchor must **outlive** the exploration window |
| League mix p1 | starter 0.6 / random 0.4 | **starter 0.5 / random 0.5** | random opponents widen state coverage early |
| **Exploration phase** | — | **`act_multi(..., temp=explore_temp)`** — rollout sampling *and* the PPO update divide logits by `T=1.3` for the first `explore_epochs` epochs — v2.2.1: **3** (was 15) | ratio math stays consistent while value warm-up sees diverse data; the window now ends before the anchor does |
| **Mode-collapse alarm** | — | **greedy eval every 5 epochs; 3 consecutive checks below 50% of the running best → early stop** (`ppo_collapsed.pt` saved, message says reload `bc_init.pt`) | the first v2.2 Colab run converged to do-nothing ($3,000) silently |
| **BC resume** | — | `bc_resume=True`: if `checkpoints/bc_init.pt` exists, load it instead of re-collecting expert data | expert collection is expensive; a rerun after a collapse shouldn't pay for it again |
| BC collection | 1 env-seq via the runner | **`bc_envs` parallel real-env episodes** (seeds drawn from a fixed rng) | more/fresher expert data per fit |

**Why the exploration changes matter**: v2.1's failure mode was that BC produced an
extremely peaked policy (≈0.25 nats entropy); PPO then saw ratios ≈ 1, KL ≈ 0 and
converged onto "the starter bot ±ε" within a handful of epochs — it never
*visited* states the starter never shows (animals mid-relay, hired-hand logistics,
price swings). v2.2 starts the policy hotter (0.55), decays the entropy bonus
slower, releases the anchor earlier, and — the biggest lever — **samples its first
PPO epochs at temperature 1.3 on both sides of the ratio** so the update stays
unbiased while the rollout distribution is deliberately wider.

#### 1.4.1 Post-mortem: the first Colab run (v2.2 → v2.2.1)

The first full Colab run of v2.2 converged to **do-nothing** — final money froze at
exactly the starting $3,000 while the starter bot finished at ~$2,400. The log
showed the mechanism: `final$ 1` at epoch 0 (the hot-sampled policy burned its whole
budget and never completed a farm loop), sampled **entropy rising to 3–4.7 nats**
(the 0.02 entropy bonus + T=1.3 rollouts), and the **KL anchor already annealed to
zero by epoch 10 while the hot phase ran to epoch 15** — during the most chaotic
epochs nothing tied the policy to the expert. PPO's reward is Δmoney, so "spend and
fail" scored worse than "do nothing"; the optimizer correctly chose do-nothing, and
the league then filled with do-nothing snapshots, locking it in. v2.2.1 rebalances
the set: entropy bonus back to 0.01, anchor 0.05 over 50 epochs (outliving the
3-epoch exploration window), plus the mode-collapse alarm above. Lesson recorded:
**the anchor, entropy bonus, and rollout temperature must be tuned as one set —
weakening the anchor while heating everything else was the error.**

#### 1.4.2 Run 2 post-mortem (v2.2.1 → v2.2.2)

The second Colab run (anchor 0.05/50, ent_coef 0.01) improved the symptoms —
sampled entropy stayed ≤ 3 nats (never the 4.7 explosion), the anchor held to
epoch 50 — but `final$` tracked the same curve as run 1 (0 → 2945 by epoch 60,
creeping to the 3000 do-nothing attractor). Post-mortem found **two bugs in the
v2.2.1 safety net as shipped**: (a) the mode-collapse alarm state
(`best_greedy, bad_greedy`) was initialized **inside** the epoch loop, so it reset
every epoch and the alarm could never accumulate — it has never fired in any run;
(b) greedy checks ran at `done_epochs % 5 == 0` (epochs 4, 9, 14 …) while logs
print at `epoch % 5 == 0` (0, 5, 10 …) — mutually exclusive, so **no log line has
ever shown a GREEDY score**. Both runs were blind. v2.2.2: alarm state hoisted
across epochs, greedy checks aligned with logged epochs (a GREEDY score now prints
in every 5th log line, starting at epoch 0 = the post-BC baseline). Also reverted
to v2.1's proven `target_entropy = 0.4` (0.55 made sampled play catastrophic) and
`explore_temp = 1.0` (hot sampling produced $0–1 episodes in both runs). Open
question after two collapsed runs: the **BC init's sampled quality** — the
BC-stage cell outputs (label histogram, post-BC eval, temperature grid) have never
been inspected; PPO cannot be judged until that gate is seen.

### 1.5 Section map of the notebook

| § | Content | v2.1 → v2.2 |
|---|---|---|
| 0 | setup, `SMOKE`, CONFIG | config gains exploration block |
| 1 | constants, exact market pricing, action tables | unchanged |
| 2 | unit-perspective encoder (24 spatial, 56 globals) | unchanged |
| 3 | `action_masks2`, index→order decoders, `build_action_dict2` | unchanged |
| 4 | `FarmPolicy`, `masked_categorical`, `act_multi` | **`temp` parameter added** |
| 5 | `SnapshotOpponent`, `SnapshotLeague` | unchanged |
| 6 | `VecKag21` vectorized runner | unchanged |
| **6c** | **the combined expert** | **new** |
| 7 | BC: labels, data collection, weighted fit, DAgger, logit adjust | **rewritten for the combined expert** |
| 8 | post-BC temperature calibration | mechanism unchanged, target 0.55 |
| 9 | `train_ppo` | **exploration temperature + mode-collapse alarm wired in** |
| 10 | final eval + **🎬 replay cell** (`replay_vs_starter.html`, browser-downloadable on Colab) | replay cell new |
| 9 (checkpoints) | **every `.pt` checkpoint also renders `trained_vs_starter_ep{N}.html`** into `checkpoints/` (`ckpt_replay` flag) — watch behavior evolve across training, not just scores | v2.2.2 addition |
| 11–13 | submission packaging, mp runner, outlook | unchanged |

---

## 2. The agent merge — how the three agents became the v2.2 BC starter

### 2.1 The three sources

| Source | Location | What it was |
|---|---|---|
| **Starter bot** ("carrot farmer") | env built-in | single farmer, plants/harvests/waters carrots, buys seeds when out; never hires, never touches animals, never responds to prices |
| **Key's V2 agent** | `Key_google_colabs/Kaggriculture_V2_Colab.ipynb` | crops-first economy + **utility-based worker scheduler** (global assignment, travel cost, continuity memory, rescue-water deadlines) |
| **Economic Orchestrator** | `Economic_Orchestrator_Colab/Kavya_Economic_Orchestrator.ipynb` | **market economics**: exact price model, metered selling, ROI livestock buying, payback land buying, workload-scaled hiring, feed management |

### 2.2 The merge principle: **one owner per decision**

The three agents disagree on almost everything — crop choice (carrot-only vs fixed
40/60 wheat-carrot vs price-scored), task assignment (fixed priority vs utility
search), selling (dump-all at a floor vs metered batches), routing (two different
step functions). Interleaving their *outputs* would produce incoherent labels, and BC
would clone the confusion. Instead each **decision type** has exactly one owner
inside `combined_expert`, and the other agents' opinions on that decision are simply
not consulted:

| Decision | Owner | Source | Conflict avoided by |
|---|---|---|---|
| Board parsing / routing | `StateView`-style parse + `_step` | **Key V2** router intent (deterministic one-step Manhattan; larger-axis-first tie rule from the Orchestrator) | the Orchestrator's `_step` was **dropped**, not merged — there is exactly one router |
| Unit → task assignment | `expert_assign` — global utility search | **Key V2** (`UtilityTaskScheduler` logic: value − 6·dist + continuity + on-tile bonus, one unit per tile, `used_units` set) | every task — crop **and** animal — goes through the *same* reservation system; no unit is ever double-assigned, no tile double-worked |
| Crop choice | `choose_crop` | **New**, built on the Orchestrator's exact `price_at` model | Key's fixed 40/60 quotas and the starter's carrot rule are **not** consulted; a single scored choice is made and reused by both seed-buying and planting |
| Which animal to buy | `choose_animal` | **New** (Orchestrator's ROI idea, extended with shop-drift forecasting) | gated: no animal while one is in transit (`pending`), crops must be established first (`day ≥ 3`), a real operating buffer must remain |
| Market order pipeline | `expert_market_orders` | **Orchestrator** structure, Key's hire guard folded in | one **ordered** pipeline with a running `spend` accumulator and a 10-order cap — buys never double-spend the same money |
| Selling policy | metered batches inside the pipeline | **Orchestrator** | Key's "dump everything ≥0.6×base" was **dropped**: metering (≤3 premium / ≤8 bulk per turn) keeps the shared market from being flooded (which would crash prices for *both* players) |
| Hiring | early-hour hire block inside the pipeline | **Orchestrator** (workload-scaled) + Key's `hour ≤ 2` window | single `want_hands` formula — no second scheduler competing for the same hands |
| Crash shield | `try/except → PASS` | **Orchestrator** | wraps the *whole* expert, so a merge bug degrades a turn, never a season |

### 2.3 The animal loop (the substantive new strategy)

1. **Buy** (`choose_animal`): max ROI for the *remaining* season —
   `daily_value × payback_days / cost`, where
   `daily_value = (units/interval)·forecast_price·saturation + fertilizer_value − wheat_cost`.
   The **forecast price** is the exact engine price model with market inventory
   **projected forward along town-shop consumption** (`unlocked_shops` eat their
   products per `shopSellInterval`; single-product shops eat 2×; a small drift term
   stands in for shops unlocking randomly as the season progresses). This is how
   "random shops may take the products" enters the decision: e.g. wool ROI is
   discounted unless the yarn store is already running hot.
   Gates: `day ≥ 3` (crops establish first), no double-buy while one animal is in
   shed/inventory transit, an 800-coin buffer must survive the purchase.
2. **Placement**: structures are built on the empty tiles **closest to the board
   center** — adjacent to the shed access tiles — so every pickup/place/feed walk is
   1–2 tiles. (`struct_needed` counts pending animals vs free matching structures.)
3. **The relay through hired hands**: FEED is a `must_finish_today` **rescue task**
   (highest board value, ~200) inside the same global scheduler as rescue-watering;
   CARE (~95), COLLECT_FERTILIZER (~105), animal HARVEST (~115), PLACE (~90),
   PICKUP-from-shed (~70–75) are normal tasks. Because assignment is a global utility
   search with travel cost and continuity memory, idle hands naturally drift into the
   animal corner and stay there — a standing "hand 2 owns the animals" relay emerges
   without a hardcoded role.
4. **Feed management**: shed WHEAT is reserved (`keep_wheat = mouths·3 + 2`, never
   auto-sold — matching the runner's `wheat_reserve`); `BUY_PRODUCT WHEAT` fires when
   shed+carried wheat < 2× mouths; a PICKUP_WHEAT task feeds units that must FEED.

### 2.4 Crop choice (replacing carrot-only)

`choose_crop` scores every legal crop:

```
cycles_left = max(0.35, remaining_days / (2 · (days_to_first_yield + 1)))
score       = (forecast_price · units_per_harvest · cycles_left − seed_cost) / (days + 1)
```

- **Cycle-aware** (new in the final version): fast wheat/carrot replants compete
  honestly against slow melon upside — without this the expert bought 24 melon seeds
  on turn 0 and went bankrupt.
- **Opponent-aware**: market inventory is projected with the standing crops of *both*
  farms (shared market).
- **Finish-in-time gate**: `remaining < days + 1.5 ⇒ crop skipped` — never planted.
- Regrowth crops (strawberry ×1.5, tomato ×1.3) get premiums; melon ×0.6 a discount.
- **Labor-scaled planting budget**: `max_plots = min(22, 5·units + 2)` — never more
  plots than the hired units can actually water (the v2.1 failure of planting more
  than 1–2 units could service).
- **Staged seed buying** (≤8/turn behind an operating buffer, ≤24 total).

### 2.5 BC integration — what the expert feeds the learner

| Piece | v2.1 (starter teacher) | v2.2 (combined-expert teacher) |
|---|---|---|
| Farmer labels | unit 0 only; mostly PASS/PLANT_CARROT | **all `U` unit slots** get real labels (moves, WATER, FEED, CARE, PLACE, BUILD, PICKUP…) |
| Hand labels | PASS-only under PASS-only masks (starter never hires) | real labels for hired hands — the scheduler's actual per-unit assignment |
| Market labels | NOOP / BUY_SEED only | full table incl. HIRE, BUY_ANIMAL_×3, BUY_WHEAT, (phase 2) SELL_×9 |
| Label target | first BUY order | **first non-SELL order** (buys/hire are the pivotal classes); first SELL if only sells |
| Data collection | through the vec runner | `bc_envs` parallel **real-env episodes vs starter**, expert's full action dict (all 10 orders), masks with `auto_sell=False` so expert sells are legal targets |
| DAgger | 1 round relabeling visited states | same mechanism, on the v2.2 collector |
| Winner-recipe constants | ×20 BUY / ×50 NOOP weights, τ=1.5/0.3 — tuned to the starter's 93% PASS / 98.4% NOOP skew | structure kept; the fit **prints the new label histogram** so the weights are re-derived for the richer distribution before the long run |

### 2.6 Conflict-prevention checklist (the "how to avoid conflicting behavior" ask)

1. **One router** — Key's; the Orchestrator's was deleted, not merged.
2. **One assignment engine** — all crop *and* animal tasks flow through the single
   global utility search; `used_units` (one task per unit per turn) and
   `taken_pos` (one unit per tile per turn) are hard reservations.
3. **Rescue discipline** — FEED and rescue-WATER are `must_finish_today`: they are
   *dropped from consideration* (not down-weighted) if unreachable before the day
   refresh, so a unit never chases an impossible deadline while a possible task waits.
4. **One market pipeline** — a single ordered list with a running `spend` budget;
   hiring, feed buys, animal buys, land and seeds each check `money − spend ≥ buffer`
   before appending. No two decision blocks can overspend the same coin.
5. **Gated escalation** — animals only after crops exist (`day ≥ 3`), only one animal
   in transit at a time, planting scaled to labor. The merge can never spend its
   operating cash into a dead state.
6. **Single crop decision per state** — `choose_crop` runs once; seed-buying and
   planting consume the same choice, so the market head and farmer head are always
   trained on consistent labels.
7. **Sell metering, not dumping** — bounded batches per turn preserve market depth
   in the shared-market zero-sum setting; the wheat feed reserve is excluded from
   every sell path.
8. **Whole-expert crash shield** — any bug anywhere degrades one turn to PASS,
   never a crash (which forfeits the season).
9. **Masks as ground truth** — every expert label is verified against
   `action_masks2` before training (belt & braces in `collect_expert_data`), so the
   learner is never asked to imitate an illegal action.

### 2.7 Provenance table — source of every expert component

| Component | Origin | Notes |
|---|---|---|
| `_step` router (deterministic one-step Manhattan) | **Key V2** router + **Orchestrator** larger-axis-first tie rule | one router, not two |
| Travel cost −6, on-tile +10, continuity +12 | **Key V2** `_utility` | values folded into `expert_assign` |
| Rescue-water value, `must_finish_today` deadline | **Key V2** `_tasks`/`_utility` | same idea, new code |
| Plant-window (`hour ≤ 14`) & day-taper | **Key V2** | adapted to the chosen crop |
| Utility-hire guard (`hour ≤ 2`) | **Key V2** `MarketStrategy` | |
| Workload-scaled hand target | **Orchestrator** hire block | `(workload + 5) // 6`, min 2 while season remains |
| Metered selling (premium-first, ≤3/≤8 batches, season-scaled threshold, last-day dump) | **Orchestrator** | Key's floor-dump dropped |
| Exact market price model `price_at` / `market_price` | **engine constants** (v2.1 cell 1) | both agents' model, reused |
| ROI livestock buying | **Orchestrator** idea | **extended**: shop-drift price forecasting, transit gate, day-3 gate, buffer |
| Feed wheat management (reserve + BUY_PRODUCT) | **Orchestrator** | |
| Land payback rule | **Orchestrator** | `20 · 0.6 · 25 · (remaining−6) > 0.8·cost` |
| `SHOP_DEMAND` / shop-drift forecasting | **New** | built from the game README shop table |
| `choose_crop` (cycle-aware score) | **New** (Orchestrator's score idea, re-derived) | replaces starter carrot / Key 40-60 quotas |
| Structures-next-to-shed placement policy | **New** | user-specified: relay distance minimization |
| Animal task values (FEED 200 rescue, CARE 95, COLLECT 105, …) | **New** | Orchestrator priorities mapped into Key's utility scale |
| `used_units` one-task-per-unit reservation | **New (bug fix)** | the original merge let one unit win every assignment round |
| Crash shield | **Orchestrator** | wraps the whole expert |
| Carrot/wheat crop core (plant→water→harvest cycle) | **Starter bot** (concept) + **Key V2** (task values) | the "proven core" both built on |

### 2.8 Sanity gates (reproduced locally, real env)

- Full 720-turn season, expert vs starter: **expert $33,870 vs starter $3,611**,
  zero illegal actions (every unit action validated against `action_masks2`).
- BC pipeline end-to-end (collect → fit → logit-adjust → DAgger → greedy eval) runs
  and saves `checkpoints/bc_init.pt`.
- Intermediate failures caught by these gates and fixed before commit: turn-0
  melon-seed bankruptcy ($148) → cycle-aware scoring + staged buys; idle units while
  plants died → `used_units` assignment fix.

---

## 3. v3 addendum — BC from real top-agent episodes (simplified)

`kaggriculture_RL_v3.ipynb` = v2.2.1 + a new **BC source** (section 6d, inserted
before section 7). The learner, PPO, exploration set, collapse alarm, and replay
cell are untouched.

- **`bc_source = "top"`** (non-SMOKE default): the BC init is fit on the **recorded
  moves of the three downloaded top performers** — full episode JSONs dropped into
  `top_performers/` (one 720-step episode per file; per step both seats' recorded
  action *and* observation). No Kaggle credentials, no downloads, no scoring pass —
  every seat in every file is a top performer, so all seats are cloned.
- **Replay convention (verified against env 1.32.7 locally)**: `steps[t].observation`
  is the *post-action* state; the recorded `steps[t].action` was chosen from
  `steps[t−1].observation`. The loader pairs action[t] with that **pre-action**
  observation before encoding/masking. (Pairing with the post-action state
  mislabels ~97% of frames as illegal — this was found and fixed in testing.)
- **Labels**: recorded actions → frozen action-table indices (section-3 decoders'
  vocabulary). Ops outside the table (`DROP`, shed-side `PLACE <item>`) label as
  PASS for that unit; market label = first non-SELL order. Only the first
  `U = 5` units of each episode are cloned (top agents hire up to 13 hands).
- **Filter**: env-steps whose farmer or market label is illegal under its own mask
  are dropped (~17% in practice — genuinely illegal recorded attempts the env
  silently no-ops), never imitated. Tensors cache to `checkpoints/bc_top.pt`.
- **The combined expert stays** as the DAgger relabeler and the fallback
  (`bc_source = "expert"`, or automatically when `top_performers/` is missing).
- **Verified locally on the real three files**: parse (3570 env-steps kept),
  100% label legality, `bc_fit` converging, eval end-to-end. The downloaded
  agents' episode rewards: **$109k–$126k** — ~3× the hand-coded expert.