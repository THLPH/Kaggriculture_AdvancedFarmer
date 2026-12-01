"""V1 Wheat Baseline: deterministic single-farmer Kaggriculture agent.

Self-contained and Python standard-library only. Operates strictly within the
starting 5x5 NW quadrant using fixed task priorities:
    Water (endangered -> routine) > Harvest > Dig Weeds > Plant

Uses deterministic Manhattan routing, keeps plot count within a single farmer's
daily watering capacity, and automatically sells shed produce each turn.
"""

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple


WHEAT_SEED_COST = 10
WHEAT_FIRST_YIELD_DAY = 2
WHEAT_MAX_YIELD_DAY = 4
DEFAULT_SEASON_DAYS = 30
TURNS_PER_DAY = 24

# Single-farmer sustainable cap on the 5x5 NW quadrant within 24 turns/day.
MAX_WHEAT_PLOTS = 10
# Freshly planted seeds start with consecutive_unwatered=1; stop planting late
# in the day so new seeds can always be watered before the end-of-day refresh.
PLANT_CUTOFF_HOUR = 20
MAX_MARKET_ORDERS = 10
DROP_CARRY_THRESHOLD = 20

Position = Tuple[int, int]
Action = List[Any]

# Module-level goal telemetry updated in-place on every agent() call for
# RL/DAgger/BC pipelines that inspect exact teacher intent alongside actions.
_INTENT: Dict[str, Any] = {"target": None, "task": "pass"}


def _get(obj: Any, key: str, default: Any = None) -> Any:
    """Read dict-like and attribute-like observations without raising."""
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _as_dict(value: Any) -> Dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _as_pos(raw_pos: Any, default: Position = (0, 0)) -> Position:
    try:
        return (int(raw_pos[0]), int(raw_pos[1]))
    except (TypeError, ValueError, IndexError):
        return default


@dataclass(frozen=True)
class CandidateTask:
    """Candidate farmer action with deterministic priority tie-breakers."""

    priority: float
    dist_farmer: int
    dist_shed: int
    position: Position
    action: Action
    name: str

    def sort_key(self) -> Tuple[float, int, int, int, int, str]:
        return (
            self.priority,
            self.dist_farmer,
            self.dist_shed,
            self.position[1],
            self.position[0],
            self.name,
        )


class StateView:
    """Defensive parser for Kaggriculture public and private observations."""

    def __init__(self, obs: Any):
        self.raw = obs
        self.player = int(_get(obs, "player", 0) or 0)
        self.step = int(_get(obs, "step", 0) or 0)
        self.day = int(_get(obs, "day", self.step // TURNS_PER_DAY) or 0)
        self.hour = int(_get(obs, "hour", self.step % TURNS_PER_DAY) or 0)

        farms = _get(obs, "farms", []) or []
        self.valid = bool(farms) and 0 <= self.player < len(farms)
        self.farm = farms[self.player] if self.valid else {}
        self.tiles = _get(self.farm, "tiles", []) or []
        self.board_size = len(self.tiles) if self.tiles else 10
        self.money = float(_get(self.farm, "money", 0) or 0)

        half = self.board_size // 2
        default_shed_pos = (max(0, half - 1), max(0, half - 1))
        self.farmer: Position = _as_pos(
            _get(self.farm, "farmer", default_shed_pos), default=default_shed_pos
        )
        self.hands: List[Position] = [
            _as_pos(h, default=default_shed_pos)
            for h in (_get(self.farm, "hands", []) or [])
        ]

        private = _get(obs, "private", {}) or {}
        self.shed = _as_dict(_get(private, "shed", {}) or {})
        self.seeds = _as_dict(_get(private, "seeds", {}) or {})
        inventories = _get(private, "inventories", []) or []
        self.farmer_inventory = _as_dict(inventories[0]) if inventories else {}


def manhattan_distance(a: Position, b: Position) -> int:
    """Return L1 grid distance between two board positions."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def manhattan_step(source: Position, target: Position) -> Action:
    """Return one deterministic horizontal-first Manhattan move toward target."""
    sx, sy = source
    tx, ty = target
    if sx < tx:
        return ["EAST"]
    if sx > tx:
        return ["WEST"]
    if sy < ty:
        return ["SOUTH"]
    if sy > ty:
        return ["NORTH"]
    return ["PASS"]


def shed_access_tiles(board_size: int) -> List[Position]:
    """Return the four center tiles orthogonally adjacent to the shed."""
    half = board_size // 2
    return [
        (half - 1, half - 1),
        (half, half - 1),
        (half - 1, half),
        (half, half),
    ]


def nw_tiles(state: StateView) -> Iterable[Tuple[int, int, Any]]:
    """Yield (x, y, tile) strictly within the starting 5x5 NW quadrant."""
    half = state.board_size // 2
    for y in range(min(half, len(state.tiles))):
        row = state.tiles[y]
        for x in range(min(half, len(row))):
            tile = row[x]
            if tile != "LOCKED":
                yield x, y, tile


def count_nw_farm_state(state: StateView) -> Tuple[int, int]:
    """Return (active_plant_count, open_empty_or_weed_count) in the NW quadrant."""
    plants = 0
    open_slots = 0
    for _, _, tile in nw_tiles(state):
        if tile is None:
            open_slots += 1
        elif isinstance(tile, dict):
            kind = tile.get("kind")
            if kind == "PLANT":
                plants += 1
            elif kind == "WEED":
                open_slots += 1
    return plants, open_slots


def select_farmer_task(state: StateView) -> Optional[CandidateTask]:
    """Select the highest-priority farmer task in the NW quadrant."""
    half = state.board_size // 2
    nw_shed = (max(0, half - 1), max(0, half - 1))
    plant_count, _ = count_nw_farm_state(state)
    wheat_seeds = int(state.seeds.get("WHEAT", 0) or 0)
    can_plant_wheat = (
        plant_count < MAX_WHEAT_PLOTS
        and wheat_seeds > 0
        and state.hour <= PLANT_CUTOFF_HOUR
        and state.day + WHEAT_FIRST_YIELD_DAY < DEFAULT_SEASON_DAYS
    )

    candidates: List[CandidateTask] = []

    for x, y, tile in nw_tiles(state):
        pos = (x, y)
        d_farmer = manhattan_distance(state.farmer, pos)
        d_shed = manhattan_distance(nw_shed, pos)

        if isinstance(tile, dict) and tile.get("kind") == "PLANT":
            watered = bool(tile.get("watered_today", False))
            consecutive = int(tile.get("consecutive_unwatered", 0) or 0)
            age = state.day - int(tile.get("planted_day", state.day))
            units = int(tile.get("yield_units", 0) or 0)

            # 1. Water (endangered plants first, then routine daily watering)
            if not watered:
                prio = 0.0 if consecutive >= 1 else 1.0
                name = "rescue-water" if consecutive >= 1 else "water"
                candidates.append(
                    CandidateTask(prio, d_farmer, d_shed, pos, ["WATER"], name)
                )

            # 2. Harvest mature plants (early harvest allowed in the final 2 days)
            harvest_age = (
                WHEAT_FIRST_YIELD_DAY
                if state.day >= DEFAULT_SEASON_DAYS - 2
                else WHEAT_MAX_YIELD_DAY
            )
            if units > 0 and age >= harvest_age:
                candidates.append(
                    CandidateTask(2.0, d_farmer, d_shed, pos, ["HARVEST"], "harvest")
                )

        # 3. Dig Weeds
        elif isinstance(tile, dict) and tile.get("kind") == "WEED":
            candidates.append(
                CandidateTask(3.0, d_farmer, d_shed, pos, ["DIG"], "dig")
            )

        # 4. Plant Wheat
        elif tile is None and can_plant_wheat:
            candidates.append(
                CandidateTask(4.0, d_farmer, d_shed, pos, ["PLANT", "WHEAT"], "plant")
            )

    # Safeguard: deposit carried wheat before end-of-season or if inventory builds up.
    carried = sum(max(0, int(v or 0)) for v in state.farmer_inventory.values())
    endgame_drop = state.day >= DEFAULT_SEASON_DAYS - 1 and state.hour >= 18
    if carried > 0 and (carried >= DROP_CARRY_THRESHOLD or endgame_drop):
        nearest_shed = min(
            shed_access_tiles(state.board_size),
            key=lambda p: (manhattan_distance(state.farmer, p), p[1], p[0]),
        )
        candidates.append(
            CandidateTask(
                1.5,
                manhattan_distance(state.farmer, nearest_shed),
                0,
                nearest_shed,
                ["DROP"],
                "drop",
            )
        )

    if not candidates:
        return None
    return min(candidates, key=lambda task: task.sort_key())


def build_market_orders(state: StateView) -> List[Action]:
    """Sell all shed produce automatically and buy needed wheat seeds."""
    orders: List[Action] = []

    for item in sorted(state.shed.keys()):
        qty = int(state.shed.get(item, 0) or 0)
        if qty > 0:
            orders.append(["SELL", item, qty])

    if state.day + WHEAT_FIRST_YIELD_DAY < DEFAULT_SEASON_DAYS:
        plants, open_slots = count_nw_farm_state(state)
        wheat_seeds = int(state.seeds.get("WHEAT", 0) or 0)
        target_room = max(0, MAX_WHEAT_PLOTS - plants - wheat_seeds)
        slot_room = max(0, open_slots - wheat_seeds)
        affordable = int(max(0.0, state.money) // WHEAT_SEED_COST)
        n_buy = min(target_room, slot_room, affordable)
        if n_buy > 0:
            orders.append(["BUY_SEED", "WHEAT", n_buy])

    return orders[:MAX_MARKET_ORDERS]


def agent(obs: Any, config: Any = None) -> Dict[str, Any]:
    """Kaggle entry point for the deterministic V1 Wheat baseline agent."""
    try:
        state = StateView(obs)
        if not state.valid:
            _INTENT.update({"target": None, "task": "pass"})
            return {"farmer": ["PASS"], "hands": [], "market": []}

        task = select_farmer_task(state)
        if task is None:
            _INTENT.update({"target": None, "task": "pass"})
            farmer_action: Action = ["PASS"]
        else:
            _INTENT.update(
                {
                    "target": (int(task.position[0]), int(task.position[1])),
                    "task": task.name,
                }
            )
            if state.farmer == task.position:
                farmer_action = task.action
            else:
                farmer_action = manhattan_step(state.farmer, task.position)

        hands_actions: List[Action] = [["PASS"] for _ in state.hands]
        market_orders = build_market_orders(state)
        return {
            "farmer": farmer_action,
            "hands": hands_actions,
            "market": market_orders,
        }
    except Exception:
        _INTENT.update({"target": None, "task": "pass"})
        return {"farmer": ["PASS"], "hands": [], "market": []}
