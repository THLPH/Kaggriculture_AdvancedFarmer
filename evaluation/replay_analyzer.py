"""Replay and episode trajectory analyzer for Kaggriculture.

Runs a live match (or loads a saved Kaggle replay JSON), extracts per-turn
economic and farm-state telemetry for both players, optionally writes CSV
telemetry, and produces a NeurIPS-style multi-panel figure
(evaluation/episode_trajectory.png).
"""

import argparse
import csv
import importlib.util
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


REPO_ROOT = Path(__file__).resolve().parent.parent
TURNS_PER_DAY = 24
DEFAULT_RESOURCES = ("WHEAT", "CARROT", "MELON", "EGG")
BUILTIN_AGENTS = {"starter", "random", "pass"}

BASE_PRICES: Dict[str, int] = {
    "WHEAT": 25,
    "CARROT": 35,
    "TOMATO": 60,
    "STRAWBERRY": 120,
    "MELON": 250,
    "EGG": 50,
    "MILK": 160,
    "WOOL": 200,
    "FERTILIZER": 100,
}


@dataclass
class EpisodeTelemetry:
    """Per-turn time series extracted from a two-player Kaggriculture episode."""

    labels: Tuple[str, str]
    resources: Tuple[str, ...]
    turns: List[int] = field(default_factory=list)
    days: List[float] = field(default_factory=list)
    money_p0: List[float] = field(default_factory=list)
    money_p1: List[float] = field(default_factory=list)
    prices: Dict[str, List[float]] = field(default_factory=dict)
    crops_p0: List[int] = field(default_factory=list)
    crops_p1: List[int] = field(default_factory=list)
    animals_p0: List[int] = field(default_factory=list)
    animals_p1: List[int] = field(default_factory=list)
    weeds_p0: List[int] = field(default_factory=list)
    weeds_p1: List[int] = field(default_factory=list)
    hands_p0: List[int] = field(default_factory=list)
    hands_p1: List[int] = field(default_factory=list)
    n_shops: List[int] = field(default_factory=list)
    unlock_events_p0: List[Tuple[float, int]] = field(default_factory=list)
    unlock_events_p1: List[Tuple[float, int]] = field(default_factory=list)


def _field(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _agent_label(spec: str) -> str:
    low = spec.strip().lower()
    if low == "starter":
        return "Starter"
    if low == "random":
        return "Random"
    if low == "pass":
        return "Pass"
    path = Path(spec)
    if path.name == "main.py":
        return "Utility V2 (main.py)"
    if path.name == "v1_wheat_baseline.py":
        return "V1 Wheat Baseline"
    return path.stem


def _resolve_agent_path(spec: str) -> Path:
    candidate = Path(spec)
    if candidate.is_file():
        return candidate.resolve()
    from_root = REPO_ROOT / spec
    if from_root.is_file():
        return from_root.resolve()
    raise FileNotFoundError(f"Agent file not found: {spec}")


def _load_agent_runner(spec: str) -> Any:
    low = spec.strip().lower()
    if low in BUILTIN_AGENTS:
        return low
    path = _resolve_agent_path(spec)
    mod_name = f"_kagg_replay_{path.stem}_{abs(hash(str(path)))}"
    module_spec = importlib.util.spec_from_file_location(mod_name, path)
    if module_spec is None or module_spec.loader is None:
        raise ImportError(f"Could not load module spec for {path}")
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[mod_name] = module
    module_spec.loader.exec_module(module)
    entry = getattr(module, "agent", None) or getattr(module, "main", None)
    if not callable(entry):
        raise AttributeError(f"Agent file {path} does not expose a callable agent(obs).")
    return entry


def load_replay_json(path: Path) -> Tuple[List[Any], Optional[Tuple[str, str]]]:
    """Load steps and optional TeamNames from a saved Kaggle replay JSON file."""
    with path.open("r", encoding="utf-8") as fp:
        data = json.load(fp)

    steps = data.get("steps")
    if not isinstance(steps, list) or not steps:
        raise ValueError(f"Replay file {path} contains no valid 'steps' list.")

    labels: Optional[Tuple[str, str]] = None
    info = data.get("info")
    if isinstance(info, dict):
        names = info.get("TeamNames")
        if isinstance(names, list) and len(names) >= 2:
            labels = (str(names[0]), str(names[1]))
    return steps, labels


def run_live_match(
    agent0: str,
    agent1: str,
    seed: int,
    steps: int,
    save_replay: Optional[Path] = None,
    make_fn: Optional[Any] = None,
) -> List[Any]:
    """Run a live kaggriculture episode and return its step history."""
    runner0 = _load_agent_runner(agent0)
    runner1 = _load_agent_runner(agent1)

    if make_fn is not None:
        env = make_fn(steps, seed)
    else:
        try:
            from kaggle_environments import make
        except ImportError as exc:
            raise ImportError(
                "kaggle-environments is required to run live matches. "
                "Install it with: pip install -U kaggle-environments, "
                "or pass --replay <replay.json>."
            ) from exc
        env = make(
            "kaggriculture",
            configuration={"episodeSteps": steps, "seed": seed},
            debug=True,
        )

    env.run([runner0, runner1])
    if save_replay is not None:
        save_replay.parent.mkdir(parents=True, exist_ok=True)
        with save_replay.open("w", encoding="utf-8") as fp:
            json.dump(env.toJSON(), fp)
    return env.steps


def _extract_shared_obs(step_frame: Sequence[Any]) -> Optional[Dict[str, Any]]:
    """Return the observation dictionary holding shared 'farms'/'market' fields."""
    fallback: Optional[Dict[str, Any]] = None
    for entry in step_frame:
        obs = _field(entry, "observation", None)
        if isinstance(obs, dict):
            if fallback is None:
                fallback = obs
            farms = obs.get("farms")
            if isinstance(farms, list) and len(farms) >= 2:
                return obs
    return fallback


def _count_farm_entities(farm: Dict[str, Any]) -> Tuple[int, int, int]:
    """Count (active_crops, active_animals, weeds) on a farm board."""
    crops = 0
    animals = 0
    weeds = 0
    for row in farm.get("tiles", []) or []:
        for tile in row:
            if not isinstance(tile, dict):
                continue
            kind = tile.get("kind")
            if kind == "PLANT":
                crops += 1
            elif kind in ("COOP", "PASTURE") and tile.get("animal"):
                animals += 1
            elif kind == "WEED":
                weeds += 1
    return crops, animals, weeds


def extract_telemetry(
    steps: Sequence[Any],
    resources: Sequence[str] = DEFAULT_RESOURCES,
    labels: Tuple[str, str] = ("Player 0", "Player 1"),
) -> EpisodeTelemetry:
    """Extract per-turn cash, price, crop, animal, and land-unlock time series."""
    res_tuple = tuple(r.strip().upper() for r in resources if r.strip())
    telemetry = EpisodeTelemetry(
        labels=labels,
        resources=res_tuple,
        prices={r: [] for r in res_tuple},
    )

    prev_quads = [1, 1]
    for idx, frame in enumerate(steps):
        if not isinstance(frame, (list, tuple)) or len(frame) < 2:
            continue
        obs = _extract_shared_obs(frame)
        if not obs:
            continue

        farms = obs.get("farms")
        if not isinstance(farms, list) or len(farms) < 2:
            continue

        turn = int(obs.get("step", idx) or 0)
        if "day" in obs and "hour" in obs:
            day = float(obs["day"]) + float(obs["hour"]) / float(TURNS_PER_DAY)
        else:
            day = float(turn) / float(TURNS_PER_DAY)

        f0, f1 = farms[0] or {}, farms[1] or {}
        m0 = float(f0.get("money", 0.0) or 0.0)
        m1 = float(f1.get("money", 0.0) or 0.0)
        c0, a0, w0 = _count_farm_entities(f0)
        c1, a1, w1 = _count_farm_entities(f1)
        h0 = len(f0.get("hands", []) or [])
        h1 = len(f1.get("hands", []) or [])

        q0 = len(f0.get("unlocked_quadrants", ["NW"]) or ["NW"])
        q1 = len(f1.get("unlocked_quadrants", ["NW"]) or ["NW"])
        if q0 > prev_quads[0]:
            telemetry.unlock_events_p0.append((day, q0))
            prev_quads[0] = q0
        if q1 > prev_quads[1]:
            telemetry.unlock_events_p1.append((day, q1))
            prev_quads[1] = q1

        market_prices = (obs.get("market") or {}).get("prices") or {}
        town_shops = (obs.get("town") or {}).get("unlocked_shops") or []

        telemetry.turns.append(turn)
        telemetry.days.append(day)
        telemetry.money_p0.append(m0)
        telemetry.money_p1.append(m1)
        telemetry.crops_p0.append(c0)
        telemetry.crops_p1.append(c1)
        telemetry.animals_p0.append(a0)
        telemetry.animals_p1.append(a1)
        telemetry.weeds_p0.append(w0)
        telemetry.weeds_p1.append(w1)
        telemetry.hands_p0.append(h0)
        telemetry.hands_p1.append(h1)
        telemetry.n_shops.append(len(town_shops))
        for res in res_tuple:
            default_px = BASE_PRICES.get(res, 1)
            telemetry.prices[res].append(float(market_prices.get(res, default_px)))

    if not telemetry.turns:
        raise ValueError("No valid observation frames found in episode steps.")
    return telemetry


def export_telemetry_csv(telemetry: EpisodeTelemetry, output_path: Path) -> Path:
    """Export extracted per-turn telemetry to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "turn",
        "day",
        "money_p0",
        "money_p1",
        "crops_p0",
        "crops_p1",
        "animals_p0",
        "animals_p1",
        "weeds_p0",
        "weeds_p1",
        "hands_p0",
        "hands_p1",
        "n_shops",
    ] + [f"price_{r.lower()}" for r in telemetry.resources]

    with output_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        for i in range(len(telemetry.turns)):
            row: Dict[str, Any] = {
                "turn": telemetry.turns[i],
                "day": f"{telemetry.days[i]:.4f}",
                "money_p0": f"{telemetry.money_p0[i]:.2f}",
                "money_p1": f"{telemetry.money_p1[i]:.2f}",
                "crops_p0": telemetry.crops_p0[i],
                "crops_p1": telemetry.crops_p1[i],
                "animals_p0": telemetry.animals_p0[i],
                "animals_p1": telemetry.animals_p1[i],
                "weeds_p0": telemetry.weeds_p0[i],
                "weeds_p1": telemetry.weeds_p1[i],
                "hands_p0": telemetry.hands_p0[i],
                "hands_p1": telemetry.hands_p1[i],
                "n_shops": telemetry.n_shops[i],
            }
            for r in telemetry.resources:
                row[f"price_{r.lower()}"] = f"{telemetry.prices[r][i]:.2f}"
            writer.writerow(row)
    return output_path


def print_telemetry_summary(telemetry: EpisodeTelemetry) -> None:
    """Print concise end-of-episode telemetry statistics to stdout."""
    l0, l1 = telemetry.labels
    final0, final1 = telemetry.money_p0[-1], telemetry.money_p1[-1]
    margin = final0 - final1
    print(f"Episode frames: {len(telemetry.turns)} (days 0.00 -> {telemetry.days[-1]:.2f})")
    print(
        f"  P0 [{l0}]: final=${final0:,.0f} | peak_crops={max(telemetry.crops_p0)} "
        f"| peak_animals={max(telemetry.animals_p0)} | peak_hands={max(telemetry.hands_p0)}"
    )
    print(
        f"  P1 [{l1}]: final=${final1:,.0f} | peak_crops={max(telemetry.crops_p1)} "
        f"| peak_animals={max(telemetry.animals_p1)} | peak_hands={max(telemetry.hands_p1)}"
    )
    print(f"  Margin (P0 - P1): ${margin:+,.0f} | Town shops unlocked: {telemetry.n_shops[-1]}")


def plot_episode_trajectory(
    telemetry: EpisodeTelemetry, output_path: Path
) -> Optional[Path]:
    """Generate a 3-panel NeurIPS-style trajectory figure."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.ticker as mticker
    except ImportError:
        print(
            "[WARN] matplotlib is not installed; skipping trajectory plot. "
            "Install it with: pip install matplotlib",
            file=sys.stderr,
        )
        return None

    plt.rcParams.update(
        {
            "font.family": "DejaVu Serif",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    c_p0 = "#0072B2"
    c_p1 = "#D55E00"
    res_palette = ["#E69F00", "#009E73", "#CC79A7", "#0072B2", "#56B4E9", "#8C564B"]

    days = telemetry.days
    l0, l1 = telemetry.labels
    fig, (ax0, ax1, ax2) = plt.subplots(
        3, 1, figsize=(8.5, 9.2), sharex=True, constrained_layout=True
    )

    # Panel (a): Bank balance trajectories + advantage shading + land unlock markers
    ax0.plot(days, telemetry.money_p0, color=c_p0, linewidth=2.1, label=f"P0: {l0}")
    ax0.plot(
        days,
        telemetry.money_p1,
        color=c_p1,
        linewidth=1.9,
        linestyle="--",
        label=f"P1: {l1}",
    )
    ax0.fill_between(
        days,
        telemetry.money_p0,
        telemetry.money_p1,
        where=[a >= b for a, b in zip(telemetry.money_p0, telemetry.money_p1)],
        interpolate=True,
        color=c_p0,
        alpha=0.10,
    )
    ax0.fill_between(
        days,
        telemetry.money_p0,
        telemetry.money_p1,
        where=[a < b for a, b in zip(telemetry.money_p0, telemetry.money_p1)],
        interpolate=True,
        color=c_p1,
        alpha=0.10,
    )

    y_max_cash = max(max(telemetry.money_p0), max(telemetry.money_p1), 1.0)
    for idx_ev, (ev_day, q_count) in enumerate(telemetry.unlock_events_p0):
        lbl = "P0 Land Unlock" if idx_ev == 0 else None
        ax0.axvline(ev_day, color=c_p0, linestyle=":", alpha=0.55, linewidth=1.1, label=lbl)
        ax0.text(
            ev_day + 0.15,
            y_max_cash * 0.94,
            f"Q{q_count}",
            color=c_p0,
            fontsize=7.5,
        )
    for idx_ev, (ev_day, q_count) in enumerate(telemetry.unlock_events_p1):
        lbl = "P1 Land Unlock" if idx_ev == 0 else None
        ax0.axvline(ev_day, color=c_p1, linestyle=":", alpha=0.55, linewidth=1.1, label=lbl)
        ax0.text(
            ev_day + 0.15,
            y_max_cash * 0.86,
            f"Q{q_count}",
            color=c_p1,
            fontsize=7.5,
        )

    final0, final1 = telemetry.money_p0[-1], telemetry.money_p1[-1]
    margin = final0 - final1
    ax0.annotate(
        f"${final0:,.0f}",
        xy=(days[-1], final0),
        xytext=(-6, 6),
        textcoords="offset points",
        ha="right",
        fontsize=8.2,
        fontweight="bold",
        color=c_p0,
    )
    ax0.annotate(
        f"${final1:,.0f}",
        xy=(days[-1], final1),
        xytext=(-6, -12),
        textcoords="offset points",
        ha="right",
        fontsize=8.2,
        fontweight="bold",
        color=c_p1,
    )
    ax0.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f"${y:,.0f}"))
    ax0.set_ylabel("Bank Balance ($)")
    ax0.set_title(
        f"(a) Cumulative Bank Balance Trajectory  |  Final Margin: ${margin:+,.0f}"
    )
    ax0.grid(True, linestyle="--", alpha=0.3)
    ax0.legend(loc="upper left", frameon=True, framealpha=0.9)

    # Panel (b): Dynamic market prices on log dollar scale
    for idx, res in enumerate(telemetry.resources):
        series = [max(0.5, v) for v in telemetry.prices[res]]
        base = BASE_PRICES.get(res)
        lbl = f"{res.title()} (base ${base})" if base is not None else res.title()
        ax1.plot(
            days,
            series,
            color=res_palette[idx % len(res_palette)],
            linewidth=1.8,
            label=lbl,
        )

    ax1.set_yscale("log")
    ticks = [1, 5, 10, 25, 50, 100, 250, 400]
    ax1.set_yticks(ticks)
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f"${int(y)}"))
    ax1.yaxis.set_minor_formatter(mticker.NullFormatter())
    max_price = max((max(v) for v in telemetry.prices.values() if v), default=400.0)
    ax1.set_ylim(0.85, max(500.0, max_price * 1.15))
    ax1.set_ylabel("Market Price ($, log)")
    ax1.set_title("(b) Dynamic Market Price Evolution Across Key Resources")
    ax1.grid(True, which="major", linestyle="--", alpha=0.3)
    ax1.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.9)

    # Panel (c): Active crop plots & livestock units
    ax2.plot(
        days,
        telemetry.crops_p0,
        color=c_p0,
        linewidth=1.9,
        label=f"{l0} — Crops",
    )
    ax2.plot(
        days,
        telemetry.crops_p1,
        color=c_p1,
        linewidth=1.8,
        label=f"{l1} — Crops",
    )
    ax2.plot(
        days,
        telemetry.animals_p0,
        color=c_p0,
        linewidth=1.7,
        linestyle="--",
        label=f"{l0} — Animals",
    )
    ax2.plot(
        days,
        telemetry.animals_p1,
        color=c_p1,
        linewidth=1.7,
        linestyle="--",
        label=f"{l1} — Animals",
    )
    ax2.set_ylabel("Active Farm Units")
    ax2.set_xlabel("Season Time (Days, 24 turns/day)")
    ax2.set_title("(c) Active Crop Plots & Livestock Allocations Over Time")
    ax2.set_xlim(days[0], max(days[-1], days[0] + 1.0))
    ax2.grid(True, linestyle="--", alpha=0.3)
    ax2.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.9)

    fig.suptitle(
        f"Kaggriculture Episode Trajectory: {l0} vs. {l1}",
        fontsize=12,
        fontweight="bold",
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract per-turn telemetry and plot a multi-panel episode trajectory."
    )
    parser.add_argument(
        "--replay",
        type=str,
        default=None,
        help="Path to a saved Kaggle replay JSON. If omitted, runs a live match.",
    )
    parser.add_argument(
        "--agent0",
        default="main.py",
        help="Player 0 agent path or built-in name when running live (default: main.py).",
    )
    parser.add_argument(
        "--agent1",
        default="starter",
        help="Player 1 agent path or built-in name when running live (default: starter).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for live match simulation (default: 42).",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=720,
        help="Episode steps for live match simulation (default: 720).",
    )
    parser.add_argument(
        "--save-replay",
        type=str,
        default=None,
        help="Optional output path to save the live match replay JSON.",
    )
    parser.add_argument(
        "--label0",
        default=None,
        help="Optional display label for Player 0.",
    )
    parser.add_argument(
        "--label1",
        default=None,
        help="Optional display label for Player 1.",
    )
    parser.add_argument(
        "--resources",
        default=",".join(DEFAULT_RESOURCES),
        help="Comma-separated market resources to plot (default: WHEAT,CARROT,MELON,EGG).",
    )
    parser.add_argument(
        "--output",
        default="evaluation/episode_trajectory.png",
        help="Output PNG figure path (default: evaluation/episode_trajectory.png).",
    )
    parser.add_argument(
        "--output-csv",
        default=None,
        help="Optional CSV path to save extracted per-turn telemetry.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    resources = [r.strip().upper() for r in args.resources.split(",") if r.strip()]
    if not resources:
        parser.error("--resources must specify at least one product.")

    if args.replay:
        steps, team_names = load_replay_json(Path(args.replay))
        inferred0 = team_names[0] if team_names else "Player 0"
        inferred1 = team_names[1] if team_names else "Player 1"
    else:
        save_path = Path(args.save_replay) if args.save_replay else None
        steps = run_live_match(
            agent0=args.agent0,
            agent1=args.agent1,
            seed=args.seed,
            steps=args.steps,
            save_replay=save_path,
        )
        inferred0 = _agent_label(args.agent0)
        inferred1 = _agent_label(args.agent1)

    labels = (args.label0 or inferred0, args.label1 or inferred1)
    telemetry = extract_telemetry(steps, resources=resources, labels=labels)
    print_telemetry_summary(telemetry)

    if args.output_csv:
        csv_path = export_telemetry_csv(telemetry, Path(args.output_csv))
        print(f"Saved telemetry CSV: {csv_path}")

    plot_path = plot_episode_trajectory(telemetry, Path(args.output))
    if plot_path is not None:
        print(f"Saved trajectory figure: {plot_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
