"""Multi-seed tournament benchmark CLI for Kaggriculture agents.

Evaluates pairwise matchups across fixed random seeds (with optional seat
swapping), tracks win/loss/tie rates, mean +/- std final bank balances, and
per-step execution latency (ms), exports results to CSV, and generates a
publication-ready 3-panel comparison plot.
"""

import argparse
import csv
import importlib.util
import inspect
import itertools
import math
import random
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_AGENTS = [
    "main.py",
    "evaluation/v1_wheat_baseline.py",
    "starter",
    "random",
]
BUILTIN_AGENTS = {"starter", "random", "pass"}


def parse_seeds(spec: str) -> List[int]:
    """Parse comma-separated seeds, an inclusive range (a-b / a..b), or count N."""
    text = spec.strip()
    if not text:
        raise ValueError("Seed specification cannot be empty.")

    if "," in text:
        seeds = [int(part.strip()) for part in text.split(",") if part.strip()]
        if not seeds:
            raise ValueError(f"No valid seeds found in {spec!r}.")
        return seeds

    for sep in ("..", "-"):
        if sep in text and not text.startswith("-"):
            parts = text.split(sep, 1)
            start, end = int(parts[0].strip()), int(parts[1].strip())
            if end < start:
                raise ValueError(f"Invalid seed range {spec!r}: end < start.")
            return list(range(start, end + 1))

    count = int(text)
    if count <= 0:
        raise ValueError(f"Seed count must be positive, got {count}.")
    return list(range(count))


def agent_display_name(spec: str) -> str:
    """Return a concise, human-readable label for an agent path or built-in name."""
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


def resolve_agent_path(spec: str) -> Path:
    """Resolve an agent file path against cwd or repository root."""
    candidate = Path(spec)
    if candidate.is_file():
        return candidate.resolve()
    from_root = REPO_ROOT / spec
    if from_root.is_file():
        return from_root.resolve()
    raise FileNotFoundError(f"Agent file not found: {spec}")


def _accepts_config(fn: Callable[..., Any]) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    params = list(sig.parameters.values())
    if any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params):
        return True
    positional = [
        p
        for p in params
        if p.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
    ]
    return len(positional) >= 2


class TimedAgent:
    """Callable wrapper measuring per-step agent wall-clock latency."""

    def __init__(self, fn: Callable[..., Any], label: str):
        self.fn = fn
        self.label = label
        self._takes_config = _accepts_config(fn)
        self.total_ms = 0.0
        self.calls = 0

    def reset(self) -> None:
        self.total_ms = 0.0
        self.calls = 0

    @property
    def avg_step_ms(self) -> float:
        return self.total_ms / self.calls if self.calls > 0 else 0.0

    def __call__(self, obs: Any, config: Any = None) -> Any:
        t0 = time.perf_counter()
        try:
            if self._takes_config:
                return self.fn(obs, config)
            return self.fn(obs)
        finally:
            self.total_ms += (time.perf_counter() - t0) * 1000.0
            self.calls += 1


def load_agent(spec: str) -> Tuple[Any, Optional[TimedAgent]]:
    """Load an agent from a Python file or built-in kaggriculture agent name."""
    low = spec.strip().lower()
    label = agent_display_name(spec)
    if low in BUILTIN_AGENTS:
        try:
            from kaggle_environments.envs.kaggriculture import kaggriculture as kag_mod

            builtin_fn = getattr(kag_mod, "agents", {}).get(low)
            if callable(builtin_fn):
                wrapped = TimedAgent(builtin_fn, label)
                return wrapped, wrapped
        except Exception:
            pass
        return low, None

    path = resolve_agent_path(spec)
    mod_name = f"_kagg_eval_{path.stem}_{abs(hash(str(path)))}"
    module_spec = importlib.util.spec_from_file_location(mod_name, path)
    if module_spec is None or module_spec.loader is None:
        raise ImportError(f"Could not load module spec for {path}")
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[mod_name] = module
    module_spec.loader.exec_module(module)

    entry = getattr(module, "agent", None) or getattr(module, "main", None)
    if not callable(entry):
        raise AttributeError(f"Agent file {path} does not expose a callable agent(obs).")
    wrapped = TimedAgent(entry, label)
    return wrapped, wrapped


@dataclass
class MatchRecord:
    """Result and latency summary for a single two-player episode."""

    matchup: str
    seed: int
    swapped: bool
    agent_a: str
    agent_b: str
    reward_a: float
    reward_b: float
    margin: float
    outcome: str
    status_a: str
    status_b: str
    avg_step_ms_a: float
    avg_step_ms_b: float
    steps: int


def _field(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _extract_cash_and_status(step_entry: Any, seat: int) -> Tuple[float, str]:
    status = str(_field(step_entry, "status", "UNKNOWN") or "UNKNOWN")
    obs = _field(step_entry, "observation", None)
    if isinstance(obs, dict):
        farms = obs.get("farms")
        if isinstance(farms, list) and 0 <= seat < len(farms):
            money = farms[seat].get("money")
            if money is not None:
                return float(money), status
    reward = _field(step_entry, "reward", 0.0)
    try:
        return (float(reward) if reward is not None else 0.0), status
    except (TypeError, ValueError):
        return 0.0, status


def _default_make(steps: int, seed: int) -> Any:
    try:
        from kaggle_environments import make
    except ImportError as exc:
        raise ImportError(
            "kaggle-environments is required to run simulations. "
            "Install it with: pip install -U kaggle-environments"
        ) from exc
    return make(
        "kaggriculture",
        configuration={"episodeSteps": steps, "seed": seed},
        debug=True,
    )


def run_match(
    spec_a: str,
    spec_b: str,
    seed: int,
    steps: int,
    swapped: bool = False,
    make_fn: Optional[Callable[[int, int], Any]] = None,
) -> MatchRecord:
    """Run one match between spec_a and spec_b and return structured metrics."""
    name_a = agent_display_name(spec_a)
    name_b = agent_display_name(spec_b)
    matchup = f"{name_a} vs {name_b}"

    runner_a, timer_a = load_agent(spec_a)
    runner_b, timer_b = load_agent(spec_b)
    seat_a = 1 if swapped else 0
    seat_b = 0 if swapped else 1
    players = [runner_b, runner_a] if swapped else [runner_a, runner_b]

    try:
        env = make_fn(steps, seed) if make_fn is not None else _default_make(steps, seed)
        env.run(players)
        final_step = env.steps[-1]
        cash_a, status_a = _extract_cash_and_status(final_step[seat_a], seat_a)
        cash_b, status_b = _extract_cash_and_status(final_step[seat_b], seat_b)
    except Exception as exc:
        print(
            f"[ERROR] {matchup} | seed={seed} | swapped={swapped}: {exc!r}",
            file=sys.stderr,
        )
        return MatchRecord(
            matchup=matchup,
            seed=seed,
            swapped=swapped,
            agent_a=name_a,
            agent_b=name_b,
            reward_a=float("nan"),
            reward_b=float("nan"),
            margin=float("nan"),
            outcome="ERROR",
            status_a="ERROR",
            status_b="ERROR",
            avg_step_ms_a=timer_a.avg_step_ms if timer_a else 0.0,
            avg_step_ms_b=timer_b.avg_step_ms if timer_b else 0.0,
            steps=steps,
        )

    margin = cash_a - cash_b
    if margin > 0:
        outcome = "WIN"
    elif margin < 0:
        outcome = "LOSS"
    else:
        outcome = "TIE"

    return MatchRecord(
        matchup=matchup,
        seed=seed,
        swapped=swapped,
        agent_a=name_a,
        agent_b=name_b,
        reward_a=cash_a,
        reward_b=cash_b,
        margin=margin,
        outcome=outcome,
        status_a=status_a,
        status_b=status_b,
        avg_step_ms_a=timer_a.avg_step_ms if timer_a else 0.0,
        avg_step_ms_b=timer_b.avg_step_ms if timer_b else 0.0,
        steps=steps,
    )


def run_tournament(
    agents: Sequence[str],
    seeds: Sequence[int],
    steps: int,
    swap_seats: bool = True,
    make_fn: Optional[Callable[[int, int], Any]] = None,
    verbose: bool = True,
) -> List[MatchRecord]:
    """Run an all-pairs round-robin tournament across fixed seeds."""
    records: List[MatchRecord] = []
    seat_modes = (False, True) if swap_seats else (False,)

    for spec_a, spec_b in itertools.combinations(agents, 2):
        for seed in seeds:
            for swapped in seat_modes:
                rec = run_match(
                    spec_a,
                    spec_b,
                    seed=seed,
                    steps=steps,
                    swapped=swapped,
                    make_fn=make_fn,
                )
                records.append(rec)
                if verbose:
                    seat_tag = "P1/P0" if swapped else "P0/P1"
                    if rec.outcome == "ERROR":
                        print(f"{rec.matchup:40} seed={seed:3d} ({seat_tag}) ERROR")
                    else:
                        print(
                            f"{rec.matchup:40} seed={seed:3d} ({seat_tag}) "
                            f"${rec.reward_a:9,.0f} vs ${rec.reward_b:9,.0f} "
                            f"margin={rec.margin:+9,.0f} [{rec.outcome:4s}] "
                            f"({rec.avg_step_ms_a:.2f} / {rec.avg_step_ms_b:.2f} ms/step)"
                        )
    return records


def _mean_std(values: Sequence[float]) -> Tuple[float, float]:
    if not values:
        return 0.0, 0.0
    if len(values) == 1:
        return float(values[0]), 0.0
    return float(statistics.mean(values)), float(statistics.stdev(values))


def _valid_record(rec: MatchRecord) -> bool:
    return (
        rec.outcome != "ERROR"
        and math.isfinite(rec.reward_a)
        and math.isfinite(rec.reward_b)
    )


def summarize_matchups(records: Sequence[MatchRecord]) -> Dict[str, Dict[str, Any]]:
    """Aggregate win/loss/tie, mean +/- std coins, margin, and latency by matchup."""
    grouped: Dict[str, List[MatchRecord]] = {}
    for rec in records:
        grouped.setdefault(rec.matchup, []).append(rec)

    summary: Dict[str, Dict[str, Any]] = {}
    for matchup, rows in grouped.items():
        valid = [r for r in rows if _valid_record(r)]
        n = len(valid)
        wins = sum(1 for r in valid if r.outcome == "WIN")
        losses = sum(1 for r in valid if r.outcome == "LOSS")
        ties = sum(1 for r in valid if r.outcome == "TIE")
        mean_a, std_a = _mean_std([r.reward_a for r in valid])
        mean_b, std_b = _mean_std([r.reward_b for r in valid])
        mean_m, std_m = _mean_std([r.margin for r in valid])
        ms_a_vals = [r.avg_step_ms_a for r in valid if r.avg_step_ms_a > 0]
        ms_b_vals = [r.avg_step_ms_b for r in valid if r.avg_step_ms_b > 0]
        summary[matchup] = {
            "agent_a": rows[0].agent_a,
            "agent_b": rows[0].agent_b,
            "total": len(rows),
            "completed": n,
            "errors": len(rows) - n,
            "wins": wins,
            "losses": losses,
            "ties": ties,
            "win_rate": wins / n if n else 0.0,
            "mean_a": mean_a,
            "std_a": std_a,
            "mean_b": mean_b,
            "std_b": std_b,
            "mean_margin": mean_m,
            "std_margin": std_m,
            "mean_ms_a": statistics.mean(ms_a_vals) if ms_a_vals else 0.0,
            "mean_ms_b": statistics.mean(ms_b_vals) if ms_b_vals else 0.0,
        }
    return summary


def summarize_agents(
    records: Sequence[MatchRecord], ordered_names: Optional[Sequence[str]] = None
) -> Dict[str, Dict[str, Any]]:
    """Aggregate overall performance and latency per agent across all matchups."""
    cash_by_agent: Dict[str, List[float]] = {}
    ms_by_agent: Dict[str, List[float]] = {}
    wlt_by_agent: Dict[str, List[int]] = {}  # [wins, losses, ties]

    for rec in records:
        if not _valid_record(rec):
            continue
        for name, cash, opp_cash, ms in (
            (rec.agent_a, rec.reward_a, rec.reward_b, rec.avg_step_ms_a),
            (rec.agent_b, rec.reward_b, rec.reward_a, rec.avg_step_ms_b),
        ):
            cash_by_agent.setdefault(name, []).append(cash)
            if ms > 0:
                ms_by_agent.setdefault(name, []).append(ms)
            wlt = wlt_by_agent.setdefault(name, [0, 0, 0])
            if cash > opp_cash:
                wlt[0] += 1
            elif cash < opp_cash:
                wlt[1] += 1
            else:
                wlt[2] += 1

    names = list(ordered_names) if ordered_names else list(cash_by_agent.keys())
    summary: Dict[str, Dict[str, Any]] = {}
    for name in names:
        cash_vals = cash_by_agent.get(name, [])
        w, l, t = wlt_by_agent.get(name, [0, 0, 0])
        games = len(cash_vals)
        mean_c, std_c = _mean_std(cash_vals)
        ms_vals = ms_by_agent.get(name, [])
        summary[name] = {
            "games": games,
            "wins": w,
            "losses": l,
            "ties": t,
            "win_rate": w / games if games else 0.0,
            "mean_cash": mean_c,
            "std_cash": std_c,
            "mean_step_ms": statistics.mean(ms_vals) if ms_vals else 0.0,
        }
    return summary


def print_summary_tables(
    matchup_stats: Dict[str, Dict[str, Any]],
    agent_stats: Dict[str, Dict[str, Any]],
) -> None:
    """Print readable tournament summary tables to stdout."""
    print("\n" + "=" * 98)
    print("AGENT SUMMARY (across all completed matches)")
    print("=" * 98)
    print(
        f"{'Agent':26} {'Games':>5} {'W-L-T':>9} {'Win%':>7} "
        f"{'Final Coins (Mean +/- SD)':>28} {'Step ms':>9}"
    )
    print("-" * 98)
    for name, st in agent_stats.items():
        wlt = f"{st['wins']}-{st['losses']}-{st['ties']}"
        coins = f"${st['mean_cash']:,.0f} +/- ${st['std_cash']:,.0f}"
        print(
            f"{name:26} {st['games']:5d} {wlt:>9} {st['win_rate']:6.1%} "
            f"{coins:>28} {st['mean_step_ms']:8.3f}"
        )

    print("\n" + "=" * 98)
    print("PAIRWISE MATCHUP SUMMARY")
    print("=" * 98)
    print(
        f"{'Matchup (A vs B)':40} {'W-L-T':>8} {'A Win%':>7} "
        f"{'A Mean +/- SD':>18} {'Margin (A-B)':>21}"
    )
    print("-" * 98)
    for matchup, st in matchup_stats.items():
        wlt = f"{st['wins']}-{st['losses']}-{st['ties']}"
        a_str = f"${st['mean_a']:,.0f}+/-${st['std_a']:,.0f}"
        m_str = f"${st['mean_margin']:+,.0f}+/-${st['std_margin']:,.0f}"
        print(
            f"{matchup:40} {wlt:>8} {st['win_rate']:6.1%} "
            f"{a_str:>18} {m_str:>21}"
        )


def export_results_csv(records: Sequence[MatchRecord], output_path: Path) -> Path:
    """Write per-game tournament results to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "matchup",
        "seed",
        "swapped",
        "agent_a",
        "agent_b",
        "reward_a",
        "reward_b",
        "margin",
        "outcome",
        "status_a",
        "status_b",
        "avg_step_ms_a",
        "avg_step_ms_b",
        "steps",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        for rec in records:
            writer.writerow(
                {
                    "matchup": rec.matchup,
                    "seed": rec.seed,
                    "swapped": rec.swapped,
                    "agent_a": rec.agent_a,
                    "agent_b": rec.agent_b,
                    "reward_a": f"{rec.reward_a:.2f}" if math.isfinite(rec.reward_a) else "",
                    "reward_b": f"{rec.reward_b:.2f}" if math.isfinite(rec.reward_b) else "",
                    "margin": f"{rec.margin:.2f}" if math.isfinite(rec.margin) else "",
                    "outcome": rec.outcome,
                    "status_a": rec.status_a,
                    "status_b": rec.status_b,
                    "avg_step_ms_a": f"{rec.avg_step_ms_a:.4f}",
                    "avg_step_ms_b": f"{rec.avg_step_ms_b:.4f}",
                    "steps": rec.steps,
                }
            )
    return output_path


def generate_comparison_plot(
    records: Sequence[MatchRecord],
    agent_stats: Dict[str, Dict[str, Any]],
    output_path: Path,
) -> Optional[Path]:
    """Render a 3-panel publication-ready benchmark comparison plot."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print(
            "[WARN] matplotlib is not installed; skipping plot generation. "
            "Install it with: pip install matplotlib",
            file=sys.stderr,
        )
        return None

    agents = list(agent_stats.keys())
    if not agents:
        return None

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    palette = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#56B4E9"]
    colors = [palette[i % len(palette)] for i in range(len(agents))]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), constrained_layout=True)

    # Panel (a): Mean Final Bank Balance +/- SD with overlaid individual-game points
    ax0 = axes[0]
    means = [agent_stats[a]["mean_cash"] for a in agents]
    stds = [agent_stats[a]["std_cash"] for a in agents]
    x_pos = list(range(len(agents)))
    bars = ax0.bar(
        x_pos,
        means,
        yerr=stds,
        capsize=4,
        color=colors,
        alpha=0.85,
        edgecolor="#222222",
        linewidth=0.8,
        error_kw={"elinewidth": 1.2, "ecolor": "#222222"},
    )
    rng = random.Random(42)
    for idx, name in enumerate(agents):
        pts = []
        for rec in records:
            if not _valid_record(rec):
                continue
            if rec.agent_a == name:
                pts.append(rec.reward_a)
            elif rec.agent_b == name:
                pts.append(rec.reward_b)
        xs = [idx + rng.uniform(-0.14, 0.14) for _ in pts]
        ax0.scatter(xs, pts, color="#111111", s=16, alpha=0.55, zorder=3)

    for bar, mean_val, std_val in zip(bars, means, stds):
        y_offset = max(means) * 0.02 if means and max(means) > 0 else 1.0
        ax0.text(
            bar.get_x() + bar.get_width() / 2.0,
            mean_val + std_val + y_offset,
            f"${mean_val:,.0f}",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
        )
    max_top = max((m + s for m, s in zip(means, stds)), default=0.0)
    if max_top > 0:
        ax0.set_ylim(0.0, max_top * 1.15)
    ax0.set_xticks(x_pos)
    ax0.set_xticklabels(agents, rotation=18, ha="right")
    ax0.set_ylabel("Final Bank Balance ($)")
    ax0.set_title("(a) Mean Final Coins (± 1 SD)")
    ax0.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel (b): Pairwise Win-Rate Matrix (Row Agent vs Column Agent)
    ax1 = axes[1]
    n_agents = len(agents)
    idx_map = {name: i for i, name in enumerate(agents)}
    wins_mat = [[0] * n_agents for _ in range(n_agents)]
    games_mat = [[0] * n_agents for _ in range(n_agents)]
    for rec in records:
        if not _valid_record(rec):
            continue
        ia, ib = idx_map.get(rec.agent_a), idx_map.get(rec.agent_b)
        if ia is None or ib is None:
            continue
        games_mat[ia][ib] += 1
        games_mat[ib][ia] += 1
        if rec.reward_a > rec.reward_b:
            wins_mat[ia][ib] += 1
        elif rec.reward_b > rec.reward_a:
            wins_mat[ib][ia] += 1

    rate_mat = [[float("nan")] * n_agents for _ in range(n_agents)]
    for i in range(n_agents):
        for j in range(n_agents):
            if i != j and games_mat[i][j] > 0:
                rate_mat[i][j] = wins_mat[i][j] / games_mat[i][j]

    ax1.imshow(rate_mat, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
    ax1.set_xticks(range(n_agents))
    ax1.set_yticks(range(n_agents))
    ax1.set_xticklabels(agents, rotation=18, ha="right")
    ax1.set_yticklabels(agents)
    ax1.set_xlabel("Opponent (Column)")
    ax1.set_ylabel("Agent (Row)")
    ax1.set_title("(b) Pairwise Win Rate (Row vs. Col)")
    for i in range(n_agents):
        for j in range(n_agents):
            if i == j:
                txt = "—"
                col = "#555555"
            elif games_mat[i][j] == 0:
                txt = "n/a"
                col = "#555555"
            else:
                pct = 100.0 * rate_mat[i][j]
                txt = f"{pct:.0f}%\n({wins_mat[i][j]}/{games_mat[i][j]})"
                col = "white" if rate_mat[i][j] >= 0.58 else "#111111"
            ax1.text(j, i, txt, ha="center", va="center", fontsize=8, color=col)

    # Panel (c): Average Step Execution Time (ms/step)
    ax2 = axes[2]
    latencies = [agent_stats[a]["mean_step_ms"] for a in agents]
    bars2 = ax2.bar(
        x_pos,
        latencies,
        color=colors,
        alpha=0.85,
        edgecolor="#222222",
        linewidth=0.8,
    )
    max_lat = max(latencies, default=0.0)
    for bar, ms_val in zip(bars2, latencies):
        lat_offset = max_lat * 0.02 if max_lat > 0 else 0.05
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + lat_offset,
            f"{ms_val:.2f} ms" if ms_val > 0 else "builtin",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    if max_lat > 0:
        ax2.set_ylim(0.0, max_lat * 1.18)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(agents, rotation=18, ha="right")
    ax2.set_ylabel("Execution Time (ms / step)")
    ax2.set_title("(c) Average Decision Latency")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Multi-seed round-robin tournament benchmark for Kaggriculture."
    )
    parser.add_argument(
        "--agents",
        nargs="+",
        default=DEFAULT_AGENTS,
        help=(
            "Agent .py paths or built-ins ('starter', 'random', 'pass'). "
            "Default: main.py evaluation/v1_wheat_baseline.py starter random"
        ),
    )
    parser.add_argument(
        "--seeds",
        default="0,1,2,3,4",
        help="Comma-separated seeds, range '0-4', or integer seed count (default: 0,1,2,3,4).",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=720,
        help="Episode length in turns (default: 720 = 30 days x 24 turns).",
    )
    parser.add_argument(
        "--no-swap-seats",
        action="store_true",
        help="Evaluate each (pair, seed) only in P0 vs P1 order without seat swapping.",
    )
    parser.add_argument(
        "--output-csv",
        default="evaluation/results.csv",
        help="Output CSV path (default: evaluation/results.csv).",
    )
    parser.add_argument(
        "--output-plot",
        default="evaluation/benchmark_comparison.png",
        help="Output PNG plot path (default: evaluation/benchmark_comparison.png).",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip generating the PNG comparison figure.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if len(args.agents) < 2:
        parser.error("Provide at least two agents to run a tournament.")

    seeds = parse_seeds(args.seeds)
    records = run_tournament(
        agents=args.agents,
        seeds=seeds,
        steps=args.steps,
        swap_seats=not args.no_swap_seats,
        verbose=True,
    )

    ordered_names = [agent_display_name(spec) for spec in args.agents]
    matchup_stats = summarize_matchups(records)
    agent_stats = summarize_agents(records, ordered_names=ordered_names)
    print_summary_tables(matchup_stats, agent_stats)

    csv_path = export_results_csv(records, Path(args.output_csv))
    print(f"\nSaved CSV results: {csv_path}")

    if not args.no_plot:
        plot_path = generate_comparison_plot(
            records, agent_stats, Path(args.output_plot)
        )
        if plot_path is not None:
            print(f"Saved comparison plot: {plot_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
