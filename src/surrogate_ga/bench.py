"""Two experiments.

small: on missions small enough for the exact solver, how far from the optimum do the searches end?
large: on a larger mission with random wind, how good is the best plan after a given number of
simulations, for each search? The same missions and seeds are used for every search, so the
comparisons are paired.

    python -m surrogate_ga.bench               # the numbers of the README, a few minutes
    python -m surrogate_ga.bench --quick       # a few missions, under a minute
    python -m surrogate_ga.bench --out results # also write results.md and results.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy as np
from scipy.stats import binomtest

from .exact import optimum
from .mission import random_mission
from .search import Evaluator, genetic_search, pool_search, random_search, surrogate_search

SEARCHES = {
    "random": random_search,
    "genetic": genetic_search,
    "pool only": pool_search,
    "surrogate": surrogate_search,
}


def run(name: str, mission, budget: int, seed: int) -> Evaluator:
    ev = Evaluator(mission, budget)
    SEARCHES[name](ev, np.random.default_rng(seed))
    return ev


def small(instances: int, targets: int, drones: int, budget: int) -> dict[str, list[float]]:
    """Value of the best plan found, as a share of the exact optimum, for each mission. A mission
    in which no drone can reach any target (optimum 0) is skipped."""
    shares: dict[str, list[float]] = {name: [] for name in SEARCHES}
    seed = 0
    while len(shares["random"]) < instances:
        mission = random_mission(targets, drones, seed)
        best = optimum(mission)
        if best > 0:
            for name in SEARCHES:
                shares[name].append(run(name, mission, budget, seed).best_value / best)
        seed += 1
    return shares


def large(seeds: int, targets: int, drones: int, sigma: float, scenarios: int, budgets: list[int]):
    """Best value after each budget for every search and mission (arrays of shape (seeds, budgets))
    and the wall time of each run in seconds."""
    values = {name: np.zeros((seeds, len(budgets))) for name in SEARCHES}
    seconds = {name: np.zeros(seeds) for name in SEARCHES}
    for seed in range(seeds):
        mission = random_mission(targets, drones, 1000 + seed, sigma=sigma, scenarios=scenarios)
        for name in SEARCHES:
            started = time.perf_counter()
            ev = run(name, mission, max(budgets), seed)
            seconds[name][seed] = time.perf_counter() - started
            values[name][seed] = [ev.best_after(b) for b in budgets]
    return values, seconds


def paired(a: np.ndarray, b: np.ndarray) -> str:
    """Mean difference a - b, missions where a is better / tied / worse, two-sided sign test."""
    diff = a - b
    wins, losses = int(np.sum(diff > 1e-9)), int(np.sum(diff < -1e-9))
    ties = len(diff) - wins - losses
    p = binomtest(wins, wins + losses).pvalue if wins + losses else 1.0
    return f"{diff.mean():+.2f} | {wins} / {ties} / {losses} | {p:.3g}"


def report(shares, values, seconds, budgets, setup) -> str:
    lines: list[str] = []
    if shares:
        lines += [f"### Small missions against the exact optimum ({setup['small']})", ""]
        lines += [
            "| search | optimum found | mean share of the optimum | worst share |",
            "|:--|--:|--:|--:|",
        ]
        for name, s in shares.items():
            s = np.array(s)
            found = int(np.sum(s >= 1 - 1e-9))
            lines.append(f"| {name} | {found} of {len(s)} | {s.mean():.4f} | {s.min():.4f} |")
        lines.append("")
    lines += [f"### Larger mission with random wind ({setup['large']})", ""]
    lines += ["Mean best value after n simulations, standard error over missions in brackets.", ""]
    lines += ["| simulations | " + " | ".join(values) + " |", "|--:|" + "--:|" * len(values)]
    for j, b in enumerate(budgets):
        cells = [
            f"{v[:, j].mean():.2f} ({v[:, j].std(ddof=1) / np.sqrt(len(v)):.2f})"
            for v in values.values()
        ]
        lines.append(f"| {b} | " + " | ".join(cells) + " |")

    lines += [
        "",
        "Surrogate against the others, paired by mission: mean difference, missions where",
    ]
    lines += ["the surrogate is better / tied / worse, two-sided sign test.", ""]
    lines += [
        "| simulations | vs genetic | better / tied / worse | p | "
        "vs pool only | better / tied / worse | p |",
        "|--:|--:|:--:|--:|--:|:--:|--:|",
    ]
    for j, b in enumerate(budgets):
        s = values["surrogate"][:, j]
        lines.append(
            f"| {b} | {paired(s, values['genetic'][:, j])} | "
            f"{paired(s, values['pool only'][:, j])} |"
        )

    top = max(budgets)
    lines += ["", f"Wall time of one run of {top} simulations, mean over missions.", ""]
    lines += ["| search | seconds |", "|:--|--:|"]
    lines += [f"| {name} | {t.mean():.2f} |" for name, t in seconds.items()]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--quick", action="store_true", help="5 missions instead of 20")
    parser.add_argument("--out", type=pathlib.Path, help="folder for results.md and results.json")
    parser.add_argument("--skip-small", action="store_true", help="no comparison with the optimum")
    parser.add_argument("--targets", type=int, default=40, help="targets of the larger mission")
    parser.add_argument("--drones", type=int, default=4, help="drones of the larger mission")
    parser.add_argument("--sigma", type=float, default=0.2, help="log-normal wind spread")
    parser.add_argument("--budgets", default="250,500,1000,2000", help="simulations to report")
    args = parser.parse_args(argv)

    instances, seeds = (5, 5) if args.quick else (20, 20)
    budgets = [int(b) for b in args.budgets.split(",")]
    started = time.time()
    shares = {} if args.skip_small else small(instances, targets=14, drones=3, budget=1000)
    values, seconds = large(
        seeds, args.targets, args.drones, args.sigma, scenarios=100, budgets=budgets
    )
    setup = {
        "small": f"{instances} missions, 14 targets, 3 drones, 1,000 simulations each",
        "large": f"{seeds} missions, {args.targets} targets, {args.drones} drones, "
        f"wind spread {args.sigma}, 100 wind scenarios",
    }
    text = report(shares, values, seconds, budgets, setup)
    print(text)
    print(f"\n(whole run: {time.time() - started:.0f} s)")
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "results.md").write_text(text + "\n", encoding="utf-8")
        data = {
            "small": {k: list(map(float, v)) for k, v in shares.items()},
            "large": {k: v.tolist() for k, v in values.items()},
            "seconds": {k: v.tolist() for k, v in seconds.items()},
            "budgets": budgets,
            "setup": setup,
        }
        (args.out / "results.json").write_text(json.dumps(data), encoding="utf-8")


if __name__ == "__main__":
    main()
