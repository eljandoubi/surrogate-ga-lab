"""A multi-drone surveillance mission: which targets to visit, in which order, by which drone."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SLACK = 1e-12


@dataclass(frozen=True)
class Mission:
    """Targets with a value in the plane, one base, and `uavs` drones with a flight budget each.

    A drone flies its targets in order and collects one only if it can still be back at the base in
    time. `wind` holds one speed factor per scenario and per drone: every leg takes `factor` times
    as long. A single row of ones is the deterministic mission.
    """

    base: np.ndarray
    xy: np.ndarray
    value: np.ndarray
    uavs: int
    budget: float
    wind: np.ndarray

    @property
    def n(self) -> int:
        return len(self.xy)


def random_mission(
    n: int, uavs: int, seed: int, reach: float = 0.4, sigma: float = 0.0, scenarios: int = 100
) -> Mission:
    """Targets drawn in the unit square. A drone can fly `reach` times its share of a greedy tour
    through all targets. With sigma > 0 the wind of each scenario and drone is log-normal."""
    rng = np.random.default_rng(seed)
    base = np.array([0.5, 0.5])
    xy = rng.random((n, 2))
    value = rng.integers(1, 11, n).astype(float)
    budget = reach * greedy_tour(base, xy) / uavs
    wind = (
        np.exp(sigma * rng.standard_normal((scenarios, uavs))) if sigma > 0 else np.ones((1, uavs))
    )
    return Mission(base, xy, value, uavs, float(budget), wind)


def greedy_tour(base: np.ndarray, xy: np.ndarray) -> float:
    """Length of the nearest-neighbour tour from the base through every point and back."""
    left = list(range(len(xy)))
    here, total = base, 0.0
    while left:
        step = np.linalg.norm(xy[left] - here, axis=1)
        k = int(np.argmin(step))
        total += float(step[k])
        here = xy[left.pop(k)]
    return total + float(np.linalg.norm(here - base))


def routes_of(chromosome: tuple[int, ...], n: int) -> list[list[int]]:
    """Genes below n are targets, genes from n up are separators between two drones."""
    routes: list[list[int]] = [[]]
    for gene in chromosome:
        if gene < n:
            routes[-1].append(gene)
        else:
            routes.append([])
    return routes


def collected(mission: Mission, routes: list[list[int]]) -> float:
    """Mean value collected over the wind scenarios. A target counts when the drone can reach it
    and still fly home; by the triangle inequality the targets that count form a prefix."""
    total = np.zeros(len(mission.wind))
    for k, route in enumerate(routes):
        if not route:
            continue
        pts = mission.xy[route]
        legs = np.r_[
            np.linalg.norm(pts[0] - mission.base), np.linalg.norm(np.diff(pts, axis=0), axis=1)
        ]
        needed = np.cumsum(legs) + np.linalg.norm(pts - mission.base, axis=1)
        in_time = needed[None, :] * mission.wind[:, k, None] <= mission.budget + SLACK
        total += in_time @ mission.value[route]
    return float(total.mean())
