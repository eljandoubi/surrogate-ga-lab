"""The exact optimum of the deterministic mission by dynamic programming over subsets (Held-Karp).

Only for a dozen targets or so. It is the yardstick for the genetic search, not a competitor.
"""

from __future__ import annotations

import numpy as np

from .mission import SLACK, Mission

MAX_TARGETS = 14


def optimum(mission: Mission) -> float:
    n, drones = mission.n, mission.uavs
    if n > MAX_TARGETS:
        raise ValueError(f"at most {MAX_TARGETS} targets")
    if mission.wind.shape[0] != 1 or not np.allclose(mission.wind, 1.0):
        raise ValueError("the exact optimum needs the deterministic mission")
    full = 1 << n
    inf = float("inf")
    home = np.linalg.norm(mission.xy - mission.base, axis=1).tolist()
    between = np.linalg.norm(mission.xy[:, None] - mission.xy[None], axis=2).tolist()

    # path[subset][j]: shortest path base -> every target of the subset -> j (j is the last)
    path = [[inf] * n for _ in range(full)]
    for j in range(n):
        path[1 << j][j] = home[j]
    for subset in range(1, full):
        for j in range(n):
            here = path[subset][j]
            if here == inf:
                continue
            for k in range(n):
                if not subset >> k & 1:
                    bigger = path[subset | 1 << k]
                    bigger[k] = min(bigger[k], here + between[j][k])
    tour = [0.0] + [min(path[s][j] + home[j] for j in range(n)) for s in range(1, full)]

    value = mission.value.tolist()
    worth = [0.0] * full
    for subset in range(1, full):
        low = (subset & -subset).bit_length() - 1
        worth[subset] = worth[subset & (subset - 1)] + value[low]
    doable = [t <= mission.budget + SLACK for t in tour]

    # best[subset]: most value the drones counted so far can collect among the targets of the subset
    best = [0.0] * full
    for _ in range(drones):
        better = best.copy()
        for subset in range(1, full):
            part = subset
            while part:
                if doable[part]:
                    better[subset] = max(better[subset], worth[part] + best[subset ^ part])
                part = (part - 1) & subset
        best = better
    return best[full - 1]
