import itertools
import math

import numpy as np
import pytest

from surrogate_ga import optimum, random_mission
from surrogate_ga.mission import Mission, collected, greedy_tour, routes_of


def tiny(xy, value, uavs=1, budget=10.0, wind=None):
    wind = np.ones((1, uavs)) if wind is None else np.asarray(wind, dtype=float)
    return Mission(
        np.zeros(2), np.array(xy, dtype=float), np.array(value, dtype=float), uavs, budget, wind
    )


def test_a_route_collects_what_it_can_reach_and_still_fly_home():
    # targets on a line: 1, 2 and 3 away from the base; going to 3 and back costs 6
    m = tiny([[1, 0], [2, 0], [3, 0]], [1, 10, 100], budget=4.0)
    assert collected(m, [[0, 1, 2]]) == 11  # target 2 would need 6
    assert collected(m, [[0, 1]]) == 11
    assert collected(m, [[2]]) == 0  # the round trip to 3 is 6
    assert collected(tiny([[1, 0], [2, 0], [3, 0]], [1, 10, 100], budget=6.0), [[0, 1, 2]]) == 111


def test_the_order_of_the_route_matters():
    m = tiny([[1, 0], [0, 2], [-1, 0]], [5, 5, 5], budget=4.5)
    assert collected(m, [[0, 2, 1]]) > collected(m, [[1, 0, 2]])


def test_a_slower_wind_collects_less_and_the_mean_is_over_scenarios():
    xy, value = [[1, 0], [2, 0]], [1, 10]
    calm = tiny(xy, value, budget=4.0)
    windy = tiny(xy, value, budget=4.0, wind=[[1.2]])  # a round trip to 2 needs 4.8
    mixed = tiny(xy, value, budget=4.0, wind=[[1.0], [1.2]])
    assert collected(calm, [[0, 1]]) == 11
    assert collected(windy, [[0, 1]]) == 1
    assert collected(mixed, [[0, 1]]) == 6


def test_every_drone_has_its_own_wind_column():
    m = tiny([[1, 0], [0, 1]], [3, 4], uavs=2, budget=2.5, wind=[[1.0, 3.0]])
    assert collected(m, [[0], [1]]) == 3


def test_chromosomes_split_into_one_route_per_drone():
    assert routes_of((3, 0, 4, 1, 2, 5), 3) == [[], [0], [1, 2], []]
    assert routes_of((0, 1, 2), 3) == [[0, 1, 2]]


def test_greedy_tour_is_a_valid_tour_length():
    base = np.zeros(2)
    assert greedy_tour(base, np.array([[1.0, 0.0], [2.0, 0.0]])) == pytest.approx(4.0)
    assert greedy_tour(base, np.empty((0, 2))) == 0.0


def plain_greedy_tour(base, xy):
    """The nearest-neighbour tour written with plain loops."""
    left, here, total = [tuple(p) for p in xy], tuple(base), 0.0
    while left:
        nearest = min(left, key=lambda p: math.dist(p, here))
        total += math.dist(nearest, here)
        left.remove(nearest)
        here = nearest
    return total + math.dist(here, tuple(base))


def test_greedy_tour_is_the_nearest_neighbour_tour():
    base = np.array([0.5, 0.5])
    for seed in range(20):
        xy = np.random.default_rng(seed).random((12, 2))
        assert greedy_tour(base, xy) == pytest.approx(plain_greedy_tour(base, xy))


def test_a_round_trip_a_hair_too_long_still_counts_but_not_a_visible_bit_more():
    xy = [[0.3, 0.4]]  # 0.5 from the base: a round trip of 1.0
    assert collected(tiny(xy, [7], budget=1.0 - 5e-13), [[0]]) == 7
    assert collected(tiny(xy, [7], budget=1.0 - 5e-11), [[0]]) == 0


def test_random_missions_are_reproducible_and_wind_is_optional():
    a, b = random_mission(10, 2, seed=5), random_mission(10, 2, seed=5)
    assert np.array_equal(a.xy, b.xy) and a.budget == b.budget
    assert a.wind.shape == (1, 2) and np.all(a.wind == 1)
    windy = random_mission(10, 2, seed=5, sigma=0.3, scenarios=50)
    assert windy.wind.shape == (50, 2) and np.array_equal(windy.xy, a.xy)
    assert windy.wind.std() > 0


def test_the_flight_budget_is_a_share_of_a_greedy_tour_through_all_targets_per_drone():
    for uavs in (1, 3):
        m = random_mission(12, uavs, seed=1)
        assert m.budget == pytest.approx(0.4 * greedy_tour(m.base, m.xy) / uavs)
    m = random_mission(12, 2, seed=1, reach=0.7)
    assert m.budget == pytest.approx(0.7 * greedy_tour(m.base, m.xy) / 2)


def brute_force(m):
    """Every assignment of targets to drones or to nobody, and every order inside each route."""
    best = 0.0
    for assign in itertools.product(range(m.uavs + 1), repeat=m.n):
        value = 0.0
        for drone in range(m.uavs):
            group = [i for i, a in enumerate(assign) if a == drone]
            value += max(
                collected(m, [list(order)] + [[]] * (m.uavs - 1))
                for order in itertools.permutations(group)
            )
        best = max(best, value)
    return best


@pytest.mark.parametrize("uavs", [1, 2])
def test_the_exact_optimum_matches_brute_force(uavs):
    for seed in range(6):
        m = random_mission(5, uavs, seed=seed, reach=0.7)
        assert optimum(m) == pytest.approx(brute_force(m))


def test_more_drones_never_hurt_the_exact_optimum():
    base = random_mission(8, 1, seed=3, reach=0.6)
    one = optimum(base)
    two = optimum(Mission(base.base, base.xy, base.value, 2, base.budget, np.ones((1, 2))))
    assert two >= one


def test_the_exact_solver_refuses_wind_and_large_missions():
    with pytest.raises(ValueError, match="deterministic"):
        optimum(random_mission(5, 2, seed=0, sigma=0.2))
    with pytest.raises(ValueError, match="at most"):
        optimum(random_mission(20, 2, seed=0))
