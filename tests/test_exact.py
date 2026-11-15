import numpy as np
import pytest

from surrogate_ga import optimum, random_mission
from surrogate_ga.exact import MAX_TARGETS
from surrogate_ga.mission import Mission


def line(budget, uavs=1, wind=None):
    """Three targets on a line, 1, 2 and 3 away from the base, worth 1, 10 and 100."""
    xy = np.array([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]])
    wind = np.ones((1, uavs)) if wind is None else np.asarray(wind, dtype=float)
    return Mission(np.zeros(2), xy, np.array([1.0, 10.0, 100.0]), uavs, budget, wind)


def test_a_budget_equal_to_a_round_trip_is_enough_and_a_bit_less_is_not():
    assert optimum(line(6.0)) == 111  # out to 3 and back
    assert optimum(line(5.9)) == 11  # out to 2 and back
    assert optimum(line(4.0)) == 11
    assert optimum(line(3.9)) == 1
    assert optimum(line(1.9)) == 0


def test_two_drones_split_the_targets_they_cannot_fly_together():
    # one drone can do 3 or {1, 2}; two with budget 4 and 6: one flies to 3, the other to 2
    assert optimum(line(6.0, uavs=2)) == 111
    assert optimum(line(4.0, uavs=2)) == 11  # nobody can reach 3 with a budget of 4


def test_every_drone_may_fly_the_same_budget_but_not_the_same_target_twice():
    xy = np.array([[1.0, 0.0], [0.0, 1.0]])
    m = Mission(np.zeros(2), xy, np.array([5.0, 7.0]), 3, 2.0, np.ones((1, 3)))
    assert optimum(m) == 12  # each of the first two drones takes one, the third has nothing left


def test_the_largest_allowed_mission_is_solved():
    assert MAX_TARGETS == 14
    assert optimum(random_mission(MAX_TARGETS, 1, seed=0)) > 0


@pytest.mark.parametrize("factor", [1.2, 1.000001, 0.999999])
def test_a_single_wind_scenario_that_is_not_exactly_calm_is_refused_too(factor):
    # a wind a hair slower than calm already costs the round trip of 6 its target: refuse it
    with pytest.raises(ValueError, match="deterministic"):
        optimum(line(6.0, wind=[[factor]]))
