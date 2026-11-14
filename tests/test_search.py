import dataclasses

import numpy as np
import pytest

import surrogate_ga.search as engine
from surrogate_ga import (
    Evaluator,
    genetic_search,
    optimum,
    random_mission,
    random_search,
    surrogate_search,
)
from surrogate_ga.search import (
    BudgetExhausted,
    archive_sample,
    breed,
    insert,
    invert,
    order_crossover,
    pick,
    random_chromosome,
    survivors,
    swap,
)

SEARCHES = [random_search, genetic_search, surrogate_search]


class Fixed:
    """A generator whose `choice` always answers the same two positions."""

    def __init__(self, *places):
        self.places = list(places)

    def choice(self, n, size=None, replace=True):
        return np.array(self.places)


def is_permutation(c, m):
    return sorted(c) == list(range(m))


def test_order_crossover_keeps_a_slice_of_one_parent_and_the_order_of_the_other():
    a, b = tuple(range(8)), tuple(range(7, -1, -1))
    assert order_crossover(a, b, Fixed(2, 5)) == (6, 5, 2, 3, 4, 1, 0, 7)
    assert order_crossover(a, b, Fixed(5, 2)) == (6, 5, 2, 3, 4, 1, 0, 7)
    assert order_crossover(a, a, Fixed(1, 4)) == a


def test_each_mutation_moves_genes_the_way_it_says():
    c = (0, 1, 2, 3, 4)
    assert swap(c, Fixed(1, 3)) == (0, 3, 2, 1, 4)
    assert insert(c, Fixed(1, 3)) == (0, 2, 3, 1, 4)
    assert insert(c, Fixed(3, 1)) == (0, 3, 1, 2, 4)
    assert invert(c, Fixed(1, 3)) == (0, 3, 2, 1, 4)
    assert invert(c, Fixed(3, 1)) == (0, 3, 2, 1, 4)
    assert invert(c, Fixed(0, 4)) == (4, 3, 2, 1, 0)


@pytest.mark.parametrize("operator", [swap, insert, invert])
def test_mutations_and_crossover_always_give_permutations(operator):
    rng = np.random.default_rng(0)
    for length in (2, 3, 9, 20):
        c = tuple(int(g) for g in rng.permutation(length))
        for _ in range(50):
            assert is_permutation(operator(c, rng), length)
            assert is_permutation(order_crossover(c, tuple(rng.permutation(length)), rng), length)


def test_tournament_picks_the_best_of_the_contenders():
    rng = np.random.default_rng(0)
    fit = [0.0, 1.0, 2.0, 3.0, 4.0]
    assert all(pick(fit, rng, 5000) == 4 for _ in range(20))
    assert {pick(fit, rng, 1) for _ in range(200)} == {0, 1, 2, 3, 4}


def test_breeding_with_no_crossover_and_no_mutation_copies_a_parent():
    rng = np.random.default_rng(0)
    pop = [tuple(rng.permutation(6)) for _ in range(5)]
    pop = [tuple(int(g) for g in p) for p in pop]
    kids = {breed(pop, [0.0] * 5, rng, crossover=0.0, mutation=0.0) for _ in range(50)}
    assert kids <= set(pop)
    changed = [breed(pop, [0.0] * 5, rng, crossover=0.0, mutation=0.0, extra=2) for _ in range(50)]
    assert any(k not in pop for k in changed)


def test_survivors_are_the_best_distinct_chromosomes():
    chromosomes = [(0, 1), (1, 0), (0, 1), (2, 3), (3, 2)]
    values = [1.0, 5.0, 1.0, 3.0, 4.0]
    assert survivors(chromosomes, values, 3) == ([(1, 0), (3, 2), (2, 3)], [5.0, 4.0, 3.0])
    assert survivors(chromosomes, values, 10)[0].count((0, 1)) == 1


def test_the_evaluator_charges_each_distinct_chromosome_once():
    m = random_mission(6, 2, seed=0)
    ev = Evaluator(m, budget=3)
    rng = np.random.default_rng(0)
    cs = [random_chromosome(rng, m) for _ in range(3)]
    values = [ev(c) for c in cs]
    assert ev.calls == 3 and ev(cs[0]) == values[0] and ev.calls == 3
    fresh = next(
        c for c in map(lambda _: random_chromosome(rng, m), range(100)) if c not in ev.cache
    )
    with pytest.raises(BudgetExhausted):
        ev(fresh)
    assert ev.calls == 3 and fresh not in ev.cache


def test_the_evaluator_remembers_the_best_and_its_history_never_drops():
    m = random_mission(8, 2, seed=3)
    ev = genetic_search(Evaluator(m, 200), np.random.default_rng(0))
    assert len(ev.history) == ev.calls == 200
    assert all(a <= b for a, b in zip(ev.history, ev.history[1:], strict=False))
    assert ev.best_value == max(ev.cache.values()) == ev.history[-1]
    assert ev.cache[ev.best] == ev.best_value
    assert ev.best_after(1) == ev.history[0]
    assert ev.best_after(50) == ev.history[49]
    assert ev.best_after(10**6) == ev.history[-1]
    assert ev.best_after(0) == -np.inf


@pytest.mark.parametrize("search", SEARCHES)
def test_a_search_spends_exactly_its_budget(search):
    m = random_mission(15, 3, seed=2, sigma=0.2, scenarios=10)
    ev = search(Evaluator(m, 150), np.random.default_rng(1))
    assert ev.calls == 150


@pytest.mark.parametrize("search", SEARCHES)
def test_the_same_seed_gives_the_same_search_and_another_seed_another_one(search):
    m = random_mission(15, 3, seed=2, sigma=0.2, scenarios=10)

    def run(seed):
        return search(Evaluator(m, 120), np.random.default_rng(seed))

    assert run(5).history == run(5).history
    assert list(run(5).cache) == list(run(5).cache)
    assert list(run(5).cache) != list(run(6).cache)


@pytest.mark.parametrize("search", SEARCHES)
def test_no_search_beats_the_exact_optimum_and_all_find_it_on_a_tiny_mission(search):
    m = random_mission(5, 2, seed=4, reach=0.7)
    best = optimum(m)
    ev = search(Evaluator(m, 3000), np.random.default_rng(0))
    assert ev.best_value <= best + 1e-9
    assert ev.best_value == pytest.approx(best)


@pytest.mark.parametrize("search", SEARCHES)
def test_a_search_stops_when_it_has_seen_every_chromosome(search):
    m = random_mission(4, 1, seed=0)  # 4! = 24 chromosomes
    ev = search(Evaluator(m, 1000), np.random.default_rng(0))
    assert ev.calls == 24 == ev.space


@pytest.mark.parametrize("search", [genetic_search, surrogate_search])
def test_a_population_that_only_copies_itself_is_pushed_to_mutate_until_nothing_is_left(search):
    m = random_mission(4, 1, seed=0)  # 24 chromosomes
    ev = search(
        Evaluator(m, 1000), np.random.default_rng(0), pop_size=5, crossover=0.0, mutation=0.0
    )
    assert ev.calls == 24


def test_a_search_may_be_asked_for_less_than_one_generation():
    m = random_mission(10, 2, seed=0)
    for search in SEARCHES:
        ev = search(Evaluator(m, 7), np.random.default_rng(0))
        assert ev.calls == 7


def test_the_archive_sample_keeps_everything_or_the_best_and_the_latest():
    m = random_mission(8, 2, seed=1)
    ev = random_search(Evaluator(m, 50), np.random.default_rng(0))
    known, seen = archive_sample(ev, 400)
    assert len(known) == len(seen) == 50
    known, seen = archive_sample(ev, 20)
    keys = list(ev.cache)
    assert len(known) == len(seen) == len(set(known))
    assert set(keys[-10:]) <= set(known)
    top = sorted(ev.cache.values())[-10:]
    assert set(top) <= set(seen)
    assert all(ev.cache[c] == v for c, v in zip(known, seen, strict=True))


def test_the_archive_sample_at_exactly_the_cap_keeps_everything():
    m = random_mission(8, 2, seed=1)
    ev = random_search(Evaluator(m, 50), np.random.default_rng(0))
    known, seen = archive_sample(ev, 50)
    assert known == list(ev.cache) and seen == list(ev.cache.values())


def test_the_best_of_each_generation_never_gets_worse(monkeypatch):
    tops = []
    real = engine.breed
    last = []

    def spy(pop, fit, *args, **kwargs):
        if not last or last[0] is not fit:  # a new generation hands over a new list
            last[:] = [fit]
            tops.append(max(fit))
        return real(pop, fit, *args, **kwargs)

    monkeypatch.setattr(engine, "breed", spy)
    m = random_mission(15, 3, seed=2, sigma=0.2, scenarios=10)
    genetic_search(Evaluator(m, 400), np.random.default_rng(0), pop_size=7)
    assert len(tops) > 10 and tops == sorted(tops)


def test_the_genetic_search_beats_random_search_on_the_same_budget():
    wins = 0
    for seed in range(6):
        m = random_mission(25, 3, seed=seed + 10, sigma=0.15, scenarios=20)
        ga = genetic_search(Evaluator(m, 600), np.random.default_rng(seed)).best_value
        rs = random_search(Evaluator(m, 600), np.random.default_rng(seed)).best_value
        wins += ga > rs
    assert wins >= 5


class Spy:
    """A generator that records the size of every `choice` it is asked for."""

    def __init__(self):
        self.rng = np.random.default_rng(0)
        self.sizes = []

    def choice(self, n, size=None, replace=True):
        self.sizes.append(n)
        return self.rng.choice(n, size=size, replace=replace)


def test_cut_points_and_mutation_places_range_over_every_gap_and_gene():
    a = tuple(range(8))
    spy = Spy()
    order_crossover(a, a[::-1], spy)
    assert spy.sizes == [9]  # 8 genes have 9 cut points, both ends included
    for operator in (swap, insert, invert):
        spy = Spy()
        operator(a, spy)
        assert spy.sizes == [8]


def test_on_a_tie_the_first_chromosome_found_stays_the_best():
    m = dataclasses.replace(random_mission(6, 2, seed=0), budget=0.0)  # nothing can be reached
    rng = np.random.default_rng(0)
    ev = Evaluator(m, 10)
    first = random_chromosome(rng, m)
    for c in [first] + [random_chromosome(rng, m) for _ in range(5)]:
        ev(c)
    assert ev.best == first and ev.best_value == 0.0


def test_the_mutation_rate_and_the_choice_among_mutations(monkeypatch):
    seen = []

    def recorder(name):
        def mutate(c, rng):
            seen.append(name)
            return swap(c, rng)

        return mutate

    monkeypatch.setattr(engine, "MUTATIONS", tuple(recorder(name) for name in "abc"))
    rng = np.random.default_rng(0)
    pop = [tuple(int(g) for g in rng.permutation(8)) for _ in range(5)]
    fit = [0.0] * 5
    for _ in range(100):
        breed(pop, fit, rng, crossover=0.0, mutation=1.0)
    assert len(seen) == 100 and set(seen) == set("abc")
    seen.clear()
    for _ in range(100):
        breed(pop, fit, rng, crossover=0.0, mutation=0.0)
    assert seen == []
    breed(pop, fit, rng, crossover=0.0, mutation=0.0, extra=3)
    assert len(seen) == 3
    seen.clear()
    for _ in range(2000):
        breed(pop, fit, rng, crossover=0.0, mutation=0.5)
    assert 800 < len(seen) < 1200


def test_the_crossover_rate(monkeypatch):
    calls = []
    real = engine.order_crossover
    monkeypatch.setattr(
        engine, "order_crossover", lambda a, b, rng: calls.append(1) or real(a, b, rng)
    )
    rng = np.random.default_rng(0)
    pop = [tuple(int(g) for g in rng.permutation(8)) for _ in range(5)]
    for _ in range(100):
        breed(pop, [0.0] * 5, rng, crossover=1.0, mutation=0.0)
    assert len(calls) == 100
    calls.clear()
    for _ in range(100):
        breed(pop, [0.0] * 5, rng, crossover=0.0, mutation=0.0)
    assert calls == []


@pytest.mark.parametrize(("run", "per_generation"), [(genetic_search, 7), (surrogate_search, 35)])
def test_each_generation_breeds_the_documented_number_of_children(monkeypatch, run, per_generation):
    counts = {"breed": 0, "survivors": 0}
    real_breed, real_survivors = engine.breed, engine.survivors

    def counting_breed(*args, **kwargs):
        counts["breed"] += 1
        return real_breed(*args, **kwargs)

    def counting_survivors(*args, **kwargs):
        counts["survivors"] += 1
        return real_survivors(*args, **kwargs)

    monkeypatch.setattr(engine, "breed", counting_breed)
    monkeypatch.setattr(engine, "survivors", counting_survivors)
    m = random_mission(15, 3, seed=2, sigma=0.2, scenarios=10)
    run(Evaluator(m, 60), np.random.default_rng(0), pop_size=7)
    # every finished generation breeds the same number of children, plus the one the budget cut
    assert counts["breed"] == per_generation * (counts["survivors"] + 1)
    assert counts["survivors"] >= 5
