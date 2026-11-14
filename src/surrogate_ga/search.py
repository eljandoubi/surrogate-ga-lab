"""Searches over chromosomes: a permutation of the targets with drone separators mixed in.

With n targets and d drones a chromosome is a permutation of n + d - 1 genes; the d - 1 genes from
n up cut the sequence into one route per drone.
"""

from __future__ import annotations

import math

import numpy as np

from .gp import GaussianProcess, features
from .mission import Mission, collected, routes_of

Chromosome = tuple[int, ...]


class BudgetExhausted(Exception):
    pass


class Evaluator:
    """Runs the simulator and counts the distinct chromosomes it has been asked about. A chromosome
    asked twice is answered from memory and costs nothing."""

    def __init__(self, mission: Mission, budget: int):
        self.mission = mission
        self.budget = budget
        self.cache: dict[Chromosome, float] = {}
        self.best: Chromosome | None = None
        self.best_value = -np.inf
        self.history: list[float] = []  # best value so far after each simulation

    @property
    def calls(self) -> int:
        return len(self.cache)

    @property
    def space(self) -> int:
        """How many distinct chromosomes exist."""
        return math.factorial(self.mission.n + self.mission.uavs - 1)

    def __call__(self, chromosome: Chromosome) -> float:
        known = self.cache.get(chromosome)
        if known is not None:
            return known
        if len(self.cache) >= self.budget:
            raise BudgetExhausted
        value = collected(self.mission, routes_of(chromosome, self.mission.n))
        self.cache[chromosome] = value
        if value > self.best_value:
            self.best, self.best_value = chromosome, value
        self.history.append(self.best_value)
        return value

    def best_after(self, calls: int) -> float:
        if calls <= 0 or not self.history:
            return -np.inf
        return self.history[min(calls, len(self.history)) - 1]


def random_chromosome(rng: np.random.Generator, mission: Mission) -> Chromosome:
    return tuple(int(g) for g in rng.permutation(mission.n + mission.uavs - 1))


def order_crossover(a: Chromosome, b: Chromosome, rng: np.random.Generator) -> Chromosome:
    """Keep a slice of `a`, fill the other places with the missing genes in the order of `b`."""
    m = len(a)
    i, j = sorted(int(x) for x in rng.choice(m + 1, size=2, replace=False))
    kept = set(a[i:j])
    rest = [g for g in b[j:] + b[:j] if g not in kept]
    child: list[int] = [0] * m
    child[i:j] = a[i:j]
    for place, gene in zip(list(range(j, m)) + list(range(i)), rest, strict=True):
        child[place] = gene
    return tuple(child)


def swap(c: Chromosome, rng: np.random.Generator) -> Chromosome:
    i, j = (int(x) for x in rng.choice(len(c), size=2, replace=False))
    out = list(c)
    out[i], out[j] = out[j], out[i]
    return tuple(out)


def insert(c: Chromosome, rng: np.random.Generator) -> Chromosome:
    i, j = (int(x) for x in rng.choice(len(c), size=2, replace=False))
    out = list(c)
    out.insert(j, out.pop(i))
    return tuple(out)


def invert(c: Chromosome, rng: np.random.Generator) -> Chromosome:
    i, j = sorted(int(x) for x in rng.choice(len(c), size=2, replace=False))
    return c[:i] + c[i : j + 1][::-1] + c[j + 1 :]


MUTATIONS = (swap, insert, invert)


def pick(fit: list[float], rng: np.random.Generator, size: int) -> int:
    """Tournament selection: the fittest of `size` random members."""
    contenders = rng.integers(0, len(fit), size=size)
    return int(max(contenders, key=lambda i: fit[i]))


def breed(pop, fit, rng, crossover=0.9, mutation=0.5, size=3, extra=0) -> Chromosome:
    a, b = pop[pick(fit, rng, size)], pop[pick(fit, rng, size)]
    child = order_crossover(a, b, rng) if rng.random() < crossover else a
    for _ in range(extra + int(rng.random() < mutation)):
        child = MUTATIONS[int(rng.integers(len(MUTATIONS)))](child, rng)
    return child


def survivors(chromosomes, values, size):
    """The `size` best distinct chromosomes."""
    unique = dict(zip(chromosomes, values, strict=True))
    ranked = sorted(unique.items(), key=lambda item: -item[1])[:size]
    return [c for c, _ in ranked], [v for _, v in ranked]


def random_search(ev: Evaluator, rng: np.random.Generator) -> Evaluator:
    try:
        while ev.calls < ev.space:
            ev(random_chromosome(rng, ev.mission))
    except BudgetExhausted:
        pass
    return ev


def genetic_search(
    ev: Evaluator, rng: np.random.Generator, pop_size=40, crossover=0.9, mutation=0.5
) -> Evaluator:
    """Elitist (mu + lambda) genetic algorithm. When a whole generation was already known, the next
    one gets one more mutation per child, so the search cannot stand still."""
    stall = 0
    try:
        pop = [random_chromosome(rng, ev.mission) for _ in range(pop_size)]
        fit = [ev(c) for c in pop]
        while ev.calls < ev.space:
            before = ev.calls
            kids = [breed(pop, fit, rng, crossover, mutation, extra=stall) for _ in range(pop_size)]
            kid_fit = [ev(c) for c in kids]
            pop, fit = survivors(pop + kids, fit + kid_fit, pop_size)
            stall = stall + 1 if ev.calls == before else 0
    except BudgetExhausted:
        pass
    return ev


def archive_sample(ev: Evaluator, cap: int) -> tuple[list[Chromosome], list[float]]:
    """Every simulated chromosome, or the best half and the latest half of the cap."""
    items = list(ev.cache.items())
    if len(items) > cap:
        by_value = sorted(range(len(items)), key=lambda i: -items[i][1])[: cap // 2]
        keep = sorted(set(by_value) | set(range(len(items) - cap // 2, len(items))))
        items = [items[i] for i in keep]
    return [c for c, _ in items], [v for _, v in items]


def surrogate_search(
    ev: Evaluator,
    rng: np.random.Generator,
    pop_size=40,
    factor=5,
    beta=1.0,
    crossover=0.9,
    mutation=0.5,
    archive=400,
    use_model=True,
) -> Evaluator:
    """Genetic algorithm that breeds `factor` times more children than it can afford to simulate,
    ranks them with a Gaussian process fitted on the simulations so far (mean plus beta standard
    deviations) and simulates the best `pop_size` only. With `use_model=False` the children kept
    are drawn at random instead: the control that shows what the model adds to the larger pool."""
    stall = 0
    try:
        pop = [random_chromosome(rng, ev.mission) for _ in range(pop_size)]
        fit = [ev(c) for c in pop]
        while ev.calls < ev.space:
            before = ev.calls
            pool = {}
            for _ in range(pop_size * factor):
                child = breed(pop, fit, rng, crossover, mutation, extra=stall)
                if child not in ev.cache:
                    pool[child] = None
            kids = list(pool)
            if len(kids) > pop_size:
                if use_model:
                    known, seen = archive_sample(ev, archive)
                    gp = GaussianProcess().fit(features(known, ev.mission), np.array(seen))
                    mean, std = gp.predict(features(kids, ev.mission))
                    order = np.argsort(-(mean + beta * std), kind="stable")
                else:
                    order = rng.permutation(len(kids))
                kids = [kids[i] for i in order[:pop_size]]
            kid_fit = [ev(c) for c in kids]
            pop, fit = survivors(pop + kids, fit + kid_fit, pop_size)
            stall = stall + 1 if ev.calls == before else 0
    except BudgetExhausted:
        pass
    return ev


def pool_search(ev: Evaluator, rng: np.random.Generator, **options) -> Evaluator:
    """The surrogate search without its model: same pool of children, a random pick of them."""
    return surrogate_search(ev, rng, use_model=False, **options)
