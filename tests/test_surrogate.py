import numpy as np
import pytest

import surrogate_ga.search as search
from surrogate_ga import Evaluator, pool_search, random_mission, routes_of, surrogate_search
from surrogate_ga.gp import features


@pytest.fixture
def fits(monkeypatch):
    """The number of points of every Gaussian process fit during a search."""
    sizes = []
    original = search.GaussianProcess.fit

    def counting(self, x, y):
        sizes.append(len(y))
        return original(self, x, y)

    monkeypatch.setattr(search.GaussianProcess, "fit", counting)
    return sizes


M = random_mission(15, 3, seed=2, sigma=0.2, scenarios=10)


def test_the_surrogate_search_fits_a_model_each_generation_and_the_pool_search_never(fits):
    pool_search(Evaluator(M, 150), np.random.default_rng(0))
    assert fits == []
    surrogate_search(Evaluator(M, 150), np.random.default_rng(0))
    assert len(fits) == 3  # 40 simulated at the start, then generations of 40 up to 150
    assert fits == [40, 80, 120]


def test_the_model_is_fitted_on_the_simulated_values_of_the_archive(monkeypatch):
    fitted = []

    class Recorder:
        def fit(self, x, y):
            fitted.append((x, y))
            return self

        def predict(self, x):
            return np.zeros(len(x)), np.zeros(len(x))

    monkeypatch.setattr(search, "GaussianProcess", Recorder)
    ev = surrogate_search(Evaluator(M, 80), np.random.default_rng(0))
    x, y = fitted[0]
    first = list(ev.cache)[:40]
    assert list(y) == [ev.cache[c] for c in first]
    assert np.array_equal(x, features(first, M))


def test_the_model_sees_at_most_the_archive_cap(fits):
    surrogate_search(Evaluator(M, 400), np.random.default_rng(0), archive=60)
    assert max(fits) <= 60 and len(fits) > 5


def test_the_surrogate_skips_the_model_when_the_pool_is_no_bigger_than_a_generation(fits):
    surrogate_search(Evaluator(M, 150), np.random.default_rng(0), pop_size=40, factor=1)
    assert fits == []
    # a pool of exactly one generation has nothing to choose from either
    surrogate_search(Evaluator(M, 12), np.random.default_rng(0), pop_size=3, factor=1)
    assert fits == []


def test_the_pool_search_is_the_surrogate_search_without_model():
    a = pool_search(Evaluator(M, 200), np.random.default_rng(3))
    b = surrogate_search(Evaluator(M, 200), np.random.default_rng(3), use_model=False)
    assert list(a.cache) == list(b.cache)


def test_the_model_changes_which_children_are_simulated():
    with_model = surrogate_search(Evaluator(M, 200), np.random.default_rng(3))
    without = pool_search(Evaluator(M, 200), np.random.default_rng(3))
    assert list(with_model.cache)[:40] == list(without.cache)[:40]  # same first population
    assert list(with_model.cache)[40:80] != list(without.cache)[40:80]


def test_a_ranking_by_the_model_picks_the_children_it_expects_to_be_good(monkeypatch):
    # a model that likes children in which target 0 comes early in its drone's route
    class Early:
        def fit(self, x, y):
            return self

        def predict(self, x):
            return -x[:, 1], np.zeros(len(x))  # feature 1 is the place of target 0

    monkeypatch.setattr(search, "GaussianProcess", Early)
    ev = surrogate_search(Evaluator(M, 80), np.random.default_rng(0), beta=0.0)
    chromosomes = list(ev.cache)

    def place(c):
        return next(r.index(0) for r in routes_of(c, M.n) if 0 in r)

    first = np.mean([place(c) for c in chromosomes[:40]])
    second = np.mean([place(c) for c in chromosomes[40:]])
    assert second < first - 1


def test_beta_trades_the_expected_value_against_the_doubt(monkeypatch):
    class Doubt:
        def fit(self, x, y):
            return self

        def predict(self, x):
            return np.zeros(len(x)), x[:, 1]  # all equal means, doubt grows with the place

    monkeypatch.setattr(search, "GaussianProcess", Doubt)
    careful = surrogate_search(Evaluator(M, 80), np.random.default_rng(0), beta=0.0)
    bold = surrogate_search(Evaluator(M, 80), np.random.default_rng(0), beta=5.0)

    def place(c):
        return np.mean([r.index(0) for r in routes_of(c, M.n) if 0 in r])

    assert np.mean([place(c) for c in list(bold.cache)[40:]]) > np.mean(
        [place(c) for c in list(careful.cache)[40:]]
    )
