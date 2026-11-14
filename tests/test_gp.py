import numpy as np
import pytest

import surrogate_ga.gp as gp_module
from surrogate_ga.gp import GaussianProcess, features, sq_dist
from surrogate_ga.mission import random_mission


def reference(x, y, xs, noise):
    """The same process written plainly: solve with the whole matrix, no Cholesky."""

    def d2(a, b):
        return ((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)

    apart = d2(x, x)[np.triu_indices(len(x), 1)]
    scale = np.median(apart[apart > 0])
    mu, sd = y.mean(), y.std()
    k = np.exp(-0.5 * d2(x, x) / scale) + noise * np.eye(len(x))
    ks = np.exp(-0.5 * d2(xs, x) / scale)
    mean = ks @ np.linalg.solve(k, (y - mu) / sd)
    var = 1 + noise - np.einsum("ij,ji->i", ks, np.linalg.solve(k, ks.T))
    return mean * sd + mu, np.sqrt(np.maximum(var, 0)) * sd


def test_the_features_say_which_drone_flies_a_target_and_when():
    m = random_mission(3, 2, seed=0)
    # target 1 first, target 0 second, a separator (gene 3), then target 2 for the second drone
    out = features([(1, 0, 3, 2)], m)
    assert out.shape == (1, 6)
    expected = [0, 1 / 3, 0, 0, 1 / 2, 0]  # (drone, place) per target 0, 1, 2
    assert out[0] == pytest.approx(expected)


def test_squared_distances_are_exact_and_never_negative():
    a = np.array([[0.0, 0.0], [3.0, 4.0]])
    assert sq_dist(a, a) == pytest.approx(np.array([[0, 25], [25, 0]]))
    x = np.random.default_rng(0).normal(size=(300, 5)) * 1e3
    assert np.all(sq_dist(x, x) >= 0)


def test_the_process_matches_a_plain_implementation_of_the_same_formulas():
    rng = np.random.default_rng(3)
    x, xs = rng.random((25, 3)), rng.random((10, 3))
    y = np.sin(x @ [1.0, 2.0, 3.0]) * 4 + 7
    for noise in (1e-2, 1e-1):
        mean, std = GaussianProcess(noise).fit(x, y).predict(xs)
        want_mean, want_std = reference(x, y, xs, noise)
        assert mean == pytest.approx(want_mean, abs=1e-6)
        assert std == pytest.approx(want_std, abs=1e-6)


def test_the_process_goes_through_its_training_points_with_no_doubt_there():
    rng = np.random.default_rng(0)
    x = rng.random((12, 4))
    y = np.sin(x @ [1.0, 2.0, 3.0, 4.0])
    gp = GaussianProcess(noise=1e-8).fit(x, y)
    mean, std = gp.predict(x)
    assert mean == pytest.approx(y, abs=1e-3)
    assert std.max() < 0.01 * y.std()


def test_the_process_doubts_what_is_far_from_the_data_and_predicts_the_mean_there():
    rng = np.random.default_rng(1)
    x = rng.random((20, 3))
    y = 5.0 + x[:, 0]
    gp = GaussianProcess().fit(x, y)
    near = gp.predict(x[:1] + 1e-3)[1]
    mean, far = gp.predict(np.full((1, 3), 100.0))
    assert far[0] > 10 * near[0]
    assert mean[0] == pytest.approx(y.mean(), abs=1e-6)
    assert far[0] == pytest.approx(y.std(), rel=1e-3)


def test_the_process_learns_a_smooth_function_it_has_not_seen():
    rng = np.random.default_rng(2)
    x = rng.random((80, 2))
    y = np.sin(3 * x[:, 0]) + x[:, 1] ** 2
    gp = GaussianProcess().fit(x[:60], y[:60])
    mean, _ = gp.predict(x[60:])
    assert np.corrcoef(mean, y[60:])[0, 1] > 0.95


def test_a_constant_target_and_repeated_points_do_not_break_the_fit():
    x = np.zeros((5, 2))
    mean, std = GaussianProcess().fit(x, np.full(5, 3.0)).predict(x)
    assert mean == pytest.approx(3.0)
    assert np.all(np.isfinite(std))


def test_repeated_points_do_not_ruin_the_length_scale():
    # chromosomes that differ only by their separators have the same features: many zero distances
    x = np.array([[0.0], [0.0], [0.0], [0.0], [1.0]])
    y = np.array([0.0, 0.0, 0.0, 0.0, 1.0])
    gp = GaussianProcess().fit(x, y)
    assert gp.scale == pytest.approx(1.0)
    mean, std = gp.predict(x)
    assert np.all(np.isfinite(mean)) and np.all(np.isfinite(std))
    assert mean == pytest.approx(y, abs=0.01)


def test_a_singular_kernel_is_regularized_with_more_and_more_jitter():
    x = np.array([[0.0], [0.0], [1.0]])
    gp = GaussianProcess(noise=0.0).fit(x, np.array([1.0, 1.0, 2.0]))
    assert gp.jitter == pytest.approx(0.1)
    gp = GaussianProcess().fit(np.array([[0.0], [1.0]]), np.array([1.0, 2.0]))
    assert gp.jitter == pytest.approx(1e-4)


def test_without_noise_the_doubt_at_a_training_point_is_zero_not_a_rounding_error():
    # the exact variance there is 0; in floating point it can come out a hair below it
    for seed in range(20):
        rng = np.random.default_rng(seed)
        x = rng.random((int(rng.integers(2, 8)), int(rng.integers(1, 4))))
        gp = GaussianProcess(noise=0.0).fit(x, rng.random(len(x)))
        std = gp.predict(x)[1]
        assert np.all(np.isfinite(std)) and np.all(std >= 0) and std.max() < 1e-6


def test_when_no_jitter_helps_the_fit_says_so(monkeypatch):
    def refuse(*args, **kwargs):
        raise gp_module.LinAlgError("no")

    monkeypatch.setattr(gp_module, "cho_factor", refuse)
    with pytest.raises(gp_module.LinAlgError, match="positive definite"):
        GaussianProcess().fit(np.zeros((3, 1)), np.zeros(3))
