import dataclasses
import json

import numpy as np

from surrogate_ga import bench


def test_a_mission_where_nothing_can_be_reached_is_skipped(monkeypatch):
    real = bench.random_mission

    def rigged(n, drones, seed, **options):
        mission = real(n, drones, seed, **options)
        return dataclasses.replace(mission, budget=0.0) if seed == 0 else mission

    monkeypatch.setattr(bench, "random_mission", rigged)
    shares = bench.small(instances=2, targets=6, drones=2, budget=100)
    assert all(len(values) == 2 for values in shares.values())


def test_small_gives_a_share_of_the_exact_optimum_for_every_search():
    shares = bench.small(instances=2, targets=6, drones=2, budget=300)
    assert set(shares) == set(bench.SEARCHES)
    for values in shares.values():
        assert len(values) == 2
        assert all(0 < s <= 1 + 1e-9 for s in values)


def test_large_gives_the_best_value_after_each_budget_and_it_never_drops():
    values, seconds = bench.large(2, 10, 2, 0.2, 5, [20, 40, 80])
    for name in bench.SEARCHES:
        assert values[name].shape == (2, 3)
        assert np.all(np.diff(values[name], axis=1) >= 0)
        assert seconds[name].shape == (2,) and np.all(seconds[name] > 0)


def test_all_searches_see_the_same_missions():
    a, _ = bench.large(2, 10, 2, 0.2, 5, [30])
    b, _ = bench.large(2, 10, 2, 0.2, 5, [30])
    for name in bench.SEARCHES:
        assert np.array_equal(a[name], b[name])


def test_the_paired_summary_counts_wins_ties_and_losses_and_gives_a_sign_test():
    a = np.array([3.0, 2.0, 5.0, 5.0, 1.0])
    b = np.array([1.0, 2.0, 4.0, 5.0, 2.0])
    assert bench.paired(a, b) == "+0.40 | 2 / 2 / 1 | 1"
    assert bench.paired(a + 1, a) == "+1.00 | 5 / 0 / 0 | 0.0625"
    assert bench.paired(a, a) == "+0.00 | 0 / 5 / 0 | 1"


def test_the_report_has_a_row_per_search_and_per_budget():
    budgets = [20, 40]
    shares = bench.small(2, 6, 2, 100)
    values, seconds = bench.large(3, 10, 2, 0.2, 5, budgets)
    text = bench.report(shares, values, seconds, budgets, {"small": "S", "large": "L"})
    assert "(S)" in text and "(L)" in text
    for name in bench.SEARCHES:
        assert f"| {name} | " in text
    for b in budgets:
        assert text.count(f"| {b} | ") == 2  # the means table and the paired table
    assert "of 2 |" in text  # optimum found in x of 2 missions
    assert "Wall time of one run of 40 simulations" in text


def crafted():
    """Values for which every number of the report is known."""
    base = np.array([[1.0], [2.0], [3.0]])
    values = {
        "random": base - 5,
        "genetic": base - 1,
        "pool only": base - 2,
        "surrogate": base,
    }
    seconds = {name: np.array([1.0, 3.0]) for name in values}
    return values, seconds


def test_the_report_gives_means_standard_errors_and_the_right_pairs():
    values, seconds = crafted()
    text = bench.report({}, values, seconds, [10], {"small": "", "large": "L"})
    # surrogate 1, 2, 3: mean 2, standard error 1 / sqrt(3)
    assert "| 10 | -3.00 (0.58) | 1.00 (0.58) | 0.00 (0.58) | 2.00 (0.58) |" in text
    # against genetic (one less everywhere) and against pool only (two less everywhere)
    assert "| 10 | +1.00 | 3 / 0 / 0 | 0.25 | +2.00 | 3 / 0 / 0 | 0.25 |" in text
    assert "| random | 2.00 |" in text and "Small missions" not in text


def test_the_report_counts_a_share_within_a_hair_of_one_as_the_optimum():
    shares = {
        "random": [1.0 - 1e-12, 0.5],
        "genetic": [1.0, 1.0],
        "pool only": [1.0 - 1e-6, 1.0],
        "surrogate": [1.0, 1.0],
    }
    values, seconds = crafted()
    text = bench.report(shares, values, seconds, [10], {"small": "S", "large": "L"})
    assert "| random | 1 of 2 | 0.7500 | 0.5000 |" in text
    assert "| genetic | 2 of 2 | 1.0000 | 1.0000 |" in text
    assert "| pool only | 1 of 2 | 1.0000 | 1.0000 |" in text


def test_large_is_each_search_run_on_each_mission_with_the_same_seed():
    budgets = list(range(1, 61))  # every length of run, so an off-by-one shows
    values, _ = bench.large(2, 10, 2, 0.2, 5, budgets)
    for seed in range(2):
        mission = bench.random_mission(10, 2, 1000 + seed, sigma=0.2, scenarios=5)
        for name in bench.SEARCHES:
            ev = bench.run(name, mission, 60, seed)
            assert list(values[name][seed]) == [ev.best_after(b) for b in budgets]


def test_the_command_line_runs_the_large_experiment_alone_and_writes_its_results(tmp_path, capsys):
    argv = ["--quick", "--skip-small", "--targets", "8", "--drones", "2", "--budgets", "20,40"]
    bench.main([*argv, "--out", str(tmp_path)])
    out = capsys.readouterr().out
    assert (
        "Larger mission with random wind (5 missions, 8 targets, 2 drones, wind spread 0.2" in out
    )
    assert "Small missions" not in out
    data = json.loads((tmp_path / "results.json").read_text())
    assert data["budgets"] == [20, 40] and data["small"] == {}
    assert set(data["large"]) == set(bench.SEARCHES) == set(data["seconds"])
    assert (tmp_path / "results.md").read_text().strip() == out.split("\n\n(whole run")[0].strip()
