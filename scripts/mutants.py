"""Mutation testing with hand-made faults.

Each mutant changes one place of the source; the test suite must then fail. A mutant that leaves
the suite green (SURVIVED) is a hole in the tests, or a change that does not alter behaviour.

    python scripts/mutants.py            # every mutant
    python scripts/mutants.py M03 S07    # some of them
    python scripts/mutants.py --check    # only check that every anchor exists
"""

from __future__ import annotations

import pathlib
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parents[1]
TIMEOUT = 60  # seconds; a mutant that makes a search loop for ever ends here, counted as killed
WORKERS = 3

# (id, file, old text, new text[, which occurrence: 0 = first, -1 = all])
MUTANTS = [
    # mission.py
    (
        "M01",
        "mission",
        "budget = reach * greedy_tour(base, xy) / uavs",
        "budget = reach * greedy_tour(base, xy)",
    ),
    ("M02", "mission", "if gene < n:", "if gene <= n:"),
    ("M03", "mission", "routes[-1].append(gene)", "routes[0].append(gene)"),
    ("M04", "mission", "<= mission.budget + SLACK", "< mission.budget"),
    ("M05", "mission", "mission.wind[:, k, None]", "mission.wind[:, 0, None]"),
    (
        "M06",
        "mission",
        "needed = np.cumsum(legs) + np.linalg.norm(pts - mission.base, axis=1)",
        "needed = np.cumsum(legs)",
    ),
    ("M07", "mission", "return float(total.mean())", "return float(total.max())"),
    (
        "M08",
        "mission",
        "np.linalg.norm(np.diff(pts, axis=0), axis=1)",
        "np.abs(np.diff(pts, axis=0)).sum(axis=1)",
    ),
    ("M09", "mission", "np.linalg.norm(pts[0] - mission.base), ", "0.0, "),
    ("M10", "mission", "if not route:\n            continue", "if False:\n            continue"),
    ("M11", "mission", "k = int(np.argmin(step))", "k = int(np.argmax(step))"),
    ("M12", "mission", "return total + float(np.linalg.norm(here - base))", "return total"),
    ("M13", "mission", "SLACK = 1e-12", "SLACK = 0.0"),
    ("M14", "mission", "SLACK = 1e-12", "SLACK = 1e-9"),
    (
        "M15",
        "mission",
        "if sigma > 0 else np.ones((1, uavs))",
        "if sigma >= 0 else np.ones((1, uavs))",
    ),
    (
        "M16",
        "mission",
        "rng.standard_normal((scenarios, uavs))",
        "rng.standard_normal((uavs, scenarios))",
    ),
    # exact.py
    ("E01", "exact", "if n > MAX_TARGETS:", "if n >= MAX_TARGETS:"),
    ("E02", "exact", "or not np.all(mission.wind == 1.0)", "or False"),
    ("E13", "exact", "np.all(mission.wind == 1.0)", "np.allclose(mission.wind, 1.0)"),
    ("E03", "exact", "path[1 << j][j] = home[j]", "path[1 << j][j] = 0.0"),
    (
        "E04",
        "exact",
        "bigger[k] = min(bigger[k], here + between[j][k])",
        "bigger[k] = max(bigger[k], here + between[j][k])",
    ),
    (
        "E05",
        "exact",
        "min(path[s][j] + home[j] for j in range(n))",
        "min(path[s][j] for j in range(n))",
    ),
    ("E06", "exact", "t <= mission.budget + SLACK", "t < mission.budget"),
    ("E07", "exact", "+ value[low]", "+ value[0]"),
    ("E08", "exact", "for _ in range(drones):", "for _ in range(drones - 1):"),
    ("E09", "exact", "part = (part - 1) & subset", "part = part - 1"),
    ("E10", "exact", "if doable[part]:", "if True:"),
    ("E11", "exact", "worth[part] + best[subset ^ part]", "worth[part] + best[part]"),
    (
        "E12",
        "exact",
        "home = np.linalg.norm(mission.xy - mission.base, axis=1).tolist()",
        "home = np.abs(mission.xy - mission.base).sum(axis=1).tolist()",
    ),
    # gp.py
    ("G01", "gp", "out[row, 2 * gene] = drone / mission.uavs", "out[row, 2 * gene] = drone"),
    ("G02", "gp", "out[row, 2 * gene + 1] = place / n", "out[row, 2 * gene + 1] = place"),
    ("G03", "gp", "drone, place = drone + 1, 0", "drone, place = drone + 1, place"),
    ("G04", "gp", "- 2 * a @ b.T", "+ 2 * a @ b.T"),
    ("G05", "gp", "return np.maximum(d, 0.0)", "return d"),
    ("G06", "gp", "self.sd = float(y.std()) or 1.0", "self.sd = float(y.std())"),
    ("G07", "gp", "float(np.median(apart[apart > 0]))", "float(np.median(apart))"),
    ("G08", "gp", "kernel = np.exp(-0.5 * d2 / self.scale)", "kernel = np.exp(-d2 / self.scale)"),
    ("G09", "gp", "for jitter in (self.noise, 10 * self.noise,", "for jitter in (10 * self.noise,"),
    (
        "G10",
        "gp",
        "var = np.maximum(1.0 + self.jitter - np.sum(v**2, axis=0), 0.0)",
        "var = 1.0 + self.jitter - np.sum(v**2, axis=0)",
    ),
    ("G11", "gp", "np.sqrt(var) * self.sd", "np.sqrt(var)"),
    ("G12", "gp", "self.mu = float(y.mean())", "self.mu = 0.0"),
    ("G13", "gp", "(y - self.mu) / self.sd", "(y - self.mu)"),
    ("G14", "gp", "var = np.maximum(1.0 + self.jitter", "var = np.maximum(1.0"),
    (
        "G15",
        "gp",
        "solve_triangular(self.factor[0], k.T, lower=True)",
        "solve_triangular(self.factor[0], k.T, lower=False)",
    ),
    # search.py
    ("S01", "search", "if len(self.cache) >= self.budget:", "if len(self.cache) > self.budget:"),
    ("S02", "search", "if value > self.best_value:", "if value >= self.best_value:"),
    ("S03", "search", "self.history.append(self.best_value)", "self.history.append(value)"),
    (
        "S04",
        "search",
        "return self.history[min(calls, len(self.history)) - 1]",
        "return self.history[min(calls, len(self.history))]",
    ),
    ("S05", "search", "if calls <= 0 or not self.history:", "if calls < 0 or not self.history:"),
    (
        "S06",
        "search",
        "rng.permutation(mission.n + mission.uavs - 1)",
        "rng.permutation(mission.n + mission.uavs)",
    ),
    (
        "S07",
        "search",
        "rng.choice(m + 1, size=2, replace=False)",
        "rng.choice(m, size=2, replace=False)",
    ),
    ("S08", "search", "b[j:] + b[:j]", "b[:j] + b[j:]"),
    ("S09", "search", "list(range(j, m)) + list(range(i))", "list(range(i)) + list(range(j, m))"),
    ("S10", "search", "out[i], out[j] = out[j], out[i]", "out[i] = out[j]"),
    ("S11", "search", "out.insert(j, out.pop(i))", "out.insert(i, out.pop(j))"),
    ("S12", "search", "c[:i] + c[i : j + 1][::-1] + c[j + 1 :]", "c[:i] + c[i:j][::-1] + c[j:]"),
    (
        "S13",
        "search",
        "int(max(contenders, key=lambda i: fit[i]))",
        "int(min(contenders, key=lambda i: fit[i]))",
    ),
    ("S14", "search", "if rng.random() < crossover else a", "if rng.random() > crossover else a"),
    ("S15", "search", "int(rng.random() < mutation)", "int(rng.random() > mutation)"),
    ("S16", "search", "MUTATIONS[int(rng.integers(len(MUTATIONS)))]", "MUTATIONS[0]"),
    ("S17", "search", "key=lambda item: -item[1])[:size]", "key=lambda item: item[1])[:size]"),
    (
        "S18",
        "search",
        "key=lambda item: -item[1])[:size]",
        "key=lambda item: -item[1])[: size + 1]",
    ),
    ("S19", "search", "stall = stall + 1 if ev.calls == before else 0", "stall = 0", 0),
    ("S20", "search", "stall = stall + 1 if ev.calls == before else 0", "stall = 0", 1),
    ("S21", "search", "while ev.calls < ev.space:", "while True:", 0),
    ("S22", "search", "while ev.calls < ev.space:", "while True:", 1),
    ("S23", "search", "while ev.calls < ev.space:", "while True:", 2),
    (
        "S24",
        "search",
        "for _ in range(pop_size)]\n            kid_fit",
        "for _ in range(pop_size // 2)]\n            kid_fit",
    ),
    (
        "S25",
        "search",
        "for _ in range(pop_size * factor):",
        "for _ in range(pop_size * (factor - 1)):",
    ),
    ("S26", "search", "if child not in ev.cache:", "if True:"),
    ("S27", "search", "if len(kids) > pop_size:", "if len(kids) >= pop_size:"),
    (
        "S28",
        "search",
        'np.argsort(-(mean + beta * std), kind="stable")',
        'np.argsort(mean + beta * std, kind="stable")',
    ),
    ("S29", "search", "-(mean + beta * std)", "-mean"),
    ("S30", "search", "order[:pop_size]", "order[: pop_size - 1]"),
    ("S31", "search", "if len(items) > cap:", "if len(items) >= cap:"),
    ("S32", "search", "[: cap // 2]", "[:cap]"),
    ("S33", "search", "set(range(len(items) - cap // 2, len(items)))", "set(range(cap // 2))"),
    ("S34", "search", "key=lambda i: -items[i][1]", "key=lambda i: items[i][1]"),
    ("S35", "search", "np.array(seen))", "-np.array(seen))"),
    (
        "S36",
        "search",
        "survivors(pop + kids, fit + kid_fit, pop_size)",
        "survivors(kids, kid_fit, pop_size)",
        0,
    ),
    (
        "S37",
        "search",
        "if known is not None:\n            return known",
        "if False:\n            return known",
    ),
    (
        "S38",
        "search",
        "math.factorial(self.mission.n + self.mission.uavs - 1)",
        "math.factorial(self.mission.n + self.mission.uavs)",
    ),
    ("S39", "search", "use_model=False, **options", "use_model=True, **options"),
    # bench.py
    ("B01", "bench", "if best > 0:", "if best >= 0:"),
    ("B02", "bench", "1000 + seed", "seed"),
    ("B03", "bench", "std(ddof=1)", "std(ddof=0)"),
    ("B04", "bench", "paired(s, values['genetic'][:, j])", "paired(s, values['pool only'][:, j])"),
    ("B05", "bench", "else 1.0", "else 0.0"),
    ("B06", "bench", "diff = a - b", "diff = b - a"),
    ("B07", "bench", "s >= 1 - 1e-9", "s >= 1"),
    ("B08", "bench", "ev.best_after(b) for b in budgets", "ev.best_after(b + 1) for b in budgets"),
]


def apply(text: str, old: str, new: str, which: int = 0) -> str:
    parts = text.split(old)
    assert len(parts) > 1 + max(which, 0), f"anchor not found often enough: {old!r}"
    if which == -1:
        return new.join(parts)
    return old.join(parts[: which + 1]) + new + old.join(parts[which + 1 :])


def mutated_copy(mutant: tuple, into: pathlib.Path) -> None:
    _, name, old, new, *which = mutant
    for folder in ("src", "tests"):
        shutil.copytree(ROOT / folder, into / folder, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(ROOT / "pyproject.toml", into / "pyproject.toml")
    target = into / "src" / "surrogate_ga" / f"{name}.py"
    mutated = apply(target.read_text(), old, new, *which)
    compile(mutated, str(target), "exec")  # a mutant that does not even parse would be a false kill
    target.write_text(mutated, encoding="utf-8")


def tests_pass(folder: pathlib.Path) -> str:
    command = [sys.executable, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider"]
    try:
        done = subprocess.run(command, cwd=folder, capture_output=True, text=True, timeout=TIMEOUT)
    except subprocess.TimeoutExpired:
        return "killed (timeout)"
    if done.returncode == 0:
        return "SURVIVED"
    # pytest exit code 1: some tests failed. 2 (interrupted, collection error), 3 (internal error),
    # 4 (usage) and 5 (no test) mean a broken mutant or a broken harness, which is not a kill.
    return "killed" if done.returncode == 1 else f"ERROR (pytest exit {done.returncode})"


def run(mutant: tuple) -> tuple[str, str]:
    with tempfile.TemporaryDirectory() as tmp:
        mutated_copy(mutant, pathlib.Path(tmp))
        return mutant[0], tests_pass(pathlib.Path(tmp))


def main(argv: list[str]) -> int:
    ids = {a for a in argv if a != "--check"}
    chosen = [m for m in MUTANTS if not ids or m[0] in ids]
    assert len({m[0] for m in MUTANTS}) == len(MUTANTS), "duplicate mutant id"
    for m in chosen:
        with tempfile.TemporaryDirectory() as tmp:
            mutated_copy(m, pathlib.Path(tmp))
    if "--check" in argv:
        print(f"{len(chosen)} mutants, every anchor found")
        return 0
    with tempfile.TemporaryDirectory() as tmp:  # the suite must be green before any mutation
        for folder in ("src", "tests"):
            shutil.copytree(
                ROOT / folder,
                pathlib.Path(tmp) / folder,
                ignore=shutil.ignore_patterns("__pycache__"),
            )
        shutil.copy(ROOT / "pyproject.toml", pathlib.Path(tmp) / "pyproject.toml")
        assert tests_pass(pathlib.Path(tmp)) == "SURVIVED", "the unmutated suite is not green"
    results = {}
    with ThreadPoolExecutor(WORKERS) as pool:
        for mutant_id, verdict in pool.map(run, chosen):
            results[mutant_id] = verdict
            print(f"{mutant_id}  {verdict}", flush=True)
    alive = sorted(i for i, v in results.items() if not v.startswith("killed"))
    timeouts = sorted(i for i, v in results.items() if "timeout" in v)
    print(f"\n{len(results) - len(alive)} of {len(results)} mutants killed")
    if timeouts:
        print(f"{len(timeouts)} of them by a timeout (a search that never ends):", *timeouts)
    if alive:
        print("not killed:", ", ".join(f"{i} ({results[i]})" for i in alive))
    return 1 if alive else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
