# surrogate-ga-lab

![ci](https://github.com/eljandoubi/surrogate-ga-lab/actions/workflows/ci.yml/badge.svg)

A genetic algorithm and a surrogate-assisted genetic algorithm for a black-box mission-planning problem: several drones with a flight budget fly over valuable targets in a random wind, and the only way to judge a plan is to simulate it. The repository has the simulator, the searches, a Gaussian process written from scratch, an exact solver that gives the true optimum on small missions, an experiment script, and tests that check all of it, including 91 hand-made faults that the tests must catch.

## The problem

A mission has a base at the centre of the unit square, `n` targets drawn in the square with a value from 1 to 10, and `d` drones. A drone flies its targets in order and collects one only if it can still be back at the base in time. Together the drones can fly `reach = 0.4` times a greedy tour through all targets. With wind, every leg of drone `k` takes `w` times as long, where `w` is log-normal and drawn once per scenario and drone; a plan is scored by the mean value collected over 100 scenarios. This is a team orienteering problem with a stochastic travel time. The mission is invented: no customer data, no flight dynamics.

A plan is a chromosome, a permutation of the `n` targets and `d - 1` separators; the separators cut it into one route per drone. The searches never look inside the simulator. They get a budget of simulations, counted as distinct chromosomes: asking about the same plan twice is answered from memory and costs nothing.

## What is in it

| Piece | Where |
|:--|:--|
| the mission, the simulator `collected`, a greedy tour for the budget | `src/surrogate_ga/mission.py` |
| `optimum`: the exact optimum of a deterministic mission (dynamic programming over subsets) | `src/surrogate_ga/exact.py` |
| random search, genetic algorithm, surrogate-assisted genetic algorithm, and the control without the model | `src/surrogate_ga/search.py` |
| a Gaussian process regressor and the features of a chromosome | `src/surrogate_ga/gp.py` |
| the two experiments below | `src/surrogate_ga/bench.py` |
| mutation testing with hand-made faults | `scripts/mutants.py` |

## The searches

* **random**: draw permutations.
* **genetic**: population 40, tournament selection (3 contestants), order crossover (probability 0.9), one mutation (swap, insert or invert, probability 0.5), 40 children per generation, the 40 best distinct plans among parents and children survive. When a whole generation brings nothing new, every child gets one more mutation than in the generation before, so the search cannot stand still.
* **surrogate**: the same, but each generation breeds 200 children, drops those that were already simulated, fits a Gaussian process on the plans simulated so far (at most 400: the best and the latest) and simulates only the 40 children with the highest predicted mean plus one standard deviation. The process sees, for each target, the drone that flies it and its place in the route. It has an RBF kernel whose length scale is the median pairwise distance, noise 1e-4 and a Cholesky factorization from SciPy.
* **pool only**: the control. The same 200 children, but the 40 that are simulated are drawn at random. It shows what the model adds beyond a larger pool and the removal of known plans.

No parameter of any search was tuned. They were set once, before the first run.

## The exact solver

`optimum(mission)` works for a deterministic mission (no wind) with up to 14 targets. A Held-Karp program gives the shortest tour through every subset of targets, and a second program over the submasks gives the most value that `d` drones can collect from disjoint subsets that each fit in the budget. It takes 0.7 to 0.9 s for 14 targets and 2 or 3 drones. It is the yardstick for the genetic search, not a competitor, and it is tested against brute force. No search ever returns more than it.

## Results

Everything below comes from `python -m surrogate_ga.bench --out results` (about 75 s) and two more runs with other sizes. The same missions and seeds are used for every search, so the comparisons are paired. Parameters were not tuned.

### Small missions against the exact optimum

20 missions, 14 targets, 3 drones, 1,000 simulations each (the search space has 16! = 2 x 10^13 plans).

| search | optimum found | mean share of the optimum | worst share |
|:--|--:|--:|--:|
| random | 14 of 20 | 0.9531 | 0.7895 |
| genetic | 19 of 20 | 0.9986 | 0.9714 |
| pool only | 20 of 20 | 1.0000 | 1.0000 |
| surrogate | 20 of 20 | 1.0000 | 1.0000 |

### Larger mission with random wind

20 missions, 40 targets, 4 drones, wind spread 0.2, 100 scenarios. There is no exact optimum here: the numbers are the value collected by the best plan found after n simulations, with the standard error over the missions in brackets.

| simulations | random | genetic | pool only | surrogate |
|--:|--:|--:|--:|--:|
| 250 | 27.72 (1.47) | 33.05 (1.89) | 33.99 (1.61) | 36.64 (1.89) |
| 500 | 29.15 (1.53) | 38.63 (2.14) | 38.64 (2.05) | 41.81 (2.37) |
| 1000 | 30.29 (1.67) | 42.95 (2.34) | 42.99 (2.25) | 45.74 (2.50) |
| 2000 | 32.70 (1.86) | 46.91 (2.65) | 46.73 (2.39) | 49.53 (2.71) |

The surrogate against the others, paired by mission: mean difference, missions where the surrogate is better, tied or worse, and a two-sided sign test.

| simulations | vs genetic | better / tied / worse | p | vs pool only | better / tied / worse | p |
|--:|--:|:--:|--:|--:|:--:|--:|
| 250 | +3.59 | 17 / 0 / 3 | 0.00258 | +2.64 | 14 / 0 / 6 | 0.115 |
| 500 | +3.18 | 14 / 0 / 6 | 0.115 | +3.16 | 16 / 0 / 4 | 0.0118 |
| 1000 | +2.79 | 16 / 0 / 4 | 0.0118 | +2.75 | 15 / 0 / 5 | 0.0414 |
| 2000 | +2.62 | 15 / 0 / 5 | 0.0414 | +2.80 | 16 / 0 / 4 | 0.0118 |

Wall time of one run of 2,000 simulations on a laptop CPU, mean over missions: random 0.24 s, genetic 0.29 s, pool only 0.49 s, surrogate 0.82 s.

### Two other sizes

The same command with `--skip-small` and other sizes (the full tables are in `results/t25_d3_s0.3/` and `results/t60_d5_s0.1/`). Surrogate minus genetic, with the missions where the surrogate is better, tied or worse and the sign test:

| simulations | 25 targets, 3 drones, wind 0.3 | 60 targets, 5 drones, wind 0.1 |
|--:|:--|:--|
| 250 | +2.41, 19 / 0 / 1, p = 4e-05 | -0.52, 8 / 0 / 12, p = 0.50 |
| 500 | +3.04, 18 / 0 / 2, p = 4e-04 | -2.43, 8 / 0 / 12, p = 0.50 |
| 1000 | +3.09, 17 / 0 / 3, p = 0.003 | +1.39, 14 / 0 / 6, p = 0.12 |
| 2000 | +2.28, 17 / 0 / 3, p = 0.003 | +2.39, 14 / 0 / 6, p = 0.12 |

### What the numbers say

* **Both genetic searches are far better than random.** On the 40-target mission the genetic algorithm collects 46.9 after 2,000 simulations against 32.7 for random search.
* **On small missions the genetic algorithm is already close to the optimum.** It finds it in 19 of 20 missions with 1,000 simulations out of 2 x 10^13 plans; random search finds it in 14, and its worst mission is at 79% of the optimum. The two searches with a pool of 200 children find it in 20 of 20, so this test cannot separate them.
* **On the 40-target mission the model helps.** The surrogate is ahead of the genetic algorithm at every budget, by 2.6 to 3.6 on a base of 33 to 47, and ahead of the pool-only control by 2.6 to 3.2, so the gain is not just the larger pool. With 1,000 simulations it collects 45.7, close to the 46.9 of the genetic algorithm with 2,000. I ran 8 sign tests on this mission without correcting for it; 3 of the 4 against the genetic algorithm and 3 of the 4 against the control are below 0.05, and the other two have p = 0.115 with 14 missions out of 20 in favour. With a Holm correction over the 8 tests only the first one (p = 0.00258) stays below 0.05, so the evidence is moderate: the sign of the difference is the same at every budget, but each test alone is not strong.
* **It also helps on 25 targets and 3 drones** with a stronger wind, in 17 to 19 missions out of 20 at every budget.
* **At 60 targets and 5 drones there is no clear advantage.** The surrogate is behind the genetic algorithm on average at 250 and 500 simulations and ahead at 1,000 and 2,000 (+1.4, +2.4), with p = 0.115 at best, so these missions neither show a gain nor rule one out. I did not look into why. A guess is that the process is fitted on 120 features and at most 400 points; it is a guess.
* **The model has a price.** One run of 2,000 simulations takes 0.82 s instead of 0.29 s, while a simulation here costs about 0.1 ms, so with a cheap simulator like this one plain genetic search gets more per second. The simulation cost at which the model starts to pay was not measured.

## Tests

`pytest` runs 85 tests in about 8 seconds. The ones that matter:

* the exact optimum equals brute force over every assignment and order of targets (5 targets, 1 and 2 drones, 6 missions each); a budget equal to a round trip is enough and a bit less is not; a wind a hair away from calm is refused; no search ever beats it, and on a mission small enough to be enumerated every search finds it;
* the simulator against hand-made missions: the targets that count are a prefix of the route, a slower wind collects less, each drone has its own wind column, the mean is over scenarios, and a round trip a hair too long counts but not a visible bit more;
* the Gaussian process against a plain implementation of the same formulas (solve with the whole matrix, no Cholesky), through its training points, far from the data, with repeated points, with a constant target, with a singular kernel and with noise 0, where rounding pushes a variance below zero;
* the operators keep permutations, order crossover gives the textbook child on a fixed pair of cut points, each mutation does what it says, and cut points can be anywhere including both ends;
* each search spends exactly its budget, is the same for the same seed, stops when it has seen every plan, and is pushed out of a population that only copies itself;
* each generation breeds the documented number of children, the best plan of a generation never gets worse, the model is fitted on the simulated values of the archive and is skipped when the pool is no bigger than a generation;
* the benchmark: the numbers of every table cell on hand-made values, the same missions for every search, the sign test, and the command line.

I also ran 91 hand-made faults against the suite (`python scripts/mutants.py`, about 7 minutes; the output of the last run is in `results/mutants.txt`): a wrong comparison in the simulator, a wind column of the wrong drone, a wrong cut in order crossover, a mutation that duplicates a gene, a tournament that picks the worst, a pool of the wrong size, a model that ranks backwards or is fitted on the negated values, an exact solver that forgets the way home, and so on. Six of the first 90 survived the first version of the tests: a budget that is not divided by the number of drones (nothing pinned the formula); a benchmark that reads the best value one simulation too late (the checks used budgets where it did not change); a variance clamp, needed only when rounding pushes a variance below zero; the rule that pushes a search out of a standstill (two mutants), needed only when a population just copies itself; and the model that must be skipped when the pool is exactly one generation. A later review of the code found that the exact solver accepted a wind a hair away from calm (it compared with `np.allclose`), where the simulator gives another answer; it now refuses anything but exactly 1, and the 91st fault puts the old comparison back. All 91 are caught now. Seven of them are caught because the test never finishes (a mutant that removes the stopping rule of a search); the script counts a timeout as a kill, and a failed test as a kill, but a mutant that does not parse or breaks the collection of the tests is reported as an error, not as a kill.

## Run

```bash
pip install -e ".[dev]"
pytest
python -m surrogate_ga.bench --out results
python -m surrogate_ga.bench --skip-small --targets 25 --drones 3 --sigma 0.3 --out results/t25_d3_s0.3
python -m surrogate_ga.bench --skip-small --targets 60 --drones 5 --sigma 0.1 --out results/t60_d5_s0.1
python scripts/mutants.py
```

`python -m surrogate_ga.bench --quick` runs 5 missions per experiment in about 20 seconds. The numbers were identical in two runs on the same machine (the seeds are fixed); only the wall times change.

## Limits

* The mission is invented: a unit square, random values, a log-normal wind. There is no real data, no flight dynamics, no obstacles and no communication constraint.
* The simulator is cheap, so the case the surrogate is made for (an expensive black box) is only emulated by counting simulations. The wall-time numbers above say that here the model costs more than it saves.
* 20 missions per configuration. The tests are two-sided sign tests, with no correction for the number of them, so read the p values as indications.
* The values are measured on the same 100 wind scenarios that the searches used, so they are slightly optimistic, for every search alike. I did not score the best plans on fresh scenarios.
* The budget counts distinct chromosomes, and a few of them encode the same plan (separators next to each other), so a few simulations go to plans that were already seen.
* Nothing was tuned, for any search. Other population sizes, rates, pool factors or kernels could change the ranking, in either direction.
* The surrogate is one Gaussian process on hand-made features. It was not compared with other models (random forest, neural network) or with other evolutionary methods such as CMA-ES; they are not in this repository.
* The exact solver only handles deterministic missions up to 14 targets, so the large missions have no known optimum.
* One machine, one language, no parallelism.
