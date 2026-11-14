### Larger mission with random wind (20 missions, 60 targets, 5 drones, wind spread 0.1, 100 wind scenarios)

Mean best value after n simulations, standard error over missions in brackets.

| simulations | random | genetic | pool only | surrogate |
|--:|--:|--:|--:|--:|
| 250 | 31.09 (1.63) | 42.37 (2.45) | 41.49 (2.28) | 41.85 (2.45) |
| 500 | 32.97 (1.66) | 51.07 (2.81) | 50.27 (2.77) | 48.63 (2.86) |
| 1000 | 35.03 (1.80) | 54.86 (2.83) | 57.00 (3.06) | 56.25 (3.09) |
| 2000 | 36.54 (1.69) | 60.28 (3.17) | 61.66 (3.59) | 62.66 (3.18) |

Surrogate against the others, paired by mission: mean difference, missions where
the surrogate is better / tied / worse, two-sided sign test.

| simulations | vs genetic | better / tied / worse | p | vs pool only | better / tied / worse | p |
|--:|--:|:--:|--:|--:|:--:|--:|
| 250 | -0.52 | 8 / 0 / 12 | 0.503 | +0.37 | 11 / 0 / 9 | 0.824 |
| 500 | -2.43 | 8 / 0 / 12 | 0.503 | -1.64 | 8 / 0 / 12 | 0.503 |
| 1000 | +1.39 | 14 / 0 / 6 | 0.115 | -0.75 | 11 / 0 / 9 | 0.824 |
| 2000 | +2.39 | 14 / 0 / 6 | 0.115 | +1.00 | 13 / 0 / 7 | 0.263 |

Wall time of one run of 2000 simulations, mean over missions.

| search | seconds |
|:--|--:|
| random | 0.32 |
| genetic | 0.37 |
| pool only | 0.60 |
| surrogate | 1.03 |
