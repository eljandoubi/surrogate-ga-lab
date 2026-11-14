### Small missions against the exact optimum (20 missions, 14 targets, 3 drones, 1,000 simulations each)

| search | optimum found | mean share of the optimum | worst share |
|:--|--:|--:|--:|
| random | 14 of 20 | 0.9531 | 0.7895 |
| genetic | 19 of 20 | 0.9986 | 0.9714 |
| pool only | 20 of 20 | 1.0000 | 1.0000 |
| surrogate | 20 of 20 | 1.0000 | 1.0000 |

### Larger mission with random wind (20 missions, 40 targets, 4 drones, wind spread 0.2, 100 wind scenarios)

Mean best value after n simulations, standard error over missions in brackets.

| simulations | random | genetic | pool only | surrogate |
|--:|--:|--:|--:|--:|
| 250 | 27.72 (1.47) | 33.05 (1.89) | 33.99 (1.61) | 36.64 (1.89) |
| 500 | 29.15 (1.53) | 38.63 (2.14) | 38.64 (2.05) | 41.81 (2.37) |
| 1000 | 30.29 (1.67) | 42.95 (2.34) | 42.99 (2.25) | 45.74 (2.50) |
| 2000 | 32.70 (1.86) | 46.91 (2.65) | 46.73 (2.39) | 49.53 (2.71) |

Surrogate against the others, paired by mission: mean difference, missions where
the surrogate is better / tied / worse, two-sided sign test.

| simulations | vs genetic | better / tied / worse | p | vs pool only | better / tied / worse | p |
|--:|--:|:--:|--:|--:|:--:|--:|
| 250 | +3.59 | 17 / 0 / 3 | 0.00258 | +2.64 | 14 / 0 / 6 | 0.115 |
| 500 | +3.18 | 14 / 0 / 6 | 0.115 | +3.16 | 16 / 0 / 4 | 0.0118 |
| 1000 | +2.79 | 16 / 0 / 4 | 0.0118 | +2.75 | 15 / 0 / 5 | 0.0414 |
| 2000 | +2.62 | 15 / 0 / 5 | 0.0414 | +2.80 | 16 / 0 / 4 | 0.0118 |

Wall time of one run of 2000 simulations, mean over missions.

| search | seconds |
|:--|--:|
| random | 0.24 |
| genetic | 0.29 |
| pool only | 0.49 |
| surrogate | 0.82 |
