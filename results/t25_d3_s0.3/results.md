### Larger mission with random wind (20 missions, 25 targets, 3 drones, wind spread 0.3, 100 wind scenarios)

Mean best value after n simulations, standard error over missions in brackets.

| simulations | random | genetic | pool only | surrogate |
|--:|--:|--:|--:|--:|
| 250 | 22.45 (1.51) | 26.57 (1.78) | 25.53 (1.51) | 28.98 (1.89) |
| 500 | 23.11 (1.42) | 28.84 (1.97) | 28.25 (1.66) | 31.88 (2.21) |
| 1000 | 24.14 (1.46) | 31.77 (2.08) | 31.36 (2.07) | 34.87 (2.51) |
| 2000 | 25.21 (1.62) | 34.27 (2.19) | 34.00 (2.14) | 36.56 (2.57) |

Surrogate against the others, paired by mission: mean difference, missions where
the surrogate is better / tied / worse, two-sided sign test.

| simulations | vs genetic | better / tied / worse | p | vs pool only | better / tied / worse | p |
|--:|--:|:--:|--:|--:|:--:|--:|
| 250 | +2.41 | 19 / 0 / 1 | 4.01e-05 | +3.45 | 19 / 0 / 1 | 4.01e-05 |
| 500 | +3.04 | 18 / 0 / 2 | 0.000402 | +3.63 | 17 / 0 / 3 | 0.00258 |
| 1000 | +3.09 | 17 / 0 / 3 | 0.00258 | +3.51 | 17 / 0 / 3 | 0.00258 |
| 2000 | +2.28 | 17 / 0 / 3 | 0.00258 | +2.55 | 17 / 0 / 3 | 0.00258 |

Wall time of one run of 2000 simulations, mean over missions.

| search | seconds |
|:--|--:|
| random | 0.19 |
| genetic | 0.23 |
| pool only | 0.41 |
| surrogate | 0.71 |
