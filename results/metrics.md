# Results

Train 2011–2012 · select on 2013 · test 2014–2015.

## NOX (selected: mlp)

| Year | Frozen-model MAE | R² | Bias | Expanding-window MAE | Frozen + weekly bias correction |
|---|---|---|---|---|---|
| 2011 (train) | 2.352 | 0.873 | +0.230 | — | — |
| 2012 (train) | 2.590 | 0.866 | -0.039 | — | — |
| 2013 (val) | 5.363 | 0.629 | -1.555 | 5.3627 | 4.1199 |
| 2014 (test) | 9.894 | -0.287 | +8.954 | 8.6554 | 4.0309 |
| 2015 (test) | 13.623 | -0.711 | +13.547 | 8.2905 | 3.0836 |

- Validation MAE 2013 by model: {'ridge': 7.6776, 'mlp': 5.3627, 'random_forest': 5.7099, 'xgboost': 5.66}
- Test MAE with 2011–2013 training: {2014: {'mae': 8.6554, 'r2': -0.166}, 2015: {'mae': 13.9832, 'r2': -1.072}}
- Shuffled 5-fold CV MAE (leaks future): 3.0522
- Frozen-model error growth 2013 → 2015: **154.0%**

## CO (selected: random_forest)

| Year | Frozen-model MAE | R² | Bias | Expanding-window MAE | Frozen + weekly bias correction |
|---|---|---|---|---|---|
| 2011 (train) | 0.212 | 0.867 | +0.023 | — | — |
| 2012 (train) | 0.262 | 0.908 | -0.015 | — | — |
| 2013 (val) | 0.799 | 0.705 | -0.470 | 0.7988 | 0.6885 |
| 2014 (test) | 0.812 | 0.559 | +0.389 | 0.7586 | 0.6421 |
| 2015 (test) | 1.052 | 0.451 | -0.746 | 1.0061 | 0.6626 |

- Validation MAE 2013 by model: {'ridge': 0.9218, 'mlp': 0.9521, 'random_forest': 0.7988, 'xgboost': 0.801}
- Test MAE with 2011–2013 training: {2014: {'mae': 0.7586, 'r2': 0.593}, 2015: {'mae': 0.9642, 'r2': 0.5025}}
- Shuffled 5-fold CV MAE (leaks future): 0.4779
- Frozen-model error growth 2013 → 2015: **31.7%**

## Input drift (PSI vs 2011–2012; > 0.25 is usually called major)

| Feature | 2013 | 2014 | 2015 |
|---|---|---|---|
| AT | 0.06 | 0.04 | 0.01 |
| AP | 0.07 | 0.05 | 0.04 |
| AH | 0.02 | 0.09 | 1.12 |
| AFDP | 0.59 | 0.34 | 1.80 |
| GTEP | 0.06 | 0.27 | 0.32 |
| TIT | 0.06 | 1.31 | 1.03 |
| TAT | 0.05 | 0.31 | 0.35 |
| TEY | 0.27 | 0.74 | 1.54 |
| CDP | 0.07 | 0.49 | 0.41 |
| NOX | 0.04 | 0.80 | 0.96 |
| CO | 0.28 | 0.34 | 1.26 |
