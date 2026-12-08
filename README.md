# Gas-turbine NOx / CO prediction under drift

Predict hourly NOx and CO emissions of a gas turbine from 9 ambient and process
variables, validate it the way it would be deployed (train on the past, test on
later years), measure how much the model decays, and test two cheap fixes.

**Data:** "Gas Turbine CO and NOx Emission Data Set" (Kaya, Tüfekci & Uzun,
UCI #551). 36,733 hourly records from a plant in Turkey, 2011–2015. Inputs:
ambient temperature, pressure and humidity, air-filter pressure drop, exhaust
pressure, turbine inlet and after temperatures, energy yield, compressor
discharge pressure.

## Run

```bash
pip install -r requirements.txt
python data/download.py
python src/nox_drift.py      # a few minutes; writes results/
```

## Protocol

As in the dataset paper: **train 2011–2012, choose the model on 2013, test on
2014 and 2015.** Ridge, MLP, random forest and XGBoost are compared on 2013;
the MLP wins for NOx and the random forest for CO.

## Results ([results/metrics.md](results/metrics.md))

**NOx** (MLP), MAE in mg/m³:

| Year | Model frozen after 2012 | Retrained every year on all past data | Frozen + weekly bias correction |
|---|---|---|---|
| 2013 (val) | 5.36 | 5.36 | 4.12 |
| 2014 (test) | 9.89 | 8.66 | 4.03 |
| 2015 (test) | 13.62 | 8.29 | **3.08** |

- A shuffled 5-fold CV over all years reports **MAE 3.05**, which looks like an
  excellent model. Evaluated the right way, the frozen model's error grows
  **154% from 2013 to 2015** and it ends up worse than predicting the mean
  (R² −0.71).
- The error is almost all **bias**: in 2015 the model over-predicts by
  +13.5 on average. Measured NOx levels dropped (PSI 0.96 vs the training
  years) while turbine inlet temperature, energy yield and filter pressure
  drop moved too (PSI 1.0–1.8), so this is concept drift, not just noise.
- **Retraining** every year on everything before it only partly helps (8.3).
- **Online bias correction** fixes most of it: add the mean residual of the
  previous 168 hours of analyser readings (strictly past data) to the frozen
  model's prediction. 2015 MAE falls from 13.6 to **3.1 (−77%)**. A plant with a
  continuous emissions monitor already has those readings, so this is a
  realistic fix for a soft sensor that has to keep running between analyser
  calibrations or outages.

**CO** (random forest): frozen-model MAE 0.80 → 1.05 from 2013 to 2015 (+32%);
weekly bias correction brings 2015 to 0.66.

Plots: [NOx rolling error over 5 years](results/nox_rolling_mae.png),
[CO rolling error](results/co_rolling_mae.png),
[feature distributions by year](results/feature_drift_by_year.png).

## CV bullet

- Predicted gas-turbine NOx from 9 process variables with year-wise validation
  (train 2011–12, test 2014–15); showed a shuffled split hides 154% error
  growth from drift, and cut 2015 MAE by 77% (13.6 → 3.1 mg/m³) with a causal
  weekly bias correction.
