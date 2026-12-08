"""Gas-turbine NOx / CO emission prediction with time-aware validation and drift analysis.

Protocol (as in Kaya et al., 2019, who released the data):
    train 2011-2012, validate / select model on 2013, test on 2014 and 2015.

Also reports:
  * how optimistic a shuffled random split is compared with the time split,
  * per-year MAE and bias of the frozen model (error growth = drift),
  * input drift per feature (KS statistic and PSI vs the training years),
  * an expanding-window retraining experiment (retrain each year on all past data).

    python src/nox_drift.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "results"
FEATURES = ["AT", "AP", "AH", "AFDP", "GTEP", "TIT", "TAT", "TEY", "CDP"]
TARGETS = ["NOX", "CO"]
TRAIN_YEARS, VAL_YEAR, TEST_YEARS = [2011, 2012], 2013, [2014, 2015]
SEED = 0


def load() -> pd.DataFrame:
    frames = []
    for y in range(2011, 2016):
        d = pd.read_csv(RAW / f"gt_{y}.csv")
        d.columns = [c.strip().upper() for c in d.columns]
        d["YEAR"] = y
        d["T"] = np.arange(len(d))  # hourly order within the year
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def models():
    return {
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "mlp": make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-3,
                                                            max_iter=600, early_stopping=True,
                                                            random_state=SEED)),
        "random_forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=3, n_jobs=-1,
                                               random_state=SEED),
        "xgboost": XGBRegressor(n_estimators=800, learning_rate=0.03, max_depth=6, subsample=0.8,
                                colsample_bytree=0.8, n_jobs=-1, random_state=SEED),
    }


def psi(expected, actual, bins=10) -> float:
    """Population stability index with quantile bins from the reference sample."""
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


def fit(model, X, y):
    from sklearn.base import clone
    return clone(model).fit(X, y)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = load()
    print("rows per year:", df.groupby("YEAR").size().to_dict())
    tr = df[df.YEAR.isin(TRAIN_YEARS)]
    va = df[df.YEAR == VAL_YEAR]
    report: dict = {"protocol": {"train": TRAIN_YEARS, "val": VAL_YEAR, "test": TEST_YEARS}}

    for target in TARGETS:
        res = {}
        # ---- model selection on 2013
        val_mae = {}
        for name, m in models().items():
            fm = fit(m, tr[FEATURES], tr[target])
            val_mae[name] = mean_absolute_error(va[target], fm.predict(va[FEATURES]))
        best = min(val_mae, key=val_mae.get)
        print(f"[{target}] validation MAE 2013:", {k: round(v, 3) for k, v in val_mae.items()}, "->", best)
        res["val_mae_2013"] = {k: round(v, 4) for k, v in val_mae.items()}
        res["selected_model"] = best

        # ---- frozen model: train 2011-12 (+ refit with 2013 as in the paper's final step)
        frozen = fit(models()[best], tr[FEATURES], tr[target])
        per_year = {}
        for y in range(2011, 2016):
            d = df[df.YEAR == y]
            p = frozen.predict(d[FEATURES])
            per_year[y] = {"mae": mean_absolute_error(d[target], p), "r2": r2_score(d[target], p),
                           "bias": float(np.mean(p - d[target]))}
        res["frozen_per_year"] = {y: {k: round(v, 4) for k, v in s.items()} for y, s in per_year.items()}

        trval = df[df.YEAR.isin(TRAIN_YEARS + [VAL_YEAR])]
        final = fit(models()[best], trval[FEATURES], trval[target])
        test_scores = {}
        for y in TEST_YEARS:
            d = df[df.YEAR == y]
            p = final.predict(d[FEATURES])
            test_scores[y] = {"mae": round(mean_absolute_error(d[target], p), 4),
                              "r2": round(r2_score(d[target], p), 4)}
        res["test_trained_2011_2013"] = test_scores

        # ---- optimistic baseline: shuffled 5-fold CV over all years (leaks the future)
        p_rand = cross_val_predict(models()[best], df[FEATURES], df[target],
                                   cv=KFold(5, shuffle=True, random_state=SEED), n_jobs=1)
        res["random_split_cv_mae"] = round(mean_absolute_error(df[target], p_rand), 4)

        # ---- expanding-window retraining: for year Y, train on all years < Y
        retrain = {}
        for y in [2013, 2014, 2015]:
            past = df[df.YEAR < y]
            d = df[df.YEAR == y]
            m = fit(models()[best], past[FEATURES], past[target])
            retrain[y] = round(mean_absolute_error(d[target], m.predict(d[FEATURES])), 4)
        res["expanding_window_mae"] = retrain

        # online bias correction: add the mean residual of the previous week of
        # analyser readings (strictly past data, shifted by one hour)
        p_all = frozen.predict(df[FEATURES])
        resid = pd.Series(df[target].to_numpy() - p_all)
        offset = resid.shift(1).rolling(168, min_periods=24).mean().fillna(0).to_numpy()
        corrected = p_all + offset
        res["bias_corrected_mae"] = {
            y: round(mean_absolute_error(df.loc[df.YEAR == y, target], corrected[(df.YEAR == y).to_numpy()]), 4)
            for y in [2013, 2014, 2015]}

        base, last = per_year[VAL_YEAR]["mae"], per_year[2015]["mae"]
        res["frozen_error_growth_2013_to_2015_pct"] = round(100 * (last - base) / base, 1)
        res["frozen_vs_random_split_ratio_2015"] = round(last / res["random_split_cv_mae"], 2)
        report[target] = res

        # ---- plot: chronological rolling MAE of the frozen and bias-corrected model
        err = pd.Series(np.abs(p_all - df[target].to_numpy()))
        err_c = pd.Series(np.abs(corrected - df[target].to_numpy()))
        fig, ax = plt.subplots(figsize=(11, 3.5))
        ax.plot(err.rolling(500, min_periods=100).mean().to_numpy(), lw=1, label="frozen model")
        ax.plot(err_c.rolling(500, min_periods=100).mean().to_numpy(), lw=1, label="+ weekly bias correction")
        starts = df.groupby("YEAR").head(1).index
        for y, s in zip(range(2011, 2016), starts):
            ax.axvline(s, color="grey", lw=0.6)
            ax.text(s + 100, ax.get_ylim()[1] * 0.92, str(y), fontsize=8)
        ax.axvspan(0, starts[2], color="tab:green", alpha=0.06, label="training years")
        ax.set_ylabel(f"{target} rolling MAE (500 h)")
        ax.set_xlabel("hour index (2011 → 2015)")
        ax.set_title(f"{target}: error of a model frozen after 2011–2012 ({best})")
        ax.legend(loc="upper left")
        fig.tight_layout()
        fig.savefig(OUT / f"{target.lower()}_rolling_mae.png", dpi=110)
        plt.close(fig)

    # ---- input drift per feature vs the training years
    drift = {}
    for f in FEATURES + TARGETS:
        drift[f] = {}
        for y in [2013, 2014, 2015]:
            a = df.loc[df.YEAR == y, f]
            drift[f][y] = {"ks": round(float(ks_2samp(tr[f], a).statistic), 3),
                           "psi": round(psi(tr[f].to_numpy(), a.to_numpy()), 3)}
    report["input_drift_vs_2011_2012"] = drift

    fig, axes = plt.subplots(2, 6, figsize=(18, 6))
    for ax, f in zip(axes.flat, FEATURES + TARGETS):
        for y in range(2011, 2016):
            ax.hist(df.loc[df.YEAR == y, f], bins=50, histtype="step", density=True, label=str(y))
        ax.set_title(f"{f}  (PSI 2015: {drift[f][2015]['psi']:.2f})", fontsize=9)
    axes.flat[0].legend(fontsize=7)
    axes.flat[-1].axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "feature_drift_by_year.png", dpi=110)
    plt.close(fig)

    (OUT / "metrics.json").write_text(json.dumps(report, indent=2, default=str))

    # ---- markdown summary
    L = ["# Results", "", "Train 2011–2012 · select on 2013 · test 2014–2015.", ""]
    for t in TARGETS:
        r = report[t]
        L += [f"## {t} (selected: {r['selected_model']})", "",
              "| Year | Frozen-model MAE | R² | Bias | Expanding-window MAE | Frozen + weekly bias correction |",
              "|---|---|---|---|---|---|"]
        for y in range(2011, 2016):
            s = r["frozen_per_year"][y]
            ew = r["expanding_window_mae"].get(y, "—")
            bc = r["bias_corrected_mae"].get(y, "—")
            tag = " (train)" if y in TRAIN_YEARS else (" (val)" if y == VAL_YEAR else " (test)")
            L.append(f"| {y}{tag} | {s['mae']:.3f} | {s['r2']:.3f} | {s['bias']:+.3f} | {ew} | {bc} |")
        L += ["", f"- Validation MAE 2013 by model: {r['val_mae_2013']}",
              f"- Test MAE with 2011–2013 training: {r['test_trained_2011_2013']}",
              f"- Shuffled 5-fold CV MAE (leaks future): {r['random_split_cv_mae']}",
              f"- Frozen-model error growth 2013 → 2015: **{r['frozen_error_growth_2013_to_2015_pct']}%**", ""]
    L += ["## Input drift (PSI vs 2011–2012; > 0.25 is usually called major)", "",
          "| Feature | 2013 | 2014 | 2015 |", "|---|---|---|---|"]
    for f in FEATURES + TARGETS:
        L.append(f"| {f} | " + " | ".join(f"{drift[f][y]['psi']:.2f}" for y in [2013, 2014, 2015]) + " |")
    (OUT / "metrics.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
