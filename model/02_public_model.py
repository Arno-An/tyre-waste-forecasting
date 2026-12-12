"""Step 2 - public-data model of waste intensity, with leave-one-company-out validation.

Target  : y = log(1 + intensity in kg waste per tonne of tyres)
Features: waste type, region, site-vs-group, year, log10(production) (missing allowed)
Models  : baseline (median of the waste type), ridge, random forest, gradient boosting
Split   : leave-one-company-out (all years of a company are held out together)

Outputs : cv_predictions.csv, cv_metrics.csv, public_models.pkl, fig_cv_parity.png

Run:  python3 02_public_model.py
"""
from pathlib import Path
import pickle
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
df = pd.read_csv(HERE / "public_model_table.csv")

CAT = ["type", "region"]
NUM = ["year", "is_site", "log_prod_t"]
X, y, groups = df[CAT + NUM], df["y"].values, df["company"].values


def make(model, scale):
    num = [("imp", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        num.append(("sc", StandardScaler()))
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT),
        ("num", Pipeline(num), NUM)])
    return Pipeline([("pre", pre), ("m", model)])


MODELS = {
    "ridge": lambda: make(Ridge(alpha=1.0), True),
    "random_forest": lambda: make(RandomForestRegressor(
        n_estimators=500, max_depth=4, min_samples_leaf=3, random_state=0), False),
    "grad_boosting": lambda: make(GradientBoostingRegressor(
        n_estimators=200, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=0), False),
}

# ---- leave-one-company-out predictions -------------------------------------------
oof = df[["company", "entity", "region", "scope", "year", "type", "int_kg_per_t", "y"]].copy()
for name in ["baseline"] + list(MODELS):
    oof[name] = np.nan
for tr, te in LeaveOneGroupOut().split(X, y, groups):
    med = df.iloc[tr].groupby("type")["y"].median()
    oof.iloc[te, oof.columns.get_loc("baseline")] = df.iloc[te]["type"].map(med).values
    for name, f in MODELS.items():
        m = f().fit(X.iloc[tr], y[tr])
        oof.iloc[te, oof.columns.get_loc(name)] = m.predict(X.iloc[te])
oof.to_csv(HERE / "cv_predictions.csv", index=False)

# ---- metrics ---------------------------------------------------------------------
rows = []
for t, g in list(oof.groupby("type")) + [("ALL", oof)]:
    for name in ["baseline"] + list(MODELS):
        ok = g[name].notna()
        if ok.sum() == 0:
            continue
        e = g.loc[ok, name] - g.loc[ok, "y"]
        pred_kg = np.expm1(g.loc[ok, name])
        ape = (pred_kg - g.loc[ok, "int_kg_per_t"]).abs() / g.loc[ok, "int_kg_per_t"].clip(lower=0.5)
        rows.append(dict(type=t, model=name, n=int(ok.sum()),
                         companies=g.loc[ok, "company"].nunique(),
                         mae_log=e.abs().mean(), rmse_log=np.sqrt((e ** 2).mean()),
                         median_abs_pct_err=100 * ape.median()))
met = pd.DataFrame(rows).round(3)
met.to_csv(HERE / "cv_metrics.csv", index=False)
print(met.to_string(index=False))

# per-company error of the hazardous class (shows where transfer works / fails)
hz = oof[oof.type == "hazardous"]
print("\nhazardous, error by held-out company (MAE in log units):")
print(hz.assign(b=(hz.baseline - hz.y).abs(), r=(hz.ridge - hz.y).abs(),
                rf=(hz.random_forest - hz.y).abs(), gb=(hz.grad_boosting - hz.y).abs())
        .groupby("company")[["b", "r", "rf", "gb"]].mean().round(2)
        .join(hz.groupby("company").size().rename("n")))

# ---- fit on all public data and save ---------------------------------------------
fitted = {name: f().fit(X, y) for name, f in MODELS.items()}
resid_sd = {t: {name: float(np.sqrt(((g[name] - g["y"]) ** 2).mean()))
                for name in ["baseline"] + list(MODELS) if g[name].notna().any()}
            for t, g in oof.groupby("type")}
with open(HERE / "public_models.pkl", "wb") as fh:
    pickle.dump(dict(models=fitted, cat=CAT, num=NUM, cv_rmse_log=resid_sd,
                     type_median=df.groupby("type")["y"].median().to_dict()), fh)

# ---- parity plot -----------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharex=True, sharey=True)
colors = {"hazardous": "#c0392b", "nonhazardous": "#2471a3", "total": "#555555", "domestic": "#229954"}
for ax, name in zip(axes, ["baseline", "ridge", "random_forest"]):
    for t, g in oof.groupby("type"):
        ax.scatter(np.expm1(g["y"]), np.expm1(g[name]), s=14, alpha=.7, color=colors[t], label=t)
    ax.plot([0.3, 300], [0.3, 300], "k--", lw=.8)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_title(name)
    ax.set_xlabel("reported intensity (kg/t)")
axes[0].set_ylabel("predicted, company held out (kg/t)")
axes[0].legend(fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig(HERE / "fig_cv_parity.png", dpi=200)
