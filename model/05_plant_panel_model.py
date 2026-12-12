"""Step 5 - plant-side panel model: one ML model for all 31 waste categories, monthly.

Idea    : every row is (category, forecast origin t0, horizon h = 1..5). All features use data up to t0
          only, except the production of the target month (treated as known/planned, as in step 3).
Target  : waste of month t0+h divided by the category's own scale (mean of the 12 months before t0),
          so that categories of very different size can share one model.
Features: production of target month (relative to the last-12-month mean), recent levels of the
          category (last value, 3/6/12-month means, relative to scale), share of zero months,
          months since last non-zero, month of year, horizon, waste class, public-model prior ratio.
Models  : naive baselines (last-3 and last-12 month intensity x production), ridge, random forest,
          gradient boosting (HistGradientBoosting).
Split   : time-aware. Final test = origin 2024-12 -> 2025-01..05. Robustness = 13 rolling origins,
          each model re-trained only on target months up to its origin.

Outputs : panel_metrics.csv, panel_rolling_metrics.csv, panel_test_predictions.csv,
          panel_by_category.csv, panel_model.pkl, fig_panel_models.png

Run:  python3 05_plant_panel_model.py
"""
from pathlib import Path
import pickle
import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
H = 5

long = pd.read_csv(ROOT / "plant_data" / "plant_monthly_ledger.csv")
col = long.drop_duplicates("类别").set_index("类别")["原始列"]


def wclass(c):                      # raw spreadsheet column -> waste class
    if len(c) == 1 and "C" <= c <= "N":
        return "hazardous"
    if len(c) == 1 and "O" <= c <= "Z":
        return "general_industrial"
    return "domestic"


W = long.pivot(index="ym", columns="类别", values="产生量kg").sort_index()     # blank cells stay NaN
prod = long.drop_duplicates("ym").set_index("ym")["产量"].sort_index() / 1000.0  # kg -> t
months = list(W.index)
prior = pd.read_csv(HERE / "plant_public_prior.csv").set_index("waste_class")
CLS = {c: wclass(col[c]) for c in W.columns}
CLS_CODE = {"hazardous": 0, "general_industrial": 1, "domestic": 2}

# ---- build the (category, origin, horizon) table -----------------------------------
rows = []
for i0 in range(12, len(months)):                       # origin index (needs 12 months of history)
    for c in W.columns:
        hist = W[c].iloc[:i0 + 1]
        last12 = hist.iloc[-12:]
        if last12.notna().sum() < 6:
            continue
        scale = last12.mean()
        p12 = prod.iloc[max(0, i0 - 11):i0 + 1].mean()   # NaN before 2023
        nz = np.flatnonzero(hist.fillna(0).values > 0)
        cls_tot12 = W[[k for k in W.columns if CLS[k] == CLS[c]]].iloc[i0 - 11:i0 + 1].sum().sum()
        for h in range(1, H + 1):
            if i0 + h >= len(months):
                break
            ym = months[i0 + h]
            y, p = W[c].iloc[i0 + h], prod.iloc[i0 + h]
            if np.isnan(y) or np.isnan(p):
                continue
            r = dict(category=c, waste_class=CLS[c], origin=months[i0], ym=ym, h=h, y_kg=y, scale=scale, prod_t=p)
            s = scale if scale > 0 else np.nan
            r["prod_rel"] = p / p12 if p12 > 0 else np.nan
            r["last1_rel"] = hist.iloc[-1] / s
            r["mean3_rel"] = hist.iloc[-3:].mean() / s
            r["mean6_rel"] = hist.iloc[-6:].mean() / s
            r["trend_3v12"] = hist.iloc[-3:].mean() / s - 1
            r["cv12"] = last12.std() / s
            r["zero_share12"] = float((last12.fillna(0) == 0).mean())
            r["months_since_nonzero"] = (len(hist) - 1 - nz[-1]) if len(nz) else 24
            r["month_sin"] = np.sin(2 * np.pi * (ym % 100) / 12)
            r["month_cos"] = np.cos(2 * np.pi * (ym % 100) / 12)
            r["class_code"] = CLS_CODE[CLS[c]]
            r["log_scale"] = np.log10(scale + 1)
            # public-model prior for the class, shared out by the category's share of its class,
            # expressed relative to the category scale (1 = prior agrees with recent plant level)
            share = (last12.sum() / cls_tot12) if cls_tot12 > 0 else 0
            r["public_prior_rel"] = prior.loc[CLS[c], "random_forest"] * p * share / s
            # naive baselines (kg)
            i3 = (hist.iloc[-3:] / prod.iloc[i0 - 2:i0 + 1]).mean()
            i12 = (last12 / prod.iloc[i0 - 11:i0 + 1]).mean()
            r["naive3"] = i3 * p if not np.isnan(i3) else hist.iloc[-3:].mean()
            r["naive12"] = i12 * p if not np.isnan(i12) else scale
            r["y_rel"] = y / s if scale > 0 else np.nan
            rows.append(r)
P = pd.DataFrame(rows)
FEATS = ["prod_rel", "last1_rel", "mean3_rel", "mean6_rel", "trend_3v12", "cv12", "zero_share12",
         "months_since_nonzero", "month_sin", "month_cos", "h", "class_code", "log_scale", "public_prior_rel"]

MODELS = {
    "ridge": lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=10.0)),
    "random_forest": lambda: make_pipeline(SimpleImputer(strategy="median"), RandomForestRegressor(
        n_estimators=400, min_samples_leaf=5, max_features=0.5, random_state=0)),
    "grad_boosting": lambda: HistGradientBoostingRegressor(
        loss="absolute_error", max_depth=3, learning_rate=0.05, max_iter=300, min_samples_leaf=10, random_state=0),
}


def run(origin):
    """Train on rows whose target month is <= origin, predict the 5 months after origin."""
    tr = P[(P.ym <= origin) & P.y_rel.notna()]
    te = P[P.origin == origin].copy()
    ytr = tr.y_rel.clip(upper=tr.y_rel.quantile(0.99))          # limit the pull of rare spikes
    fitted = {}
    for name, f in MODELS.items():
        m = f().fit(tr[FEATS], ytr)
        pred = m.predict(te[FEATS]) * te["scale"].values
        te[name] = np.where(te["scale"] > 0, np.clip(pred, 0, None), 0.0)
        fitted[name] = m
    return te, fitted, len(tr)


def metrics(te, tag):
    out = []
    groups = [("ALL", te)] + list(te.groupby("waste_class")) + \
             [("continuous (zero share < 30%)", te[te.zero_share12 < 0.3]),
              ("intermittent (zero share >= 30%)", te[te.zero_share12 >= 0.3])]
    for gname, g in groups:
        for m in ["naive3", "naive12"] + list(MODELS):
            err = (g[m] - g.y_kg).abs()
            out.append(dict(run=tag, group=gname, model=m, rows=len(g), categories=g.category.nunique(),
                            wape_pct=100 * err.sum() / g.y_kg.sum(),
                            mean_norm_mae=(err / g["scale"].where(g["scale"] > 0)).mean(),
                            total_err_pct=100 * (g[m].sum() - g.y_kg.sum()) / g.y_kg.sum()))
    return out


# ---- final test: origin 2024-12 -> 2025-01..05 --------------------------------------
te, fitted, ntr = run(202412)
met = pd.DataFrame(metrics(te, "test 2025-01..05")).round(3)
met.to_csv(HERE / "panel_metrics.csv", index=False)
te.to_csv(HERE / "panel_test_predictions.csv", index=False)
print(f"training rows: {ntr}, test rows: {len(te)}")
print(met.drop(columns="run").to_string(index=False), "\n")

bycat = te.groupby(["waste_class", "category"]).apply(lambda g: pd.Series(
    dict(actual_kg=g.y_kg.sum(), zero_share12=g.zero_share12.iloc[0],
         **{m: 100 * (g[m] - g.y_kg).abs().sum() / max(g.y_kg.sum(), 1) for m in ["naive3", "naive12"] + list(MODELS)}))).round(1)
bycat.to_csv(HERE / "panel_by_category.csv")

# ---- rolling origins ---------------------------------------------------------------
ro = []
for origin in [m for m in months if 202312 <= m <= 202412]:
    t, _, _ = run(origin)
    if len(t):
        ro += metrics(t, str(origin))
ro = pd.DataFrame(ro)
ro.round(3).to_csv(HERE / "panel_rolling_metrics.csv", index=False)
rm = ro.groupby(["group", "model"])[["wape_pct", "mean_norm_mae"]].mean().round(2)
print("rolling origins (2023-12 .. 2024-12), mean over origins:\n", rm.to_string(), "\n")
wins = ro[ro.group == "ALL"].pivot(index="run", columns="model", values="wape_pct")
print("WAPE by origin (ALL):\n", wins.round(1).to_string())

with open(HERE / "panel_model.pkl", "wb") as fh:
    pickle.dump(dict(models=fitted, feats=FEATS), fh)
P.to_csv(HERE / "panel_table.csv", index=False)

# ---- figure ------------------------------------------------------------------------
order = ["naive3", "naive12", "ridge", "random_forest", "grad_boosting"]
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
a = met[met.group == "ALL"].set_index("model").wape_pct[order]
b = rm.loc["ALL"].wape_pct[order]
for x, v, t in [(ax[0], a, "hold-out 2025-01..05"), (ax[1], b, "mean of 13 rolling origins")]:
    x.bar(order, v, color=["#888888"] * 2 + ["#2471a3"] * 3)
    x.set_title(t); x.set_ylabel("WAPE, all 31 categories (%)"); x.tick_params(axis="x", rotation=25)
fig.tight_layout(); fig.savefig(HERE / "fig_panel_models.png", dpi=200)
