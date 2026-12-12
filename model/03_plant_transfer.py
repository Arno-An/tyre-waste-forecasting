"""Step 3 - apply the public model to the Plant plant, calibrate with k plant months, predict the hold-out.

Three set-ups compared on the same hold-out months:
  public-only   : intensity predicted by the public model x monthly production (no plant data)
  plant-only    : mean intensity of the k most recent plant months x monthly production
  public+calib. : precision-weighted (shrinkage) combination of the two, in log(1+kg/t) units
                    post = (prior/tau^2 + k*mean_k/sigma^2) / (1/tau^2 + k/sigma^2)
                  tau   = leave-one-company-out RMSE of the public model (how wrong the prior can be)
                  sigma = month-to-month sd of the k calibration months; for k < 3 (too few months
                          to estimate it) the typical within-entity year-to-year sd of the same waste
                          type in the public data is used instead

Unit: the plant's production column is in kg (confirmed by the data owner), so tonnes = value / 1000.

Outputs: plant_public_prior.csv, plant_holdout_2025.csv, plant_calibration_curve.csv,
         plant_rolling_origin.csv, fig_plant_holdout.png, fig_calibration_curve.png

Run:  python3 03_plant_transfer.py
"""
from pathlib import Path
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
PUBLIC_MODEL = "random_forest"          # which public model supplies the prior
CLASSES = {"hazardous": "hazardous", "general_industrial": "nonhazardous", "domestic": "domestic"}
KS = [0, 1, 2, 3, 6, 9, 12, 18, 24]
TEST = [202501, 202502, 202503, 202504, 202505]

pk = pickle.load(open(HERE / "public_models.pkl", "rb"))
pub = pd.read_csv(HERE / "public_model_table.csv")
h = pd.read_csv(HERE.parent / "plant_data" / "plant_monthly_3class.csv", encoding="utf-8-sig")
h = h[h.production.notna()].reset_index(drop=True)
h["prod_t"] = h.production / 1000.0                                   # production column is in kg -> t
for c in CLASSES:
    h["y_" + c] = np.log1p(h[c] / h.prod_t)                           # log(1 + kg waste per t tyres)

# ---- public prior for the plant ----------------------------------------------------
annual_prod = h[h.year == 2024].prod_t.sum()
rows = []
for c, t in CLASSES.items():
    x = pd.DataFrame([dict(type=t, region="China", year=2025, is_site=1, log_prod_t=np.log10(annual_prod))])
    r = dict(waste_class=c, public_type=t, baseline_median=np.expm1(pk["type_median"][t]))
    for name, m in pk["models"].items():
        r[name] = float(np.expm1(m.predict(x[pk["cat"] + pk["num"]])[0]))
    tau = pk["cv_rmse_log"].get(t, {}).get(PUBLIC_MODEL, np.nan)
    if t == "domestic":      # only one company publishes this class -> no cross-company error available
        tau = float(pub[pub.type == t].y.std())
    r["tau_log"] = tau
    # typical variation over time inside one reporting entity (public data, entities with >= 4 years)
    g = pub[pub.type == t].groupby("entity").y.agg(["std", "size"])
    r["sigma_within_log"] = float(g[g["size"] >= 4]["std"].median())
    r["plant_2023_24_actual"] = float(np.expm1(h[h.year.isin([2023, 2024])]["y_" + c].mean()))
    rows.append(r)
prior = pd.DataFrame(rows).set_index("waste_class")
prior.round(3).to_csv(HERE / "plant_public_prior.csv")
print("Public prior vs plant (kg/t):\n", prior.round(2).to_string(), "\n")


def predict(c, origin_idx, k):
    """Intensity estimates (log units) using the k months before row origin_idx."""
    mu0, tau = np.log1p(prior.loc[c, PUBLIC_MODEL]), prior.loc[c, "tau_log"]
    if k == 0:
        return dict(public=mu0, plant=np.nan, combined=mu0, w=0.0)
    yk = h["y_" + c].iloc[origin_idx - k:origin_idx].values
    sigma = yk.std(ddof=1) if k >= 3 else prior.loc[c, "sigma_within_log"]
    sigma = max(sigma, 1e-3)
    w = (k / sigma ** 2) / (1 / tau ** 2 + k / sigma ** 2)
    return dict(public=mu0, plant=yk.mean(), combined=w * yk.mean() + (1 - w) * mu0, w=w)


def score(c, origin_idx, k, horizon=5):
    te = h.iloc[origin_idx:origin_idx + horizon]
    est = predict(c, origin_idx, k)
    out = dict(waste_class=c, origin=int(h.ym.iloc[origin_idx]), k=k, weight_on_plant=est["w"])
    for s in ["public", "plant", "combined"]:
        if np.isnan(est[s]):
            out[s + "_mape"] = np.nan; out[s + "_cum_err_pct"] = np.nan
            continue
        pred = np.expm1(est[s]) * te.prod_t.values          # kg per month
        act = te[c].values
        out[s + "_mape"] = 100 * np.mean(np.abs(pred - act) / act)
        out[s + "_cum_err_pct"] = 100 * (pred.sum() - act.sum()) / act.sum()
    return out


# ---- main hold-out: 2025-01..05, calibration = k most recent months up to 2024-12 --
o = int(h.index[h.ym == TEST[0]][0])
curve = pd.DataFrame([score(c, o, k) for c in CLASSES for k in KS])
curve.round(2).to_csv(HERE / "plant_calibration_curve.csv", index=False)
print("Hold-out 2025-01..05, error vs number of calibration months:")
print(curve.round(1).to_string(index=False), "\n")

# month-by-month table for k = 0 / 3 / 12 / 24
rows = []
for c in CLASSES:
    te = h.iloc[o:o + 5]
    for k in [0, 3, 12, 24]:
        est = predict(c, o, k)
        for s in ["public", "plant", "combined"]:
            if np.isnan(est[s]) or (s == "public" and k > 0):
                continue
            for ym, p, a in zip(te.ym, np.expm1(est[s]) * te.prod_t.values, te[c].values):
                rows.append(dict(waste_class=c, setup=s, k=k, ym=int(ym), actual_kg=a, predicted_kg=round(p, 1)))
pd.DataFrame(rows).to_csv(HERE / "plant_holdout_2025.csv", index=False)

# ---- robustness: rolling origin (every start month 2024-01..2025-01, k <= 12) ------
ro = pd.DataFrame([score(c, i, k) for c in CLASSES for k in [0, 1, 2, 3, 6, 9, 12]
                   for i in range(12, len(h) - 4)])
ro.round(2).to_csv(HERE / "plant_rolling_origin.csv", index=False)
ro_mean = ro.groupby(["waste_class", "k"])[["public_mape", "plant_mape", "combined_mape"]].mean()
print("Rolling origin (13 start months), mean MAPE %:")
print(ro_mean.round(1).to_string(), "\n")

# ---- figures -----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(11, 3.5))
for ax, c in zip(axes, CLASSES):
    g = ro_mean.loc[c]
    ax.axhline(g.public_mape.iloc[0], color="#888888", ls="--", label="public-only")
    ax.plot(g.index[1:], g.plant_mape.iloc[1:], "o-", color="#2471a3", label="plant-only")
    ax.plot(g.index, g.combined_mape, "s-", color="#c0392b", label="public + calibration")
    ax.set_title(c); ax.set_xlabel("calibration months k"); ax.set_yscale("log")
axes[0].set_ylabel("MAPE of next 5 months (%)"); axes[0].legend(fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig(HERE / "fig_calibration_curve.png", dpi=200)

fig, axes = plt.subplots(1, 3, figsize=(11, 3.5))
hist = h[h.ym >= 202301]
for ax, c in zip(axes, CLASSES):
    ax.plot(range(len(hist)), hist[c] / 1000, "k.-", lw=.8, label="actual")
    te = h.iloc[o:o + 5]; xs = range(len(hist) - 5, len(hist))
    for k, s, col, lab in [(0, "public", "#888888", "public-only"), (3, "plant", "#2471a3", "plant-only, k=3"),
                           (3, "combined", "#c0392b", "public + calib., k=3")]:
        ax.plot(xs, np.expm1(predict(c, o, k)[s]) * te.prod_t.values / 1000, "o--", ms=3, color=col, label=lab)
    ax.axvline(len(hist) - 5.5, color="#bbbbbb", lw=.8)
    ax.set_title(c); ax.set_xlabel("months since 2023-01")
axes[0].set_ylabel("waste (t / month)"); axes[0].legend(fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig(HERE / "fig_plant_holdout.png", dpi=200)
