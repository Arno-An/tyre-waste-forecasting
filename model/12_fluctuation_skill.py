"""Step 12 - can the plant-only model predict the month-to-month FLUCTUATION?

Uses the saved rolling predictions of script 07 (plant data only, 37 origins, one-month-ahead).
Fluctuation = deviation from the category's mean of the previous 12 months, in units of that mean.
Question: does the model's predicted deviation track the actual deviation?

  skill      = 1 - SSE(model) / SSE(12-month mean)      (0 = no better than the mean, 1 = perfect)
  corr       = correlation between predicted and actual deviation
  direction  = share of months where the predicted deviation has the right sign
  big moves  = months where the actual value differs from the 12-month mean by more than 30 %

Input : v2_rolling_predictions.csv       Output: fluctuation_skill.csv, fig_fluctuation.png
Run   : python3 12_fluctuation_skill.py   (after 07_plant_model_v2.py)
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
P = pd.read_csv(HERE / "v2_rolling_predictions.csv")
P = P[(P.h == 1) & (P.naive12 > 0)].copy()                 # non-overlapping one-month-ahead forecasts
P["act"] = (P.y_kg - P.naive12) / P.naive12
P["pred"] = (P.gb_single - P.naive12) / P.naive12
P["pred3"] = (P.naive3 - P.naive12) / P.naive12             # "recent 3 months" as a second reference


def row(g, tag, col="pred"):
    big = g[g.act.abs() > 0.3]
    return dict(set=tag, n=len(g),
                skill=1 - ((g[col] - g.act) ** 2).sum() / (g.act ** 2).sum(),
                corr=g[col].corr(g.act), spearman=g[col].corr(g.act, method="spearman"),
                direction=(np.sign(g[col]) == np.sign(g.act)).mean(),
                n_big=len(big), big_direction=(np.sign(big[col]) == np.sign(big.act)).mean(),
                big_captured=(big[col] / big.act).clip(0, 1).mean(),
                median_abs_actual=g.act.abs().median(), median_abs_pred=g[col].abs().median())


cont, inter = P[P.intermittent == 0], P[P.intermittent == 1]
res = [row(cont, "continuous categories, gradient boosting"), row(cont, "continuous categories, recent 3-month mean", "pred3"),
       row(inter, "intermittent categories, gradient boosting")]
for c, g in cont.groupby("waste_class"):
    res.append(row(g, f"continuous, {c}"))
T = P.groupby("ym")[["y_kg", "gb_single", "naive12", "naive3"]].sum()      # plant total per month
T["act"], T["pred"], T["pred3"] = (T.y_kg - T.naive12) / T.naive12, (T.gb_single - T.naive12) / T.naive12, (T.naive3 - T.naive12) / T.naive12
res += [row(T, "plant total of all categories, gradient boosting"), row(T, "plant total, recent 3-month mean", "pred3")]
R = pd.DataFrame(res).round(3)
R.to_csv(HERE / "fluctuation_skill.csv", index=False)
pd.set_option("display.width", 220)
print(R.to_string(index=False))
by = cont.groupby("category").apply(lambda g: pd.Series(row(g, "")))[["n", "skill", "corr", "direction"]].astype(float).round(2)
print("\nby category (continuous), sorted by skill\n", by.sort_values("skill", ascending=False).to_string())

fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.4, 3.6))
a1.scatter(cont.act.clip(-1, 2), cont.pred.clip(-1, 2), s=6, alpha=0.35, color="#2c3e50")
a1.plot([-1, 2], [-1, 2], color="#c0392b", lw=0.8, ls="--"); a1.axhline(0, color="k", lw=0.4); a1.axvline(0, color="k", lw=0.4)
a1.set_xlabel("actual deviation from 12-month mean", fontsize=8); a1.set_ylabel("predicted deviation", fontsize=8)
a1.set_title(f"continuous categories, 1 month ahead (n = {len(cont)})\ncorr = {cont.pred.corr(cont.act):.2f}", fontsize=8)
d = pd.to_datetime(T.index.astype(str), format="%Y%m")
a2.plot(d, 100 * T.act, color="#2c3e50", lw=1.2, label="actual"); a2.plot(d, 100 * T.pred, color="#c0392b", lw=1.2, label="gradient boosting")
a2.axhline(0, color="k", lw=0.4); a2.set_ylabel("plant total, % deviation from 12-month mean", fontsize=8)
a2.set_title(f"plant total of all categories\ncorr = {T.pred.corr(T.act):.2f}", fontsize=8); a2.legend(fontsize=7, frameon=False)
a2.tick_params(axis="x", labelsize=7)
fig.tight_layout(); fig.savefig(HERE / "fig_fluctuation.png", dpi=200)

# ---- model-free checks: is there any signal in the fluctuation at all? (continuous categories) ------
cont = cont.sort_values(["category", "ym"]).copy()
g = cont.groupby("category").act
cont["dev_lag1"], cont["dev_lag12"] = g.shift(1), g.shift(12)
X = cont[["dev_lag1", "dev_lag12"]].assign(prod=(cont.prod_rel - 1).where(cont.prod_rel > 0)).dropna()
yv = cont.loc[X.index, "act"].values
A_ = np.c_[X.values, np.ones(len(X))]
b_ = np.linalg.lstsq(A_, yv, rcond=None)[0]
r2 = 1 - ((A_ @ b_ - yv) ** 2).sum() / ((yv - yv.mean()) ** 2).sum()
pr = cont[cont.prod_rel > 0]
checks = pd.Series({
    "corr(deviation, deviation last month)": cont.act.corr(cont.dev_lag1),
    "corr(deviation, deviation same month last year)": cont.act.corr(cont.dev_lag12),
    "corr(deviation, change in output)": pr.act.corr(pr.prod_rel - 1),
    "in-sample R2 of deviation on all three (hindsight upper bound)": r2,
    "rows used for R2": len(X)}).round(3)
checks.to_csv(HERE / "fluctuation_signal_checks.csv", header=["value"])
print("\nmodel-free checks\n", checks.to_string())

# ---- does aggregating to quarters or years help? -----------------------------------------------------
L = pd.read_csv(HERE.parent / "plant_data" / "plant_monthly_ledger.csv")
L = L[L.ym <= 202505]
Wm = L.pivot_table(index="ym", columns="类别", values="产生量kg", aggfunc="sum").fillna(0)
prod = L.drop_duplicates("ym").set_index("ym")["产量"].dropna()
cats = [c for c in Wm if (Wm[c] == 0).mean() < 0.3]          # recorded in at least 70 % of months
agg = []
for k, name in [(1, "monthly"), (3, "quarterly"), (6, "half-year"), (12, "annual")]:
    devs, cors = [], []
    for c in cats:
        s = Wm[c].values
        for e in range(len(s) - 1, 12 + k - 2, -k):
            base = s[e - k + 1 - 12:e - k + 1].mean() * k
            if base > 0:
                devs.append(s[e - k + 1:e + 1].sum() / base - 1)
    n = len(prod) // k
    if n >= 4:
        pb = np.array([prod.values[len(prod) - (i + 1) * k:len(prod) - i * k].sum() for i in range(n)])
        for c in cats:
            s = Wm.loc[prod.index, c].values
            wb = np.array([s[len(s) - (i + 1) * k:len(s) - i * k].sum() for i in range(n)])
            if wb.std() > 0:
                cors.append(np.corrcoef(wb, pb)[0, 1])
    agg.append(dict(level=name, points_per_category=len(devs) // len(cats), median_abs_deviation=np.median(np.abs(devs)),
                    periods_with_output=n, median_corr_with_output=np.median(cors) if cors else np.nan))
agg = pd.DataFrame(agg).round(2)
agg.to_csv(HERE / "aggregation_check.csv", index=False)
print(f"\naggregation check ({len(cats)} continuous categories)\n", agg.to_string(index=False))
