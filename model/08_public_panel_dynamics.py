"""Step 8 - can year-to-year dynamics learned from public plant registers be transferred to the plant?

Public panels (one series = one facility in one register, annual):
  US_TRI   : EPA Toxics Release Inventory, tyre plants, production-related waste of listed chemicals
             (with the reported production ratio = this year's output / last year's)
  JP_PRTR  : Japan PRTR, rubber-product plants, listed chemicals transferred off-site as waste
             (with number of employees)
  CL       : Chile SINADER, rubber-product establishments, total non-hazardous waste
  EU_HW / EU_NONHW : E-PRTR, tyre plants, hazardous / non-hazardous waste transferred off-site
The registers measure different things (chemical mass vs waste mass), so every series is divided by
its own mean of the previous three years; only the relative change is modelled.

Task    : predict  y(t) / mean(y(t-1), y(t-2), y(t-3))
Baselines: last value y(t-1);  mean of the last three years (= 1)
Model   : gradient boosting trained on public target years <= 2018
Tests   : (a) public target years >= 2019;
          (b) zero-shot on the Plant plant: annual totals of each of the 31 categories, no plant data
              used for training;
          (c) ablation on US_TRI: does the production ratio help?

Outputs : dyn_table.csv, dyn_metrics.csv, dyn_predictions.csv, fig_dyn_transfer.png

Run:  python3 08_public_panel_dynamics.py
"""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.ensemble import HistGradientBoostingRegressor
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
OD = HERE.parent / "open_datasets"
SPLIT = 2018

S = []
t = pd.read_csv(OD / "us_tri_tire_facility_year.csv")
S.append(pd.DataFrame(dict(src="US_TRI", fac=t.TRIFD, year=t.YEAR, y=t.production_related_waste_lb * 0.4536,
                           prod_ratio=t.production_ratio_median.clip(0.3, 3))))   # clip obvious entry errors
j = pd.read_csv(OD / "jp_prtr_rubber_facility_year.csv")
S.append(pd.DataFrame(dict(src="JP_PRTR", fac=j.company + j.facility.fillna("") + j.city.fillna(""),
                           year=j.fiscal_year, y=j.waste_transfer_offsite_kg, emp=j.employees)))
c = pd.read_csv(OD / "cl_sinader_rubber_establishment_year.csv")
S.append(pd.DataFrame(dict(src="CL", fac=c.id_vu.astype(str), year=c["año"], y=c.waste_tonnes * 1000)))
e = pd.read_csv(HERE.parent / "public_data" / "round2_eprtr" / "plant_year_wide.csv")
S.append(pd.DataFrame(dict(src="EU_HW", fac=e.company + e.site, year=e.year, y=e.HW_total * 1000)))
S.append(pd.DataFrame(dict(src="EU_NONHW", fac=e.company + e.site, year=e.year, y=e.NONHW_total * 1000)))
D = pd.concat(S).dropna(subset=["y"])
D = D.groupby(["src", "fac", "year"], as_index=False).agg(y=("y", "sum"), prod_ratio=("prod_ratio", "first"),
                                                          emp=("emp", "first"))

# Plant plant: annual total per category (full years 2020-2024)
L = pd.read_csv(HERE.parent / "plant_data" / "plant_monthly_ledger.csv")
L = L[L["年"] <= 2024]
Hf = L.groupby(["类别", "年"])["产生量kg"].sum(min_count=6).reset_index()
Hf.columns = ["fac", "year", "y"]
Hf["src"] = "PLANT"
hp = L.drop_duplicates("ym").groupby("年")["产量"].sum(min_count=12)
Hf["prod_ratio"] = Hf.year.map(hp / hp.shift(1))
D = pd.concat([D, Hf])

rows = []
for (s, f), g in D.groupby(["src", "fac"]):
    g = g.set_index("year").sort_index()
    for y in g.index:
        if not all(k in g.index for k in (y - 1, y - 2, y - 3)):
            continue
        l1, l2, l3 = g.y[y - 1], g.y[y - 2], g.y[y - 3]
        sc = np.mean([l1, l2, l3])
        if not sc > 0:
            continue
        rows.append(dict(src=s, fac=f, year=y, y=g.y[y], scale=sc, lag1=l1 / sc, lag2=l2 / sc, lag3=l3 / sc,
                         cv3=np.std([l1, l2, l3]) / sc, log_scale=np.log10(sc), prod_ratio=g.prod_ratio[y],
                         emp_ratio=(g.emp[y] / g.emp[y - 1]) if g.emp[y - 1] > 0 else np.nan,
                         target=min(g.y[y] / sc, 5.0)))
P = pd.DataFrame(rows)
P.to_csv(HERE / "dyn_table.csv", index=False)
FEATS = ["lag1", "lag2", "lag3", "cv3", "log_scale", "prod_ratio", "emp_ratio"]
GB = dict(loss="absolute_error", max_depth=3, learning_rate=0.05, max_iter=300, min_samples_leaf=20, random_state=0)

pub = P[P.src != "PLANT"]
tr, te, hf = pub[pub.year <= SPLIT], pub[pub.year > SPLIT].copy(), P[P.src == "PLANT"].copy()
model = HistGradientBoostingRegressor(**GB).fit(tr[FEATS], tr.target)
for d in (te, hf):
    d["gb"] = model.predict(d[FEATS]).clip(0)
    d["last_value"] = d.lag1
    d["mean3"] = 1.0
M = ["last_value", "mean3", "gb"]


def metrics(g, tag):
    out = dict(set=tag, n=len(g), series=g.fac.nunique())
    for m in M:
        out["mae_rel_" + m] = (g[m] - g.target).abs().mean()
        out["wape_" + m] = 100 * ((g[m] - g.target).abs() * g["scale"]).sum() / (g.target * g["scale"]).sum()
    out["p_gb_vs_last"] = wilcoxon((g.gb - g.target).abs(), (g.last_value - g.target).abs()).pvalue
    out["p_gb_vs_mean3"] = wilcoxon((g.gb - g.target).abs(), (g.mean3 - g.target).abs()).pvalue
    return out


res = [metrics(te, "public test (> 2018), all registers")]
res += [metrics(g, "public test: " + s) for s, g in te.groupby("src")]
res += [metrics(hf, "Plant plant, zero-shot (31 categories, annual)")]
res += [metrics(g, f"Plant plant, target year {y}") for y, g in hf.groupby("year")]

# ablation on US_TRI: production ratio on / off
tri_tr, tri_te = tr[tr.src == "US_TRI"], te[te.src == "US_TRI"].copy()
TF = [f for f in FEATS if tri_tr[f].notna().any()]          # employees are not reported in TRI
for name, feats in [("with production ratio", TF), ("without production ratio", [f for f in TF if f != "prod_ratio"])]:
    m = HistGradientBoostingRegressor(**GB).fit(tri_tr[feats], tri_tr.target)
    tri_te["abl_" + name] = m.predict(tri_te[feats]).clip(0)
a, b = (tri_te["abl_with production ratio"] - tri_te.target).abs(), (tri_te["abl_without production ratio"] - tri_te.target).abs()
print(f"US_TRI ablation (trained on US_TRI only, n test = {len(tri_te)}): "
      f"MAE with production ratio {a.mean():.3f}, without {b.mean():.3f}, Wilcoxon p = {wilcoxon(a, b).pvalue:.3f}")
ok = tri_te.prod_ratio.notna()
print("  rank correlation between production ratio and actual relative change y(t)/y(t-1):",
      round(pd.concat([tri_te.prod_ratio, tri_te.target / tri_te.lag1.where(tri_te.lag1 > 0)], axis=1)[ok].corr(method="spearman").iloc[0, 1], 3), "\n")

R = pd.DataFrame(res).round(3)
R.to_csv(HERE / "dyn_metrics.csv", index=False)
pd.concat([te, hf]).to_csv(HERE / "dyn_predictions.csv", index=False)
print("training rows:", len(tr))
print(R.to_string(index=False))

fig, ax = plt.subplots(figsize=(6.5, 3.4))
show = R[R.set.str.contains("all registers|zero-shot")]
x = np.arange(len(show))
for i, (m, col) in enumerate(zip(M, ["#888888", "#bbbbbb", "#c0392b"])):
    ax.bar(x + (i - 1) * 0.26, show["mae_rel_" + m], width=0.25, color=col, label=m)
ax.set_xticks(x); ax.set_xticklabels(["public plants, 2019+\n(n = %d)" % show.n.iloc[0], "Plant plant, zero-shot\n(n = %d)" % show.n.iloc[1]])
ax.set_ylabel("mean absolute error (relative to 3-year mean)"); ax.legend(fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig(HERE / "fig_dyn_transfer.png", dpi=200)
