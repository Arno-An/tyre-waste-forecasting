"""Step 4 - what drives the public model, and why it misses the Plant plant.

(a) SHAP values of the random-forest public model: global importance and beeswarm.
(b) SHAP break-down of the three predictions made for the Plant plant.
(c) Calibration offset = log(plant intensity) - log(public prediction), per waste class.

Outputs: shap_importance.csv, shap_plant_breakdown.csv, calibration_offset.csv,
         fig_shap_beeswarm.png, fig_shap_importance.png

Run:  python3 04_shap.py
"""
from pathlib import Path
import pickle
import numpy as np
import pandas as pd
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
pk = pickle.load(open(HERE / "public_models.pkl", "rb"))
df = pd.read_csv(HERE / "public_model_table.csv")
pipe = pk["models"]["random_forest"]
pre, rf = pipe.named_steps["pre"], pipe.named_steps["m"]

cols = pk["cat"] + pk["num"]
names = [n.split("__", 1)[1] for n in pre.get_feature_names_out()]
names = [n.replace("missingindicator_log_prod_t", "production_not_published") for n in names]
Xt = pd.DataFrame(pre.transform(df[cols]), columns=names)

expl = shap.TreeExplainer(rf)
sv = expl.shap_values(Xt)

# (a) global importance; one-hot columns are also summed back to the original variable
imp = pd.DataFrame({"feature": names, "mean_abs_shap": np.abs(sv).mean(0)})
imp["variable"] = imp.feature.str.replace(r"^(type|region)_.*", r"\1", regex=True)
imp["variable"] = imp.variable.replace({"production_not_published": "production", "log_prod_t": "production"})
by_var = imp.groupby("variable").mean_abs_shap.sum().sort_values(ascending=False)
imp.sort_values("mean_abs_shap", ascending=False).round(4).to_csv(HERE / "shap_importance.csv", index=False)
print("mean |SHAP| by variable (log units):\n", by_var.round(3).to_string(), "\n")

# importance inside the hazardous rows only (the class that is comparable with the plant)
hz = (df.type == "hazardous").values
imp_h = pd.Series(np.abs(sv[hz]).mean(0), index=names).sort_values(ascending=False)
print("hazardous rows only, top features:\n", imp_h.head(8).round(3).to_string(), "\n")

shap.summary_plot(sv, Xt, show=False, max_display=12, plot_size=(7, 4.5))
plt.tight_layout(); plt.savefig(HERE / "fig_shap_beeswarm.png", dpi=200); plt.close()

fig, ax = plt.subplots(figsize=(5, 3))
by_var[::-1].plot.barh(ax=ax, color="#2471a3")
ax.set_xlabel("mean |SHAP|  (log(1+kg/t) units)"); ax.set_ylabel("")
fig.tight_layout(); fig.savefig(HERE / "fig_shap_importance.png", dpi=200)

# (b) break-down of the plant predictions
h = pd.read_csv(HERE.parent / "plant_data" / "plant_monthly_3class.csv", encoding="utf-8-sig")
h = h[h.production.notna()]
annual_prod_t = h[h.year == 2024].production.sum() / 1000.0     # production column is in kg
rows, off = [], []
for c, t in {"hazardous": "hazardous", "general_industrial": "nonhazardous", "domestic": "domestic"}.items():
    x = pd.DataFrame([dict(type=t, region="China", year=2025, is_site=1, log_prod_t=np.log10(annual_prod_t))])
    xt = pd.DataFrame(pre.transform(x[cols]), columns=names)
    s = expl.shap_values(xt)[0]
    base = float(np.ravel(expl.expected_value)[0])
    r = pd.Series(s, index=names)
    grp = {"type": r[[n for n in names if n.startswith("type_")]].sum(),
           "region": r[[n for n in names if n.startswith("region_")]].sum(),
           "year": r["year"], "is_site": r["is_site"],
           "production": r["log_prod_t"] + r["production_not_published"]}
    pred = base + sum(grp.values())
    rows.append(dict(waste_class=c, base_value=base, **grp, prediction_log=pred, prediction_kg_per_t=np.expm1(pred)))
    act = np.log1p(h[h.year.isin([2023, 2024])][c].sum() / (h[h.year.isin([2023, 2024])].production.sum() / 1000))
    off.append(dict(waste_class=c, public_pred_kg_per_t=np.expm1(pred), plant_2023_24_kg_per_t=np.expm1(act),
                    offset_log=act - pred, ratio_plant_over_public=np.expm1(act) / np.expm1(pred)))
bd = pd.DataFrame(rows).round(3); bd.to_csv(HERE / "shap_plant_breakdown.csv", index=False)
of = pd.DataFrame(off).round(3); of.to_csv(HERE / "calibration_offset.csv", index=False)
print("SHAP break-down of the plant predictions (log units):\n", bd.to_string(index=False), "\n")
print("Calibration offset:\n", of.to_string(index=False))
