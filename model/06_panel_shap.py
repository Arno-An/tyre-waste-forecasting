"""Step 6 - SHAP analysis of the plant panel model (gradient boosting from step 5).

Answers: which information the model uses overall, and for each waste category whether its forecast
is driven by production, by its own recent level, by intermittency, or by season.

Outputs: panel_shap_importance.csv, panel_shap_by_category.csv,
         fig_panel_shap_beeswarm.png, fig_panel_shap_by_category.png, fig_panel_shap_production.png

Run:  python3 06_panel_shap.py   (after 05_plant_panel_model.py)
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
pk = pickle.load(open(HERE / "panel_model.pkl", "rb"))
P = pd.read_csv(HERE / "panel_table.csv")
FEATS = pk["feats"]
model = pk["models"]["grad_boosting"]
D = P[(P.ym >= 202301) & P.y_rel.notna()].reset_index(drop=True)     # all rows with production known
X = D[FEATS]

sv = shap.TreeExplainer(model).shap_values(X)
S = pd.DataFrame(sv, columns=FEATS)

GROUPS = {"production": ["prod_rel"],
          "recent level": ["last1_rel", "mean3_rel", "mean6_rel", "trend_3v12"],
          "intermittency": ["zero_share12", "months_since_nonzero", "cv12"],
          "season": ["month_sin", "month_cos"],
          "public prior": ["public_prior_rel"],
          "other (horizon, class, size)": ["h", "class_code", "log_scale"]}

imp = S.abs().mean().sort_values(ascending=False)
imp.round(4).to_csv(HERE / "panel_shap_importance.csv", header=["mean_abs_shap"])
grp = pd.Series({g: S[f].abs().sum(axis=1).mean() for g, f in GROUPS.items()}).sort_values(ascending=False)
grp.rename("mean_abs_shap").to_csv(HERE / "panel_shap_groups.csv")          # used by 13_report_figures.py
print("mean |SHAP| by feature (units: multiples of the category's own 12-month mean):")
print(imp.round(3).to_string(), "\n\nby feature group:\n", grp.round(3).to_string(), "\n")

# ---- per category --------------------------------------------------------------------
G = pd.DataFrame({g: S[f].abs().sum(axis=1) for g, f in GROUPS.items()})
G["category"], G["waste_class"] = D.category, D.waste_class
bycat = G.groupby(["waste_class", "category"]).mean()
bycat["dominant"] = bycat[list(GROUPS)].idxmax(axis=1)
bycat["production_share"] = bycat["production"] / bycat[list(GROUPS)].sum(axis=1)
bycat["zero_share"] = D.groupby(["waste_class", "category"]).zero_share12.mean()
# direct check that does not depend on the model: correlation of monthly waste with production
c = D[D.h == 1].groupby(["waste_class", "category"]).apply(
    lambda g: np.corrcoef(g.y_kg, g.prod_t)[0, 1] if g.y_kg.std() > 0 else np.nan)
bycat["corr_with_production"] = c
bycat = bycat.sort_values("production_share", ascending=False).round(3)
bycat.to_csv(HERE / "panel_shap_by_category.csv")
print(bycat[["production", "recent level", "intermittency", "season", "dominant",
             "production_share", "zero_share", "corr_with_production"]].to_string(), "\n")
print("dominant driver, number of categories:\n", bycat.dominant.value_counts().to_string())
print("\nrank correlation between SHAP production share and raw corr with production:",
      round(bycat[["production_share", "corr_with_production"]].corr(method="spearman").iloc[0, 1], 2))

# ---- figures -------------------------------------------------------------------------
shap.summary_plot(sv, X, show=False, max_display=14, plot_size=(7, 5))
plt.tight_layout(); plt.savefig(HERE / "fig_panel_shap_beeswarm.png", dpi=200); plt.close()

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti TC", "Arial Unicode MS", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
b = bycat[list(GROUPS)]
b = b.div(b.sum(axis=1), axis=0).iloc[::-1]
fig, ax = plt.subplots(figsize=(7.5, 7))
left = np.zeros(len(b))
for g, colr in zip(GROUPS, ["#c0392b", "#2471a3", "#888888", "#229954", "#d4ac0d", "#bbbbbb"]):
    ax.barh([i[1] for i in b.index], b[g], left=left, color=colr, label=g); left += b[g].values
ax.set_xlabel("share of mean |SHAP|"); ax.legend(fontsize=7, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
fig.tight_layout(); fig.savefig(HERE / "fig_panel_shap_by_category.png", dpi=200); plt.close()

fig, ax = plt.subplots(figsize=(4.5, 3.4))
ax.scatter(X.prod_rel, S.prod_rel, s=6, alpha=.4, color="#c0392b")
ax.axhline(0, color="k", lw=.6); ax.axvline(1, color="k", lw=.6)
ax.set_xlabel("production of target month / last-12-month mean"); ax.set_ylabel("SHAP value of production")
fig.tight_layout(); fig.savefig(HERE / "fig_panel_shap_production.png", dpi=200)
