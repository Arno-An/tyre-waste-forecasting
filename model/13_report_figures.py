"""Step 13 - figures for the written report, drawn from results already saved by steps 03-12.

No model is re-trained here. Each figure also gets a small CSV with exactly the numbers it shows,
so the figure can be checked or redrawn in another program.

  report_figures/fig1_scope.png       <- copy of fig_scope.png (step 10)
  report_figures/fig2_monthly.png     monthly model vs baselines             (step 07)
  report_figures/fig3_why.png         SHAP by feature group; correlation with output (steps 06, 11)
  report_figures/fig4_hazardous.png   hazardous waste: error vs months of plant data (step 03)
  report_figures/fig5_annual.png      annual model on public plants and the study plant (step 09)
  report_figures/figN_data.csv        data behind each figure

Run:  python3 13_report_figures.py      (after steps 03, 06, 07, 09, 10 and 11)
"""
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = HERE / "report_figures"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
DARK, GREY, LIGHT, RED, BLUE = "#2c3e50", "#7f8c8d", "#bdc3c7", "#c0392b", "#2471a3"
NAMES = {"naive3": "3-month mean", "naive12": "12-month mean", "seasonal": "same month last year",
         "gb_single": "gradient boosting", "gb_hurdle": "two-stage model"}

# ---- Figure 1: reporting scope ---------------------------------------------------------------
shutil.copy2(HERE / "fig_scope.png", OUT / "fig1_scope.png")
pd.read_csv(HERE / "scope_summary.csv").to_csv(OUT / "fig1_data.csv", index=False)

# ---- Figure 2: monthly model vs baselines (37 rolling origins) -------------------------------
pt = pd.read_csv(HERE / "v2_rolling_point.csv")
methods = list(NAMES)
bars = (pt[pt.group.isin(["ALL", "continuous", "intermittent"])].groupby("group")[methods].mean()
        .reindex(["ALL", "continuous", "intermittent"]))
bars.round(1).rename(columns=NAMES).to_csv(OUT / "fig2_data.csv")
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 3.2), gridspec_kw=dict(width_ratios=[1.3, 1]))
allp = pt[pt.group == "ALL"].copy()
d = pd.to_datetime(allp.origin.astype(str), format="%Y%m")
for m, c, ls in [("seasonal", LIGHT, "-"), ("naive12", DARK, "--"), ("gb_single", RED, "-")]:
    a1.plot(d, allp[m], color=c, ls=ls, lw=1.3, label=f"{NAMES[m]} ({allp[m].mean():.1f}%)")
a1.set_ylabel("WAPE of the next 5 months (%)")
import matplotlib.dates as mdates
a1.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7])); a1.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
a1.tick_params(axis="x", labelrotation=30, labelsize=7)
a1.set_title("(a) all 31 categories, each forecast origin", loc="left")
a1.legend(frameon=False, fontsize=7, title="mean over 37 origins", title_fontsize=7)
x = np.arange(len(methods))
for i, (g, c) in enumerate([("ALL", DARK), ("continuous", BLUE), ("intermittent", RED)]):
    a2.bar(x + (i - 1) * 0.27, bars.loc[g, methods], width=0.26, color=c,
           label={"ALL": "all categories", "continuous": "continuous", "intermittent": "intermittent"}[g])
SHORT = {"naive3": "3-month\nmean", "naive12": "12-month\nmean", "seasonal": "same month\nlast year",
         "gb_single": "gradient\nboosting", "gb_hurdle": "two-stage\nmodel"}
a2.set_xticks(x); a2.set_xticklabels([SHORT[m] for m in methods], fontsize=6.5)
a2.set_ylabel("mean WAPE over 37 origins (%)")
a2.set_title("(b) by type of category", loc="left"); a2.legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(OUT / "fig2_monthly.png", dpi=300); plt.close(fig)

# ---- Figure 3: why the model ties with the mean ------------------------------------------------
grp = pd.read_csv(HERE / "panel_shap_groups.csv", index_col=0).iloc[:, 0]
grp = grp.rename(index={"other (horizon, class, size)": "class, scale and horizon"}).sort_values()
corr = pd.read_csv(HERE / "corr_by_category.csv", encoding="utf-8-sig").dropna(subset=["corr"])
corr = corr.sort_values("corr")
pd.concat([grp.rename("mean_abs_shap").reset_index().rename(columns={"index": "feature_group"}).assign(panel="a"),
           corr[["english", "origin", "corr"]].assign(panel="b")]).round(3).to_csv(OUT / "fig3_data.csv", index=False)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 3.8), gridspec_kw=dict(width_ratios=[1, 1.1]))
a1.barh(grp.index, grp.values, color=[RED if g == "production" else GREY for g in grp.index])
for y, v in enumerate(grp.values):
    a1.text(v + 0.004, y, f"{v:.2f}", va="center", fontsize=7)
a1.set_xlabel("mean |SHAP| (multiples of the 12-month mean)")
a1.set_title("(a) SHAP by feature group", loc="left")
col = {"raw-material packaging": DARK, "canteen and general refuse": GREY,
       "maintenance, utilities, process residues": RED}
a2.barh(corr.english, corr["corr"], color=[col[o] for o in corr.origin])
a2.axvline(0, color="k", lw=0.5); a2.axvline(0.55, color=LIGHT, lw=0.8, ls="--")
a2.tick_params(axis="y", labelsize=6)
a2.set_xlabel("correlation with tyre output (29 months)")
a2.set_title("(b) waste vs output, by category", loc="left")
short = {"raw-material packaging": "packaging", "canteen and general refuse": "canteen / refuse",
         "maintenance, utilities, process residues": "maintenance / process"}
for k, v in col.items():
    a2.barh([np.nan], [np.nan], color=v, label=short[k])
a2.legend(frameon=False, fontsize=6.5, loc="lower right")
fig.tight_layout(); fig.savefig(OUT / "fig3_why.png", dpi=300); plt.close(fig)

# ---- Figure 4: hazardous waste, value of plant months ------------------------------------------
ro = pd.read_csv(HERE / [f for f in ("plant_rolling_origin.csv", "plant_rolling_origin.csv") if (HERE / f).exists()][0])
hz = ro[ro.waste_class == "hazardous"].groupby("k")[["public_mape", "plant_mape", "combined_mape"]].mean()
hz.round(2).to_csv(OUT / "fig4_data.csv")
fig, ax = plt.subplots(figsize=(4.6, 3.0))
ax.axhline(hz.public_mape.iloc[0], color=GREY, ls=":", lw=1, label="external estimate only")
ax.plot(hz.index[1:], hz.plant_mape.iloc[1:], "s--", color=DARK, ms=4, lw=1.2, label="plant data only")
ax.plot(hz.index, hz.combined_mape, "o-", color=RED, ms=4, lw=1.2, label="external + plant data")
for k in [0, 1, 3, 6, 12]:
    ax.annotate(f"{hz.combined_mape[k]:.0f}%", (k, hz.combined_mape[k]), textcoords="offset points",
                xytext=(4, 5), fontsize=7)
ax.set_xticks(hz.index); ax.set_ylim(0, hz.public_mape.max() * 1.15)
ax.set_xlabel("months of plant data used (k)"); ax.set_ylabel("MAPE of the next 5 months (%)")
ax.set_title("hazardous waste, mean over 13 rolling origins", loc="left")
ax.legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(OUT / "fig4_hazardous.png", dpi=300); plt.close(fig)

# ---- Figure 5: annual category model -------------------------------------------------------------
cm = pd.read_csv(HERE / "cat_metrics.csv", encoding="utf-8-sig")
pick = {"public tyre plants\n2021 onward": cm[cm.set.str.startswith("(a) public tyre plants, target")],
        "study plant, zero-shot\n2023-2024": cm[cm.set.str.contains("zero-shot, 20")],
        "study plant 2024,\nweights fitted on 2023": cm[cm.set.str.contains("weights fitted")]}
rows = []
for lab, r in pick.items():
    r = r.iloc[0]
    rows.append(dict(test=lab.replace("\n", " "), n=int(r.n), previous_year=r.mae_rel_last_value,
                     three_year_mean=r.mae_rel_mean3, gradient_boosting=r.mae_rel_gb,
                     calibrated=r.get("mae_rel_corrected", np.nan)))
F5 = pd.DataFrame(rows)
F5.round(3).to_csv(OUT / "fig5_data.csv", index=False)
fig, ax = plt.subplots(figsize=(6.0, 3.0))
x = np.arange(len(F5))
series = [("previous_year", DARK, "previous year"), ("three_year_mean", LIGHT, "3-year mean"),
          ("gradient_boosting", RED, "gradient boosting"), ("calibrated", BLUE, "calibrated on 2023")]
for i, (c, colr, lab) in enumerate(series):
    v = F5[c].values
    ax.bar(x + (i - 1.5) * 0.2, np.nan_to_num(v), width=0.19, color=colr, label=lab)
    for xi, vi in zip(x, v):
        if vi == vi:
            ax.text(xi + (i - 1.5) * 0.2, vi + 0.008, f"{vi:.2f}", ha="center", fontsize=6)
ax.set_xticks(x); ax.set_xticklabels([f"{l}\n(n = {n})" for l, n in zip(pick, F5.n)], fontsize=7)
ax.set_ylabel("MAE relative to the 3-year mean")
ax.legend(frameon=False, fontsize=7, ncol=2)
fig.tight_layout(); fig.savefig(OUT / "fig5_annual.png", dpi=300); plt.close(fig)

print("figures and data written to", OUT)
for f in sorted(OUT.glob("*_data.csv")):
    print("\n==", f.name); print(pd.read_csv(f).to_string(index=False))
