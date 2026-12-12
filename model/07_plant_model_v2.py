"""Step 7 - plant panel model, version 2.

Changes against step 5 (all decided before looking at v2 results; hyper-parameters are not tuned):
  1. uses the full history 2020-01..2025-05 (production is missing before 2023 and enters as NaN),
     which gives 37 rolling origins (2021-12 .. 2024-12) instead of 13;
  2. two-step ("hurdle") model for zeros: classifier P(waste > 0) x regressor E[waste | waste > 0];
  3. 80 % prediction intervals from quantile gradient boosting, compared with the empirical
     10-90 % range of the category's own last 12 months.

Row     : (category, origin t0, horizon h = 1..5); features use data up to t0 only
          (+ production of the target month when it exists).
Scaling : every quantity is divided by scale_nz = mean of the category's non-zero months in the
          24 months before t0, so categories of different size share one model.
Baselines: mean of last 3 months, mean of last 12 months, same month last year.

Outputs : v2_rolling_point.csv, v2_rolling_summary.csv, v2_occurrence.csv, v2_intervals.csv,
          v2_test_predictions.csv, v2_paired_tests.csv, v2_models.pkl, v2_table.csv,
          fig_v2_rolling.png, fig_v2_intervals.png

Run:  python3 07_plant_model_v2.py      (takes a few minutes)
"""
from pathlib import Path
import pickle
import warnings
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
H = 5
FIRST_ORIGIN, LAST_ORIGIN = 202112, 202412

long = pd.read_csv(ROOT / "plant_data" / "plant_monthly_ledger.csv")
col = long.drop_duplicates("类别").set_index("类别")["原始列"]


def wclass(c):
    if len(c) == 1 and "C" <= c <= "N":
        return "hazardous"
    if len(c) == 1 and "O" <= c <= "Z":
        return "general_industrial"
    return "domestic"


W = long.pivot(index="ym", columns="类别", values="产生量kg").sort_index()
W = W[W.index <= 202505]
prod = long.drop_duplicates("ym").set_index("ym")["产量"].sort_index().reindex(W.index) / 1000.0
months = list(W.index)
CLS = {c: wclass(col[c]) for c in W.columns}
CODE = {"hazardous": 0, "general_industrial": 1, "domestic": 2}

# ---- table of (category, origin, horizon) ---------------------------------------------
rows = []
for i0 in range(11, len(months) - 1):
    for c in W.columns:
        hist = W[c].iloc[:i0 + 1]
        l12, l24 = hist.iloc[-12:], hist.iloc[-24:]
        if l12.notna().sum() < 6:
            continue
        nzv = l24[l24 > 0]
        if len(nzv) == 0:
            nzv = hist[hist > 0]
        s = nzv.mean() if len(nzv) else np.nan              # scale_nz
        nzpos = np.flatnonzero(hist.fillna(0).values > 0)
        p12 = prod.iloc[i0 - 11:i0 + 1].mean()
        for h in range(1, H + 1):
            if i0 + h >= len(months):
                break
            y = W[c].iloc[i0 + h]
            if np.isnan(y):
                continue
            ym, p = months[i0 + h], prod.iloc[i0 + h]
            same = W[c].iloc[i0 + h - 12] if i0 + h - 12 >= 0 else np.nan
            r = dict(category=c, waste_class=CLS[c], origin=months[i0], ym=ym, h=h, y_kg=y, scale=s,
                     naive3=hist.iloc[-3:].mean(), naive12=l12.mean(),
                     seasonal=same if not np.isnan(same) else l12.mean(),
                     q10_emp=l12.quantile(0.10), q90_emp=l12.quantile(0.90),
                     nz_share12=float((l12.fillna(0) > 0).mean()),
                     nz_share24=float((l24.fillna(0) > 0).mean()),
                     months_since_nonzero=(len(hist) - 1 - nzpos[-1]) if len(nzpos) else 36,
                     last1_rel=hist.iloc[-1] / s, mean3_rel=hist.iloc[-3:].mean() / s,
                     mean6_rel=hist.iloc[-6:].mean() / s, mean12_rel=l12.mean() / s,
                     same_month_rel=same / s, cv12=l12.std() / s if s else np.nan,
                     max12_rel=l12.max() / s,
                     prod_rel=p / p12 if (p12 > 0 and not np.isnan(p)) else np.nan,
                     month_sin=np.sin(2 * np.pi * (ym % 100) / 12), month_cos=np.cos(2 * np.pi * (ym % 100) / 12),
                     class_code=CODE[CLS[c]], log_scale=np.log10(s + 1) if s == s else np.nan)
            r["y_rel"] = y / s if s == s and s > 0 else np.nan
            rows.append(r)
P = pd.DataFrame(rows)
P["intermittent"] = (P.nz_share12 < 0.7).astype(int)          # same 30 %-zeros rule as the anomaly analysis
P.to_csv(HERE / "v2_table.csv", index=False)
FEATS = ["nz_share12", "nz_share24", "months_since_nonzero", "last1_rel", "mean3_rel", "mean6_rel",
         "mean12_rel", "same_month_rel", "cv12", "max12_rel", "prod_rel", "month_sin", "month_cos",
         "h", "class_code", "log_scale"]

GB = dict(max_depth=3, learning_rate=0.05, max_iter=300, min_samples_leaf=10, random_state=0)
CLF = {"logistic": lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                          LogisticRegression(C=1.0, max_iter=2000)),
       "gb_small": lambda: HistGradientBoostingClassifier(max_depth=2, learning_rate=0.05, max_iter=50,
                                                          min_samples_leaf=20, random_state=0),
       "gb_large": lambda: HistGradientBoostingClassifier(**GB)}


def run(origin):
    tr = P[(P.ym <= origin) & P.y_rel.notna()].copy()
    te = P[P.origin == origin].copy()
    for f in FEATS:                       # a feature with no value yet (production before 2023)
        if tr[f].isna().all():            # is switched off for this origin
            tr[f] = 0.0
            te[f] = 0.0
    ok = te.y_rel.notna().values | te["scale"].notna().values
    cap = tr.y_rel.quantile(0.99)
    ytr = tr.y_rel.clip(upper=cap)
    sc = te["scale"].fillna(0).values
    m = {}
    m["single"] = HistGradientBoostingRegressor(loss="absolute_error", **GB).fit(tr[FEATS], ytr)
    # occurrence classifier. It is trained on ALL past rows, including categories that have never
    # produced anything so far (they have no scale and are skipped by the regressors).
    # The candidate is chosen inside the training period only: fit on all but the last 6 target
    # months, compare the Brier score on those 6 months.
    ca = P[P.ym <= origin].copy()
    for f in FEATS:
        if ca[f].isna().all():
            ca[f] = 0.0
    z = (ca.y_kg > 0).astype(int)
    tm = sorted(ca.ym.unique())
    best = "logistic"
    if len(tm) >= 12:
        inner, val = ca.ym <= tm[-7], ca.ym > tm[-7]
        if z[inner].nunique() == 2 and z[val].nunique() == 2:
            Xi = ca[FEATS].copy()
            for f_ in FEATS:
                if Xi.loc[inner, f_].isna().all():
                    Xi[f_] = 0.0
            sc_ = {k: brier_score_loss(z[val], f().fit(Xi[inner], z[inner]).predict_proba(Xi[val])[:, 1])
                   for k, f in CLF.items()}
            best = min(sc_, key=sc_.get)
    m["clf"] = CLF[best]().fit(ca[FEATS], z)
    te["clf_choice"] = best
    pos = tr[tr.y_rel > 0]
    m["reg_pos"] = HistGradientBoostingRegressor(loss="squared_error", **GB).fit(pos[FEATS], pos.y_rel.clip(upper=cap))
    m["q10"] = HistGradientBoostingRegressor(loss="quantile", quantile=0.10, **GB).fit(tr[FEATS], ytr)
    m["q90"] = HistGradientBoostingRegressor(loss="quantile", quantile=0.90, **GB).fit(tr[FEATS], ytr)
    te["gb_single"] = np.clip(m["single"].predict(te[FEATS]), 0, None) * sc
    te["p_nonzero"] = m["clf"].predict_proba(te[FEATS])[:, 1]
    te["gb_hurdle"] = te.p_nonzero * np.clip(m["reg_pos"].predict(te[FEATS]), 0, None) * sc
    te["q10_gb"] = np.clip(m["q10"].predict(te[FEATS]), 0, None) * sc
    te["q90_gb"] = np.maximum(np.clip(m["q90"].predict(te[FEATS]), 0, None) * sc, te.q10_gb)
    return te, m


POINT = ["naive3", "naive12", "seasonal", "gb_single", "gb_hurdle"]
origins = [m for m in months if FIRST_ORIGIN <= m <= LAST_ORIGIN]
allte, models = [], None
for o in origins:
    te, models = run(o)
    allte.append(te)
A = pd.concat(allte, ignore_index=True)

# ---- conformal calibration of the 80 % intervals ----------------------------------------------
# For each origin, widen (or narrow) both kinds of interval by the 80th percentile of the
# past interval errors  max(lower - y, y - upper) / scale, using only target months already
# observed at that origin. Done separately for continuous and intermittent categories.
for lo, hi in [("q10_gb", "q90_gb"), ("q10_emp", "q90_emp")]:
    A[lo + "_cal"], A[hi + "_cal"] = A[lo], A[hi]
    sc = A["scale"].where(A["scale"] > 0)
    A["_e"] = np.maximum(A[lo] - A.y_kg, A.y_kg - A[hi]) / sc
    for o in origins:
        for flag in (0, 1):
            past = A[(A.ym <= o) & (A.origin < o) & (A.intermittent == flag)]["_e"].dropna()
            if len(past) < 50:
                continue
            adj = np.quantile(past, 0.80)
            cur = (A.origin == o) & (A.intermittent == flag)
            A.loc[cur, lo + "_cal"] = (A.loc[cur, lo] - adj * A.loc[cur, "scale"].fillna(0)).clip(lower=0)
            A.loc[cur, hi + "_cal"] = np.maximum(A.loc[cur, hi] + adj * A.loc[cur, "scale"].fillna(0), A.loc[cur, lo + "_cal"])
A = A.drop(columns="_e")
A.to_csv(HERE / "v2_rolling_predictions.csv", index=False)
with open(HERE / "v2_models.pkl", "wb") as fh:
    pickle.dump(dict(models=models, feats=FEATS), fh)         # models of the last origin (2024-12)
A[A.origin == LAST_ORIGIN].to_csv(HERE / "v2_test_predictions.csv", index=False)


def wape(g, m):
    return 100 * (g[m] - g.y_kg).abs().sum() / g.y_kg.sum()


# ---- 1. point forecasts ------------------------------------------------------------------
GROUPS = {"ALL": lambda d: d, "continuous": lambda d: d[d.intermittent == 0],
          "intermittent": lambda d: d[d.intermittent == 1],
          "hazardous": lambda d: d[d.waste_class == "hazardous"],
          "general_industrial": lambda d: d[d.waste_class == "general_industrial"],
          "domestic": lambda d: d[d.waste_class == "domestic"]}
pt = []
for o, d in A.groupby("origin"):
    for gname, f in GROUPS.items():
        g = f(d)
        if g.y_kg.sum() > 0:
            pt.append(dict(origin=o, group=gname, rows=len(g), **{m: wape(g, m) for m in POINT}))
pt = pd.DataFrame(pt)
pt.round(2).to_csv(HERE / "v2_rolling_point.csv", index=False)
summ = pt.groupby("group")[POINT].agg(["mean", "max"]).round(1)
test = pt[pt.origin == LAST_ORIGIN].set_index("group")[POINT].round(1)
print(f"rows: {len(P)}, origins: {len(origins)}\n")
print("WAPE %, mean and worst over rolling origins:\n", summ.to_string(), "\n")
print("WAPE %, final hold-out (origin 2024-12 -> 2025-01..05):\n", test.to_string(), "\n")
summ.to_csv(HERE / "v2_rolling_summary.csv")

# paired tests on one-step-ahead months (h = 1: test months do not overlap between origins)
h1 = A[A.h == 1]
tests = []
for gname, f in GROUPS.items():
    g = f(h1)
    by = g.groupby("ym").apply(lambda d: pd.Series({m: wape(d, m) for m in POINT}) if d.y_kg.sum() > 0 else None).dropna()
    for ml in ["gb_single", "gb_hurdle"]:
        for nv in ["naive3", "naive12", "seasonal"]:
            diff = by[ml] - by[nv]
            tests.append(dict(group=gname, model=ml, versus=nv, months=len(by), mean_wape_model=by[ml].mean(),
                              mean_wape_naive=by[nv].mean(), mean_diff=diff.mean(),
                              months_model_better=int((diff < 0).sum()),
                              wilcoxon_p=wilcoxon(by[ml], by[nv]).pvalue))
tests = pd.DataFrame(tests).round(3)
tests.to_csv(HERE / "v2_paired_tests.csv", index=False)
print("one-step-ahead months, paired comparison (negative mean_diff = model better):")
print(tests[tests.group.isin(["ALL", "continuous", "intermittent"])].to_string(index=False), "\n")

# ---- 2. occurrence (will the category produce anything this month?) ------------------------
occ = []
for gname in ["ALL", "intermittent"]:
    g = GROUPS[gname](A)
    z = (g.y_kg > 0).astype(int)
    for name, p in [("classifier", g.p_nonzero), ("historical frequency (last 12 m)", g.nz_share12),
                    ("historical frequency (last 24 m)", g.nz_share24)]:
        occ.append(dict(group=gname, method=name, rows=len(g), share_nonzero=z.mean(),
                        auc=roc_auc_score(z, p), brier=brier_score_loss(z, p.clip(0, 1))))
occ = pd.DataFrame(occ).round(3)
occ.to_csv(HERE / "v2_occurrence.csv", index=False)
print("occurrence prediction (all rolling origins):\n", occ.to_string(index=False))
print("classifier chosen per origin:", A.drop_duplicates("origin").clf_choice.value_counts().to_dict(), "\n")


# ---- 3. 80 % intervals ----------------------------------------------------------------------
def interval(g, lo, hi, alpha=0.2):
    s = g["scale"].where(g["scale"] > 0)
    cover = ((g.y_kg >= g[lo]) & (g.y_kg <= g[hi])).mean()
    width = ((g[hi] - g[lo]) / s).mean()
    winkler = ((g[hi] - g[lo]) + (2 / alpha) * ((g[lo] - g.y_kg).clip(lower=0) + (g.y_kg - g[hi]).clip(lower=0))) / s
    above = (g.y_kg > g[hi]).mean()
    return dict(coverage=cover, mean_width_rel=width, interval_score_rel=winkler.mean(), share_above_upper=above)


iv = []
for gname in ["ALL", "continuous", "intermittent"]:
    g = GROUPS[gname](A)
    for name, lo, hi in [("quantile GB", "q10_gb", "q90_gb"), ("empirical last-12-month range", "q10_emp", "q90_emp")]:
        iv.append(dict(group=gname, method=name, rows=len(g), **interval(g, lo, hi)))
    gc = g[g.origin >= 202212]            # origins with enough past errors for calibration
    for name, lo, hi in [("quantile GB, calibrated (origins >= 2022-12)", "q10_gb_cal", "q90_gb_cal"),
                         ("empirical, calibrated (origins >= 2022-12)", "q10_emp_cal", "q90_emp_cal")]:
        iv.append(dict(group=gname, method=name, rows=len(gc), **interval(gc, lo, hi)))
    gt = g[g.origin == LAST_ORIGIN]
    for name, lo, hi in [("quantile GB (hold-out 2025)", "q10_gb", "q90_gb"),
                         ("empirical (hold-out 2025)", "q10_emp", "q90_emp")]:
        iv.append(dict(group=gname, method=name, rows=len(gt), **interval(gt, lo, hi)))
iv = pd.DataFrame(iv).round(3)
iv.to_csv(HERE / "v2_intervals.csv", index=False)
print("80 % prediction intervals (target coverage 0.80; lower interval score is better):\n", iv.to_string(index=False))

# ---- figures --------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
a = pt[pt.group == "ALL"].set_index("origin")
xs = range(len(a))
for m, c in zip(POINT, ["#bbbbbb", "#888888", "#d4ac0d", "#2471a3", "#c0392b"]):
    ax[0].plot(xs, a[m], color=c, lw=1.2, label=m)
ax[0].set_xticks(list(xs)[::6]); ax[0].set_xticklabels([str(o) for o in a.index[::6]], rotation=30, fontsize=7)
ax[0].set_ylabel("WAPE of next 5 months, all categories (%)"); ax[0].legend(fontsize=7, frameon=False)
b = summ.loc[["ALL", "continuous", "intermittent"]].xs("mean", axis=1, level=1)
b.T.plot.bar(ax=ax[1], color=["#555555", "#2471a3", "#c0392b"]); ax[1].set_ylabel("mean WAPE over origins (%)")
ax[1].tick_params(axis="x", rotation=25); ax[1].legend(fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig(HERE / "fig_v2_rolling.png", dpi=200)

fig, ax = plt.subplots(figsize=(5, 3.4))
d = iv[~iv.method.str.contains("hold-out|calibrated")]
for i, (meth, c) in enumerate([("quantile GB", "#c0392b"), ("empirical last-12-month range", "#888888")]):
    v = d[d.method == meth].set_index("group").coverage
    ax.bar(np.arange(3) + i * 0.38, v.values, width=0.36, color=c, label=meth)
ax.axhline(0.8, color="k", ls="--", lw=.8); ax.set_xticks(np.arange(3) + 0.19); ax.set_xticklabels(v.index)
ax.set_ylabel("coverage of 80 % interval"); ax.legend(fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig(HERE / "fig_v2_intervals.png", dpi=200)
