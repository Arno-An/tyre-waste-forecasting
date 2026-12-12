"""Step 9 - category-level annual model: public tyre plants -> correction with part of the plant data -> plant.

Follows the proposal's pipeline at the level of single waste categories:
  1. public data : facility x year x waste code registers (panels/*/panel.csv), TYRE PLANTS ONLY
                   Brazil IBAMA (2012+), Spain PRTR, Serbia SEPA, US e-Manifest (hazardous, shipped),
                   Hungary permits, Chile, China disclosure reports, French plants from the IREP register
  2. public model: gradient boosting, predicts  y(t) / mean(y(t-1), y(t-2), y(t-3))  for one
                   facility x waste-code series
  3. correction  : weights of (model, last value, 3-year mean) fitted on the Plant plant's 2023 values
  4. prediction  : Plant plant 2024, 31 categories, compared with the ledger

Baselines : last value y(t-1);  mean of the last three years (= 1)
Checks    : (a) public tyre plants, target years > SPLIT
            (b) leave one register out (tyre plants)
            (c) Plant plant: zero-shot 2023-2024; corrected on 2023 -> tested on 2024
            (d) control: does adding the other rubber-product plants to the training set help?
            (e) control (Brazil only): does the change in electricity use help?
            (f) SHAP values of the public tyre-plant model

Outputs: cat_table.csv, cat_metrics.csv, cat_predictions.csv, cat_shap_importance.csv,
         fig_cat_transfer.png, fig_cat_shap.png

Run:  python3 09_category_panel.py
"""
from pathlib import Path
import re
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
ROOT = HERE.parent
SPLIT = 2020            # public test: target years after this
PLANT_TRAIN_END = 2022  # public rows used for the Plant predictions (Plant targets are 2023, 2024)
SLICES = ["cn_disclosure", "eu_registers", "open_registers", "fr_irep"]

# ---- waste groups: same rules as eia/build_eia_table.py ---------------------------------------
_src = (ROOT / "eia" / "build_eia_table.py").read_text(encoding="utf-8")
_ns = {}
exec(re.search(r"RULES = \[.*?\n\]\n", _src, re.S).group(0), _ns)
exec(re.search(r"EWC6 = \{.*?\}\nEWC4 = \{.*?\}\n", _src, re.S).group(0), _ns)
exec(re.search(r"LEDGER = \{.*?\}\n", _src, re.S).group(0), _ns)
RULES, EWC6, EWC4, LEDGER = _ns["RULES"], _ns["EWC6"], _ns["EWC4"], _ns["LEDGER"]
HAZ_GROUPS = {"waste_oil", "chemicals", "containers", "sludge", "filter_media", "batteries", "oily_rags", "lamps"}


def group_of(code, name, cset):
    if re.fullmatch(r"\d{6}", code):                       # European list (also used by Brazil, Chile)
        if code in EWC6:
            return EWC6[code]
        if code[:2] == "13":
            return "waste_oil"
        if code[:2] == "08":
            return "chemicals"
        return EWC4.get(code[:4], "other")
    if cset.startswith("US"):
        return "us_hazardous"
    for g, pat in RULES:                                   # Chinese waste names
        if re.search(pat, name):
            return g
    return "other"


# ---- 1. public panels ---------------------------------------------------------------------------
parts = []
for d in SLICES:
    f = ROOT / "panels" / d / "panel.csv"
    f = f if f.exists() else f.with_suffix(".csv.gz")
    if f.exists():
        parts.append(pd.read_csv(f, encoding="utf-8-sig", low_memory=False).assign(slice=d))
P = pd.concat(parts, ignore_index=True)
P = P[~P.source.astype(str).str.contains("Biennial")].reset_index(drop=True)   # biennial: no consecutive years
P["set"] = P.country.astype(str) + np.where(P.source.astype(str).str.contains("anifest", case=False), "-eManifest", "")
P["tyre"] = P.is_tyre_plant.astype(str).str.lower().isin(["1", "1.0", "true", "yes"])
P = P[P.generated_t.notna() & (P.generated_t > 0) & (P.year <= 2025)]
P = P[~((P.country == "BR") & (P.year < 2012))]             # earlier Brazilian years look double counted
P = P[~((P.set == "US-eManifest") & (P.year <= 2018))]      # 2018 is a partial year
P = P[~P.note.astype(str).str.contains("FLAG|TOTAL row|SUBLINE|可疑|CAUTION")]
P["fid"] = P.set + "|" + P.facility_id.astype(str)
P["code"] = P.waste_code.astype(str).str.replace(r"[\s\*]", "", regex=True)
P["name"] = P.waste_name_raw.astype(str).str.replace(r"\s+", "", regex=True)
P["hz"] = (P.waste_class == "hazardous").astype(float)
S = P.groupby(["set", "fid", "tyre", "code", "year"], as_index=False).agg(
    y=("generated_t", "sum"), name=("name", "first"), haz=("hz", "max"), fac=("facility_name", "first"))
S["group"] = [group_of(c, n, s) for c, n, s in zip(S.code, S.name, S.set)]

# electricity (Brazil only), for control (e)
A = pd.read_csv(ROOT / "panels" / "open_registers" / "activity.csv", encoding="utf-8-sig", low_memory=False)
A = A[A.variable == "electricity_grid_MWh"]
ELEC = A.assign(fid="BR|" + A.facility_id.astype(str)).groupby(["fid", "year"]).value.sum()

# ---- Plant plant: annual total per category (full years 2020-2024) --------------------------------
L = pd.read_csv(ROOT / "plant_data" / "plant_monthly_ledger.csv")
L = L[L["年"] <= 2024]
H = L.groupby(["类别", "年"])["产生量kg"].sum(min_count=6).reset_index()
H.columns = ["code", "year", "y"]
H = H[H.y > 0]
H["y"] /= 1000
H["set"], H["fid"], H["tyre"], H["fac"], H["name"] = "PLANT", "PLANT", True, "Plant plant", H.code
H["group"] = H.code.map(LEDGER)
H["haz"] = H.group.isin(HAZ_GROUPS).astype(float)
S = pd.concat([S, H], ignore_index=True)

# ---- supervised table -------------------------------------------------------------------------
FT = S.groupby(["fid", "year"]).y.sum()                     # facility total over the listed categories
NC = S.groupby(["fid", "year"]).code.nunique()
rows = []
for (cset, fid, tyre, code), g in S.groupby(["set", "fid", "tyre", "code"]):
    yy = dict(zip(g.year, g.y))
    for t in yy:
        if not all(k in yy for k in (t - 1, t - 2, t - 3)):
            continue
        l1, l2, l3 = yy[t - 1], yy[t - 2], yy[t - 3]
        sc = (l1 + l2 + l3) / 3
        f1, f2, f3 = (FT.get((fid, k), np.nan) for k in (t - 1, t - 2, t - 3))
        e0, e1 = ELEC.get((fid, t), np.nan), ELEC.get((fid, t - 1), np.nan)
        rows.append(dict(set=cset, fid=fid, tyre=tyre, code=code, fac=g.fac.iloc[0], name=g.name.iloc[0],
                         group=g.group.iloc[0], year=t, y=yy[t], scale=sc, lag1=l1 / sc, lag2=l2 / sc, lag3=l3 / sc,
                         cv3=np.std([l1, l2, l3]) / sc, log_scale=np.log10(sc), share1=l1 / f1,
                         fac_trend=f1 / np.mean([f1, f2, f3]), n_codes=NC.get((fid, t - 1), np.nan),
                         haz=g.haz.max(), elec_ratio=np.clip(e0 / e1, 0.3, 3) if e1 and e1 > 0 else np.nan,
                         target=min(yy[t] / sc, 5.0)))
T = pd.DataFrame(rows)
T.to_csv(HERE / "cat_table.csv", index=False, encoding="utf-8-sig")
BASE = ["lag1", "lag2", "lag3", "cv3", "log_scale", "share1", "fac_trend", "n_codes", "haz", "group_te"]
GB = dict(loss="absolute_error", max_depth=3, learning_rate=0.05, max_iter=300, min_samples_leaf=20, random_state=0)
M = ["last_value", "mean3", "gb"]


def fit_predict(train, tests, feats=BASE):
    """Fit on `train`; the waste group enters as the mean target of that group in the training rows."""
    te = train.groupby("group").target.mean()
    def X(d):
        return d.assign(group_te=d.group.map(te).fillna(train.target.mean()))[feats]
    model = HistGradientBoostingRegressor(**GB).fit(X(train), train.target)
    return model, [model.predict(X(d)).clip(0) for d in tests], X


def metrics(g, tag, cols=M):
    out = dict(set=tag, n=len(g), series=g.groupby(["fid", "code"]).ngroups, plants=g.fid.nunique())
    for m in cols:
        out["mae_rel_" + m] = (g[m] - g.target).abs().mean()
        out["wape_" + m] = 100 * ((g[m] - g.target).abs() * g["scale"]).sum() / (g.target * g["scale"]).sum()
    return out


def pval(g, a, b):
    d = (g[a] - g.target).abs() - (g[b] - g.target).abs()
    return wilcoxon(d).pvalue if (d != 0).any() else np.nan


pub = T[T.set != "PLANT"].copy()
hef = T[T.set == "PLANT"].copy()
for d in (pub, hef):
    d["last_value"], d["mean3"] = d.lag1, 1.0
tyre, rub = pub[pub.tyre], pub[~pub.tyre]
print(f"public rows: {len(pub)} (tyre plants {len(tyre)}, other rubber plants {len(rub)}); Plant rows: {len(hef)}")
print(tyre.groupby("set").agg(rows=("y", "size"), plants=("fid", "nunique"), years=("year", lambda v: f"{v.min()}-{v.max()}")).to_string(), "\n")
res = []

# (a) public tyre plants, temporal split; (d) control with the other rubber plants -----------------
tr, te = tyre[tyre.year <= SPLIT], tyre[tyre.year > SPLIT].copy()
_, (te["gb"],), _ = fit_predict(tr, [te])
_, (te["gb_plus_rubber"],), _ = fit_predict(pd.concat([tr, rub[rub.year <= SPLIT]]), [te])
r = metrics(te, f"(a) public tyre plants, target years > {SPLIT}", M + ["gb_plus_rubber"])
r.update(p_gb_vs_last=pval(te, "gb", "last_value"), p_gb_vs_mean3=pval(te, "gb", "mean3"),
         p_rubber_vs_tyre_only=pval(te, "gb_plus_rubber", "gb"))
res.append(r)
for s, g in te.groupby("set"):
    if len(g) >= 30:
        res.append(metrics(g, f"(a) by register: {s}", M + ["gb_plus_rubber"]))
print(f"training rows (a): tyre only {len(tr)}, with other rubber plants {len(tr) + (rub.year <= SPLIT).sum()}")

# (b) leave one register out ----------------------------------------------------------------------
for s, g in tyre.groupby("set"):
    if len(g) < 30:
        continue
    g = g.copy()
    _, (g["gb"],), _ = fit_predict(tyre[tyre.set != s], [g])
    r = metrics(g, f"(b) leave-one-register-out: {s}")
    r.update(p_gb_vs_last=pval(g, "gb", "last_value"), p_gb_vs_mean3=pval(g, "gb", "mean3"))
    res.append(r)

# (c) Plant plant ---------------------------------------------------------------------------------
ptr = tyre[tyre.year <= PLANT_TRAIN_END]
model, (hef["gb"], pub_gb), X = fit_predict(ptr, [hef, tyre])
_, (hef["gb_plus_rubber"],), _ = fit_predict(pd.concat([ptr, rub[rub.year <= PLANT_TRAIN_END]]), [hef])
r = metrics(hef, "(c) Plant plant, zero-shot, 2023-2024", M + ["gb_plus_rubber"])
r.update(p_gb_vs_last=pval(hef, "gb", "last_value"), p_gb_vs_mean3=pval(hef, "gb", "mean3"),
         p_rubber_vs_tyre_only=pval(hef, "gb_plus_rubber", "gb"))
res.append(r)
cal, tst = hef[hef.year == 2023], hef[hef.year == 2024].copy()
grid = [(a / 20, b / 20, 1 - a / 20 - b / 20) for a in range(21) for b in range(21 - a)]
err = [((a * cal.gb + b * cal.last_value + c * cal.mean3) - cal.target).abs().mean() for a, b, c in grid]
w = grid[int(np.argmin(err))]
tst["corrected"] = w[0] * tst.gb + w[1] * tst.last_value + w[2] * tst.mean3
hef.loc[tst.index, "corrected"] = tst.corrected
r = metrics(tst, "(c) Plant plant 2024 (weights fitted on 2023)", M + ["corrected"])
r.update(p_gb_vs_last=pval(tst, "gb", "last_value"), p_gb_vs_mean3=pval(tst, "gb", "mean3"),
         w_gb=w[0], w_last=w[1], w_mean3=w[2], p_corrected_vs_gb=pval(tst, "corrected", "gb"))
res.append(r)
res.append(metrics(cal, "(c) Plant plant 2023 (used to fit the weights)"))
print(f"correction weights fitted on Plant 2023 (n = {len(cal)}): model {w[0]:.2f}, last value {w[1]:.2f}, 3-year mean {w[2]:.2f}")

# (g) control: train only on waste groups that exist in the Plant ledger ---------------------------
#     (drops process scrap such as rubber, scrap tyres, cord/steel, bladders, and boiler ash)
LEDGER_GROUPS = set(LEDGER.values())
same = tyre[tyre.group.isin(LEDGER_GROUPS)]
print("public tyre rows by waste group:", tyre.group.value_counts().to_dict())
print(f"rows in ledger groups: {len(same)} of {len(tyre)}")
hs = hef.copy()
_, (hs["gb_same_scope"],), _ = fit_predict(same[same.year <= PLANT_TRAIN_END], [hs])
r = metrics(hs, "(g) Plant zero-shot, trained on ledger waste groups only", M + ["gb_same_scope"])
r.update(p_same_scope_vs_all=pval(hs, "gb_same_scope", "gb"), p_same_scope_vs_last=pval(hs, "gb_same_scope", "last_value"))
res.append(r)
ts = te[te.group.isin(LEDGER_GROUPS)].copy()
_, (ts["gb_same_scope"],), _ = fit_predict(same[same.year <= SPLIT], [ts])
r = metrics(ts, f"(g) public tyre plants > {SPLIT}, ledger waste groups only", M + ["gb_same_scope"])
r.update(p_same_scope_vs_all=pval(ts, "gb_same_scope", "gb"), p_same_scope_vs_last=pval(ts, "gb_same_scope", "last_value"))
res.append(r)
to = te[~te.group.isin(LEDGER_GROUPS)]
res.append(metrics(to, f"(g) public tyre plants > {SPLIT}, groups NOT in the ledger (process scrap etc.)"))

# (e) Brazil: electricity ratio on / off ---------------------------------------------------------
br = pub[(pub.set == "BR") & pub.elec_ratio.notna()]
btr, bte = br[br.year <= SPLIT], br[br.year > SPLIT].copy()
_, (bte["gb"],), _ = fit_predict(btr, [bte])
_, (bte["gb_elec"],), _ = fit_predict(btr, [bte], BASE + ["elec_ratio"])
r = metrics(bte, f"(e) Brazil rubber sector with electricity data, > {SPLIT}", M + ["gb_elec"])
r.update(p_elec_vs_without=pval(bte, "gb_elec", "gb"))
res.append(r)
ok = bte.lag1 > 0
print("rank correlation, electricity ratio vs actual change y(t)/y(t-1), Brazil test rows:",
      round(pd.concat([bte.elec_ratio[ok], (bte.target / bte.lag1)[ok]], axis=1).corr(method="spearman").iloc[0, 1], 3), "\n")

R = pd.DataFrame(res).round(3)
R.to_csv(HERE / "cat_metrics.csv", index=False, encoding="utf-8-sig")
pd.concat([te, hef]).to_csv(HERE / "cat_predictions.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 250)
show = [c for c in R.columns if c.startswith(("set", "n", "plants", "mae_rel", "p_", "w_"))]
print(R[show].to_string(index=False))
print("\nWAPE (%)\n", R[["set"] + [c for c in R.columns if c.startswith("wape")]].to_string(index=False))
print("\nPlant 2024 by category\n", tst.assign(actual_t=tst.y, pred_t=tst.corrected * tst["scale"], gb_t=tst.gb * tst["scale"],
      last_t=tst.last_value * tst["scale"])[["code", "group", "actual_t", "pred_t", "gb_t", "last_t"]].round(1).to_string(index=False))

# (f) SHAP ------------------------------------------------------------------------------------------
import shap
Xp, Xh = X(tyre[tyre.year > PLANT_TRAIN_END]), X(hef)
ex = shap.TreeExplainer(model)
sv_p, sv_h = ex.shap_values(Xp), ex.shap_values(Xh)
imp = pd.DataFrame({"feature": BASE, "mean_abs_shap_public_tyre_2023plus": np.abs(sv_p).mean(0),
                    "mean_abs_shap_plant": np.abs(sv_h).mean(0)}).sort_values("mean_abs_shap_public_tyre_2023plus", ascending=False)
imp.round(4).to_csv(HERE / "cat_shap_importance.csv", index=False)
print("\nmean |SHAP| (target is the ratio to the 3-year mean)\n", imp.round(4).to_string(index=False))
plt.figure()
shap.summary_plot(sv_p, Xp, show=False, max_display=10, plot_size=(6.5, 3.8))
plt.tight_layout(); plt.savefig(HERE / "fig_cat_shap.png", dpi=200); plt.close()

fig, ax = plt.subplots(figsize=(7, 3.4))
pick = R[R.set.str.startswith(("(a) public tyre", "(c) Plant plant, zero", "(c) Plant plant 2024"))]
x = np.arange(len(pick))
for i, (m, col) in enumerate(zip(M, ["#888888", "#bbbbbb", "#c0392b"])):
    ax.bar(x + (i - 1) * 0.26, pick["mae_rel_" + m], width=0.25, color=col, label=m)
ax.bar([x[-1] + 0.52], pick["mae_rel_corrected"].iloc[-1:], width=0.25, color="#2c3e50", label="corrected")
ax.set_xticks(x); ax.set_xticklabels([f"public tyre plants\n> {SPLIT} (n = {pick.n.iloc[0]})", f"study plant, zero-shot\n2023-24 (n = {pick.n.iloc[1]})",
                                      f"study plant 2024\n(n = {pick.n.iloc[2]})"], fontsize=8)
ax.set_ylabel("mean absolute error\n(relative to 3-year mean)", fontsize=8); ax.legend(fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig(HERE / "fig_cat_transfer.png", dpi=200)
