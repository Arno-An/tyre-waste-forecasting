"""Step 11 - two descriptive figures for the presentation / report.

fig_data_overview.png   : what the plant ledger looks like
                          (a) monthly hazardous-waste total and tyre output
                          (b) one continuous and one intermittent category
fig_corr_by_category.png: correlation between monthly waste and monthly tyre output, per category,
                          coloured by where the waste comes from
corr_by_category.csv    : the numbers behind the second figure

Input: ../plant_data/plant_monthly_ledger.csv  (plant ledger; output available 2023-01 .. 2025-05)
Run :  python3 11_fig_slides.py
"""
from pathlib import Path
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
_ns = {}
exec(re.search(r"LEDGER = \{.*?\}\n", (ROOT / "eia" / "build_eia_table.py").read_text(encoding="utf-8"), re.S).group(0), _ns)
LEDGER = _ns["LEDGER"]
ORIGIN = {"packaging": "raw-material packaging", "containers": "raw-material packaging",
          "domestic": "canteen and general refuse",
          "waste_oil": "maintenance, utilities, process residues", "sludge": "maintenance, utilities, process residues",
          "filter_media": "maintenance, utilities, process residues", "batteries": "maintenance, utilities, process residues",
          "chemicals": "maintenance, utilities, process residues", "carbon_black_dust": "maintenance, utilities, process residues",
          "metal": "maintenance, utilities, process residues"}
COL = {"raw-material packaging": "#2c3e50", "canteen and general refuse": "#888888",
       "maintenance, utilities, process residues": "#c0392b"}
EN = {"Mixedunrecycle": "mixed refuse", "食堂油脂": "canteen grease", "报废炭黑": "scrap carbon black", "废金属": "scrap metal",
      "IBC油桶": "IBC oil drums", "喷涂液桶": "spray-liquid drums", "化学品瓶子": "chemical bottles", "化学小药袋": "chemical bags",
      "白炭黑托盘": "silica pallets", "塑料托盘": "plastic pallets", "炭黑袋": "carbon-black bags", "纸盒": "cardboard",
      "塑料皮": "plastic film", "废胶合板": "plywood", "废木材": "wood", "捆扎带": "strapping", "塑料瓶子": "plastic bottles",
      "泡沫板": "foam board", "木托盘": "wood pallets", "报废隔板": "separators", "报废海绵": "sponge",
      "废矿物油": "waste mineral oil", "混合化学小料": "mixed chemicals", "隔离剂": "release agent", "喷涂液": "spray liquid",
      "树脂": "resin", "混合物B": "mixture B", "污泥": "sludge", "活性炭": "activated carbon",
      "报废炭黑滤芯": "carbon-black filters", "废铅蓄电池": "lead batteries"}

L = pd.read_csv(ROOT / "plant_data" / "plant_monthly_ledger.csv")
L["date"] = pd.to_datetime(L.ym.astype(str), format="%Y%m")
L = L[L.date <= "2025-05-31"]                              # last month with output
W = L.pivot_table(index="date", columns="类别", values="产生量kg", aggfunc="sum").fillna(0) / 1000    # t / month
prod = L.drop_duplicates("ym").set_index("date")["产量"].dropna() / 1e6                               # kt / month (plotted as an index)
haz = [c for c in W if ORIGIN[LEDGER[c]].startswith("maintenance") and LEDGER[c] not in ("metal", "carbon_black_dust")]

# ---- correlation with output, months with output only ----------------------------------------------
Wp = W.loc[prod.index]
rows = []
for c in W:
    nz = (Wp[c] > 0).sum()
    rows.append(dict(category=c, english=EN.get(c, c), group=LEDGER[c], origin=ORIGIN[LEDGER[c]], months_nonzero=nz,
                     share_zero_all_months=round((W[c] == 0).mean(), 2),
                     corr=Wp[c].corr(prod) if nz >= 12 else np.nan, mean_t_per_month=Wp[c].mean()))
C = pd.DataFrame(rows).sort_values("corr", ascending=False)
C.round(3).to_csv(HERE / "corr_by_category.csv", index=False, encoding="utf-8-sig")
ok = C.dropna(subset=["corr"])
print(f"months with output: {len(prod)}; categories with >= 12 non-zero months: {len(ok)} of {len(C)}")
print(ok.groupby("origin")["corr"].agg(["count", "median", "min", "max"]).round(2).to_string())
print(ok[["english", "origin", "corr"]].round(2).to_string(index=False))

fig, ax = plt.subplots(figsize=(6.6, 4.6))
ax.barh(range(len(ok)), ok["corr"], color=[COL[o] for o in ok.origin])
ax.set_yticks(range(len(ok))); ax.set_yticklabels(ok.english, fontsize=7); ax.invert_yaxis()
ax.axvline(0, color="k", lw=0.5)
ax.set_xlabel(f"correlation of monthly waste with monthly tyre output (n = {len(prod)} months)", fontsize=8)
for k, v in COL.items():
    ax.barh([np.nan], [np.nan], color=v, label=k)
ax.legend(fontsize=7, frameon=False, loc="lower right")
fig.tight_layout(); fig.savefig(HERE / "fig_corr_by_category.png", dpi=200)

# ---- data overview --------------------------------------------------------------------------------
cont = ok.sort_values("mean_t_per_month", ascending=False).iloc[0].category
def zero_share_after_start(c):                              # months without waste after the first record
    x = W[c][W[c].ne(0).idxmax():]
    return (x == 0).mean()
Z = pd.Series({c: zero_share_after_start(c) for c in W})
inter = (W.mean()[(Z > 0.3) & (Z < 0.85)]).idxmax()
fig, (a1, a2) = plt.subplots(2, 1, figsize=(7, 4.4), sharex=True)
# values are shown as an index (mean of the plotted period = 100) so that plant volumes are not disclosed
hz = W[haz].sum(axis=1)
a1.plot(W.index, 100 * hz / hz.mean(), color="#c0392b", lw=1.2)
a1.set_ylabel("hazardous-type waste\nindex, mean = 100", fontsize=8, color="#c0392b")
b = a1.twinx(); b.plot(prod.index, 100 * prod / prod.mean(), color="#2c3e50", lw=1.2, ls="--")
b.set_ylabel("tyre output\nindex, mean = 100", fontsize=8, color="#2c3e50")
a1.set_title("(a) monthly totals; output is recorded from 2023 only", fontsize=8, loc="left")
xc, xi = W[cont][W[cont].ne(0).idxmax():], W[inter][W[inter].ne(0).idxmax():]
a2.plot(xc.index, 100 * xc / xc.mean(), color="#2c3e50", lw=1.1, label=f"continuous: {EN.get(cont, cont)}")
a2.bar(xi.index, 100 * xi / xi[xi > 0].mean(), width=20, color="#c0392b", alpha=0.7,
       label=f"intermittent: {EN.get(inter, inter)} ({(xi == 0).mean():.0%} of months zero)")
a2.set_ylabel("index, mean = 100", fontsize=8); a2.legend(fontsize=7, frameon=False)
a2.set_title("(b) two of the 31 categories", fontsize=8, loc="left")
fig.tight_layout(); fig.savefig(HERE / "fig_data_overview.png", dpi=200)
