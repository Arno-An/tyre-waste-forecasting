"""Step 10 - figure for the "scope" argument: why the public prior and the plant ledger disagree.

Left : Plant plant, total waste intensity (kg per t of tyres) from three sources
         - public-data model prior (script 03; hazardous 3.0 + domestic 2.4 + general 49.6)
         - the monthly ledger used in this project (2023-2024)
         - the whole-plant table in the plant's own 2024 EIA report (2022 ledger), split into
           categories that are in the project ledger and process scrap that is not
Right: whole-plant intensity of other tyre plants from EIA / disclosure / permit documents
       (one point per document or year; boiler ash excluded)

Inputs : ../eia/plant_vs_eia.csv, ../eia/plant_blocks.csv   (made by ../eia/build_eia_table.py)
Output : fig_scope.png, scope_summary.csv

Denominators differ between plants (tyre mass, raw materials, rubber use, permitted capacity),
so the right panel compares orders of magnitude only.

Run:  python3 10_fig_scope.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
EIA = HERE.parent / "eia"
PRIOR = {"hazardous": 3.0, "domestic": 2.4, "general industrial": 49.6}   # script 03, kg/t
# plants whose figures look estimated or implausibly low (see ../eia/README.md)
DOUBTFUL = ["Linglong Guangxi", "Qilun Guangrao", "Huasheng Guangrao (TBR)", "Triangle Weihai Lingang (TBR)"]

h = pd.read_csv(EIA / "plant_vs_eia.csv", encoding="utf-8-sig", index_col=0)
ledger = h.plant_ledger_2023_24_kg_per_t.sum()
eia_in = h.loc[h.in_ledger, "plant_eia_table_2022_kg_per_t"].sum()
eia_out = h.loc[~h.in_ledger, "plant_eia_table_2022_kg_per_t"].sum()
prior = sum(PRIOR.values())

b = pd.read_csv(EIA / "plant_blocks.csv", encoding="utf-8-sig")
b = b[~b.plant.str.startswith("Study plant")].rename(columns={"kg_per_t_excl_boiler_ash": "kgt"})
b["kind"] = np.where(b.plant.isin(DOUBTFUL), "doubtful", np.where(b.basis == "measured_actual", "measured", "estimate"))
order = b.groupby("plant").kgt.mean().sort_values().index.tolist()
ok = b[b.kind != "doubtful"].groupby("plant").kgt.mean()

pd.DataFrame({"quantity": ["public prior (model)", "project ledger 2023-24", "EIA table 2022, categories in ledger",
                           "EIA table 2022, process scrap not in ledger", "EIA table 2022, total",
                           "other plants, median (doubtful excluded)", "other plants, min", "other plants, max",
                           "other plants, n"],
              "kg_per_t": [prior, ledger, eia_in, eia_out, eia_in + eia_out, ok.median(), ok.min(), ok.max(), len(ok)]}
             ).round(1).to_csv(HERE / "scope_summary.csv", index=False)
print(f"Plant: public prior {prior:.1f}, ledger {ledger:.1f}, EIA table {eia_in + eia_out:.1f} "
      f"(in ledger {eia_in:.1f} + not in ledger {eia_out:.1f}) kg/t")
print(f"other plants (doubtful excluded): n = {len(ok)}, median {ok.median():.1f}, range {ok.min():.1f}-{ok.max():.1f} kg/t")

fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.2, 4.2), gridspec_kw=dict(width_ratios=[1, 1.5]))
a1.bar(0, prior, color="#bbbbbb", width=0.6)
a1.bar(1, ledger, color="#2c3e50", width=0.6)
a1.bar(2, eia_in, color="#2c3e50", width=0.6, label="categories in the project ledger")
a1.bar(2, eia_out, bottom=eia_in, color="#c0392b", width=0.6, label="process scrap, not in the ledger")
for x, v in zip(range(3), [prior, ledger, eia_in + eia_out]):
    a1.text(x, v + 1, f"{v:.1f}", ha="center", fontsize=8)
a1.set_xticks(range(3))
a1.set_xticklabels(["public-data\nmodel", "project ledger\n2023-24", "plant EIA table\n(2022, whole plant)"], fontsize=8)
a1.set_ylabel("waste intensity, kg per t of tyres", fontsize=8)
a1.set_title("Study plant", fontsize=9); a1.legend(fontsize=7, frameon=False, loc="upper center")
a1.set_ylim(0, prior * 1.25)

style = {"measured": dict(marker="o", color="#2c3e50"), "estimate": dict(marker="s", color="#888888"),
         "doubtful": dict(marker="x", color="#c0392b")}
label = {"measured": "measured (ledger / annual return)", "estimate": "design or permit estimate, or unclear",
         "doubtful": "doubtful (round or implausibly low figures)"}
for k, g in b.groupby("kind"):
    a2.scatter(g.kgt, [order.index(p) for p in g.plant], s=22, label=label[k], zorder=3, **style[k])
a2.axvline(eia_in + eia_out, color="#c0392b", lw=1, ls="--", zorder=1)
a2.text(eia_in + eia_out + 0.8, len(order) + 0.9, "study plant, whole plant", color="#c0392b", fontsize=7, va="top")
a2.axvline(ledger, color="#2c3e50", lw=1, ls=":", zorder=1)
a2.text(ledger + 0.8, len(order) + 0.9, "study plant, ledger", color="#2c3e50", fontsize=7, va="top")
a2.set_yticks(range(len(order))); a2.set_yticklabels(order, fontsize=7)
a2.set_ylim(-0.7, len(order) + 1.1)
a2.set_xlabel("whole-plant waste intensity, kg per t (denominators differ, see text)", fontsize=8)
a2.set_title("Other tyre plants (EIA, disclosure and permit documents)", fontsize=9)
a2.legend(fontsize=7, frameon=True, framealpha=0.9, edgecolor="none", loc="lower right"); a2.grid(axis="x", lw=0.3)
fig.tight_layout(); fig.savefig(HERE / "fig_scope.png", dpi=200)
