"""Build a complete list of the data sources behind the project, with links.

Output: data_sources_full.csv  - one row per source document or dataset file
        summary_counts.csv     - the numbers quoted in DATA_SOURCES.md
Run   : python3 build_catalog.py   (from this folder)
"""
from pathlib import Path
import pandas as pd

H = Path(__file__).resolve().parent
P = H.parent
rows = []

# A. company reports (intensity model, scripts 01-04)
model = pd.read_csv(P / "model" / "public_model_table.csv")
excl = pd.read_csv(P / "model" / "exclusions.csv")
keys = set(model.company) | set(excl.company)
rec = pd.concat([pd.read_csv(f, low_memory=False, encoding="utf-8-sig").assign(folder=f.parent.name)
                 for f in (P / "public_data").glob("*/records.csv")], ignore_index=True)
rec = rec[rec.company.isin(keys) & rec.folder.isin(["europe_us", "japan_korea", "round2_corporate", "emas", "china"])]
for (co, url), g in rec.groupby(["company", "source_url"]):
    rows.append(dict(group="A company reports", used_in="scripts 01-04 (public intensity model)", source=co,
                     title="; ".join(sorted(set(map(str, g.source_type))))[:200], url=url,
                     years=f"{int(g.year.min())}-{int(g.year.max())}" if g.year.notna().any() else "", rows=len(g)))

# B. EIA reports, acceptance reports, disclosure reports, permits (scope check, eia/build_eia_table.py, script 10)
for d in ["foreign", "shandong", "domestic_other", "dongying2", "domestic2", "disclosure", "overseas", "jiangsu", "ocr"]:
    s = pd.read_csv(P / "eia" / d / "sources.csv", encoding="utf-8-sig")
    for r in s.itertuples():
        rows.append(dict(group="B EIA / disclosure / permit documents", used_in="eia/build_eia_table.py, script 10 (scope check)",
                         source=f"eia/{d}", title=r.title, url=r.url, years=getattr(r, "year", ""),
                         rows=getattr(r, "waste_rows_extracted", "")))

# C. facility x year x waste-code registers (script 09)
for d in ["eu_registers", "open_registers", "fr_irep", "cn_disclosure"]:
    s = pd.read_csv(P / "panels" / d / "sources.csv", encoding="utf-8-sig")
    for r in s.itertuples():
        rows.append(dict(group="C waste registers by facility and waste code", used_in="script 09 (annual category model)",
                         source=f"panels/{d}", title=r.title, url=r.url, years="", rows=r.rows))

# D. facility-total registers (script 08, appendix)
c = pd.read_csv(P / "open_datasets" / "catalog.csv")
for r in c.itertuples():
    rows.append(dict(group="D facility-total registers", used_in="script 08 (appendix)" if r.dataset_id in
                     ("us_epa_tri", "jp_prtr", "cl_retc_sinader") else "downloaded, not used",
                     source=r.dataset_id, title=r.name, url=r.url, years="", rows=r.n_rows))
rows.append(dict(group="D facility-total registers", used_in="script 08 (appendix)", source="eu_eprtr",
                 title="EEA Industrial Reporting Database (E-PRTR off-site waste transfers), tyre plants",
                 url="https://www.eea.europa.eu/en/datahub", years="2007-2024",
                 rows=len(pd.read_csv(P / "public_data" / "round2_eprtr" / "plant_year_wide.csv"))))

# E. official coefficients and literature
for f, grp in [(P / "literature_cn" / "sources.csv", "E literature (Chinese)"), (P / "literature_en" / "sources.csv", "E literature (English)")]:
    s = pd.read_csv(f, encoding="utf-8-sig")
    s = s.rename(columns={"题录": "citation", "年份": "year", "链接": "doi_or_url"})
    for r in s.itertuples():
        rows.append(dict(group=grp, used_in="reference coefficients (MEE 2021)" if str(r.source_id).startswith("MEE") else "background only",
                         source=r.source_id, title=r.citation, url=r.doi_or_url, years=r.year, rows=""))

D = pd.DataFrame(rows)
D.to_csv(H / "data_sources_full.csv", index=False, encoding="utf-8-sig")
print(D.groupby(["group", "used_in"]).size().to_string())

# numbers for the summary
L = pd.read_csv(P / "plant_data" / "plant_monthly_ledger.csv")
eia = pd.read_csv(P / "eia" / "harmonised_records.csv", encoding="utf-8-sig", low_memory=False)
blocks = pd.read_csv(P / "eia" / "plant_blocks.csv", encoding="utf-8-sig")
cat = pd.read_csv(P / "model" / "cat_table.csv", encoding="utf-8-sig", low_memory=False)
pub = cat[(cat.set != "PLANT") & cat.tyre]
S = {
    "ledger rows": len(L), "ledger categories": L["类别"].nunique(), "ledger months": L.ym.nunique(),
    "ledger first month": L.ym.min(), "ledger last month": L.ym.max(),
    "months with output": L.drop_duplicates("ym")["产量"].notna().sum(),
    "company records extracted": len(model) + len(excl), "company records used": len(model),
    "company records excluded": len(excl), "companies used": model.company.nunique(),
    "EIA-type documents": int((D.group == "B EIA / disclosure / permit documents").sum()),
    "EIA-type waste rows": len(eia), "EIA-type company names": eia.company.nunique(),
    "plants with whole-plant intensity": blocks.plant.nunique(), "intensity blocks": len(blocks),
    "register tyre-plant samples (script 09)": len(pub), "register tyre plants (script 09)": pub.fid.nunique(),
}
for s, g in pub.groupby("set"):
    S[f"script 09 {s}: plants / samples / target years"] = f"{g.fid.nunique()} / {len(g)} / {g.year.min()}-{g.year.max()}"
pd.Series(S).to_csv(H / "summary_counts.csv", header=["value"])
print(pd.Series(S).to_string())
