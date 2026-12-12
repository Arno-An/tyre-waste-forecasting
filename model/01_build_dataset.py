"""Step 1 - build the modelling table from the public intensity records.

Input : ../public_data/intensity_table_kg_per_t.csv  (one row = entity x year x waste type)
Output: public_model_table.csv  (cleaned rows + features), exclusions.csv (dropped rows + reason)

Run:  python3 01_build_dataset.py
"""
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "public_data" / "intensity_table_kg_per_t.csv"

df = pd.read_csv(SRC)
df["entity"] = df["company"] + " | " + df["site"]


# ---- region of each reporting entity (assigned by hand from company / site names) ----
def region(row):
    c, s = row["company"], row["site"]
    if "Nokian" in c:
        return {"Nokia plant": "Europe", "Vsevolozhsk plant": "Russia", "Dayton plant": "US"}[s]
    if "Cheng Shin" in c:
        if "Mainland" in s:
            return "China"
        if "Taiwan" in s:
            return "Taiwan"
        return "Asia_mixed"
    if "Nankang" in c:
        return "China" if "Zhangjiagang" in s else "Taiwan"
    if "Kenda" in c:
        return "Taiwan"
    if "Brisa" in c:
        return "Turkey"
    if "Kumho" in c:
        return "Korea" if "Domestic" in s else "Global"
    if "Nexen" in c:
        return "Korea"
    if c.split()[0] in ("Apollo", "Balkrishna", "CEAT", "JK", "MRF"):
        return "India"
    return "Global"  # Michelin, Pirelli, Continental, Hankook (multi-country groups)


df["region"] = df.apply(region, axis=1)

# ---- fix: Brisa 2018-2024 hazardous / non-hazardous intensities -------------------
# The printed per-class intensities contain typos (e.g. 0.0207 and 0.5478 t/t while the
# printed total is 0.045 / 0.0614). Re-derive the class intensity as
#   class share of absolute waste (t)  x  printed total intensity.
raw = pd.read_csv(HERE.parent / "public_data" / "round2_corporate" / "records.csv", encoding="utf-8-sig")
b = raw[(raw.company.str.contains("Brisa")) & (raw.site.str.contains("Aksaray plants")) & (raw.metric == "waste")]
haz = b[b.category_name.str.startswith("Tehlikeli")].groupby("year").value.last()
non = b[b.category_name.str.startswith("Tehlikesiz")].groupby("year").value.last()
share = (haz / (haz + non)).dropna()
m = df.company.str.contains("Brisa") & df.site.str.contains("Aksaray plants")
tot = df[m & (df.type == "total")].set_index("year").int_kg_per_t
for y in share.index:
    if y in tot.index:
        df.loc[m & (df.year == y) & (df.type == "hazardous"), ["int_kg_per_t", "how"]] = [
            round(share[y] * tot[y], 2), "derived: class share x reported total intensity"]
        df.loc[m & (df.year == y) & (df.type == "nonhazardous"), ["int_kg_per_t", "how"]] = [
            round((1 - share[y]) * tot[y], 2), "derived: class share x reported total intensity"]

# ---- exclusions (kept in a separate file so nothing disappears silently) ----------
reason = pd.Series("", index=df.index)
reason[(df.company.str.contains("Nokian")) & (df.site == "Dayton plant")] = "plant start-up years (ramp-up)"
reason[(df.company.str.contains("Nankang")) & (df.site.str.contains("Xinfeng")) & (df.year <= 2017)] = \
    "production basis differs from later years"
reason[(df.company == "Michelin") & (df.year < 2010)] = "different denominator (kg/t total production)"
reason[(df.company.str.contains("Continental"))] = "only 2 years, whole group incl. non-tyre business"
df["exclude_reason"] = reason
df[reason != ""].to_csv(HERE / "exclusions.csv", index=False)
df = df[reason == ""].copy()

# ---- features --------------------------------------------------------------------
df["is_site"] = (df["scope"] == "site").astype(int)
df["log_prod_t"] = np.log10(df["prod_t"].where(df["prod_t"] > 0))  # NaN when production not published
df["y"] = np.log1p(df["int_kg_per_t"])                              # target: log(1 + kg/t)

cols = ["company", "site", "entity", "region", "scope", "is_site", "year", "type",
        "int_kg_per_t", "y", "log_prod_t", "prod_t", "how", "basis"]
df = df[cols].sort_values(["type", "company", "site", "year"])
df.to_csv(HERE / "public_model_table.csv", index=False)

print("rows kept:", len(df), "| excluded:", int((reason != "").sum()))
print(df.groupby("type").agg(rows=("y", "size"), companies=("company", "nunique"),
                             entities=("entity", "nunique"), site_rows=("is_site", "sum"),
                             median_kg_per_t=("int_kg_per_t", "median")).round(2))
print(df.groupby(["type", "region"]).size().unstack(fill_value=0))
