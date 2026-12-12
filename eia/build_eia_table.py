"""Harmonise the solid-waste tables collected from tyre-plant EIA / acceptance documents
and compare them with the Plant plant ledger.

Inputs : <slice>/records.csv for the eight search slices (see SLICES)
         ../plant_data/plant_monthly_ledger.csv   (plant ledger, kg per month)
Outputs: harmonised_records.csv      every record + harmonised waste group
         plant_blocks.csv            the whole-plant block chosen for each plant + denominator
         plant_group_intensity.csv   kg waste per t (plant x waste group)
         plant_vs_eia.csv            Plant ledger vs Plant EIA table vs other plants, by group

Denominators are NOT all the same quantity (tyre mass, raw-material input, rubber use, final
compound). The column `denominator_type` says which one; several are scaled by me and flagged.

Run:  python3 build_eia_table.py
"""
from pathlib import Path
import re
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SLICES = ("foreign", "shandong", "domestic_other",                      # round 1
          "dongying2", "domestic2", "disclosure", "overseas", "ocr",     # round 2
          "jiangsu")                                                    # round 3: Jiangsu disclosure system
R = pd.concat([pd.read_csv(HERE / d / "records.csv", encoding="utf-8-sig").assign(slice=d)
               for d in SLICES], ignore_index=True)
_pl = HERE.parent / "plant_data" / "plant_eia_records.csv"   # study plant EIA rows, withheld for anonymity
if _pl.exists():
    R = pd.concat([R, pd.read_csv(_pl, encoding="utf-8-sig").assign(slice="foreign")], ignore_index=True)
R.to_csv(HERE / "all_records_raw.csv", index=False, encoding="utf-8-sig")
R["name"] = R.waste_name_raw.astype(str).str.replace(r"\s+", "", regex=True)

# ---- harmonised waste groups: first matching rule wins --------------------------------
RULES = [
    ("total_row",        r"合计|汇总|[öÖ]sszesen|TỔNG|^Total|^TOTAL|total$"),
    ("boiler_ash",       r"煤灰|煤渣|炉渣|炉灰|石膏|粉煤灰|灰渣|石灰石|消石灰|硝石灰|脱硝|脱硫"),
    ("domestic",         r"生活垃圾|厨余|餐厨|动植物油"),
    ("process_lumped",   r"生产固废|工艺固废|边角料|下脚料$|轮胎及部件|可再生|其[他它](一般)?工业固体废物|废旧物资|工业垃圾"),
    ("lamps",            r"灯管"),
    ("batteries",        r"电瓶|电池"),
    ("oily_rags",        r"抹布|手套|擦布|含油废物|沾染废弃物|沾有化学品"),
    ("containers",       r"桶|试剂瓶|空瓶|空容器|化学小[药料]包装袋|小料袋|包装材料（化学品）"),
    ("filter_media",     r"活性[炭碳]|过滤|滤筒|滤芯|沸石|催化剂|分子筛|滤网|布袋|滤袋|膜片|反渗透|除雾器|"
                         r"离子交换树脂|吸附介质|蓄热陶瓷|过滤器|黏土"),
    ("sludge",           r"污泥|底泥|沉淀物|栅渣|含泥|蒸发结晶"),
    ("waste_oil",        r"矿物油|润滑油|机油|液压油|废油|油泥|油渣|污油|橡胶油|软化油|含油|浮油|芳烃油|润滑剂|皂化液"),
    ("chemicals",        r"化学小料|试剂|废液|药品|药尘|隔离剂|喷涂液|防着液|树脂|溶剂|混合物B|油漆|硫磺|甘油|"
                         r"废酸|危险化学品|涂胶废料|促进剂|配料废料|实验室|化学品"),
    ("bladder",          r"胶囊|气囊"),
    ("scrap_tyres",      r"轮胎|次品|不合格|残次品|子午胎|工程胎|废胎(?!面)|品胎|外胎|成胎|钢胎|车胎|工贸胎|切割胎"),
    ("packaging",        r"包装|托盘|木|纸|塑料|打包带|炭黑袋|太空包|离型|隔离膜|渣盘|炭黑盘|传送带|静音棉"),
    ("cord_steel",       r"帘布|帘线|钢丝|钢帘|钢圈|垫布|衬布|铁丝|毛毛丝|纺织|帆布"),
    ("metal",            r"钢铁|废铁|金属|钢砂|除铁器|链条|模块链|切削丝"),
    ("carbon_black_dust", r"炭黑|碳黑|粉尘|除尘|粉末|粉料|含尘|玻璃|棕丝"),
    ("rubber_scrap",     r"橡胶|胶料|胶边|胶片|胎面|子口|胶毛|混炼胶|胎胚|废胶|胶条|试胶|垃圾胶|试验胶"),
]


def group(name):
    for g, pat in RULES:
        if re.search(pat, name):
            return g
    return "other"


# European plants: group by the six-digit European Waste Catalogue code instead of the name
EWC6 = {"070299": "rubber_scrap", "070213": "packaging", "070211": "sludge", "070212": "sludge", "160103": "scrap_tyres",
        "160117": "metal", "150110": "containers", "150111": "containers", "200101": "packaging", "200138": "packaging",
        "200139": "packaging", "200140": "metal", "200108": "domestic", "200125": "domestic", "200121": "lamps",
        "200133": "batteries", "200134": "batteries", "191202": "metal"}
EWC4 = {"0702": "chemicals", "1501": "packaging", "1502": "oily_rags", "1704": "metal", "1201": "metal", "2003": "domestic",
        "0402": "cord_steel", "1908": "sludge", "1909": "sludge", "0613": "carbon_black_dust", "1606": "batteries",
        "1001": "boiler_ash", "1605": "chemicals", "1607": "chemicals", "1406": "chemicals", "1101": "chemicals"}


def group_row(r):
    g = group(r["name"])
    code = re.sub(r"[\s\*]", "", str(r.hw_code))
    if r["slice"] == "overseas" and g != "total_row" and re.fullmatch(r"\d{6}", code):
        if code in EWC6:
            return EWC6[code]
        if code[:2] == "13":
            return "waste_oil"
        if code[:2] == "08":
            return "chemicals"
        return EWC4.get(code[:4], "other")
    return g


R["group"] = R.apply(group_row, axis=1)
R.drop(columns="name").to_csv(HERE / "harmonised_records.csv", index=False, encoding="utf-8-sig")

# ---- one whole-plant block per plant, with a tonnage denominator -----------------------
# (company keyword, project keyword, doc_year, scope, basis, denominator t/a, type, note)
BLOCKS = [
    ("Study plant", "STUDY_PLANT", "STUDY_PLANT_PROJECT", 2024, "existing", "measured_actual", 153019,
     "tyre output", "2022 ledger table; denominator = 2023 output from the plant ledger (2022 not available)"),
    ("Wanli Conghua", "万力", "三期工程年产600万条", 2023, "existing", "unclear", 251211,
     "tyre mass (design)", "2400 x 10^4 tyres"),
    ("Guizhou Tyre", "贵州轮胎", "130万条实心", 2024, "existing", "measured_actual", 588390 * 766.0245 / 910.74,
     "tyre mass (scaled by me)", "design mass of phases 1-3 x (2023 actual tyres / design tyres); lumps process waste"),
    ("Toyo Zhangjiagang", "恒达盛东洋", "技术改造", 2026, "existing", "unclear", 15499,
     "tyre mass (design)", "200 x 10^4 tyres"),
    ("Yokohama Qiantang (new)", "优科豪马（杭州", "钱塘", 2024, "whole_plant_after_project", "design_estimate", 149394,
     "final compound (design)", "not tyre mass; tyre mass would be larger"),
    ("Huasheng Guangrao (TBR)", "华盛橡胶有限", "全厂", 2024, "existing", "measured_actual", 178389.3 * 380 / 320,
     "raw materials (scaled by me)", "raw materials of the 320 x 10^4 project x 380/320"),
    ("Hongsheng Guangrao (PCR)", "宏盛", "一期,现阶段", 2024, "existing", "measured_actual", 24723.5 * 2,
     "rubber use (scaled by me)", "phase-2 rubber use for 600 x 10^4 tyres x 2; denominator smaller than tyre mass"),
    ("Qilun Guangrao", "齐轮", "全厂", 2021, "existing", "measured_actual", 32449.5 + 16773.9 + 26290 + 25870,
     "raw materials (summed by me)", "sum of the listed raw materials of 4 projects; values look rounded"),
    ("Kaitong Dongying (OTR)", "凯通", "12万套", 2021, "existing", "measured_actual", 10520,
     "raw materials", "2020 ledger"),
    ("Chaoyang Hangzhou (TBR)", "朝阳", "65万套", 2021, "existing", "design_estimate", 280000,
     "mixed compound (design)", "EIA values of the existing plant"),
    # ---- round 2 ----
    ("Triangle Weihai Lingang (TBR)", "临港", "145万条", 2022, "existing", "unclear", 279081.8,
     "tyre mass (material balance)", "existing-plant table looks capacity-scaled, probably not a ledger"),
    ("Aeolus Jiaozuo", "风神", "产品结构调整", 2026, "whole_plant_after_project", "design_estimate", 205310,
     "tyre mass of the EXISTING plant (design)", "after-project mass not published, so intensity is overstated"),
    ("Cheng Shin Xiamen (bias, 2-wheel)", "厦门正新橡胶工业", "应急预案", 2021, "existing", "unclear",
     59153 + 30517 + 10862 + 6793 + 6760 + 3153 + 2240 + 1891 + 1284 + 1149,
     "raw materials (summed by me)", "ten listed materials; bicycle/motorcycle/agricultural bias tyres"),
    ("Triangle Huasheng Weihai", "华盛轮胎", "润滑油", 2026, "existing", "measured_actual", 76066,
     "rubber use", "class totals only; denominator smaller than tyre mass"),
    ("Linglong Guangxi", "广西玲珑", "11万套", 2023, "existing", "unclear", 248978.92,
     "raw materials (summed by agent)", "amounts implausibly small; cites the discharge permit, not a ledger"),
    ("Hankook Racalmas (HU)", "Hankook", "", 2023, "existing", "measured_actual", 172412,
     "tyre capacity (permit)", "2023 annual waste return; actual output not stated"),
    ("Bridgestone Basauri (ES)", "Bridgestone Hispania", "", 2009, "existing", "design_estimate", 110500,
     "tyre capacity (permit)", "operator-declared estimates in the permit"),
    ("Bridgestone Basauri (ES)", "Bridgestone Hispania", "", 2024, "existing", "design_estimate", 62459,
     "tyre capacity (permit)", "operator-declared estimates in the permit"),
]
for _y in (2020, 2021, 2022, 2023, 2024):
    BLOCKS.append(("Apollo Gyongyoshalasz (HU)", "Apollo", "tényleges", _y, "existing", "measured_actual", 114816,
                   "tyre capacity (permit)", "annual actuals; plant was ramping up, so true intensity is higher"))
for _y in (2022, 2023, 2024, 2025):
    BLOCKS.append(("Wanli Conghua", "万力", "", _y, "existing", "measured_actual", 251211,
                   "tyre mass (design)", "disclosure annual report; no boiler/domestic lines; design mass of 2400 x 10^4 tyres"))
    BLOCKS.append(("Guizhou Tyre", "贵州轮胎", "", _y, "existing", "measured_actual", 588390 * 766.0245 / 910.74,
                   "tyre mass (scaled by me)", "disclosure annual report; same denominator as the EIA block (2023 output)"))
rows, blocks = [], []
for plant, ck, pk, yr, sc, ba, den, dtype, note in BLOCKS:
    m = (R.company.str.contains(ck, regex=False) & R.project_name.str.contains(pk, regex=False)
         & (R.doc_year == yr) & (R.scope == sc) & (R.basis == ba) & R.amount_t_per_year.notna())
    disclosure = dtype and "disclosure" in note
    m &= (R.slice == "disclosure") if disclosure else (R.slice != "disclosure")
    b = R[m]
    if plant == "Wanli Conghua" and not disclosure:   # hazardous + general + domestic of the built plant only
        b = b[~b.note.astype(str).str.contains("在建|合计")]
    if plant.startswith("Apollo"):          # second table breaks 07 02 99 down again: double counting
        b = b[~b.page_or_table.astype(str).str.contains("p72")]
    if b.group.ne("total_row").sum() <= 2:  # only class totals printed: keep them as one unallocated amount
        b = b.assign(group=b.group.replace("total_row", "unallocated_total"))
    assert len(b), plant
    blocks.append(dict(plant=plant, block=f"{plant} | {yr} | {'disclosure' if disclosure else sc}", doc_year=yr, scope=sc, basis=ba, rows=len(b), waste_t=b[b.group != "total_row"].amount_t_per_year.sum(),
                       denominator_t=round(den), denominator_type=dtype, note=note))
    g = b.groupby("group").amount_t_per_year.sum()
    for k, v in g.items():
        rows.append(dict(plant=plant, block=blocks[-1]["block"], group=k, t_per_year=v, kg_per_t=1000 * v / den))
I = pd.DataFrame(rows)
I.pivot(index="group", columns="block", values="kg_per_t").round(3).to_csv(
    HERE / "block_group_intensity.csv", encoding="utf-8-sig")
# one column per plant: mean over that plant's blocks (years / documents), so no plant counts twice
W = I.groupby(["group", "plant"]).kg_per_t.sum().unstack()          # placeholder shape
nb = I.groupby("plant").block.nunique()
W = I.groupby(["group", "plant"]).kg_per_t.sum().unstack().div(nb, axis=1)
W.round(3).to_csv(HERE / "plant_group_intensity.csv", encoding="utf-8-sig")

# ---- Plant ledger in the same groups ----------------------------------------------------
LEDGER = {"Mixedunrecycle": "domestic", "食堂油脂": "domestic", "报废炭黑": "carbon_black_dust", "废金属": "metal",
          "IBC油桶": "containers", "喷涂液桶": "containers", "化学品瓶子": "containers", "化学小药袋": "containers",
          "白炭黑托盘": "packaging", "塑料托盘": "packaging", "炭黑袋": "packaging", "纸盒": "packaging",
          "塑料皮": "packaging", "废胶合板": "packaging", "废木材": "packaging", "捆扎带": "packaging",
          "塑料瓶子": "packaging", "泡沫板": "packaging", "木托盘": "packaging", "报废隔板": "packaging",
          "报废海绵": "packaging", "废矿物油": "waste_oil", "混合化学小料": "chemicals", "隔离剂": "chemicals",
          "喷涂液": "chemicals", "树脂": "chemicals", "混合物B": "chemicals", "污泥": "sludge",
          "活性炭": "filter_media", "报废炭黑滤芯": "filter_media", "废铅蓄电池": "batteries"}
L = pd.read_csv(HERE.parent / "plant_data" / "plant_monthly_ledger.csv")
L["group"] = L["类别"].map(LEDGER)
assert L.group.notna().all(), L[L.group.isna()]["类别"].unique()
prod = L.drop_duplicates("ym").groupby("年")["产量"].sum() / 1000          # t
led = {}
for y in (2023, 2024):
    led[y] = L[L["年"] == y].groupby("group")["产生量kg"].sum() / prod[y]    # kg/t
led = pd.concat(led, axis=1).mean(axis=1)

others = W.drop(columns="Study plant")
out = pd.DataFrame({
    "plant_ledger_2023_24_kg_per_t": led,
    "plant_eia_table_2022_kg_per_t": W["Study plant"],
    "other_plants_n": others.notna().sum(axis=1),
    "other_plants_median": others.median(axis=1),
    "other_plants_min": others.min(axis=1),
    "other_plants_max": others.max(axis=1),
}).drop(index=["total_row", "unallocated_total"], errors="ignore")
out["in_ledger"] = out.plant_ledger_2023_24_kg_per_t.notna()
out.round(3).sort_values("plant_eia_table_2022_kg_per_t", ascending=False).to_csv(
    HERE / "plant_vs_eia.csv", encoding="utf-8-sig")

pd.set_option("display.width", 220)
print(len(R), "records;", R.company.nunique(), "company names")
print("unmapped ('other') share of tonnage in the chosen blocks:", round(I[I.group == "other"].t_per_year.sum() / I[I.group != "total_row"].t_per_year.sum(), 3))

print("\nPlant ledger vs EIA table vs other plants\n",
      out.round(2).sort_values("plant_eia_table_2022_kg_per_t", ascending=False).to_string())
tb = I[~I.group.isin(["boiler_ash", "total_row"])].groupby("block").kg_per_t.sum()
B = pd.DataFrame(blocks).set_index("block")
B["kg_per_t_excl_boiler_ash"] = tb.round(1)
B.round(1).to_csv(HERE / "plant_blocks.csv", encoding="utf-8-sig")
print("\ntotal excluding boiler ash, kg/t:\n", tb.round(1).to_string())
tot = W.drop(index=["boiler_ash", "total_row"], errors="ignore").sum()
print("\nper plant (mean of its blocks):\n", tot.round(1).sort_values().to_string())
