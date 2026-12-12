# Data sources

Catalogue of every data source used in the project, with what was taken from it, how it was cleaned and which analysis uses it. The full list of documents and files with links is `data_sources_full.csv` (600 rows; documents that would identify the study plant are withheld); the counts below are in `summary_counts.csv`. Both are rebuilt by `python3 build_catalog.py`.

## 1. Overview

| ID | Source | Public? | Unit of observation | Size used | Used in |
| --- | --- | --- | --- | --- | --- |
| H | Study plant monthly waste ledger | No (confidential) | category × month | 31 categories, 66 months (2020-01 to 2025-06), 2,046 rows; tyre output for 29 months (2023-01 to 2025-05) | Scripts 03, 05–07, 09, 11, 12 |
| A | Tyre-company sustainability, ESG and annual reports | Yes | company or plant × year × waste class (kg/t) | 15 companies, 271 records (290 extracted, 19 excluded) | Scripts 01–04: public intensity model and study plant prior |
| B | Environmental impact assessments, acceptance reports, environmental disclosure reports, permits | Yes | plant × document × waste category (t/a) | 142 public documents plus the study plant's own EIA (withheld), 2,756 waste rows; 18 plants (31 data blocks) with a whole-plant intensity | `eia/build_eia_table.py`, script 10: scope check |
| C | National waste registers by facility and waste code | Yes | facility × year × waste code (t) | 75 tyre plants, 3,463 category-year samples | Script 09: annual category model |
| D | Facility-total pollutant and waste registers | Yes | facility × year (total) | about 3,700 facility-years | Script 08 (appendix only) |
| E | Official emission-factor manual and literature | Yes | coefficient | MEE (2021) manual for the rubber products industry | Reference value only |

## 2. Study plant ledger (H)

- Content: monthly quantity (kg) for 31 waste categories: packaging and containers, maintenance and utility residues (oil, sludge, filters, carbon black), hazardous chemicals, and canteen and general refuse.
- 22 categories are recorded in almost every month; 9 are intermittent.
- Tyre output is recorded only from 2023-01 to 2025-05.
- Not covered: process scrap (rubber, cord fabric, bead, tread, bladders, rejected tyres). This was established by comparison with the plant's own public EIA report (2024), whose existing-plant table is based on the 2022 ledger and matches the eight hazardous categories of this ledger. That report is not listed here because it would identify the plant.
- The ledger comes from a tyre plant in East China and is confidential. It is not included in this repository, and neither are any outputs that contain its values.

## 3. Company reports (A)

| Company | Region | Scope | Report years used | Records used | Excluded | Documents |
| --- | --- | --- | --- | --- | --- | --- |
| Apollo Tyres | India | group | 2024–2025 | 4 | 0 | 10 |
| Balkrishna Industries (BKT) | India | group | 2022–2026 | 5 | 0 | 5 |
| Brisa Bridgestone Sabancı | Turkey | group / plant | 2012–2024 | 39 | 0 | 5 |
| CEAT | India | group | 2023–2026 | 4 | 0 | 5 |
| Cheng Shin Rubber (Maxxis) | Taiwan (group) | group | 2014–2025 | 73 | 0 | 13 |
| Hankook Tire & Technology | Korea (group) | group | 2017–2025 | 9 | 0 | 3 |
| JK Tyre & Industries | India | group | 2022–2026 | 5 | 0 | 3 |
| Kenda Rubber Industrial | Taiwan | group | 2019–2021 | 3 | 0 | 4 |
| Kumho Tire | Korea | group | 2019–2023 | 12 | 0 | 3 |
| MRF | India | group | 2024–2026 | 3 | 0 | 3 |
| Michelin | France (group) | group | 2010–2023 | 14 | 5 | 13 |
| Nankang Rubber Tire | Taiwan | plant | 2019–2025 | 13 | 3 | 5 |
| Nexen Tire | Korea | group | 2022–2024 | 6 | 0 | 1 |
| Nokian Tyres | Finland | plant | 1996–2022 | 55 | 9 | 12 |
| Pirelli | Italy (group) | group | 2010–2025 | 26 | 0 | 12 |
| Continental | Germany (group) | group | — | 0 | 2 | — |

Document types: sustainability and ESG reports, annual reports, Indian Business Responsibility and Sustainability Reports (BRSR), Michelin universal registration documents, Nokian EMAS environmental statements.

Preparation:

- Each record converted to kg of waste per tonne of tyres produced; where a report gave waste and production separately, the intensity was computed.
- Waste classes kept: hazardous, non-hazardous, total, domestic.

Exclusions (19 records, `model/exclusions.csv`):

| Records | Company and years | Reason |
| --- | --- | --- |
| 9 | Nokian, Dayton plant, 2020–2022 | Plant start-up years (ramp-up) |
| 5 | Michelin, 2005–2009 | Different denominator (kg per tonne of total production) |
| 3 | Nankang, 2015–2017 | Production basis differs from later years |
| 2 | Continental, 2010 and 2012 | Only two years; whole group including non-tyre business |

## 4. EIA, disclosure and permit documents (B)

| Group | Documents | Main sources |
| --- | --- | --- |
| Study plant (withheld) and foreign-owned plants in China | 3 + 15 | Acceptance reports, environmental disclosure pages, local environmental agency pages |
| Shandong, Dongying cluster | 32 | Dongying environmental protection industry association, company websites |
| Other Chinese provinces | 21 | Company websites, consultancy and testing-lab websites, city agency notices |
| Chinese environmental disclosure systems (annual reports) | 55 | Provincial systems of Zhejiang, Guizhou, Heilongjiang, Hubei, Guangdong, Jiangsu |
| Outside China | 15 | Hungarian permit decisions, Spanish environmental permits, Czech EIA portal, Nokian EMAS, Vietnamese permits, Indian consents |
| OCR of scanned documents | 4 | Already-downloaded scans |

Preparation:

- Waste names mapped to common waste groups by keyword rules (Chinese names) or by six-digit European waste code.
- For each document the scope (existing plant, project increment, plant after project) and basis (measured, design estimate, unclear) were recorded.
- Whole-plant intensity computed only where a tonnage denominator was found; the denominator type (tyre mass, raw materials, rubber use, permitted capacity) is recorded for each plant.
- Four plants with rounded or implausibly low figures are flagged and excluded from the comparison.
- Used only for orders of magnitude and for checking what the study plant ledger covers, not as training labels.

## 5. Waste registers by facility and waste code (C)

| Register | Country | Tyre plants | Samples | Target years | Quantity reported | Link |
| --- | --- | --- | --- | --- | --- | --- |
| IBAMA RAPP, solid waste by generator | Brazil | 24 | 1,503 | 2015–2025 | Generated | https://dadosabertos.ibama.gov.br/dados/RAPP/residuoSolidosGerador/relatorio.csv |
| PRTR-España, waste transfers | Spain | 7 | 1,178 | 2010–2024 | Transferred off site | https://prtr-es.es/Informes/descargasResiduos.aspx |
| SEPA, generated waste (national and local registers) | Serbia | 4 | 334 | 2014–2024 | Generated | https://data.gov.rs (datasets "Generisan otpad NRIZ / LRIZ") |
| US EPA RCRAInfo e-Manifest | USA | 30 | 170 | 2022–2025 | Shipped (hazardous only) | https://rcrapublic.epa.gov/rcra-public-export/?outputType=CSV |
| Géorisques IREP | France | 2 | 144 | 2006–2025 | Generated | https://files.georisques.fr/irep/ |
| Permit decisions quoting yearly returns | Hungary | 2 | 85 | 2021–2024 | Generated | https://kormanyhivatalok.hu |
| RETC SINADER and SIDREP | Chile | 1 | 29 | 2023–2025 | Generated | https://datosretc.mma.gob.cl |
| Environmental disclosure annual reports | China | 5 | 20 | 2025 | Generated | Provincial disclosure systems |

Preparation:

- Kept new-tyre plants only; other rubber-product plants used only in one control run.
- Removed Brazilian years before 2012 (totals two to three times later levels), lines flagged as unit errors, total and sub-total lines, and the partial year 2018 of e-Manifest.
- Each facility × waste-code series divided by its own mean of the previous three years; a sample needs three consecutive prior years.
- Waste codes mapped to the same waste groups as source B.
- The US Biennial Report (odd years only) and Japanese prefecture reports (mostly one or two years per plant) were collected but cannot form three-year sequences, so they are not used.

## 6. Facility-total registers (D, appendix)

| Register | Content | Link |
| --- | --- | --- |
| US EPA Toxics Release Inventory | Production-related waste of listed chemicals, tyre plants, with production ratio | https://www.epa.gov/toxics-release-inventory-tri-program/tri-basic-data-files-calendar-years-1987-present |
| Japan PRTR | Listed chemicals transferred off site, rubber-product plants, with employees | https://www.env.go.jp/chemi/prtr/kaiji/kaiji2.html |
| Chile RETC SINADER | Non-hazardous waste totals, rubber establishments | https://datosretc.mma.gob.cl/dataset/residuos |
| EEA Industrial Reporting Database (E-PRTR) | Hazardous and non-hazardous waste transferred off site, tyre plants | https://www.eea.europa.eu/en/datahub |

Canada NPRI and Australia NPI were downloaded but not used.

## 7. Reference values (E)

- Ministry of Ecology and Environment of China (2021), emission-source accounting manual, industrial sources, 291 rubber products industry: tyre manufacturing general industrial solid waste 5.00 kg/t and hazardous waste 2.00 kg/t of raw rubber.
- Twelve English and 38 Chinese papers and theses on tyre-plant defects and waste were reviewed; none gives category-level plant waste quantities, so none is used as data.

## 8. Known limitations of the data

- Denominators differ between sources (tyre mass, raw materials, rubber use, permitted capacity), so intensities are compared as orders of magnitude only.
- Hazardous-waste definitions differ between countries.
- Spain and the US report waste transferred or shipped, not generated.
- Values from public documents were extracted automatically and spot-checked (5–7 values per source), not checked line by line.
- Data that would explain monthly fluctuations (maintenance and transfer dates, process- or batch-level records, process-scrap ledger) are internal to the plant and not available from any public source searched.
