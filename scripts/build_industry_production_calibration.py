# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""
Real production of the endogenous industry products in the calibration year
(Mt/yr), for ``industry.production_calibration`` (prepare_sector_network.py,
production_share): per country where a source exists, and the EU27 total.

- steel: crude steel per country, EUROFER "European Steel in Figures 2025"
  (table "crude steel output per country", 2024); EU27 total incl. "others"
- cement: per country from the clinker process CO2 of the national
  inventories (CRF 2A1; Eurostat env_air_gge, GB: DESNZ), latest reported
  year up to the calibration year, / 0.525 tCO2/t clinker / 0.74 t clinker/t
  cement (the model's clinker ratio). Countries reporting 0 produce none.
- ammonia: EU27 total from PRODCOM (DS-059359, 20151075, t N x 17/14), split
  over the countries by their ammonia process CO2 (CRF 2B1); non-EU27
  countries with the same t NH3 per t CO2
- hvc: EU27 total from PRODCOM (ethylene 20141130, propylene 20141140,
  butadiene 20141160/65, aromatics 20141223/25/43/45/47)
- methanol: EU27 total from PRODCOM (20142210)

The model splits the rest (EU27 total minus the listed countries) over the
other EU27 countries by capacity; countries without any value produce at the
average utilisation of the listed ones.

Standalone (not a Snakemake rule):

    python scripts/build_industry_production_calibration.py \
        data/industry/production_calibration.csv AT BE BG ...
"""

import sys

import pandas as pd

from scripts.retrieve_eurostat_process_emissions import TO_EUROSTAT, fetch, fetch_uk

YEAR = 2024
EU27 = [
    "AT", "BE", "BG", "CY", "CZ", "DE", "DK", "EE", "ES", "FI", "FR", "GR", "HR", "HU",
    "IE", "IT", "LT", "LU", "LV", "MT", "NL", "PL", "PT", "RO", "SE", "SI", "SK",
]  # fmt: skip

# EUROFER, European Steel in Figures 2025, crude steel output per country, 2024, kt
EUROFER_STEEL_KT = {
    "AT": 7130, "BE": 7135, "BG": 450, "HR": 153, "CZ": 2548, "FI": 3664, "FR": 10753,
    "DE": 37234, "GR": 1336, "HU": 232, "IT": 20007, "LU": 1825, "NL": 6395, "PL": 7113,
    "RO": 1364, "SK": 3866, "SI": 598, "ES": 11832, "SE": 4002,
}  # fmt: skip
EUROFER_STEEL_EU27_KT = 129586  # incl. "others" 1948 kt

# PRODCOM DS-059359 (Eurostat Comext), EU27_2020, 2024, retrieved 2026-11-17, Mt
PRODCOM_EU27 = {
    "hvc": 11.64 + 10.04 + 2.28 + (5.04 + 1.08 + 0.17 + 0.70 + 0.80),
    "ammonia": 9.49 * 17 / 14,  # t N -> t NH3
    "methanol": 1.20,
}
CO2_PER_CLINKER = 0.525  # t CO2 / t clinker (process emissions, CRF 2A1)
CLINKER_RATIO = 0.74  # t clinker / t cement, as CLINKER_PER_CEMENT (prepare_sector_network)
CATEGORIES = {"cement": ["CRF2A1"], "ammonia": ["CRF2B1"]}


def latest(df: pd.DataFrame) -> pd.Series:
    """Latest reported value up to YEAR per country (Mt CO2)."""
    df = df[(df.year <= YEAR) & df.mt.notna()]
    return df.sort_values("year").groupby("country").mt.last()


if __name__ == "__main__":
    out, countries = sys.argv[1], sys.argv[2:]
    co2 = fetch(countries, since=YEAR - 5, categories=CATEGORIES)
    co2["country"] = co2.geo.replace({v: k for k, v in TO_EUROSTAT.items()})
    category = {c: cat for cat, codes in CATEGORIES.items() for c in codes}
    co2["category"] = co2.src_crf.map(category)
    co2["year"] = co2.time.astype(int)
    if "GB" in countries:
        co2 = pd.concat(
            [co2[co2.country != "GB"], fetch_uk(since=YEAR - 5, categories=CATEGORIES)],
            ignore_index=True,
        )

    rows = []

    def add(product, country, mt, source):
        rows.append({"product": product, "country": country, "year": YEAR, "mt": mt, "source": source})

    for c, kt in EUROFER_STEEL_KT.items():
        add("steel", c, kt / 1e3, "EUROFER ESIF 2025")
    add("steel", "EU27", EUROFER_STEEL_EU27_KT / 1e3, "EUROFER ESIF 2025")

    clinker = latest(co2[co2.category == "cement"]) / CO2_PER_CLINKER
    for c, mt in (clinker / CLINKER_RATIO).items():
        add("cement", c, mt, "inventory CRF 2A1 / 0.525 / 0.74")

    nh3_co2 = latest(co2[co2.category == "ammonia"])
    eu_co2 = nh3_co2[nh3_co2.index.isin(EU27)].sum()
    nh3_per_co2 = PRODCOM_EU27["ammonia"] / eu_co2
    for c, mt in (nh3_co2 * nh3_per_co2).items():
        add("ammonia", c, mt, "PRODCOM EU27 total split by inventory CRF 2B1")
    add("ammonia", "EU27", PRODCOM_EU27["ammonia"], "PRODCOM DS-059359 20151075")
    add("hvc", "EU27", PRODCOM_EU27["hvc"], "PRODCOM DS-059359 ethylene, propylene, butadiene, aromatics")
    add("methanol", "EU27", PRODCOM_EU27["methanol"], "PRODCOM DS-059359 20142210")

    df = pd.DataFrame(rows)
    df = df[df.country.isin(countries + ["EU27"])]
    with open(out, "w", newline="") as f:
        f.write(
            f"# Industry production {YEAR}, Mt/yr, for industry.production_calibration. "
            f"Built {pd.Timestamp.now():%Y-%m-%d} by scripts/build_industry_production_calibration.py "
            "(EUROFER ESIF 2025; national inventories CRF 2A1/2B1 via Eurostat env_air_gge, "
            "GB via DESNZ; PRODCOM DS-059359 EU27 totals)\n"
        )
        df.round(4).to_csv(f, index=False)
    print(df.pivot_table(index="country", columns="product", values="mt").round(2).to_string())
