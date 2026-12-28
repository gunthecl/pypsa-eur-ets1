# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""
Process CO2 emissions not covered by the industry sector ratios, per country
and year, from the national inventories (Eurostat env_air_gge, Mt CO2), for
``industry.additional_process_emissions`` (prepare_sector_network.py,
add_additional_process_emissions).

Categories (CRF codes):
    lime        2A2 lime production
    chemicals   2B5 carbide, 2B6 titanium dioxide, 2B7 soda ash
    ferroalloys 2C2 ferroalloys production

2B10 "other chemical industry" is left out: it can hold emissions the model
already covers, e.g. in the Netherlands (RIVM NID 2025, section 4.3) the
combustion of chemical waste gas moved there from 1A2c and hydrogen/CO
production from natural gas.

Standalone (not a Snakemake rule):

    python scripts/retrieve_eurostat_process_emissions.py \
        data/industry/additional_process_emissions.csv AT BE BG ...

Eurostat has no data for the UK after 2020: GB comes from the UK inventory
(DESNZ, final UK greenhouse gas emissions 1990-2024, datasets by source,
territorial CO2; categories that do not occur in the UK are 0). Countries
without data are listed in the file header and left out.
"""

import json
import sys
import urllib.request

import pandas as pd

URL = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/env_air_gge"
CATEGORIES = {
    "lime": ["CRF2A2"],
    "chemicals": ["CRF2B5", "CRF2B6", "CRF2B7"],
    "ferroalloys": ["CRF2C2"],
}
TO_EUROSTAT = {"GR": "EL", "GB": "UK"}
UK_INVENTORY = (
    "https://assets.publishing.service.gov.uk/media/69ca3ef3471d520038d0f819/"
    "final-greenhouse-gas-emissions-2024-by-source-datasets.xlsx"
)


def fetch_uk(since: int, categories: dict = CATEGORIES) -> pd.DataFrame:
    """GB rows from the UK inventory (territorial CO2, Mt), per category and year."""
    df = pd.read_excel(UK_INVENTORY, sheet_name="UK_by_source")
    df = df[(df.GHG == "CO2") & (df["Included in UK territorial total"] == "Yes")]
    df = df[df.Year >= since]
    rows = []
    for category, codes in categories.items():
        crt = ["".join(c.removeprefix("CRF")) for c in codes]
        sel = df[df["CRT category"].astype(str).isin(crt)]
        mt = sel.groupby("Year")["Emissions (MtCO2e)"].sum()
        for year in sorted(df.Year.unique()):
            rows.append(
                {
                    "country": "GB",
                    "category": category,
                    "year": int(year),
                    "mt": float(mt.get(year, 0.0)),
                }
            )
    return pd.DataFrame(rows)


def fetch(
    countries: list[str], since: int, categories: dict = CATEGORIES
) -> pd.DataFrame:
    geo = [TO_EUROSTAT.get(c, c) for c in countries]
    crf = [c for codes in categories.values() for c in codes]
    query = "&".join(
        [
            "format=JSON",
            "lang=EN",
            "unit=MIO_T",
            "airpol=CO2",
            f"sinceTimePeriod={since}",
        ]
        + [f"geo={g}" for g in geo]
        + [f"src_crf={c}" for c in crf]
    )
    with urllib.request.urlopen(f"{URL}?{query}", timeout=120) as response:
        js = json.load(response)
    dims, sizes = js["id"], js["size"]
    labels = {
        d: {i: k for k, i in js["dimension"][d]["category"]["index"].items()}
        for d in dims
    }
    rows = []
    for flat, value in js["value"].items():
        i, idx = int(flat), {}
        for d, s in zip(reversed(dims), reversed(sizes)):
            idx[d] = labels[d][i % s]
            i //= s
        rows.append({**idx, "mt": value})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    out, countries = sys.argv[1], sys.argv[2:]
    df = fetch(countries, since=2015)
    df["country"] = df.geo.replace({v: k for k, v in TO_EUROSTAT.items()})
    category = {code: cat for cat, codes in CATEGORIES.items() for code in codes}
    df["category"] = df.src_crf.map(category)
    df = (
        df.groupby(["country", "category", "time"], as_index=False)
        .mt.sum()
        .rename(columns={"time": "year"})
    )
    df["year"] = df.year.astype(int)
    if "GB" in countries:
        df = pd.concat(
            [df[df.country != "GB"], fetch_uk(since=2015)], ignore_index=True
        )
    missing = sorted(set(countries) - set(df.country))
    with open(out, "w", newline="") as f:
        f.write(
            "# Process CO2 emissions not covered by the industry sector ratios, Mt/yr, "
            "Eurostat env_air_gge (national inventories; GB: DESNZ final UK GHG emissions "
            "1990-2024 by source): lime 2A2; chemicals 2B5, 2B6, 2B7; ferroalloys "
            f"2C2. Retrieved {pd.Timestamp.now():%Y-%m-%d} by "
            f"scripts/retrieve_eurostat_process_emissions.py. No data: {', '.join(missing) or '-'}\n"
        )
        df.round(4).to_csv(f, index=False)
    print(
        df[df.year == df.year.max()]
        .pivot_table(index="country", columns="category", values="mt")
        .round(2)
    )
