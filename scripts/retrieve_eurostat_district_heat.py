# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""
District heating statistics per country and year from Eurostat (TWh), for
``existing_capacities.district_heat_statistics`` and
``sector.district_heating.statistics``:

- consumption: final consumption of derived heat (nrg_bal_c, H8000) by
  households and commercial/public services (``households_services``) and
  industry (``industry``), and distribution losses (``losses``)
- chp / heat_only: gross heat production of CHP and heat-only plants (main
  activity + autoproducer; nrg_bal_peh) by fuel

Fuels: gas (G3000), coal (solid fossil fuels without lignite, manufactured
gases, peat), lignite (C0220), oil (O4000XBIO), biomass (bioenergy without
renewable municipal waste and biogases), biogas (R5300; counted as biomass
unless existing_capacities.existing_biogas is set, see
add_existing_baseyear.read_district_heat_statistics), waste (municipal and
industrial waste, renewable and non-renewable), waste_fossil (its non-renewable part), heat_pump (ambient
heat and electricity), other (geothermal, solar thermal, nuclear heat, other).

Standalone (not a Snakemake rule):

    python scripts/retrieve_eurostat_district_heat.py \
        data/existing_capacities/district_heat_eurostat.csv AT BE BG ...

Eurostat has UK data up to 2019 (used for GB) and none for CH, which comes from
data/existing_capacities/district_heat_supplement.csv (BFE). The functions use
each country's latest year. Countries without data are listed in the file
header and left out.
"""

import json
import sys
import urllib.request

import pandas as pd

BASE = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/"
TO_EUROSTAT = {"GR": "EL", "GB": "UK"}
# national statistics of countries Eurostat does not cover (CH: BFE), same columns
SUPPLEMENT = "data/existing_capacities/district_heat_supplement.csv"
FUELS = {
    "gas": ["G3000"],
    "coal": ["C0000X0350-0370", "C0350-0370", "P1000"],
    "lignite": ["C0220"],
    "oil": ["O4000XBIO"],
    "biomass": ["BIOE"],
    "biogas": ["R5300"],
    "waste": ["W6100_6220", "W6210"],
    "waste_fossil": ["W6100_6220"],
    "heat_pump": ["RA600", "E7000"],
    "other": ["RA200", "RA410", "N900H", "X9900"],
}
PLANTS = {"chp": ["GHP_MAPCHP", "GHP_APCHP"], "heat_only": ["GHP_MAPH", "GHP_APH"]}
CONSUMPTION = {
    "households_services": ["FC_OTH_HH_E", "FC_OTH_CP_E"],
    "industry": ["FC_IND_E"],
    "losses": ["DL"],
}


def get(dataset: str, filters: dict) -> pd.DataFrame:
    query = "&".join(
        ["format=JSON", "lang=EN"]
        + [f"{k}={v}" for k, vs in filters.items() for v in vs]
    )
    with urllib.request.urlopen(f"{BASE}{dataset}?{query}", timeout=180) as response:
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
        rows.append({**idx, "gwh": value})
    df = pd.DataFrame(rows)
    df["country"] = df.geo.replace({v: k for k, v in TO_EUROSTAT.items()})
    df["year"] = df.time.str[:4].astype(int)  # also monthly data (2025-06)
    return df


if __name__ == "__main__":
    out, countries = sys.argv[1], sys.argv[2:]
    geo = [TO_EUROSTAT.get(c, c) for c in countries]
    since = ["2015"]
    frames = []

    peh = get(
        "nrg_bal_peh",
        {
            "geo": geo,
            "unit": ["GWH"],
            "sinceTimePeriod": since,
            "nrg_bal": [b for bs in PLANTS.values() for b in bs],
            "siec": sorted({c for cs in FUELS.values() for c in cs}),
        },
    )
    for item, balances in PLANTS.items():
        sel = peh[peh.nrg_bal.isin(balances)]
        for fuel, codes in FUELS.items():
            twh = sel[sel.siec.isin(codes)].groupby(["country", "year"]).gwh.sum() / 1e3
            if fuel == "coal":  # solid fossil fuels include lignite
                lignite = (
                    sel[sel.siec == "C0220"].groupby(["country", "year"]).gwh.sum()
                    / 1e3
                )
                twh = twh.sub(lignite, fill_value=0).clip(lower=0)
            if fuel == "biomass":  # bioenergy includes renewable waste and biogases
                other = sel[sel.siec.isin(["W6210", "R5300"])]
                other = other.groupby(["country", "year"]).gwh.sum() / 1e3
                twh = twh.sub(other, fill_value=0).clip(lower=0)
            frames.append(twh.rename("twh").reset_index().assign(item=item, fuel=fuel))

    fc = get(
        "nrg_bal_c",
        {
            "geo": geo,
            "unit": ["GWH"],
            "sinceTimePeriod": since,
            "siec": ["H8000"],
            "nrg_bal": [b for bs in CONSUMPTION.values() for b in bs],
        },
    )
    for item, balances in CONSUMPTION.items():
        twh = fc[fc.nrg_bal.isin(balances)].groupby(["country", "year"]).gwh.sum() / 1e3
        frames.append(
            twh.rename("twh").reset_index().assign(item="consumption", fuel=item)
        )

    supplement = pd.read_csv(SUPPLEMENT, comment="#")
    frames.append(supplement[~supplement.country.isin(fc.country.unique())])
    data = pd.concat(frames)[["country", "item", "fuel", "year", "twh"]]
    data = data.sort_values(["country", "item", "fuel", "year"])
    missing = sorted(set(countries) - set(data.country))
    with open(out, "w", newline="") as f:
        f.write(
            "# District heating statistics, TWh, Eurostat: item consumption (nrg_bal_c, "
            "derived heat H8000: households_services = FC_OTH_HH_E + FC_OTH_CP_E, industry = "
            "FC_IND_E, losses = DL); items chp / heat_only (nrg_bal_peh, gross heat production, "
            "main activity + autoproducer) by fuel. Retrieved "
            f"{pd.Timestamp.now():%Y-%m-%d} by scripts/retrieve_eurostat_district_heat.py. "
            f"No data: {', '.join(missing) or '-'}\n"
        )
        data.round(3).to_csv(f, index=False)
    latest = data[data.year == data.year.max()]
    print(
        latest.pivot_table(index="country", columns=["item", "fuel"], values="twh")
        .round(1)
        .T.to_string()
    )
