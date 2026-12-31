# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""
Net electricity generation from hard coal, lignite and natural gas per country
and year from Eurostat (TWh), for ``--observed-power-2025`` of
run_rolling_msr.py.

- gas: monthly net generation (nrg_cb_pem, G3000), summed over the year
- coal, lignite: monthly net generation from coal and manufactured gases
  (nrg_cb_pem, C0000), split by the annual gross production (nrg_bal_peh, GEP)
  of hard coal, lignite and manufactured gases (left out: the model has no
  power plants for them). Where the monthly value is confidential (FR), the
  annual gross production.

Standalone (not a Snakemake rule):

    python scripts/retrieve_eurostat_fossil_power.py \
        data/fossil_power_eurostat_2025.csv 2025 AT BE BG ...

Countries without data for the year (CH, GB, NO) are left out.
"""

import sys

import pandas as pd
from retrieve_eurostat_district_heat import TO_EUROSTAT, get

SOLID = "C0000X0350-0370"  # solid fossil fuels, lignite included
LIGNITE = "C0220"
MANUFACTURED = "C0350-0370"


def split_coal(net: pd.Series, gross: pd.DataFrame) -> pd.DataFrame:
    """Hard coal and lignite shares (by gross production) of the net
    generation from coal and manufactured gases; gross where net is missing."""
    total = gross[SOLID] + gross[MANUFACTURED]
    factor = (net.reindex(gross.index) / total.where(total > 0)).fillna(1.0)
    return pd.DataFrame(
        {
            "coal": (gross[SOLID] - gross[LIGNITE]).clip(lower=0) * factor,
            "lignite": gross[LIGNITE] * factor,
        }
    )


if __name__ == "__main__":
    out, year, countries = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
    common = {"geo": [TO_EUROSTAT.get(c, c) for c in countries], "unit": ["GWH"]}
    monthly = get(
        "nrg_cb_pem",
        {**common, "sinceTimePeriod": [f"{year}-01"], "siec": ["C0000", "G3000"]},
    )
    monthly = monthly[monthly.year == year]
    by = monthly.groupby(["country", "siec"]).gwh
    net = by.sum().where(by.count() == 12).unstack() / 1e3
    annual = get(
        "nrg_bal_peh",
        {
            **common,
            "sinceTimePeriod": [str(year)],
            "nrg_bal": ["GEP"],
            "siec": [SOLID, LIGNITE, MANUFACTURED],
        },
    )
    annual = annual[annual.year == year]
    gross = annual.pivot_table(index="country", columns="siec", values="gwh") / 1e3
    data = split_coal(net["C0000"], gross.fillna(0.0)).join(net["G3000"].rename("gas"))
    data = data.dropna()
    with open(out, "w", newline="") as f:
        f.write(
            f"# Net electricity generation {year}, TWh. Eurostat nrg_cb_pem (monthly, net; "
            "coal and manufactured gases C0000, natural gas G3000),\n"
            "# coal split into hard coal and lignite (without manufactured gases) by "
            "nrg_bal_peh (gross electricity production GEP).\n"
            f"# Retrieved {pd.Timestamp.now():%Y-%m-%d} by "
            "scripts/retrieve_eurostat_fossil_power.py. "
            f"No data: {', '.join(sorted(set(countries) - set(data.index))) or '-'}\n"
        )
        data.round(3).to_csv(f, index_label="country", lineterminator="\n")
    print(data.round(1).to_string())
