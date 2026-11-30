# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""
Installed gas capacity per country from the ENTSO-E Transparency Platform.

Installed capacity per production type (document A68, production type B04
"Fossil Gas") at the start of ``year``, as reference for
``existing_capacities.gas_calibration`` (scripts/add_existing_baseyear.py,
calibrate_existing_gas). Countries without data are listed in the log and left
out of the file, so their gas fleet stays as in the power plant list.

Standalone (not a Snakemake rule); the API token is read from the environment
variable ENTSOE_API_KEY only:

    python scripts/retrieve_entsoe_gas_capacity.py 2025 \
        data/existing_capacities/gas_entsoe_2025.csv AT BE BG ...
"""

import logging
import os
import sys

import pandas as pd
from entsoe import EntsoePandasClient
from entsoe.exceptions import NoMatchingDataError

logger = logging.getLogger(__name__)

FOSSIL_GAS = "B04"


def installed_gas_mw(client: EntsoePandasClient, country: str, year: int) -> float:
    start = pd.Timestamp(f"{year}-01-01", tz="Europe/Brussels")
    end = pd.Timestamp(f"{year}-12-31", tz="Europe/Brussels")
    df = client.query_installed_generation_capacity(
        country, start=start, end=end, psr_type=FOSSIL_GAS
    )
    return float(df.iloc[0].sum())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    year, out, countries = int(sys.argv[1]), sys.argv[2], sys.argv[3:]
    client = EntsoePandasClient(api_key=os.environ["ENTSOE_API_KEY"])
    rows, missing = [], []
    for country in countries:
        try:
            mw = installed_gas_mw(client, country, year)
        except NoMatchingDataError:
            missing.append(country)
            continue
        rows.append({"country": country, "gas_mw": round(mw, 1)})
        logger.info(f"{country}: {mw / 1e3:.1f} GW")
    if missing:
        logger.warning(f"No ENTSO-E gas capacity for {year}: {missing}")
    header = (
        f"# Installed capacity of fossil gas (ENTSO-E Transparency Platform, A68/B04) "
        f"at the start of {year}, MW. Retrieved {pd.Timestamp.now():%Y-%m-%d} "
        f"by scripts/retrieve_entsoe_gas_capacity.py. No data: {', '.join(missing) or '-'}\n"
    )
    with open(out, "w") as f:
        f.write(header)
        pd.DataFrame(rows).to_csv(f, index=False)
