# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""
Build specific energy consumption by carrier and industries and by country,
that interpolates between the current average energy consumption (from
2015-2020) and the ideal future best-in-class consumption.

Description
-------

The `config["industry"]["sector_ratios_fraction_future"]` parameter determines the progress towards the future best-in-class consumption.
For each bus, the following industry subcategories

- Electric arc
- DRI + Electric arc
- Integrated steelworks
- HVC
- HVC (mechanical recycling)
- HVC (chemical recycling)
- Ammonia
- Chlorine
- Methanol
- Other chemicals
- Pharmaceutical products etc.
- Cement
- Ceramics & other NMM
- Glass production
- Pulp production
- Paper production
- Printing and media reproduction
- Food, beverages and tobacco
- Alumina production
- Aluminium - primary production
- Aluminium - secondary production
- Other non-ferrous metals
- Transport equipment
- Machinery equipment
- Textiles and leather
- Wood and wood products
- Other Industrial Sectors

with the following carriers are considered:

- elec
- coal
- coke
- biomass
- methane
- hydrogen
- heat
- naphtha
- process emission
- process emission from feedstock
- (ammonia)

Unit of the output file is MWh/t.

With `sector.industry_heat` extra rows hold the process heat per temperature band
and today's fuel ("heat100-200 methane" etc., useful heat in MWh/t), see
`split_industry_heat`.
"""

import logging

import numpy as np
import pandas as pd

from scripts._helpers import configure_logging, set_scenario_config
from scripts.definitions.industry_heat import BOILER_BANDS
from scripts.prepare_sector_network import get

logger = logging.getLogger(__name__)

HEAT_FUELS = ["coke", "methane", "naphtha", "biomass"]


def split_industry_heat(
    today: pd.DataFrame, future: pd.DataFrame, shares: pd.DataFrame, options: dict
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Take the process heat of the bands in ``options["technologies"]`` out of
    the sector ratios of one country.

    The useful heat per tonne (today's fuel x boiler efficiency; bought-in heat
    stays) is constant over time. The future ratios supply it with biomass, else
    electricity, else methane or hydrogen: these inputs are removed there.

    Returns today's and the future ratios without this heat, and the useful heat
    with "<band> <fuel>" as index; all in MWh/t with sectors as columns.
    """
    today, future = today.copy(), future.copy()
    sectors = shares.index.intersection(today.columns).difference(
        options["exclude_sectors"]
    )
    fuels = today.loc[HEAT_FUELS, sectors].clip(lower=0)
    if "Other industrial sectors" in sectors:
        # diesel of construction and mining machinery, no heat
        fuels.loc["naphtha", "Other industrial sectors"] = 0.0

    efficiency = pd.Series(options["existing_efficiency"])
    heat = {}
    for band in options["technologies"]:
        fuel = fuels * shares.loc[sectors, band]
        today.loc[HEAT_FUELS, sectors] -= fuel
        useful = fuel.mul(efficiency, axis=0) if band in BOILER_BANDS else fuel
        heat.update({f"{band} {f}": useful.loc[f] for f in HEAT_FUELS})
    heat = pd.DataFrame(heat).T.reindex(columns=today.columns, fill_value=0.0)

    useful = heat[sectors].sum()
    biomass = (useful / efficiency["biomass"]).clip(upper=future.loc["biomass", sectors])
    additional = (future.loc["elec"] - today.loc["elec"])[sectors].clip(lower=0)
    rest = useful - biomass * efficiency["biomass"]
    elec = rest.clip(lower=0, upper=additional)
    future.loc["biomass", sectors] -= biomass
    future.loc["elec", sectors] -= elec
    # the rest where the future ratios keep fuels (alumina: methane)
    rest = rest - elec
    for fuel in [f for f in ["methane", "hydrogen"] if f in future.index]:
        used = rest.clip(lower=0, upper=future.loc[fuel, sectors])
        future.loc[fuel, sectors] -= used
        rest -= used

    return today, future, heat


def build_industry_sector_ratios_intermediate():
    # in TWh/a
    demand = pd.read_csv(
        snakemake.input.industrial_energy_demand_per_country_today,
        header=[0, 1],
        index_col=0,
    )

    # in Mt/a
    production = (
        pd.read_csv(snakemake.input.industrial_production_per_country, index_col=0)
        / 1e3
    ).stack()
    production.index.names = [None, None]

    # in MWh/t
    future_sector_ratios = pd.read_csv(
        snakemake.input.industry_sector_ratios, index_col=0
    )

    today_sector_ratios = demand.div(production, axis=1).replace([np.inf, -np.inf], 0)

    today_sector_ratios.dropna(how="all", axis=1, inplace=True)

    rename = {
        "waste": "biomass",
        "electricity": "elec",
        "solid": "coke",
        "gas": "methane",
        "other": "biomass",
        "liquid": "naphtha",
    }
    today_sector_ratios = today_sector_ratios.rename(rename).groupby(level=0).sum()

    other = "Other basic chemicals"
    if other in production.index.get_level_values(1):
        # today's useful heat electrified, as the future ratios of "Other
        # chemicals" (efficiency of fuel boilers 0.93, electric boilers 0.99)
        average = demand.xs(other, axis=1, level=1).sum(axis=1) / production.xs(
            other, level=1
        ).sum()
        fuels = average[["gas", "solid", "biomass", "waste"]].sum()
        future_sector_ratios[other] = 0.0
        future_sector_ratios.loc["elec", other] = (
            average["electricity"] + (0.93 * fuels + average["heat"]) / 0.99
        )

    fraction_future = get(params["sector_ratios_fraction_future"], year)

    industry_heat = snakemake.params.industry_heat
    if industry_heat["enable"]:
        shares = pd.read_csv(
            snakemake.input.heat_temperature_shares, index_col=0, comment="#"
        )

    intermediate_sector_ratios = {}
    for ct, group in today_sector_ratios.T.groupby(level=0):
        today_sector_ratios_ct = group.droplevel(0).T.reindex_like(future_sector_ratios)
        missing_mask = today_sector_ratios_ct.isna().all()
        today_sector_ratios_ct.loc[:, missing_mask] = future_sector_ratios.loc[
            :, missing_mask
        ]
        today_sector_ratios_ct.loc[:, ~missing_mask] = today_sector_ratios_ct.loc[
            :, ~missing_mask
        ].fillna(future_sector_ratios)
        future_sector_ratios_ct = future_sector_ratios
        heat = None
        if industry_heat["enable"]:
            # without statistics today's ratios are the future ones: no split
            with_statistics = shares[~shares.index.isin(missing_mask.index[missing_mask])]
            today_sector_ratios_ct, future_sector_ratios_ct, heat = split_industry_heat(
                today_sector_ratios_ct, future_sector_ratios, with_statistics, industry_heat
            )
        ratios = (
            today_sector_ratios_ct * (1 - fraction_future)
            + future_sector_ratios_ct * fraction_future
        )
        intermediate_sector_ratios[ct] = pd.concat([ratios, heat])

    intermediate_sector_ratios = pd.concat(intermediate_sector_ratios, axis=1)

    intermediate_sector_ratios.to_csv(snakemake.output.industry_sector_ratios)


if __name__ == "__main__":
    if "snakemake" not in globals():
        from scripts._helpers import mock_snakemake

        snakemake = mock_snakemake(
            "build_industry_sector_ratios_intermediate",
            horizon="2030",
        )
    configure_logging(snakemake)
    set_scenario_config(snakemake)

    year = int(snakemake.wildcards.horizon)

    params = snakemake.params.industry

    build_industry_sector_ratios_intermediate()
