# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""
Prepares brownfield data from previous planning horizon.
"""

import logging

import numpy as np
import pandas as pd
import pypsa
import xarray as xr

from scripts._helpers import (
    get_snapshots,
)
from scripts.add_electricity import flatten
from scripts.add_existing_baseyear import add_build_year_to_new_assets

logger = logging.getLogger(__name__)

# fixed steel capacity scaled down to demand (reduce_capacities); the EAF
# plants are carrier "EAF" (before: "DRI-EAF", which matched no carrier, so
# only BF-BOF was scaled)
STEEL_CARRIERS = ["BF-BOF", "EAF"]
idx = pd.IndexSlice


def add_brownfield(
    n,
    n_p,
    year,
    h2_retrofit=False,
    h2_retrofit_capacity_per_ch4=None,
    capacity_threshold=None,
    capacity_threshold_industry=None,
):
    """
    Add brownfield capacity from previous network.

    Parameters
    ----------
    n : pypsa.Network
        Network to add brownfield to
    n_p : pypsa.Network
        Previous network to get brownfield from
    year : int
        Planning year
    h2_retrofit : bool
        Whether to allow hydrogen pipeline retrofitting
    h2_retrofit_capacity_per_ch4 : float
        Ratio of hydrogen to methane capacity for pipeline retrofitting
    capacity_threshold : float
        Threshold for removing assets with low capacity
    capacity_threshold_industry : float
        Threshold for removing endogenous industry plants (steel, cement,
        steam crackers) with low capacity
    """
    logger.info(f"Preparing brownfield for the year {year}")

    # electric transmission grid set optimised capacities of previous as minimum
    if n_p.lines.empty and not n.lines.empty:
        # previous horizon was solved as a transport model (lines as links,
        # electricity.transmission_model: transport)
        n.lines.s_nom_min = n_p.links.p_nom_opt.reindex(n.lines.index)
    else:
        n.lines.s_nom_min = n_p.lines.s_nom_opt
    # Clamp s_nom_max to be at least s_nom_min to prevent solver infeasibility
    # from floating-point differences between s_nom_opt and s_nom_max
    n.lines.s_nom_max = n.lines.s_nom_max.clip(lower=n.lines.s_nom_min)
    dc_i = n.links[n.links.carrier == "DC"].index
    n.links.loc[dc_i, "p_nom_min"] = n_p.links.loc[dc_i, "p_nom_opt"]
    n.links.loc[dc_i, "p_nom_max"] = n.links.loc[dc_i, "p_nom_max"].clip(
        lower=n.links.loc[dc_i, "p_nom_min"]
    )

    for c in n_p.components[["Link", "Generator", "Store"]]:
        if c.static.empty:
            continue
        attr = "e" if c.name == "Store" else "p"

        # first, remove generators, links and stores that track
        # CO2 or global EU values since these are already in n
        n_p.remove(c.name, c.static.index[c.static.lifetime == np.inf])

        # remove assets whose build_year + lifetime <= year
        n_p.remove(
            c.name, c.static.index[c.static.build_year + c.static.lifetime <= year]
        )

        # remove assets if their optimized nominal capacity is lower than a threshold
        # since CHP heat Link is proportional to CHP electric Link, make sure threshold is compatible
        chp_heat = c.static.index[
            (
                c.static[f"{attr}_nom_extendable"]
                & c.static.index.str.contains("urban central")
            )
            & c.static.index.str.contains("CHP")
            & c.static.index.str.contains("heat")
        ]

        steel_processes = c.static.index[
            c.static[f"{attr}_nom_extendable"]
            & (
                c.static.index.str.contains("BOF")
                | c.static.index.str.contains("DRI")
                | c.static.index.str.contains("Blast Furnaces")
                | c.static.index.str.contains("EAF")
            )
        ]

        industry_processes = c.static.index[
            c.static[f"{attr}_nom_extendable"]
            & (
                c.static.index.str.contains("BOF")
                | c.static.index.str.contains("DRI")
                | c.static.index.str.contains("Blast Furnaces")
                | c.static.index.str.contains("EAF")
                | c.static.index.str.contains("Cement Plant")
                | c.static.index.str.contains("Cement TGR")
                | c.static.index.str.contains("naphtha steam cracker")
            )
        ]

        if not chp_heat.empty:
            threshold_chp_heat = (
                capacity_threshold
                * c.static.efficiency[chp_heat.str.replace("heat", "electric")].values
                * c.static.p_nom_ratio[chp_heat.str.replace("heat", "electric")].values
                / c.static.efficiency[chp_heat].values
            )
            n_p.remove(
                c.name,
                chp_heat[
                    c.static.loc[chp_heat, f"{attr}_nom_opt"] < threshold_chp_heat
                ],
            )

        n_p.remove(
            c.name,
            c.static.index[
                (
                    c.static[f"{attr}_nom_extendable"]
                    & ~c.static.index.isin(chp_heat)
                    & ~c.static.index.isin(steel_processes)
                )
                & (c.static[f"{attr}_nom_opt"] < capacity_threshold)
            ],
        )

        if c.name == "Link":
            n_p.remove(
                c.name,
                c.static.index[
                    (
                        c.static[f"{attr}_nom_extendable"]
                        & c.static.index.isin(industry_processes)
                    )
                    & (c.static[f"{attr}_nom_opt"] < capacity_threshold_industry)
                ],
            )

        # copy over assets but fix their capacity
        c.static[f"{attr}_nom"] = c.static[f"{attr}_nom_opt"]
        c.static[f"{attr}_nom_extendable"] = False

        n.add(c.name, c.static.index, **c.static)

        # copy time-dependent
        selection = n.component_attrs[c.name].type.str.contains(
            "series"
        ) & n.component_attrs[c.name].status.str.contains("Input")
        for tattr in n.component_attrs[c.name].index[selection]:
            # TODO: Needs to be rewritten to
            n._import_series_from_df(c.dynamic[tattr], c.name, tattr)

    # deal with gas network
    if h2_retrofit:
        # subtract the already retrofitted from the maximum capacity
        h2_retrofitted_fixed_i = n.links[
            (n.links.carrier == "H2 pipeline retrofitted")
            & (n.links.build_year != year)
        ].index
        h2_retrofitted = n.links[
            (n.links.carrier == "H2 pipeline retrofitted")
            & (n.links.build_year == year)
        ].index

        # pipe capacity always set in prepare_sector_network to todays gas grid capacity * H2_per_CH4
        # and is therefore constant up to this point
        pipe_capacity = n.links.loc[h2_retrofitted, "p_nom_max"]
        # already retrofitted capacity from gas -> H2
        already_retrofitted = (
            n.links.loc[h2_retrofitted_fixed_i, "p_nom"]
            .rename(lambda x: x.split("-2")[0] + f"-{year}")
            .groupby(level=0)
            .sum()
        )
        remaining_capacity = (
            pipe_capacity
            - already_retrofitted.reindex(index=pipe_capacity.index).fillna(0)
        ).clip(lower=0)
        n.links.loc[h2_retrofitted, "p_nom_max"] = remaining_capacity

        # reduce gas network capacity
        gas_pipes_i = n.links[n.links.carrier == "gas pipeline"].index
        if not gas_pipes_i.empty:
            # subtract the already retrofitted from today's gas grid capacity
            pipe_capacity = n.links.loc[gas_pipes_i, "p_nom"]
            fr = "H2 pipeline retrofitted"
            to = "gas pipeline"
            CH4_per_H2 = 1 / h2_retrofit_capacity_per_ch4
            already_retrofitted.index = already_retrofitted.index.str.replace(fr, to)
            remaining_capacity = (
                pipe_capacity
                - CH4_per_H2
                * already_retrofitted.reindex(index=pipe_capacity.index).fillna(0)
            ).clip(lower=0)
            n.links.loc[gas_pipes_i, "p_nom"] = remaining_capacity
            n.links.loc[gas_pipes_i, "p_nom_max"] = remaining_capacity


def disable_grid_expansion_if_limit_hit(n):
    """
    Check if transmission expansion limit is already reached; then turn off.

    In particular, this function checks if the total transmission
    capital cost or volume implied by s_nom_min and p_nom_min are
    numerically close to the respective global limit set in
    n.global_constraints. If so, the nominal capacities are set to the
    minimum and extendable is turned off; the corresponding global
    constraint is then dropped.
    """
    types = {"expansion_cost": "capital_cost", "volume_expansion": "length"}
    for limit_type in types:
        glcs = n.global_constraints.query(f"type == 'transmission_{limit_type}_limit'")

        for name, glc in glcs.iterrows():
            total_expansion = (
                (
                    n.lines.query("s_nom_extendable")
                    .eval(f"s_nom_min * {types[limit_type]}")
                    .sum()
                )
                + (
                    n.links.query("carrier == 'DC' and p_nom_extendable")
                    .eval(f"p_nom_min * {types[limit_type]}")
                    .sum()
                )
            ).sum()

            # Allow small numerical differences
            if np.abs(glc.constant - total_expansion) / glc.constant < 1e-6:
                logger.info(
                    f"Transmission expansion {limit_type} is already reached, disabling expansion and limit"
                )
                extendable_acs = n.lines.query("s_nom_extendable").index
                n.lines.loc[extendable_acs, "s_nom_extendable"] = False
                n.lines.loc[extendable_acs, "s_nom"] = n.lines.loc[
                    extendable_acs, "s_nom_min"
                ]

                extendable_dcs = n.links.query(
                    "carrier == 'DC' and p_nom_extendable"
                ).index
                n.links.loc[extendable_dcs, "p_nom_extendable"] = False
                n.links.loc[extendable_dcs, "p_nom"] = n.links.loc[
                    extendable_dcs, "p_nom_min"
                ]

                n.global_constraints.drop(name, inplace=True)


def adjust_renewable_profiles(n, input_profiles, params, year):
    """
    Adjusts renewable profiles according to the renewable technology specified,
    using the latest year below or equal to the selected year.
    """

    # temporal clustering
    dr = get_snapshots(params["snapshots"], params["drop_leap_day"])
    snapshotmaps = (
        pd.Series(dr, index=dr).where(lambda x: x.isin(n.snapshots), pd.NA).ffill()
    )

    for carrier in params["renewable_carriers"]:
        if carrier == "hydro":
            continue

        with xr.open_dataset(getattr(input_profiles, "profile_" + carrier)) as ds:
            if ds.indexes["bus"].empty or "year" not in ds.indexes:
                continue

            ds = ds.stack(bus_bin=["bus", "bin"])

            closest_year = max(
                (y for y in ds.year.values if y <= year), default=min(ds.year.values)
            )

            p_max_pu = ds["profile"].sel(year=closest_year).to_pandas()
            p_max_pu.columns = p_max_pu.columns.map(flatten) + f" {carrier}"

            # temporal_clustering
            p_max_pu = p_max_pu.groupby(snapshotmaps).mean()

            # replace renewable time series
            n.generators_t.p_max_pu.loc[:, p_max_pu.columns] = p_max_pu


def update_heat_pump_efficiency(n: pypsa.Network, n_p: pypsa.Network, year: int):
    """
    Update the efficiency of heat pumps from previous years to current year
    (e.g. 2030 heat pumps receive 2040 heat pump COPs in 2030).

    Parameters
    ----------
    n : pypsa.Network
        The original network.
    n_p : pypsa.Network
        The network with the updated parameters.
    year : int
        The year for which the efficiency is being updated.

    Returns
    -------
    None
        This function updates the efficiency in place and does not return a value.
    """

    # get names of heat pumps in previous iteration that cannot be replaced by direct utilisation in this iteration
    heat_pump_idx_previous_iteration = n_p.links.index[
        n_p.links.index.str.contains("heat pump")
        & n_p.links.index.str[:-4].isin(
            n.links_t.efficiency.columns.str.rstrip(  # sources that can be directly used are no longer represented by heat pumps in the dynamic efficiency dataframe
                str(year)
            )
        )
    ]
    # construct names of same-technology heat pumps in the current iteration
    corresponding_idx_this_iteration = heat_pump_idx_previous_iteration.str[:-4] + str(
        year
    )
    # update efficiency of heat pumps in previous iteration in-place to efficiency in this iteration
    n_p.links_t["efficiency"].loc[:, heat_pump_idx_previous_iteration] = (
        n.links_t["efficiency"].loc[:, corresponding_idx_this_iteration].values
    )

    # Change efficiency2 for heat pumps that use an explicitly modelled heat source
    # Only update if efficiency2 exists (sector-coupled networks only)
    if "efficiency2" in n_p.links_t and "efficiency2" in n.links_t:
        previous_iteration_columns = heat_pump_idx_previous_iteration.intersection(
            n_p.links_t["efficiency2"].columns
        )
        current_iteration_columns = corresponding_idx_this_iteration.intersection(
            n.links_t["efficiency2"].columns
        )
        n_p.links_t["efficiency2"].loc[:, previous_iteration_columns] = (
            n.links_t["efficiency2"].loc[:, current_iteration_columns].values
        )


def update_dynamic_ptes_capacity(
    n: pypsa.Network, n_p: pypsa.Network, year: int
) -> None:
    """
    Updates dynamic pit storage capacity based on district heating temperature changes.

    Parameters
    ----------
    n : pypsa.Network
        Original network.
    n_p : pypsa.Network
        Network with updated parameters.
    year : int
        Target year for capacity update.

    Returns
    -------
    None
        Updates capacity in-place.
    """
    # Check if e_max_pu exists in current network
    if n.stores_t.e_max_pu.empty:
        logger.debug(
            "No dynamic PTES e_max_pu profiles in current network, skipping update"
        )
        return

    # pit storages in previous iteration
    dynamic_ptes_idx_previous_iteration = n_p.stores.index[
        n_p.stores.index.str.contains("water pits")
    ]
    # construct names of same-technology dynamic pit storage in the current iteration
    corresponding_idx_this_iteration = dynamic_ptes_idx_previous_iteration.str[
        :-4
    ] + str(year)
    # update pit storage capacity in previous iteration in-place to capacity in this iteration
    n_p.stores_t.e_max_pu[dynamic_ptes_idx_previous_iteration] = n.stores_t.e_max_pu[
        corresponding_idx_this_iteration
    ].values


def reduce_capacities(n, year):
    load_dict = {
        "Haber-Bosch": ["NH3"],
        "methanolisation": ["shipping methanol", "industry methanol"],
        "naphtha steam cracker": ["HVC"],
        "cement plant": ["cement"],
    }
    for carrier in load_dict.keys():
        load = n.loads[n.loads.carrier.isin(load_dict[carrier])].p_set.sum()
        plants = n.links[
            (n.links.carrier == carrier) & ~(n.links.p_nom_extendable)
        ].index
        # multiply with efficiency
        installed_cap = (
            n.links.loc[plants].p_nom.mul(n.links.loc[plants].efficiency).sum()
        )
        if installed_cap > load:
            logger.info(
                f"Scaling down {carrier} capacity in {year} by factor {installed_cap / load} to avoid numerical issues due to low {carrier} demand."
            )
            cap_decrease = installed_cap / load * 1.1
            n.links.loc[plants, "p_nom"] /= cap_decrease

    # special case steel — EU-wide scale-down if total fixed capacity exceeds total demand
    steel_load = n.loads[n.loads.carrier == "steel"].p_set.sum()
    plants = n.links[
        (n.links.carrier.isin(STEEL_CARRIERS)) & ~(n.links.p_nom_extendable)
    ].index
    installed_cap = n.links.loc[plants].p_nom.mul(n.links.loc[plants].efficiency).sum()
    if installed_cap > steel_load:
        logger.info(
            f"Scaling down BOF and EAF capacity by factor {installed_cap / steel_load} to avoid numerical issues due to low steel demand."
        )
        cap_decrease = installed_cap / steel_load * 1.1
        n.links.loc[plants, "p_nom"] /= cap_decrease

    # Per-region: zero out fixed steel capacity where the regional bus has zero demand.
    # The EU-wide check above misses regions where one country has zero demand but
    # positive min-part-load (e.g. a tiny BF-BOF carried over from the previous horizon),
    # which makes the regional bus balance infeasible.
    steel_loads_by_bus = (
        n.loads[n.loads.carrier == "steel"].groupby("bus")["p_set"].sum()
    )
    for plant in plants:
        steel_bus = n.links.loc[plant, "bus1"]
        regional_demand = steel_loads_by_bus.get(steel_bus, 0.0)
        if regional_demand <= 0.0:
            logger.info(
                f"Zeroing fixed steel capacity '{plant}' at {steel_bus}: "
                f"regional demand is zero, min-part-load would make bus balance infeasible."
            )
            n.links.loc[plant, "p_nom"] = 0.0


def adjust_renewable_capacity_limits(
    n: pypsa.Network, horizon: str, renewable_carriers: list[str]
) -> None:
    """
    Adjust renewable capacity limits by subtracting existing capacities from previous horizons.

    For each renewable carrier, this function sums the capacity of non-extendable
    generators (representing existing capacities from previous planning horizons)
    and subtracts that value from the p_nom_max of extendable generators in the
    current horizon. This ensures that the technical potential is properly adjusted
    for brownfield scenarios.

    Parameters
    ----------
    n : pypsa.Network
        Network containing renewable generators
    horizon : str
        The current planning horizon year as string
    renewable_carriers : list[str]
        Renewable carriers of the composed network (electricity-layer carriers
        plus sector-layer carriers such as rooftop PV)

    Notes
    -----
    Modifies n.generators["p_nom_max"] in-place.
    Issues a warning if existing capacities exceed technical potential.
    Clips p_nom_max to non-negative values.
    """
    for carrier in renewable_carriers:
        ext_i = (n.generators.carrier == carrier) & ~n.generators.p_nom_extendable
        grouper = n.generators.loc[ext_i].index.str.replace(
            f" {carrier}.*$", "", regex=True
        )
        existing = n.generators.loc[ext_i, "p_nom"].groupby(grouper).sum()
        existing.index += f" {carrier}-{horizon}"
        n.generators.loc[existing.index, "p_nom_max"] -= existing

    # Check if existing capacities are larger than technical potential
    existing_large = n.generators[
        n.generators["p_nom_min"] > n.generators["p_nom_max"]
    ].index
    if len(existing_large):
        logger.warning(
            f"Existing capacities larger than technical potential for {existing_large}, "
            "adjust technical potential to existing capacities"
        )
        n.generators.loc[existing_large, "p_nom_max"] = n.generators.loc[
            existing_large, "p_nom_min"
        ]

    n.generators["p_nom_max"] = n.generators["p_nom_max"].clip(lower=0)


def adjust_window_capacity_limits(
    n: pypsa.Network,
    horizon: int,
    renewable_carriers: list[str],
) -> None:
    """
    Reduce the capacity limits of a later rolling-window period by the committed fleet.

    The first period of a window gets this from adjust_renewable_capacity_limits.
    The land-use constraint counts extendable generators only, so without this a
    later period could fill the node's potential again on top of the committed
    fleet still active in that period.

    Parameters
    ----------
    n : pypsa.Network
        Merged multi-period network of the window, up to and including horizon
    horizon : int
        The later planning horizon whose limits are reduced
    renewable_carriers : list[str]
        Renewable carriers of the composed network

    Notes
    -----
    Modifies the p_nom_max of the generators built in horizon in-place and clips
    it to non-negative values.
    """
    gens = n.generators
    for carrier in renewable_carriers:
        fleet = gens[
            (gens.carrier == carrier)
            & ~gens.p_nom_extendable
            & (gens.build_year + gens.lifetime > horizon)
        ]
        committed = fleet.p_nom.groupby(fleet.bus).sum()
        new = gens.index[
            (gens.carrier == carrier)
            & gens.p_nom_extendable
            & (gens.build_year == horizon)
        ]
        reduction = gens.loc[new, "bus"].map(committed).fillna(0.0)
        gens.loc[new, "p_nom_max"] = (gens.loc[new, "p_nom_max"] - reduction).clip(
            lower=0
        )


def main(
    n: pypsa.Network,
    n_previous: pypsa.Network,
    inputs,
    params,
    current_horizon: int,
    renewable_carriers: list[str],
) -> None:
    horizons = params.horizons

    adjust_renewable_profiles(n, inputs, params, current_horizon)

    add_build_year_to_new_assets(n, current_horizon)

    update_heat_pump_efficiency(n, n_previous, current_horizon)

    if params.tes and params.dynamic_ptes_capacity:
        update_dynamic_ptes_capacity(n, n_previous, current_horizon)

    logger.info(
        f"Applying brownfield constraints from horizon {horizons[horizons.index(current_horizon) - 1]}"
    )

    add_brownfield(
        n,
        n_previous,
        current_horizon,
        h2_retrofit=params["h2_retrofit"],
        h2_retrofit_capacity_per_ch4=params["h2_retrofit_capacity_per_ch4"],
        capacity_threshold=params["capacity_threshold"],
        capacity_threshold_industry=params["capacity_threshold_industry"],
    )
    disable_grid_expansion_if_limit_hit(n)

    reduce_capacities(n, current_horizon)

    adjust_renewable_capacity_limits(n, str(current_horizon), renewable_carriers)
