# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""
Solves optimal operation and capacity for a network with the option to
iteratively optimize while updating line reactances.

This script is used for optimizing the electrical network as well as the
sector coupled network.

Total annual system costs are minimised with PyPSA. The full formulation of the
linear optimal power flow (plus investment planning)
is provided in the
[documentation of PyPSA](https://docs.pypsa.org/latest/user-guide/network-optimization/).

The optimization is based on the `network.optimize` function.
Additionally, some extra constraints specified in [solve_network][] are added.
"""

import importlib.util
import json
import logging
import os
import re
from functools import partial
from typing import Any

import linopy
import numpy as np
import pandas as pd
import pypsa
import xarray as xr
import yaml
from linopy.constants import SolverStatus, TerminationCondition
from pypsa.costs import annuity
from pypsa.descriptors import get_activity_mask

from scripts._benchmark import memory_logger
from scripts._helpers import (
    configure_logging,
    convert_lines_to_transport_links,
    get,
    set_scenario_config,
)
from scripts.definitions.industrial_bank import product_group
from scripts.definitions.industry_heat import (
    INDUSTRY_HEAT_BANDS,
    INDUSTRY_HEAT_CARRIERS,
)

logger = logging.getLogger(__name__)

pypsa.network.power_flow.logger.setLevel(logging.WARNING)


class ObjectiveValueError(Exception):
    pass


# TODO: move to compose_network
def add_land_use_constraint(n: pypsa.Network) -> None:
    """
    Add global constraints for tech capacity limit.

    Parameters
    ----------
    n : pypsa.Network
        The PyPSA network instance

    Returns
    -------
    pypsa.Network
        Network with added land use constraints
    """
    logger.info("Add land-use constraint for perfect foresight")

    def check_p_min_p_max(p_nom_max: pd.Series) -> None:
        p_nom_min = n.generators[ext_i].groupby(grouper).sum().p_nom_min
        p_nom_min = p_nom_min.reindex(p_nom_max.index)
        check = (
            p_nom_min.groupby(level=[0, 1]).sum()
            > p_nom_max.groupby(level=[0, 1]).min()
        )
        if check.sum():
            logger.warning(
                f"summed p_min_pu values at node larger than technical potential {check[check].index}"
            )

    grouper = [n.generators.carrier, n.generators.bus, n.generators.build_year]
    ext_i = n.generators.p_nom_extendable
    # get technical limit per node and investment period
    p_nom_max = n.generators[ext_i].groupby(grouper).min().p_nom_max
    # drop carriers without tech limit
    p_nom_max = p_nom_max[~p_nom_max.isin([np.inf, np.nan])]
    carriers = p_nom_max.index.get_level_values(0).unique()
    gen_i = n.generators[(n.generators.carrier.isin(carriers)) & (ext_i)].index
    n.generators.loc[gen_i, "p_nom_min"] = 0
    # check minimum capacities
    check_p_min_p_max(p_nom_max)
    # adjust name to fit syntax of nominal constraint per bus
    df = p_nom_max.reset_index()
    df["name"] = df.apply(
        lambda row: (
            f"nom_max_{row['carrier']}"
            + (f"_{row['build_year']}" if row["build_year"] is not None else "")
        ),
        axis=1,
    )

    for name in df.name.unique():
        df_carrier = df[df.name == name]
        bus = df_carrier.bus
        n.buses.loc[bus, name] = df_carrier.p_nom_max.values


def add_solar_potential_constraints(n: pypsa.Network, config: dict) -> None:
    """
    Add constraint to make sure the sum capacity of all solar technologies (fixed, tracking, ets. ) is below the region potential.

    Example:
    ES1 0: total solar potential is 10 GW, meaning:
           solar potential : 10 GW
           solar-hsat potential : 8 GW (solar with single axis tracking is assumed to have higher land use)
    The constraint ensures that:
           solar_p_nom + solar_hsat_p_nom * 1.13 <= 10 GW
    """
    land_use_factors = {
        "solar-hsat": config["renewable"]["solar"]["capacity_per_sqkm"]
        / config["renewable"]["solar-hsat"]["capacity_per_sqkm"],
    }
    solar_carriers = ["solar", "solar-hsat"]
    solar = n.generators[
        n.generators.carrier.isin(solar_carriers) & n.generators.p_nom_extendable
    ].index

    solar_today = n.generators[
        (n.generators.carrier == "solar") & (n.generators.p_nom_extendable)
    ].index
    solar_hsat = n.generators[(n.generators.carrier == "solar-hsat")].index

    if solar.empty:
        return

    land_use = pd.DataFrame(1, index=solar, columns=["land_use_factor"])
    for carrier, factor in land_use_factors.items():
        land_use = land_use.apply(
            lambda x: (x * factor) if carrier in x.name else x, axis=1
        )

    location = pd.Series(n.buses.index, index=n.buses.index)
    ggrouper = n.generators.loc[solar].bus
    rhs = (
        n.generators.loc[solar_today, "p_nom_max"]
        .groupby(n.generators.loc[solar_today].bus.map(location))
        .sum()
        - n.generators.loc[solar_hsat, "p_nom"]
        .groupby(n.generators.loc[solar_hsat].bus.map(location))
        .sum()
        * land_use_factors["solar-hsat"]
    ).clip(lower=0)

    lhs = (
        (n.model["Generator-p_nom"].loc[solar] * land_use.squeeze())
        .groupby(ggrouper)
        .sum()
    )

    logger.info("Adding solar potential constraint.")
    n.model.add_constraints(lhs <= rhs, name="solar_potential")


def add_co2_sequestration_limit(
    n: pypsa.Network,
    limit_dict: dict[str, float],
    planning_horizons: str | None,
) -> None:
    """
    Add a global constraint on the amount of Mt CO2 that can be sequestered.

    Parameters
    ----------
    n : pypsa.Network
        The PyPSA network instance
    limit_dict : dict[str, float]
        CO2 sequestration potential limit constraints by year.
    planning_horizons : str, optional
        The current planning horizon year or None in perfect foresight
    """

    if not n.investment_periods.empty:
        nyears = n.snapshot_weightings.groupby(level="period").generators.sum() / 8760
        periods = n.investment_periods
        # PyPSA scales the LHS of multi-period stores with e_initial_per_period
        # by investment_period_weightings.years; scale the RHS alike
        period_years = n.investment_period_weightings["years"]
        limit = pd.Series(
            {
                period: nyears[period] * period_years[period] * get(limit_dict, period)
                for period in periods
            }
        )
        limit.index = limit.index.map(lambda s: f"co2_sequestration_limit-{s}")
        names = limit.index
    else:
        nyears = n.snapshot_weightings.generators.sum() / 8760
        limit = get(limit_dict, int(planning_horizons)) * nyears
        periods = np.nan
        names = "co2_sequestration_limit"

    n.add(
        "GlobalConstraint",
        names,
        sense=">=",
        constant=-limit * 1e6,
        type="operational_limit",
        carrier_attribute="co2 sequestered",
        investment_period=periods,
    )


VALID_GLC_SENSES = {"<=", ">=", "=="}


def get_glc_sense(glc: pd.Series) -> str:
    """Return the validated sense of a global constraint."""
    sense = glc.loc["sense"]
    if sense not in VALID_GLC_SENSES:
        raise ValueError(
            f"Unsupported sense {sense!r} for global constraint {glc.name!r}. "
            f"Expected one of {sorted(VALID_GLC_SENSES)}."
        )
    return sense


def emission_stores(n: pypsa.Network, emissions: pd.Index) -> pd.DataFrame:
    """Return the non-cyclic stores that accumulate emissions on their bus."""
    bus_carrier = n.stores.bus.map(n.buses.carrier)
    stores = n.stores[bus_carrier.isin(emissions) & ~n.stores.e_cyclic]
    seeded = stores.index[stores.e_initial.ne(0) | stores.e_initial_per_period]
    if not seeded.empty:
        raise ValueError(
            f"Emission stores {list(seeded)} start from a non-zero level "
            "(e_initial or e_initial_per_period). The CO2 constraints read the "
            "store level as cumulative emissions, which only holds from zero."
        )
    return stores


def stored_emissions(
    n: pypsa.Network, stores: pd.Index, period: int
) -> linopy.Variable:
    """Return the emission store levels at the last snapshot of an investment period."""
    level = n.model["Store-e"].sel(name=stores)
    last = np.flatnonzero(level.coords["period"].values == period)[-1]
    return level.isel(snapshot=last, drop=True)


def add_carbon_constraint(n: pypsa.Network, snapshots: pd.DatetimeIndex) -> None:
    for name, glc in n.global_constraints.query('type == "co2_atmosphere"').iterrows():
        emissions = n.carriers.index[n.carriers[glc.carrier_attribute] != 0]
        stores = emission_stores(n, emissions).index
        if stores.empty:
            continue
        period = int(glc.investment_period)
        lhs = stored_emissions(n, stores, period)
        previous = n.investment_periods[n.investment_periods < period]
        if not previous.empty:
            lhs -= stored_emissions(n, stores, previous[-1])
        n.model.add_constraints(
            lhs, get_glc_sense(glc), glc.constant, name=f"GlobalConstraint-{name}"
        )


def add_carbon_budget_constraint(n: pypsa.Network, snapshots: pd.DatetimeIndex) -> None:
    for name, glc in n.global_constraints.query('type == "Co2Budget"').iterrows():
        emissions = n.carriers.index[n.carriers[glc.carrier_attribute] != 0]
        stores = emission_stores(n, emissions).index
        if stores.empty:
            continue
        period = int(glc.investment_period)
        years = n.investment_period_weightings.at[period, "years"]
        lhs = stored_emissions(n, stores, period) * years
        n.model.add_constraints(
            lhs, get_glc_sense(glc), glc.constant, name=f"GlobalConstraint-{name}"
        )


def add_max_growth(n: pypsa.Network, opts: dict) -> None:
    """
    Add maximum growth rates for different carriers.
    """

    # take maximum yearly difference between investment periods since historic growth is per year
    factor = n.investment_period_weightings.years.max() * opts["factor"]
    for carrier in opts["max_growth"]:
        max_per_period = opts["max_growth"][carrier] * factor
        logger.info(
            f"set maximum growth rate per investment period of {carrier} to {max_per_period} GW."
        )
        n.carriers.loc[carrier, "max_growth"] = max_per_period * 1e3

    for carrier in opts["max_relative_growth"]:
        max_r_per_period = opts["max_relative_growth"][carrier]
        logger.info(
            f"set maximum relative growth per investment period of {carrier} to {max_r_per_period}."
        )
        n.carriers.loc[carrier, "max_relative_growth"] = max_r_per_period


def add_retrofit_gas_boiler_constraint(
    n: pypsa.Network, snapshots: pd.DatetimeIndex
) -> None:
    """
    Allow retrofitting of existing gas boilers to H2 boilers and impose a
    combined load-following must-run condition on the existing (fixed)
    gas-boiler fleet at each heat bus. Modifies the network in place, no
    return value.

    One equality per (bus, snapshot) pins the *combined heat output* of
    every fixed-vintage gas boiler plus its retrofitted-H2 counterpart at
    that bus to a demand-proportional schedule, leaving the model free to
    choose how that pinned total is split across vintages and between
    gas/H2 - this is what makes the "must run, but the fuel is a free
    choice" intent actually satisfiable.

    One equality per bus for the whole fixed fleet (per-vintage equalities
    are over-determined where several vintages share a bus). The reference
    capacity is capped at the bus's peak demand, so the pinned output never
    exceeds the demand.

    n : pypsa.Network
        The PyPSA network to be modified
    snapshots : pd.DatetimeIndex
        The snapshots of the network
    """
    c = "Link"
    # existing gas boilers
    mask = n.links.carrier.str.contains("gas boiler") & ~n.links.p_nom_extendable
    gas_i = n.links[mask].index
    mask = n.links.carrier.str.contains("retrofitted H2 boiler")
    h2_i = n.links[mask].index

    if gas_i.empty or h2_i.empty:
        return

    logger.info("Add constraint for retrofitting gas boilers to H2 boilers.")

    n.links.loc[gas_i, "p_nom_extendable"] = True
    p_nom = n.links.loc[gas_i, "p_nom"]
    n.links.loc[gas_i, "p_nom"] = 0

    # heat profile (per bus/period, 0-1 normalised to that bus's own peak
    # demand within the period) plus the raw peak itself (caps the fleet's
    # reference capacity)
    cols = n.loads_t.p_set.columns[
        n.loads_t.p_set.columns.str.contains("heat")
        & ~n.loads_t.p_set.columns.str.contains("industry")
        & ~n.loads_t.p_set.columns.str.contains("agriculture")
    ]
    peak_by_period = n.loads_t.p_set[cols].groupby(level=0).max()
    profile = n.loads_t.p_set[cols].div(peak_by_period, level=0)
    # to deal if max value is zero
    profile.fillna(0, inplace=True)
    profile.rename(columns=n.loads.bus.to_dict(), inplace=True)
    peak_by_period.rename(columns=n.loads.bus.to_dict(), inplace=True)
    # broadcast each period's peak back out to every snapshot in that period
    peak = peak_by_period.reindex(n.snapshots, level=0)

    dispatch = n.model["Link-p"]
    active = get_activity_mask(n, c, snapshots, gas_i)
    efficiency = n.links.loc[gas_i.union(h2_i), "efficiency"]

    bus_of_gas = n.links.loc[gas_i, "bus1"]
    h2_of_gas = pd.Series(
        gas_i.str.replace("gas boiler", "retrofitted H2 boiler"), index=gas_i
    )
    h2_of_gas = h2_of_gas[h2_of_gas.isin(h2_i)]

    for bus in bus_of_gas.unique():
        vintages = bus_of_gas[bus_of_gas == bus].index
        if bus not in profile.columns:
            continue

        # time-varying total heat-output capacity: only vintages still
        # active (within build_year + lifetime) at a given snapshot
        # contribute, so retiring vintages don't leave a stale requirement
        # behind; converted to heat units (p_nom * efficiency) so it's
        # directly comparable to demand.
        active_here = active[vintages]
        p_nom_heat = p_nom.loc[vintages] * efficiency.loc[vintages]
        fleet_heat_capacity_t = (
            active_here.astype(float).mul(p_nom_heat, axis=1).sum(axis=1)
        )
        if (fleet_heat_capacity_t == 0).all():
            continue

        # cap the reference capacity at the bus's own peak demand: this
        # guarantees rhs(t) = profile(t) * capacity <= profile(t) * peak
        # <= demand(t) at every snapshot, so the pinned fleet output can
        # never exceed what the bus actually needs.
        capacity_for_scaling = pd.concat(
            [fleet_heat_capacity_t, peak[bus]], axis=1
        ).min(axis=1)

        rhs = profile[bus].mul(capacity_for_scaling)
        rhs = rhs.where(active_here.any(axis=1))

        h2_vintages = pd.Index(h2_of_gas.reindex(vintages).dropna().values)
        eff_gas = xr.DataArray(
            efficiency.loc[vintages].values, dims="name", coords={"name": vintages}
        )
        eff_h2 = xr.DataArray(
            efficiency.loc[h2_vintages].values,
            dims="name",
            coords={"name": h2_vintages},
        )
        p_gas_heat = (dispatch.sel({"name": vintages}) * eff_gas).sum("name")
        p_h2_heat = (dispatch.sel({"name": h2_vintages}) * eff_h2).sum("name")
        lhs = p_gas_heat + p_h2_heat

        n.model.add_constraints(lhs == rhs, name=f"gas_retrofit-{bus}")


def fix_zero_cost_capacities(n: pypsa.Network, size: float = 1e7) -> None:
    """
    Turn extendable generators and links without capital cost into fixed
    capacities of ``size`` MW.

    Their optimal size is indeterminate (any size above the peak flow costs
    nothing), so the barrier solver lets these variables drift to arbitrary,
    huge values (~1e9 MW), which hurts conditioning. Fixing them removes the
    capacity variables altogether. Excluded are links whose capacity enters
    other constraints (charger/discharger ratios, reversed link pairs, CHP
    ratios, pipeline retrofits, DC vintages), anything with a minimum load,
    which a large fixed capacity would turn into a huge must-run, and anything
    with a finite p_nom_max, whose bound would be lost (e.g. the fleet renewal
    limit of the alternative-fuel ships). ``size`` must stay well above the
    largest flow these components ever carry: the EU gas supply alone peaks
    at ~1.3e6 MW.
    """
    gens = n.generators
    gens_i = gens.index[
        gens.p_nom_extendable
        & (gens.capital_cost == 0)
        & (gens.p_min_pu <= 0)
        & np.isinf(gens.p_nom_max)
    ]
    links = n.links
    reversed_ = links.get("reversed", pd.Series(False, index=links.index))
    coupled = links.carrier.str.contains(
        "charger|CHP|pipeline|^DC$", regex=True
    ) | reversed_.fillna(False).astype(bool)
    links_i = links.index[
        links.p_nom_extendable
        & (links.capital_cost == 0)
        & (links.p_min_pu <= 0)
        & np.isinf(links.p_nom_max)
        & ~coupled
    ]
    for c, idx in [("Generator", gens_i), ("Link", links_i)]:
        df = n.static(c)
        dynamic_min = n.dynamic(c)["p_min_pu"]
        idx = idx.difference(dynamic_min.columns[(dynamic_min > 0).any()])
        df.loc[idx, "p_nom"] = np.maximum(df.loc[idx, "p_nom"], size)
        df.loc[idx, "p_nom_extendable"] = False
        logger.info(
            f"Fixed {len(idx)} zero-cost {c}s at {size:g} MW: "
            f"{sorted(df.loc[idx, 'carrier'].unique())}"
        )


def enforce_autarky(n: pypsa.Network, only_crossborder: bool = False) -> None:
    """
    Remove transmission lines to enforce autarky.

    Parameters
    ----------
    n : pypsa.Network
        The PyPSA network instance
    only_crossborder : bool
        If True, only remove cross-border connections. If False, remove all lines.
    """
    if only_crossborder:
        lines_rm = n.lines.loc[
            n.lines.bus0.map(n.buses.country) != n.lines.bus1.map(n.buses.country)
        ].index
        links_rm = n.links.loc[
            n.links.bus0.map(n.buses.country) != n.links.bus1.map(n.buses.country)
        ].index
    else:
        lines_rm = n.lines.index
        links_rm = n.links.loc[n.links.carrier == "DC"].index

    logger.info(
        f"Enforcing autarky: removing {len(lines_rm)} lines and {len(links_rm)} links"
    )
    n.remove("Line", lines_rm)
    n.remove("Link", links_rm)


def add_load_balance_components(
    n: pypsa.Network, config: dict, sign: float = 1
) -> None:
    """
    Add load shedding or load sinks to the network with carrier 'load'.

    Parameters
    ----------
    n : pypsa.Network
        The PyPSA network to be modified.
    config : dict
        The load shedding or load sinks settings.
    sign : float
        Direction of the added generators. Positive for load shedding, negative for load sinks.

    Returns
    -------
    None
        Modifies PyPSA network in place.
    """
    if "load" not in n.carriers.index:
        n.add("Carrier", "load")

    carriers = config.get("carriers", {})
    default_cost = config.get("default_cost")
    balance_comp = "shedding" if sign > 0 else "sink"

    logger.info(
        f"Add load {balance_comp} for {'all carriers' if config.get('all_carriers') else ', '.join(carriers)}."
    )

    for bus_carrier, price in carriers.items():
        buses_i = n.buses[n.buses.carrier == bus_carrier].index
        n.add(
            "Generator",
            buses_i,
            f" load {balance_comp}",
            bus=buses_i,
            carrier="load",
            marginal_cost=price,
            p_nom=np.inf,
            sign=sign,
        )

    if config.get("all_carriers", False):
        buses_rest_i = n.buses[~n.buses.carrier.isin(carriers)].index
        n.add(
            "Generator",
            buses_rest_i,
            f" load {balance_comp}",
            bus=buses_rest_i,
            carrier="load",
            marginal_cost=default_cost,
            p_nom=np.inf,
            sign=sign,
        )


INDUSTRY_RETIREMENT_CARRIERS = [
    "BOF",
    "EAF",
    "DRI",
    "gas DRI",
    "H2 DRI",
    "cement kiln",
    "naphtha steam cracker",
    "electric steam cracker",
    "Haber-Bosch",
    "SMR",
    "SMR CC",
    "grey methanol",
    "methanolisation",
]


def allow_industry_retirement(n: pypsa.Network) -> None:
    """
    The minimum load of industrial plants applies only in the period they are
    built in; later their output may fall to zero, i.e. they can retire early.
    Always for industrial heat plants (as in add_brownfield), for the others
    with INDUSTRY_EARLY_RETIREMENT=<first year> (plants older than
    <first year> count as built then). Multi-period networks only (perfect
    foresight and every rolling window), so PF and RW treat plants alike; the
    single-period seed is unchanged. The fixed costs of a plant are sunk, so
    retiring saves only its operating costs.
    """
    first_year = os.environ.get("INDUSTRY_EARLY_RETIREMENT")
    if n.investment_periods.empty:
        return
    plants = n.links.carrier.str.fullmatch(INDUSTRY_HEAT_CARRIERS)
    if first_year:
        plants |= n.links.carrier.isin(INDUSTRY_RETIREMENT_CARRIERS)
    links = n.links.index[plants & (n.links.p_min_pu > 0)]
    if links.empty:
        return
    build_period = n.links.loc[links, "build_year"].clip(lower=int(first_year or 0))
    period = n.snapshots.get_level_values(0).to_numpy()[:, None]
    p_min = pd.DataFrame(
        np.where(
            period == build_period.to_numpy()[None, :],
            n.links.loc[links, "p_min_pu"].to_numpy()[None, :],
            0.0,
        ),
        index=n.snapshots,
        columns=links,
    )
    n.links_t.p_min_pu = pd.concat(
        [n.links_t.p_min_pu.drop(columns=links, errors="ignore"), p_min], axis=1
    )
    logger.info(
        f"Industry early retirement: minimum load only in the build period for "
        f"{len(links)} links ({', '.join(sorted(n.links.carrier[links].unique()))})"
    )


# Industry transition limit (INDUSTRY_TRANSITION_LIMIT="1" for the defaults or
# "<share>[,<share 2030>]"): industrial decarbonisation cannot happen all at once. Per
# sector, the low-carbon routes built in a model year (new vintage, build_year
# = period) may serve at most <share> of the sector's size, 2030 at most
# <share 2030> (first-of-a-kind projects); default 0.25 per 5-year period (a
# whole sector takes at least 20 years, about one reinvestment cycle of large
# plants) and 0.10 in 2030. Size = the sector's demand in the model year
# (load of the product), for hydrogen the H2 for industry plus the H2 the
# Haber-Bosch plants need for the ammonia demand. A route's capacity counts
# in product served at full load: outputs by their efficiency (H2 DRI's
# reduction agent as steel through the DRI and EAF ratios), capture units by
# the product whose emissions they capture (the conventional route's
# emissions per product, for cement with the gas-fired kiln heat). Multi-period networks only, from 2030 on
# (PF and every rolling window); conventional plants and electrolysis are
# not limited. With INDUSTRY_TRANSITION_PROCESS_CC=1 (run tag _itp) also the
# capture of the remaining process emissions (ferroalloys and upstream's
# "process emissions"), each stream a sector of its own, sized by its
# emissions.
INDUSTRY_TRANSITION_SHARES = (0.25, 0.10)
INDUSTRY_TRANSITION_FIRST_YEAR = 2030
# carrier: (sector, kind, detail) - kind "output": product made, "capture":
# conventional route whose process emissions the unit captures, "emissions":
# CO2 entering the unit (sector = the emission stream)
INDUSTRY_TRANSITION_ROUTES = {
    "H2 DRI": ("steel", "output", "DRI reduction agent"),
    "steel emission CC": ("steel", "capture", "BOF"),
    "cement emission CC": ("cement", "capture", "cement kiln"),
    "HVC process emissions CC": ("HVC", "capture", "naphtha steam cracker"),
    "electric steam cracker": ("HVC", "output", "HVC"),
    "SMR CC": ("H2", "output", "H2"),
    "gas for industry CC": ("gas for industry", "output", "gas for industry"),
    "solid biomass for industry CC": (
        "solid biomass for industry",
        "output",
        "solid biomass for industry",
    ),
    **{
        f"{band} industry {tech}": (f"{band} industry", "output", f"{band} industry")
        for band in INDUSTRY_HEAT_BANDS
        for tech in [
            "gas CC",
            "solid biomass",
            "solid biomass CC",
            "hydrogen",
            "heat pump",
            "electric boiler",
        ]
    },
}


PROCESS_CC_ROUTES = {
    f"{stream} CC": (stream, "emissions", None)
    for stream in [
        "process emissions",
        "ferroalloys process emissions",
    ]
}


def industry_transition_routes() -> dict[str, tuple[str, str, str | None]]:
    """INDUSTRY_TRANSITION_ROUTES, with INDUSTRY_TRANSITION_PROCESS_CC also
    the process emissions capture (PROCESS_CC_ROUTES)."""
    if os.environ.get("INDUSTRY_TRANSITION_PROCESS_CC"):
        return INDUSTRY_TRANSITION_ROUTES | PROCESS_CC_ROUTES
    return INDUSTRY_TRANSITION_ROUTES


def industry_transition_shares() -> tuple[float, float] | None:
    """(share per period, share in INDUSTRY_TRANSITION_FIRST_YEAR) or None if off."""
    value = os.environ.get("INDUSTRY_TRANSITION_LIMIT")
    if not value:
        return None
    if value == "1":
        return INDUSTRY_TRANSITION_SHARES
    parts = [float(v) for v in value.split(",")]
    return (parts[0], parts[1] if len(parts) > 1 else parts[0])


def _mean_efficiency(n: pypsa.Network, links: pd.DataFrame, column: str) -> pd.Series:
    """Efficiency of each link in an efficiency column, time-varying ones by
    their mean from the build year on (before it the series holds the default 1)."""
    value = links[column].copy()
    if column in n.links_t:
        series = n.links_t[column]
        if not n.investment_periods.empty:
            period = n.snapshots.get_level_values(0).to_numpy()[:, None]
            series = series.where(
                period >= n.links.build_year[series.columns].to_numpy()
            )
        value.update(series.mean())
    return value


def _port_efficiency(
    n: pypsa.Network, links: pd.DataFrame, bus_carrier: str
) -> pd.Series:
    """Efficiency of each link to its port(s) at buses of bus_carrier (0 if
    none), time-varying ones by their mean."""
    eff = pd.Series(0.0, index=links.index)
    for col in [c for c in links.columns if re.fullmatch(r"bus[1-9]\d*", c)]:
        k = col[3:]
        eff_col = "efficiency" if k == "1" else f"efficiency{k}"
        if eff_col not in links:
            continue
        at = links[col].map(n.buses.carrier) == bus_carrier
        eff = eff + _mean_efficiency(n, links, eff_col).where(at, 0.0)
    return eff


def _period_load(n: pypsa.Network, carrier: str, period: int) -> float:
    """Mean demand of the loads of carrier in period (per hour, all nodes)."""
    loads = n.loads.index[n.loads.carrier == carrier]
    if loads.empty:
        return 0.0
    sns = n.snapshots[n.snapshots.get_level_values(0) == period]
    w = n.snapshot_weightings.generators.loc[sns]
    p = n.get_switchable_as_dense("Load", "p_set", sns, loads)
    return float(p.sum(axis=1).mul(w).sum() / w.sum())


def _steel_per_reduction_agent(n: pypsa.Network) -> float | None:
    """Steel per unit of DRI reduction agent through the DRI and EAF plants (None without them)."""
    ratio = 1.0
    for plant, out, used in [
        ("DRI", "hbi", "DRI reduction agent"),
        ("EAF", "steel", "hbi"),
    ]:
        plants = n.links[n.links.carrier == plant]
        r = (
            (_port_efficiency(n, plants, out) / -_port_efficiency(n, plants, used))
            .replace([np.inf, -np.inf], np.nan)
            .dropna()
        )
        if r.empty:
            return None
        ratio *= float(r.mean())
    return ratio


def industry_transition_terms(
    n: pypsa.Network, shares: tuple[float, float]
) -> list[tuple[str, int, pd.Series, float]]:
    """
    (sector, period, product served per unit of p_nom of each new extendable
    route link, limit in product (process emissions: t CO2) per hour) for
    every sector and model year from INDUSTRY_TRANSITION_FIRST_YEAR on.
    """
    links = n.links
    routes = industry_transition_routes()
    factor = {}
    for carrier, (sector, kind, detail) in routes.items():
        route = links[links.carrier == carrier]
        if route.empty:
            continue
        if kind == "emissions":
            a = pd.Series(1.0, index=route.index)
        elif kind == "output":
            a = _port_efficiency(n, route, detail)
            if detail == "DRI reduction agent":
                ratio = _steel_per_reduction_agent(n)
                if ratio is None:
                    logger.warning(
                        f"IndustryTransition: no DRI or EAF, {carrier} not limited"
                    )
                    continue
                a = a * ratio
        else:
            conv = links[links.carrier == detail]
            emitted = route.bus0.map(n.buses.carrier).iloc[0]
            emissions = _port_efficiency(n, conv, emitted)
            if detail == "cement kiln":
                gas = links[links.carrier == "cement heat gas"]
                emissions = emissions + float(
                    _port_efficiency(n, gas, emitted).mean()
                ) * -_port_efficiency(n, conv, "cement heat")
            per_product = emissions / _port_efficiency(n, conv, sector)
            per_product = per_product.replace([np.inf, -np.inf], np.nan).dropna()
            per_product = per_product[per_product > 0]
            if per_product.empty:
                continue
            a = pd.Series(1.0 / float(per_product.mean()), index=route.index)
        factor[carrier] = a[a > 0]

    # hydrogen: industrial demand = H2 for industry + H2 of the Haber-Bosch
    # plants for the ammonia demand
    hb = links[links.carrier == "Haber-Bosch"]
    h2_per_nh3 = 0.0
    if not hb.empty:
        ratio = -_port_efficiency(n, hb, "H2") / _port_efficiency(n, hb, "NH3")
        ratio = ratio.replace([np.inf, -np.inf], np.nan).dropna()
        h2_per_nh3 = float(ratio.mean()) if not ratio.empty else 0.0

    terms = []
    for period in n.investment_periods:
        if period < INDUSTRY_TRANSITION_FIRST_YEAR:
            continue
        share = shares[1] if period == INDUSTRY_TRANSITION_FIRST_YEAR else shares[0]
        sectors = {}
        for carrier, a in factor.items():
            sector = routes[carrier][0]
            new = links.loc[a.index]
            new = new[new.p_nom_extendable & (new.build_year == period)]
            if not new.empty:
                sectors.setdefault(sector, []).append(a[new.index])
        for sector, parts in sectors.items():
            if sector == "H2":
                size = _period_load(n, "H2 for industry", period) + h2_per_nh3 * (
                    _period_load(n, "NH3", period)
                )
            elif sector.endswith("process emissions"):
                size = -_period_load(n, sector, period)  # negative loads
            else:
                size = _period_load(n, sector, period)
            if size <= 0:
                continue
            terms.append((sector, int(period), pd.concat(parts), share * size))
    return terms


def add_shipping_renewal_limit(n: pypsa.Network) -> None:
    """
    New ships of all competing fuels of a node and build year together at most
    the fleet renewal (sector.shipping_fleet): output (p_nom x efficiency) at
    most the largest output cap of one fuel, as each fuel's p_nom_max is the
    renewal over its efficiency.
    """
    links = n.links[
        n.links.carrier.isin(["shipping methanol", "shipping LNG"])
        & (n.links.bus1.map(n.buses.carrier) == "shipping")
        & n.links.p_nom_extendable
        & np.isfinite(n.links.p_nom_max)
    ]
    if links.empty:
        return
    cap = links.p_nom_max * links.efficiency
    groups = links.groupby([links.bus1, links.build_year]).groups
    for (bus, year), idx in groups.items():
        if len(idx) < 2:
            continue
        p_nom = n.model["Link-p_nom"].loc[idx]
        dim = p_nom.dims[0]
        eff = xr.DataArray(
            links.loc[idx, "efficiency"].values, coords={dim: idx}, dims=dim
        )
        n.model.add_constraints(
            (p_nom * eff).sum() <= cap[idx].max(),
            name=f"ShippingRenewal-{bus}-{year}",
        )


def add_industry_transition_limit(n: pypsa.Network) -> None:
    """Industry transition limit (INDUSTRY_TRANSITION_LIMIT), see above."""
    shares = industry_transition_shares()
    if shares is None or not n._multi_invest:
        return
    p_nom = n.model["Link-p_nom"]
    for sector, period, a, limit in industry_transition_terms(n, shares):
        coef = xr.DataArray(a.values, coords={"name": a.index}, dims="name")
        lhs = (p_nom.loc[a.index] * coef).sum()
        n.model.add_constraints(
            lhs <= limit, name=f"IndustryTransition-{sector}-{period}"
        )
        logger.info(
            f"IndustryTransition-{sector}-{period}: new low-carbon routes serve at "
            f"most {limit:.1f} (product per hour; {len(a)} links)"
        )


def _kiln_biogenic_ratio(n: pypsa.Network) -> pd.Series:
    """Biogenic to process CO2 of a kiln with biomass heat, per node: the highest
    of the kiln vintages, so that none has to capture."""
    heat = n.links[n.links.carrier == "cement heat biomass"]
    kiln = n.links[n.links.carrier == "cement kiln"]
    bio_per_heat = (
        (heat.efficiency2 / heat.efficiency)
        .groupby(heat.bus1.map(n.buses.location))
        .mean()
    )
    process_per_heat = kiln.efficiency3.groupby(kiln.bus0.map(n.buses.location)).min()
    return (bio_per_heat / process_per_heat).dropna()


def add_cement_biogenic_capture_limit(n: pypsa.Network) -> None:
    """
    One capture plant per kiln: per node and period, the biogenic CO2 capture
    capacity is at most the fossil capture capacity times the kiln's biogenic
    to process CO2 ratio with biomass heat. Only the fossil capture counts in
    the industry transition limit.
    """
    links = n.links
    bio = links.index[links.carrier == "cement biogenic emission CC"]
    if bio.empty:
        return
    fossil = links.index[links.carrier == "cement emission CC"]
    location = links.bus0.map(n.buses.location)
    ratio = _kiln_biogenic_ratio(n)
    p_nom = n.model["Link-p_nom"]
    ext = links.index[links.p_nom_extendable]
    periods = n.investment_periods if n._multi_invest else [None]
    for period in periods:
        active = (
            links.index
            if period is None
            else links.index[n.get_active_assets("Link", period)]
        )
        for node, r in ratio.items():
            b = bio[(location[bio] == node) & bio.isin(active)]
            f = fossil[(location[fossil] == node) & fossil.isin(active)]
            b_ext = b.intersection(ext)
            if b_ext.empty:
                continue
            lhs = p_nom.loc[b_ext].sum()
            f_ext = f.intersection(ext)
            if not f_ext.empty:
                lhs = lhs - r * p_nom.loc[f_ext].sum()
            rhs = (
                r * links.p_nom[f.difference(ext)].sum()
                - links.p_nom[b.difference(ext)].sum()
            )
            suffix = "" if period is None else f"-{period}"
            n.model.add_constraints(
                lhs <= rhs, name=f"CementBiogenicCapture-{node}{suffix}"
            )


def add_cement_capture_share(n: pypsa.Network) -> None:
    """
    A capture plant takes the biogenic CO2 of a kiln with the fossil CO2 of
    the same flue gas: per node and snapshot, the biogenic CO2 vented without
    capture is at most the fossil CO2 vented without capture times the kiln's
    biogenic to process CO2 ratio with biomass heat. Kilns on waste or gas can
    vent without biogenic CO2, hence no equality.
    """
    links = n.links
    bio = links.index[links.carrier == "cement biogenic emission"]
    if bio.empty:
        return
    fossil = links.index[links.carrier == "cement emission"]
    location = links.bus0.map(n.buses.location)
    p = n.model["Link-p"]
    for node, r in _kiln_biogenic_ratio(n).items():
        b = bio[location[bio] == node]
        if b.empty:
            continue
        f = fossil[location[fossil] == node]
        n.model.add_constraints(
            p.sel(name=b).sum("name") - r * p.sel(name=f).sum("name") <= 0,
            name=f"CementCaptureShare-{node}",
        )


# Industrial Decarbonisation Bank (INDUSTRIAL_BANK, scripts/industrial_bank.py):
# premium per tonne of direct emissions avoided by new industrial plants. A
# plant's avoided emissions per unit of its input flow (bus0) are its
# products times the direct emissions per unit of the product's conventional
# route below, minus its own direct emissions (flows to the atmosphere or a
# process emissions bus); a plant that takes in a process emissions bus (a
# capture unit) avoids that input minus what it vents. Conventional plants
# avoid 0; nothing is charged to a plant above its benchmark. The conversion
# steps without a vintage (fossil syngas for DRI) are shared by all plants of
# the route: their direct emissions are charged at the mean premium of the
# vintages under contract in the period. Products without an emitting route
# (NH3 from H2, HBI) avoid nothing themselves; electrolysis avoids the SMR's
# emissions per MWh of hydrogen (IDB discussion paper of 20 Oct 2026, Annex A
# row 7). Hydrogen used in a supported route (DRI, process heat, methanol) is
# charged with the same SMR emissions, whatever its source: clean hydrogen
# earns them back where it is made, hydrogen from gas does not. Ammonia is not
# charged, its conventional route uses SMR hydrogen as well.
INDUSTRIAL_BANK_ROUTES = {
    "steel": "BOF",
    "cement": "cement kiln",
    "HVC": "naphtha steam cracker",
    "H2": "SMR",
    "methanol": "grey methanol",
    "gas for industry": "gas for industry",
    # process heat: per temperature band the gas plant
    **{f"{band} industry": f"{band} industry gas" for band in INDUSTRY_HEAT_BANDS},
}
INDUSTRIAL_BANK_CARRIERS = INDUSTRY_RETIREMENT_CARRIERS + [
    "gas for industry CC",
    "H2 Electrolysis",
]
# projects "within the Union" (COM(2026) 616 Art. 10cd(1)) and Norway, which
# applies the ETS Directive through the EEA Agreement (=
# custom_extra_functionality.ETS_COUNTRIES without CH)
INDUSTRIAL_BANK_COUNTRIES = {
    "AT", "BE", "BG", "CY", "CZ", "DE", "DK", "EE", "ES", "FI", "FR", "GR", "HR", "HU",
    "IE", "IT", "LT", "LU", "LV", "MT", "NL", "PL", "PT", "RO", "SE", "SI", "SK",
    "NO",
}  # fmt: skip


def _emission_bus(carrier: str) -> bool:
    return carrier == "co2" or carrier.endswith(("process emissions", " emission"))


def industrial_bank_coefficients(n: pypsa.Network) -> pd.Series:
    """Avoided direct emissions (t CO2 per unit of bus0 flow) of the industry
    links (INDUSTRIAL_BANK_CARRIERS, process heat plants and the process
    emissions capture units); time-varying efficiencies by their mean."""
    # the conventional routes themselves avoid nothing (whatever their vintage)
    links = n.links[
        (
            n.links.carrier.isin(INDUSTRIAL_BANK_CARRIERS)
            | n.links.carrier.str.fullmatch(INDUSTRY_HEAT_CARRIERS)
            | n.links.carrier.str.endswith(("process emissions CC", " emission CC"))
        )
        & ~n.links.carrier.isin(INDUSTRIAL_BANK_ROUTES.values())
        # captured biogenic CO2 avoids no fossil emissions
        & (n.links.carrier != "cement biogenic emission CC")
    ]
    ports = [c[3:] for c in n.links.columns if re.fullmatch(r"bus[1-9]\d*", c)]

    def outputs(frame: pd.DataFrame) -> list[tuple[pd.Series, pd.Series]]:
        """(bus carrier, efficiency) of every output port."""
        return [
            (
                frame[f"bus{k}"].map(n.buses.carrier).fillna(""),
                _mean_efficiency(
                    n, frame, "efficiency" if k == "1" else f"efficiency{k}"
                ).clip(lower=0),
            )
            for k in ports
        ]

    def emissions(frame: pd.DataFrame) -> pd.Series:
        return sum(
            eff.where(bus.map(_emission_bus), 0.0) for bus, eff in outputs(frame)
        )

    benchmark = {}
    for product, route in INDUSTRIAL_BANK_ROUTES.items():
        conventional = n.links[n.links.carrier == route]
        made = sum(eff.where(bus == product, 0.0) for bus, eff in outputs(conventional))
        rate = (emissions(conventional) / made)[made > 0]
        if not rate.empty:
            benchmark[product] = float(rate.median())
    intake = links.bus0.map(n.buses.carrier)
    credit = sum(
        eff * bus.map(benchmark).fillna(0.0) for bus, eff in outputs(links)
    ) + intake.map(_emission_bus).astype(float)
    hydrogen = (intake == "H2") * benchmark.get("H2", 0.0)
    avoided = credit - emissions(links) - hydrogen
    # plants: no charge above the benchmark; shared steps: charge only
    avoided = avoided.clip(lower=0).where(
        np.isfinite(links.lifetime), avoided.clip(upper=0)
    )
    # country of the first located bus (EU-level links: none, kept)
    country = pd.Series(np.nan, index=links.index, dtype=object)
    if {"location", "country"} <= set(n.buses.columns):
        node_country = n.buses.location.map(n.buses.country.replace("", np.nan))
        for k in ["0"] + ports:
            country = country.fillna(links[f"bus{k}"].map(node_country))
    avoided = avoided.where(
        country.isna() | country.isin(INDUSTRIAL_BANK_COUNTRIES), 0.0
    )
    return avoided[avoided.abs() > 1e-6]


def _industrial_bank_setting(
    n: pypsa.Network,
) -> tuple[int, dict[int, float | dict[str, float]], float] | None:
    """INDUSTRIAL_BANK of a multi-period solve: contract years, premium (EUR/t)
    per vintage (one value or per product group) and WACC cut (as a fraction);
    None if off."""
    setting = json.loads(os.environ.get("INDUSTRIAL_BANK", "{}"))
    if not setting or n.investment_periods.empty:
        return None
    premiums = {int(v): p for v, p in setting["premium_eur_per_t"].items()}
    return setting["contract_years"], premiums, setting.get("wacc_cut", 0.0)


def _link_premium(
    n: pypsa.Network, links: pd.Index, premium: float | dict[str, float]
) -> np.ndarray:
    """Premium (EUR/t) of each link, by product group if it differs."""
    if not isinstance(premium, dict):
        return np.full(len(links), premium)
    groups = _bank_group(n, links)
    return groups.map(premium).fillna(0.0).to_numpy(dtype=float)


def _bank_group(n: pypsa.Network, links: pd.Index) -> pd.Series:
    """Product group; the shared steps (no lifetime) are the DRI fuels."""
    carrier = n.links.carrier[links]
    shared = ~np.isfinite(n.links.lifetime[links])
    return carrier.where(~shared, "shared").map(product_group)


def _under_contract(vintage: int, period: int, contract: int) -> bool:
    return vintage <= period < vintage + contract


def _industrial_bank_rates(n: pypsa.Network) -> pd.DataFrame | None:
    """Premium x avoided emissions (EUR per unit of bus0 flow) per snapshot
    and link; None if off."""
    setting = _industrial_bank_setting(n)
    if setting is None:
        return None
    contract, premiums, _ = setting
    a = industrial_bank_coefficients(n)
    period = n.snapshots.get_level_values(0).to_numpy()
    rates = pd.DataFrame(0.0, index=n.snapshots, columns=a.index)
    vintaged = np.isfinite(n.links.lifetime[a.index])
    build = n.links.build_year[a.index]
    shared = a.index[~vintaged]
    # at least the premium of newer vintages, not paid (scripts/industrial_bank.py, Replacement)
    standing = vintaged & ~n.links.p_nom_extendable[a.index].astype(bool)
    for p in n.investment_periods:
        active = {v: q for v, q in premiums.items() if _under_contract(v, p, contract)}
        for v, premium in active.items():
            cols = a.index[(vintaged & (build == v)) | (standing & (build < v))]
            rates.loc[period == p, cols] = np.maximum(
                rates.loc[period == p, cols],
                _link_premium(n, cols, premium) * a[cols].to_numpy(),
            )
        if active:
            rates.loc[period == p, shared] = (
                np.mean([_link_premium(n, shared, q) for q in active.values()], axis=0)
                * a[shared].to_numpy()
            )
    return rates.loc[:, (rates != 0).any()]


def add_industrial_bank_premium(n: pypsa.Network) -> None:
    """INDUSTRIAL_BANK: the premium lowers the marginal cost of the plants
    under contract (raises it for the shared fossil steps) in the contract
    periods, so the objective counts the payments, and the unpaid premium of
    standing plants, as a negative cost."""
    rates = _industrial_bank_rates(n)
    if rates is None or rates.empty:
        return
    base = n.get_switchable_as_dense("Link", "marginal_cost")[rates.columns]
    others = n.links_t.marginal_cost.drop(columns=rates.columns, errors="ignore")
    n.links_t.marginal_cost = pd.concat([others, base - rates], axis=1)
    logger.info(
        f"Industrial Decarbonisation Bank: premium on {rates.shape[1]} links "
        f"({', '.join(sorted(n.links.carrier[rates.columns].unique()))})"
    )


def add_industrial_bank_limit(n: pypsa.Network) -> None:
    """
    INDUSTRIAL_BANK "limit_mt": the tonnes of a vintage and product group paid
    per year at most. The premium lowers the marginal cost of every tonne
    (add_industrial_bank_premium), so the tonnes above the limit cost it again.
    """
    setting = _industrial_bank_setting(n)
    limits = json.loads(os.environ.get("INDUSTRIAL_BANK", "{}")).get("limit_mt", {})
    if setting is None or not limits:
        return
    _, premiums, _ = setting
    a = industrial_bank_coefficients(n)
    build = n.links.build_year[a.index]
    shared = ~np.isfinite(n.links.lifetime[a.index])
    group = _bank_group(n, a.index)
    p = n.model["Link-p"]
    period = n.snapshots.get_level_values(0)
    for vintage, groups in limits.items():
        for g, by_period in groups.items():
            premium = premiums[int(vintage)][g]
            links = a.index[(group == g) & (shared | (build == int(vintage)))]
            for t, limit in by_period.items():
                if int(t) not in n.investment_periods or links.empty:
                    continue
                sns = n.snapshots[period == int(t)]
                weight = n.snapshot_weightings.generators[sns].to_numpy()
                kt = xr.DataArray(
                    np.outer(weight, a[links]) / 1e3,
                    coords={"snapshot": sns, "name": links},
                    dims=("snapshot", "name"),
                )
                name = f"IndustrialBankUnpaid-{g}-{vintage}-{t}"
                unpaid = n.model.add_variables(lower=0, name=name)
                n.model.add_constraints(
                    (p.sel(snapshot=sns, name=links) * kt).sum() - unpaid
                    <= float(limit) * 1e3,
                    name=name,
                )
                years = float(n.investment_period_weightings.objective[int(t)])
                n.model.objective = n.model.objective + premium * 1e3 * years * unpaid
                logger.info(
                    f"{name}: premium on at most {float(limit):.2f} Mt/yr "
                    f"({len(links)} links)"
                )


# fixed costs (share of the investment per year, cost data) of the routes the
# bank pays a premium to
INDUSTRIAL_BANK_FOM = {
    "EAF": 0.30,
    "SMR CC": 0.05,
    "methanolisation": 0.03,
    "cement emission CC": 0.07,
    "gas for industry CC": 0.03,
    "electric steam cracker": 0.0,  # as the naphtha cracker (no fixed costs)
    "H2 Electrolysis": 0.04,
}
INDUSTRIAL_BANK_HEAT_FOM = {  # "heat<band> industry <plant>"
    "heat pump": 0.001,
    "electric boiler": 0.014,
    "hydrogen": 0.012,
    "solid biomass": 0.06,
    "solid biomass CC": 0.04,
    "gas CC": 0.03,
}
CAPTURE_FOM = 0.03  # other process emissions capture units


def lower_industrial_bank_wacc(n: pypsa.Network, config: dict) -> None:
    """Option --industrial-bank-wacc-cut: plants that get the premium are
    financed at the WACC of the cost data minus the cut over their lifetime
    (annuity part of the capital cost; fixed costs unchanged)."""
    setting = _industrial_bank_setting(n)
    if setting is None or not setting[2]:
        return
    _, premiums, cut = setting
    wacc = config["costs"]["fill_values"]["discount rate"]
    a = industrial_bank_coefficients(n)
    links = n.links.loc[a.index[a > 0]]
    links = links[np.isfinite(links.lifetime) & links.build_year.isin(list(premiums))]
    paid = pd.Series(0.0, index=links.index)
    for vintage, premium in premiums.items():
        cols = links.index[links.build_year == vintage]
        paid[cols] = _link_premium(n, cols, premium)
    links = links[paid > 0]
    fom = links.carrier.map(INDUSTRIAL_BANK_FOM)
    heat_plant = links.carrier.str.extract(r"^heat\S+ industry (.+)$")[0]
    fom = fom.fillna(heat_plant.map(INDUSTRIAL_BANK_HEAT_FOM))
    capture = links.carrier.str.endswith(("process emissions CC", " emission CC"))
    fom = fom.where(fom.notna() | ~capture, CAPTURE_FOM)
    if fom.isna().any():
        raise ValueError(f"no fixed costs for {set(links.carrier[fom.isna()])}")
    factor = (annuity(wacc - cut, links.lifetime) + fom) / (
        annuity(wacc, links.lifetime) + fom
    )
    n.links.loc[links.index, "capital_cost"] *= factor
    logger.info(
        f"Industrial Decarbonisation Bank: WACC {wacc:.1%} -> {wacc - cut:.1%}, capital "
        f"cost factors {factor.groupby(links.carrier).mean().round(3).to_dict()}"
    )


def industrial_bank_avoided_mt(
    n: pypsa.Network,
) -> dict[str, dict[str, dict[str, float]]]:
    """Avoided emissions (Mt/yr) per vintage, route (link carrier) and period
    of a solve with INDUSTRIAL_BANK; the shared steps' charge (route
    "shared") split evenly between the vintages under contract (as their
    mean premium)."""
    setting = _industrial_bank_setting(n)
    if setting is None:
        return {}
    contract, premiums, _ = setting
    a = industrial_bank_coefficients(n)
    weight = n.snapshot_weightings.generators
    flows = (
        n.links_t.p0.reindex(columns=a.index, fill_value=0.0).mul(weight, axis=0) * a
    )
    by_period = flows.groupby(level=0).sum().T / 1e6  # links x period
    vintaged = np.isfinite(n.links.lifetime[a.index])
    build = n.links.build_year[a.index]
    out = {}
    for v in premiums:
        cols = a.index[vintaged & (build == v)]
        periods = [p for p in n.investment_periods if _under_contract(v, p, contract)]
        routes = by_period.loc[cols, periods].groupby(n.links.carrier[cols]).sum()
        out[str(v)] = {
            r: {str(p): float(x) for p, x in row.items()}
            for r, row in routes.iterrows()
        }
    for p in n.investment_periods:
        active = [v for v in premiums if _under_contract(v, p, contract)]
        charge = float(by_period.loc[a.index[~vintaged], p].sum())
        for v in active:
            out[str(v)].setdefault("shared", {})[str(p)] = charge / len(active)
    return out


def prepare_network(
    n: pypsa.Network,
    config: dict,
    solve_opts: dict,
    foresight: str,
    planning_horizons: str | None,
    co2_sequestration_potential: dict[str, float],
    limit_max_growth: dict[str, Any] | None = None,
    rolling_horizon: bool = False,
) -> dict:
    """
    Prepare network with various constraints and modifications.

    Parameters
    ----------
    n : pypsa.Network
        The PyPSA network instance
    config : dict
        Configuration dictionary
    solve_opts : Dict
        Dictionary of solving options containing clip_p_max_pu, load_shedding etc.
    foresight : str
        Planning foresight type ('myopic' or 'perfect')
    planning_horizons : str or None
        The current planning horizon year or None for perfect foresight
    co2_sequestration_potential : Dict[str, float]
        CO2 sequestration potential constraints by year

    Returns
    -------
    dict
        The noise added to the costs (noisy_costs), keyed by (component,
        attribute), for remove_cost_noise after the solve
    """
    allow_industry_retirement(n)
    add_industrial_bank_premium(n)
    lower_industrial_bank_wacc(n, config)

    if "clip_p_max_pu" in solve_opts:
        for df in (
            n.generators_t.p_max_pu,
            n.generators_t.p_min_pu,
            n.links_t.p_max_pu,
            n.links_t.p_min_pu,
            n.storage_units_t.inflow,
        ):
            df.where(df.abs() > solve_opts["clip_p_max_pu"], other=0.0, inplace=True)

    if fixed_size := solve_opts.get("fix_zero_cost_capacities"):
        fix_zero_cost_capacities(n, fixed_size)

    if (load_shedding := solve_opts.get("load_shedding", {})).get("enable", False):
        # intersect between macroeconomic and surveybased willingness to pay
        # http://journal.frontiersin.org/article/10.3389/fenrg.2015.00055/full
        add_load_balance_components(n, load_shedding)

    if (load_sinks := solve_opts.get("load_sinks", {})).get("enable", False):
        add_load_balance_components(n, load_sinks, sign=-1)

    if solve_opts.get("curtailment_mode"):
        n.add("Carrier", "curtailment", color="#fedfed", nice_name="Curtailment")
        n.generators_t.p_min_pu = n.generators_t.p_max_pu
        buses_i = n.buses.query("carrier == 'AC'").index
        n.add(
            "Generator",
            buses_i,
            suffix=" curtailment",
            bus=buses_i,
            p_min_pu=-1,
            p_max_pu=0,
            marginal_cost=-0.1,
            carrier="curtailment",
            p_nom=1e6,
        )

    cost_noise = {}
    if solve_opts.get("noisy_costs"):
        for t in n.components:
            # if 'capital_cost' in t.static:
            #    t.static['capital_cost'] += 1e1 + 2.*(np.random.random(len(t.static)) - 0.5)
            if "marginal_cost" in t.static:
                noise = 1e-2 + 2e-3 * (np.random.random(len(t.static)) - 0.5)
                t.static["marginal_cost"] += noise
                cost_noise[(t.name, "marginal_cost")] = pd.Series(noise, t.static.index)

        for t in n.components[["Line", "Link"]]:
            if t.static.empty:
                continue
            noise = (1e-1 + 2e-2 * (np.random.random(len(t.static)) - 0.5)) * t.static[
                "length"
            ]
            t.static["capital_cost"] += noise
            cost_noise[(t.name, "capital_cost")] = pd.Series(noise, t.static.index)

    if solve_opts.get("nhours"):
        nhours = solve_opts["nhours"]
        n.set_snapshots(n.snapshots[:nhours])
        n.snapshot_weightings[:] = 8760.0 / nhours

    if foresight == "perfect":
        add_land_use_constraint(n)
        if limit_max_growth is not None and limit_max_growth["enable"]:
            add_max_growth(n, limit_max_growth)

    if n.stores.carrier.eq("co2 sequestered").any():
        limit_dict = co2_sequestration_potential
        add_co2_sequestration_limit(
            n, limit_dict=limit_dict, planning_horizons=planning_horizons
        )

    # Apply autarky constraint if configured
    autarky_cfg = config["electricity"]["autarky"]
    if autarky_cfg["enable"]:
        only_crossborder = autarky_cfg["by_country"]
        enforce_autarky(n, only_crossborder=only_crossborder)

    # rolling horizon disables cyclic storage
    if rolling_horizon:
        n.storage_units.cyclic_state_of_charge = False
        n.storage_units.state_of_charge_initial = 0
        n.stores.e_cyclic = False
        n.stores.e_initial = 0

    return cost_noise


def remove_cost_noise(n: pypsa.Network, cost_noise: dict) -> None:
    """
    Take the noise of noisy_costs out of the solved network before it is
    saved: myopic and rolling runs carry solved assets into the next solve,
    which adds noise again, so older assets would accumulate it (about 0.01
    EUR/MWh per solve) and look dearer to operate than new ones.
    """
    for (component, attr), noise in cost_noise.items():
        static = n.components[component].static
        idx = noise.index.intersection(static.index)
        static.loc[idx, attr] -= noise[idx]


def add_CCL_constraints(
    n: pypsa.Network, config: dict, planning_horizons: str | None
) -> None:
    """
    Add CCL (country & carrier limit) constraint to the network.

    Add minimum and maximum levels of generator nominal capacity per carrier
    for individual countries. Opts and path for agg_p_nom_minmax.csv must be defined
    in config.yaml. Default file is available at data/agg_p_nom_minmax.csv.

    Parameters
    ----------
    n : pypsa.Network
        The PyPSA network instance
    config : dict
        Configuration dictionary
    planning_horizons : str, optional
        The current planning horizon year or None in perfect foresight

    Example
    -------
    scenario:
        opts: [Co2L-CCL-24h]
    electricity:
        agg_p_nom_limits: data/agg_p_nom_minmax.csv
    """

    assert planning_horizons is not None, (
        "add_CCL_constraints are not implemented for perfect foresight, yet"
    )

    agg_p_nom_minmax = pd.read_csv(
        config["solving"]["agg_p_nom_limits"]["file"], index_col=[0, 1], header=[0, 1]
    )[planning_horizons]
    logger.info("Adding generation capacity constraints per carrier and country")
    p_nom = n.model["Generator-p_nom"]

    gens = n.generators.query("p_nom_extendable")

    if config["solving"]["agg_p_nom_limits"]["agg_offwind"]:
        rename_offwind = {
            "offwind-ac": "offwind-all",
            "offwind-dc": "offwind-all",
            "offwind-float": "offwind-all",
            "offwind": "offwind-all",
        }
        gens = gens.replace(rename_offwind)
    if config["solving"]["agg_p_nom_limits"]["agg_solar"]:
        rename_solar = {
            "solar": "solar-all",
            "solar-hsat": "solar-all",
            "solar rooftop": "solar-all",
        }
        gens = gens.replace(rename_solar)
    grouper = pd.concat([gens.bus.map(n.buses.country), gens.carrier], axis=1)
    lhs = p_nom.groupby(grouper).sum().rename(bus="country")

    if config["solving"]["agg_p_nom_limits"]["include_existing"]:
        gens_cst = n.generators.query("~p_nom_extendable").rename_axis(
            index="Generator-cst"
        )
        gens_cst = gens_cst[
            (gens_cst["build_year"] + gens_cst["lifetime"]) >= int(planning_horizons)
        ]
        if config["solving"]["agg_p_nom_limits"]["agg_offwind"]:
            gens_cst = gens_cst.replace(rename_offwind)
        if config["solving"]["agg_p_nom_limits"]["agg_solar"]:
            gens_cst = gens_cst.replace(rename_solar)
        rhs_cst = (
            pd.concat(
                [gens_cst.bus.map(n.buses.country), gens_cst[["carrier", "p_nom"]]],
                axis=1,
            )
            .groupby(["bus", "carrier"])
            .sum()
        )
        rhs_cst.index = rhs_cst.index.rename({"bus": "country"})
        rhs_min = agg_p_nom_minmax["min"].dropna()
        idx_min = rhs_min.index.join(rhs_cst.index, how="left")
        rhs_min = rhs_min.reindex(idx_min).fillna(0)
        rhs = (rhs_min - rhs_cst.reindex(idx_min).fillna(0).p_nom).dropna()
        rhs[rhs < 0] = 0
        minimum = xr.DataArray(rhs).rename(dim_0="group")
    else:
        minimum = xr.DataArray(agg_p_nom_minmax["min"].dropna()).rename(dim_0="group")

    index = minimum.indexes["group"].intersection(lhs.indexes["group"])
    if not index.empty:
        n.model.add_constraints(
            lhs.sel(group=index) >= minimum.loc[index], name="agg_p_nom_min"
        )

    if config["solving"]["agg_p_nom_limits"]["include_existing"]:
        rhs_max = agg_p_nom_minmax["max"].dropna()
        idx_max = rhs_max.index.join(rhs_cst.index, how="left")
        rhs_max = rhs_max.reindex(idx_max).fillna(0)
        rhs = (rhs_max - rhs_cst.reindex(idx_max).fillna(0).p_nom).dropna()
        rhs[rhs < 0] = 0
        maximum = xr.DataArray(rhs).rename(dim_0="group")
    else:
        maximum = xr.DataArray(agg_p_nom_minmax["max"].dropna()).rename(dim_0="group")

    index = maximum.indexes["group"].intersection(lhs.indexes["group"])
    if not index.empty:
        n.model.add_constraints(
            lhs.sel(group=index) <= maximum.loc[index], name="agg_p_nom_max"
        )


def add_EQ_constraints(n: pypsa.Network, o: str, scaling: float = 1e-1) -> None:
    """
    Add equity constraints to the network.

    Currently this is only implemented for the electricity sector only.

    Opts must be specified in the config.yaml.

    Parameters
    ----------
    n : pypsa.Network
    o : str

    Example
    -------
    scenario:
        opts: [Co2L-EQ0.7-24h]

    Require each country or node to on average produce a minimal share
    of its total electricity consumption itself. Example: EQ0.7c demands each country
    to produce on average at least 70% of its consumption; EQ0.7 demands
    each node to produce on average at least 70% of its consumption.
    """
    # TODO: Generalize to cover myopic and other sectors?
    float_regex = r"[0-9]*\.?[0-9]+"
    level = float(re.findall(float_regex, o)[0])
    if o[-1] == "c":
        ggrouper = n.generators.bus.map(n.buses.country)
        lgrouper = n.loads.bus.map(n.buses.country)
        sgrouper = n.storage_units.bus.map(n.buses.country)
    else:
        ggrouper = n.generators.bus
        lgrouper = n.loads.bus
        sgrouper = n.storage_units.bus
    load = (
        n.snapshot_weightings.generators @ n.loads_t.p_set.T.groupby(lgrouper).sum().T
    )
    eff = n.storage_units.efficiency_dispatch
    inflow = n.storage_units_t.inflow
    inflow = (
        n.snapshot_weightings.stores
        @ (inflow * eff[inflow.columns]).T.groupby(sgrouper).sum().T
    )
    inflow = inflow.reindex(load.index).fillna(0.0)
    rhs = scaling * (level * load - inflow)
    p = n.model["Generator-p"]
    lhs_gen = (
        (p * (n.snapshot_weightings.generators * scaling))
        .groupby(ggrouper.to_xarray())
        .sum()
        .sum("snapshot")
    )
    # TODO: double check that this is really needed, why do have to subtract the spillage
    if not n.storage_units_t.inflow.empty:
        spillage = n.model["StorageUnit-spill"]
        lhs_spill = (
            (spillage * (-n.snapshot_weightings.stores * scaling) * eff.to_xarray())
            .groupby(sgrouper.to_xarray())
            .sum()
            .sum("snapshot")
        )
        lhs = lhs_gen + lhs_spill
    else:
        lhs = lhs_gen
    n.model.add_constraints(lhs >= rhs, name="equity_min")


def add_BAU_constraints(n: pypsa.Network, config: dict) -> None:
    """
    Add business-as-usual (BAU) constraints for minimum capacities.

    Parameters
    ----------
    n : pypsa.Network
        PyPSA network instance
    config : dict
        Configuration dictionary containing BAU minimum capacities
    """
    mincaps = pd.Series(config["electricity"]["BAU_mincapacities"])
    p_nom = n.model["Generator-p_nom"]
    ext_i = n.generators.query("p_nom_extendable")
    ext_carrier_i = xr.DataArray(ext_i.carrier)
    lhs = p_nom.groupby(ext_carrier_i).sum()
    rhs = mincaps[lhs.indexes["carrier"]].rename_axis("carrier")
    n.model.add_constraints(lhs >= rhs, name="bau_mincaps")


# TODO: think about removing or make per country
def add_SAFE_constraints(n: pypsa.Network, config: dict) -> None:
    """
    Add a capacity reserve margin of a certain fraction above the peak demand.
    Renewable generators and storage do not contribute. Ignores network.

    Parameters
    ----------
    n : pypsa.Network
        The PyPSA network instance.
    config : dict
        Configuration dictionary.

    Example
    -------
    config.yaml requires to specify opts:

    scenario:
        opts: [Co2L-SAFE-24h]
    electricity:
        SAFE_reservemargin: 0.1
    Which sets a reserve margin of 10% above the peak demand.
    """
    peakdemand = n.loads_t.p_set.sum(axis=1).max()
    margin = 1.0 + config["electricity"]["SAFE_reservemargin"]
    reserve_margin = peakdemand * margin
    conventional_carriers = config["electricity"]["conventional_carriers"]  # noqa: F841
    ext_gens_i = n.generators.query(
        "carrier in @conventional_carriers & p_nom_extendable"
    ).index
    p_nom = n.model["Generator-p_nom"].loc[ext_gens_i]
    lhs = p_nom.sum()
    exist_conv_caps = n.generators.query(
        "~p_nom_extendable & carrier in @conventional_carriers"
    ).p_nom.sum()
    rhs = reserve_margin - exist_conv_caps
    n.model.add_constraints(lhs >= rhs, name="safe_mintotalcap")


def add_operational_reserve_margin(
    n: pypsa.Network, sns: pd.DatetimeIndex, config: dict
) -> None:
    """
    Build reserve margin constraints based on the formulation given in
    https://genxproject.github.io/GenX.jl/stable/Model_Reference/core/#Operational-Reserves.

    Parameters
    ----------
    n : pypsa.Network
        The PyPSA network instance.
    sns : pd.DatetimeIndex
        Snapshots for the simulation.
    config : dict
        Configuration dictionary.

    Example
    -------
    config.yaml requires to specify operational_reserve:
    operational_reserve:
        activate: true
        epsilon_load: 0.02 # percentage of load at each snapshot
        epsilon_vres: 0.02 # percentage of VRES at each snapshot
        contingency: 4000 # MW
    """
    reserve_config = config["electricity"]["operational_reserve"]
    EPSILON_LOAD = reserve_config["epsilon_load"]
    EPSILON_VRES = reserve_config["epsilon_vres"]
    CONTINGENCY = reserve_config["contingency"]

    vres_carriers = [  # noqa: F841
        "ror" if c == "hydro" else c
        for c in config["electricity"]["renewable_carriers"]
    ]
    gen_i = n.generators.query("carrier != 'load'").index  # exclude load shedding
    fix_i = n.generators.loc[gen_i].query("not p_nom_extendable").index
    ext_i = n.generators.loc[gen_i].query("p_nom_extendable").index
    vres_i = n.generators.loc[gen_i].query("carrier in @vres_carriers").index

    # Reserve Variables
    n.model.add_variables(0, np.inf, coords=[sns, gen_i], name="Generator-r")
    reserve = n.model["Generator-r"]
    lhs = reserve.sum("name")

    # Share of extendable renewable capacities
    if not ext_i.empty and not vres_i.empty:
        capacity_factor = n.generators_t.p_max_pu[vres_i.intersection(ext_i)]
        p_nom_vres = n.model["Generator-p_nom"].loc[vres_i.intersection(ext_i)]
        lhs += (p_nom_vres * (-EPSILON_VRES * xr.DataArray(capacity_factor))).sum(
            "name"
        )

    # Total demand per t
    demand = n.get_switchable_as_dense("Load", "p_set").sum(axis=1)

    # VRES potential of non extendable generators
    capacity_factor = n.generators_t.p_max_pu[vres_i.difference(ext_i)]
    renewable_capacity = n.generators.p_nom[vres_i.difference(ext_i)]
    potential = (capacity_factor * renewable_capacity).sum(axis=1)

    # Right-hand-side
    rhs = EPSILON_LOAD * demand + EPSILON_VRES * potential + CONTINGENCY

    n.model.add_constraints(lhs >= rhs, name="reserve_margin")

    # additional constraint that capacity is not exceeded

    dispatch = n.model["Generator-p"].sel(name=gen_i)
    reserve = n.model["Generator-r"]
    lhs = dispatch + reserve

    p_max_pu = n.get_switchable_as_dense("Generator", "p_max_pu")

    if not ext_i.empty:
        capacity_variable = n.model["Generator-p_nom"].sel(name=ext_i)
        lhs -= capacity_variable * xr.DataArray(p_max_pu[ext_i])

    capacity_fixed = n.generators.p_nom[fix_i]
    rhs = (p_max_pu[fix_i] * capacity_fixed).reindex(columns=gen_i, fill_value=0)

    n.model.add_constraints(lhs <= rhs, name="Generator-p-reserve-upper")


def add_TES_energy_to_power_ratio_constraints(n: pypsa.Network) -> None:
    """
    Add TES constraints to the network.

    For each TES storage unit, enforce:
        Store-e_nom - etpr * Link-p_nom == 0

    Parameters
    ----------
    n : pypsa.Network
        A PyPSA network with TES and heating sectors enabled.

    Raises
    ------
    KeyError
        If a TES charger has no extendable store of the same name.
    """
    if n.links.empty or n.stores.empty:
        return

    chargers = n.links.index[
        n.links.index.str.contains("water tanks charger|water pits charger")
        & n.links.p_nom_extendable
    ]
    stores = n.stores.index[
        n.stores.index.str.contains("water tanks|water pits")
        & n.stores.e_nom_extendable
    ]

    if chargers.empty or stores.empty:
        logger.debug(
            "No valid extendable charger links or stores found for TES energy-to-power constraints.Not enforcing TES energy-to-power ratio constraints!"
        )
        return

    ratio = n.links.loc[chargers, "energy to power ratio"].values
    e_nom = n.model["Store-e_nom"].loc[chargers.str.replace(" charger", "")]
    lhs = e_nom.sub(ratio * n.model["Link-p_nom"].loc[chargers], join="override")

    n.model.add_constraints(lhs == 0, name="TES_energy_to_power_ratio")


def add_TES_charger_ratio_constraints(n: pypsa.Network) -> None:
    """
    Add TES charger ratio constraints.

    For each TES unit, enforce:
        Link-p_nom(charger) - efficiency * Link-p_nom(discharger) == 0

    Parameters
    ----------
    n : pypsa.Network
        A PyPSA network with TES and heating sectors enabled.

    Raises
    ------
    KeyError
        If a TES charger has no extendable discharger of the same name.
    """
    if n.links.empty:
        return

    chargers = n.links.index[
        n.links.index.str.contains(
            "water tanks charger|water pits charger|aquifer thermal energy storage charger"
        )
        & n.links.p_nom_extendable
    ]
    dischargers = n.links.index[
        n.links.index.str.contains(
            "water tanks discharger|water pits discharger|aquifer thermal energy storage discharger"
        )
        & n.links.p_nom_extendable
    ]

    if chargers.empty or dischargers.empty:
        logger.debug(
            "No valid extendable TES discharger or charger links found for TES charger ratio constraints. Not enforcing TES charger_ratio constraints."
        )
        return

    add_charger_ratio_constraints(n, chargers, "TES_charger_ratio")


def add_charger_ratio_constraints(
    n: pypsa.Network, chargers: pd.Index, name: str
) -> None:
    """Size each charger to its discharger, i.e. charger_size = efficiency * discharger_size."""
    dischargers = chargers.str.replace(" charger", " discharger")
    efficiency = n.links.efficiency[dischargers].values
    p_nom = n.model["Link-p_nom"]
    discharger_p_nom = efficiency * p_nom.loc[dischargers]
    lhs = p_nom.loc[chargers].sub(discharger_p_nom, join="override")

    n.model.add_constraints(lhs == 0, name=name)


def add_battery_constraints(n: pypsa.Network) -> None:
    """
    Add constraint ensuring that charger = discharger, i.e.
    1 * charger_size - efficiency * discharger_size = 0
    """
    if not n.links.p_nom_extendable.any():
        return

    extendable = n.links.index[n.links.p_nom_extendable]
    chargers = extendable[extendable.str.contains("battery charger")]

    add_charger_ratio_constraints(n, chargers, "Link-charger_ratio")


def add_lossy_bidirectional_link_constraints(n: pypsa.Network) -> None:
    if not n.links.p_nom_extendable.any() or not any(n.links.get("reversed", [])):
        return

    carriers = n.links.loc[n.links.reversed, "carrier"].unique()  # noqa: F841
    backwards = n.links.query(
        "carrier in @carriers and p_nom_extendable and reversed and active"
    ).index
    forwards = backwards.str.replace("-reversed", "")
    p_nom = n.model["Link-p_nom"]
    lhs = p_nom.loc[backwards].sub(p_nom.loc[forwards], join="override")
    n.model.add_constraints(lhs == 0, name="Link-bidirectional_sync")


def add_chp_constraints(n: pypsa.Network) -> None:
    electric = (
        n.links.index.str.contains("urban central")
        & n.links.index.str.contains("CHP")
        & n.links.index.str.contains("electric")
    )
    heat = (
        n.links.index.str.contains("urban central")
        & n.links.index.str.contains("CHP")
        & n.links.index.str.contains("heat")
    )

    electric_ext = n.links[electric].query("p_nom_extendable").index
    heat_ext = n.links[heat].query("p_nom_extendable").index

    electric_fix = n.links[electric].query("~p_nom_extendable").index
    heat_fix = n.links[heat].query("~p_nom_extendable").index

    p = n.model["Link-p"]  # dimension: [time, link]

    # output ratio between heat and electricity and top_iso_fuel_line for extendable
    if not electric_ext.empty:
        p_nom = n.model["Link-p_nom"]

        lhs = (
            p_nom.loc[electric_ext]
            * (n.links.p_nom_ratio * n.links.efficiency)[electric_ext].values
            - p_nom.loc[heat_ext] * n.links.efficiency[heat_ext].values
        )
        n.model.add_constraints(lhs == 0, name="chplink-fix_p_nom_ratio")

        lhs = p.loc[:, electric_ext] + p.loc[:, heat_ext] - p_nom.loc[electric_ext]
        n.model.add_constraints(lhs <= 0, name="chplink-top_iso_fuel_line_ext")

    # top_iso_fuel_line for fixed
    if not electric_fix.empty:
        lhs = p.loc[:, electric_fix] + p.loc[:, heat_fix]
        rhs = n.links.p_nom[electric_fix]
        n.model.add_constraints(lhs <= rhs, name="chplink-top_iso_fuel_line_fix")

    # back-pressure
    if not electric.empty:
        lhs = (
            p.loc[:, heat] * (n.links.efficiency[heat] * n.links.c_b[electric].values)
            - p.loc[:, electric] * n.links.efficiency[electric]
        )
        n.model.add_constraints(lhs <= rhs, name="chplink-backpressure")


def add_dc_vintage_expansion_limit(n: pypsa.Network) -> None:
    """
    Cap the combined capacity of all investment-period vintages of a DC link.

    In perfect foresight, prepare_perfect_foresight turns each line (and each
    extendable DC link) into one extendable link per period, named
    ``<name>-<period>``, each carrying the full ``p_nom_max``. Without this
    constraint the vintages' bounds add up, so a corridor could reach a multiple
    of the ``s_nom_max`` it has in the myopic pathway.
    """
    dc = n.links.query("carrier == 'DC' and p_nom_extendable")
    periods = "|".join(str(p) for p in n.investment_periods)
    corridor = pd.Series(
        dc.index.str.replace(rf"-({periods})$", "", regex=True), index=dc.index
    )
    corridor = corridor[corridor.duplicated(keep=False)]
    p_nom_max = dc.p_nom_max[corridor.index].groupby(corridor).max()
    p_nom_max = p_nom_max[np.isfinite(p_nom_max)]
    corridor = corridor[corridor.isin(p_nom_max.index)]
    if corridor.empty:
        return

    groups = xr.DataArray(
        corridor.values, coords={"name": corridor.index}, dims="name", name="corridor"
    )
    lhs = n.model["Link-p_nom"].loc[corridor.index].groupby(groups).sum()
    rhs = xr.DataArray(p_nom_max.rename_axis("corridor"))

    n.model.add_constraints(lhs <= rhs, name="Link-DC_vintage_expansion_limit")
    logger.info(f"Capped combined vintage capacity for {len(p_nom_max)} DC corridors.")


def add_pipe_retrofit_constraint(n: pypsa.Network) -> None:
    """
    Add constraint for retrofitting existing CH4 pipelines to H2 pipelines.
    """
    if "reversed" not in n.links.columns:
        n.links["reversed"] = False
    gas_pipes_i = n.links.query(
        "carrier == 'gas pipeline' and p_nom_extendable and ~reversed and active"
    ).index
    h2_retrofitted_i = n.links.query(
        "carrier == 'H2 pipeline retrofitted' and p_nom_extendable and ~reversed and active"
    ).index

    if h2_retrofitted_i.empty or gas_pipes_i.empty:
        return

    gas_pipes_i = h2_retrofitted_i.str.replace(r"-\d{4}$", "", regex=True).str.replace(
        "H2 pipeline retrofitted", "gas pipeline"
    )
    if gas_pipes_i.has_duplicates:
        raise NotImplementedError(
            "Pipe retrofitting with several H2 build years per gas pipeline "
            "(perfect foresight) is not supported."
        )
    p_nom = n.model["Link-p_nom"]

    config = n.config
    CH4_per_H2 = 1 / config["sector"]["H2_retrofit_capacity_per_CH4"]
    h2_p_nom = CH4_per_H2 * p_nom.loc[h2_retrofitted_i]
    lhs = p_nom.loc[gas_pipes_i].add(h2_p_nom, join="override")
    rhs = n.links.p_nom[gas_pipes_i]
    n.model.add_constraints(lhs == rhs, name="Link-pipe_retrofit")


def add_flexible_egs_constraint(n: pypsa.Network) -> None:
    """
    Limit each geothermal reservoir to the capacity of the wells at its surface bus.
    """
    wells = n.links.query("carrier == 'geothermal heat'")
    new_wells = wells.query("p_nom_extendable")
    reservoirs = n.storage_units.query(
        "carrier == 'geothermal heat' and p_nom_extendable"
    )
    reservoir_p_nom = n.model["StorageUnit-p_nom"].loc[reservoirs.index]
    well_p_nom = n.model["Link-p_nom"].loc[new_wells.index]
    lhs = reservoir_p_nom.groupby(reservoirs.bus).sum()
    rhs = well_p_nom.groupby(new_wells.bus1.rename("bus")).sum()
    existing = (
        wells.query("not p_nom_extendable")
        .groupby("bus1")
        .p_nom.sum()
        .reindex(reservoirs.bus.unique(), fill_value=0.0)
        .rename_axis("bus")
    )

    n.model.add_constraints(
        lhs - rhs <= existing.to_xarray(),
        name="upper_bound_charging_capacity_of_geothermal_reservoir",
    )


def add_import_limit_constraint(n: pypsa.Network, sns: pd.DatetimeIndex) -> None:
    """
    Add constraint for limiting green energy imports (synthetic and biomass).
    Does not include fossil fuel imports.
    """

    nyears = n.snapshot_weightings.generators.sum() / 8760

    import_links = n.links.loc[n.links.carrier.str.contains("import")].index
    import_gens = n.generators.loc[n.generators.carrier.str.contains("import")].index

    config = n.config
    limit = config["sector"]["imports"]["limit"]
    limit_sense = config["sector"]["imports"]["limit_sense"]

    if (import_links.empty and import_gens.empty) or not np.isfinite(limit):
        return

    weightings = n.snapshot_weightings.loc[sns, "generators"]

    # everything needs to be in MWh_fuel
    eff = n.links.loc[import_links, "efficiency"]

    p_gens = n.model["Generator-p"].loc[sns, import_gens]
    p_links = n.model["Link-p"].loc[sns, import_links]

    lhs = (p_gens * weightings).sum() + (p_links * eff * weightings).sum()

    rhs = limit * 1e6 * nyears

    n.model.add_constraints(lhs, limit_sense, rhs, name="import_limit")


def add_co2_atmosphere_constraint(
    n: pypsa.Network, snapshots: pd.DatetimeIndex
) -> None:
    glcs = n.global_constraints[n.global_constraints.type == "co2_atmosphere"]

    if glcs.empty:
        return
    for name, glc in glcs.iterrows():
        carattr = glc.carrier_attribute
        emissions = n.carriers.query(f"{carattr} != 0")[carattr]

        if emissions.empty:
            continue

        stores = emission_stores(n, emissions.index)
        if not stores.empty:
            last_i = snapshots[-1]
            lhs = n.model["Store-e"].loc[last_i, stores.index]
            rhs = glc.constant

            n.model.add_constraints(
                lhs, get_glc_sense(glc), rhs, name=f"GlobalConstraint-{name}"
            )


def extra_functionality(
    n: pypsa.Network,
    snapshots: pd.DatetimeIndex,
    planning_horizons: str | None = None,
    snakemake=None,
) -> None:
    """
    Add custom constraints and functionality.

    Parameters
    ----------
    n : pypsa.Network
        The PyPSA network instance with config and params attributes
    snapshots : pd.DatetimeIndex
        Simulation timesteps
    planning_horizons : str, optional
        The current planning horizon year or None in perfect foresight.

    Notes
    -----
    Collects supplementary constraints which will be passed to
    ``pypsa.optimization.optimize``.

    If you want to enforce additional custom constraints, this is a good
    location to add them. The arguments ``opts`` and
    ``snakemake.config`` are expected to be attached to the network.
    """
    config = n.config
    constraints = config["solving"].get("constraints", {})
    if constraints["BAU"] and n.generators.p_nom_extendable.any():
        add_BAU_constraints(n, config)
    if constraints["SAFE"] and n.generators.p_nom_extendable.any():
        add_SAFE_constraints(n, config)
    if constraints["CCL"] and n.generators.p_nom_extendable.any():
        add_CCL_constraints(n, config, planning_horizons)

    reserve = config["electricity"].get("operational_reserve", {})
    if reserve.get("activate"):
        if config["sector"]["enabled"]:
            logger.warning(
                "Operational reserve margin only considers electricity generators "
                "and ignores sector-coupling components."
            )
        add_operational_reserve_margin(n, snapshots, config)

    if EQ_o := constraints["EQ"]:
        add_EQ_constraints(n, EQ_o.replace("EQ", ""))

    if {"solar-hsat", "solar"}.issubset(
        config["electricity"]["renewable_carriers"]
    ) and {"solar-hsat", "solar"}.issubset(
        config["electricity"]["extendable_carriers"]["Generator"]
    ):
        add_solar_potential_constraints(n, config)

    add_TES_energy_to_power_ratio_constraints(n)
    add_TES_charger_ratio_constraints(n)
    add_battery_constraints(n)
    add_lossy_bidirectional_link_constraints(n)
    add_pipe_retrofit_constraint(n)
    if n._multi_invest:
        add_carbon_constraint(n, snapshots)
        add_carbon_budget_constraint(n, snapshots)
        if config["perfect_foresight"]["retrofit_gas_boilers"]:
            add_retrofit_gas_boiler_constraint(n, snapshots)
        add_dc_vintage_expansion_limit(n)
        add_industry_transition_limit(n)
        add_industrial_bank_limit(n)
    else:
        add_co2_atmosphere_constraint(n, snapshots)

    add_cement_biogenic_capture_limit(n)
    add_cement_capture_share(n)
    add_shipping_renewal_limit(n)

    egs = config["sector"]["enhanced_geothermal"]
    if egs["enable"] and egs["flexible"]:
        add_flexible_egs_constraint(n)

    if config["sector"]["imports"]["enable"]:
        add_import_limit_constraint(n, snapshots)

    if n.params.custom_extra_functionality:
        source_path = n.params.custom_extra_functionality
        assert os.path.exists(source_path), f"{source_path} does not exist"
        module_name = os.path.splitext(os.path.basename(source_path))[0]
        # load exactly this file: a module search via sys.path picked up a stray
        # copy of the same name in the working directory instead
        spec = importlib.util.spec_from_file_location(module_name, source_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        logger.info(
            f"Loaded custom extra functionality from {os.path.abspath(source_path)}"
        )
        custom_extra_functionality = getattr(module, module_name)
        custom_extra_functionality(n, snapshots, snakemake)


def check_objective_value(n: pypsa.Network, solving: dict, horizon: str) -> None:
    """
    Check if total system cost matches expected value within tolerance.

    The total system cost is the sum of capital and operational expenditure
    from `n.statistics`.

    Parameters
    ----------
    n : pypsa.Network
        Solved network
    solving : Dict
        Dictionary containing objective checking parameters
    horizon : str
        Planning horizon of the current solve, used to select the expected
        value for myopic foresight (per-horizon mapping)

    Raises
    ------
    ObjectiveValueError
        If total system cost differs from expected value beyond tolerance
    """
    check_objective = solving["check_objective"]
    if not check_objective["enable"]:
        return
    atol = check_objective["atol"]
    rtol = check_objective["rtol"]
    expected_value = check_objective["expected_value"]
    if isinstance(expected_value, dict):
        expected_value = expected_value[int(horizon)]
    system_cost = np.nansum(n.statistics.capex()) + np.nansum(n.statistics.opex())
    if not np.isclose(system_cost, expected_value, atol=atol, rtol=rtol):
        raise ObjectiveValueError(
            f"Total system cost {system_cost} differs from expected value "
            f"{expected_value} by more than {atol}."
        )


def period_years_override() -> dict[int, list[int]]:
    """
    Calendar years each investment period stands for, if set by the ETS/MSR
    drivers (PF_PERIOD_YEARS, JSON {period: [years]}), e.g. the centred mapping
    2030 -> 2028..2032 with the first period reduced to its future years.
    """
    return {
        int(p): v
        for p, v in json.loads(os.environ.get("PF_PERIOD_YEARS", "{}")).items()
    }


def apply_period_years(n: pypsa.Network, config: dict) -> None:
    """
    Discount weight of each investment period = sum of the social discount
    factors of the calendar years it stands for (PF_PERIOD_YEARS), relative to
    the first period's year as before. For a uniform shift (centred periods)
    this only scales all weights by a constant; it matters for a period that
    covers fewer years, e.g. the first one when part of it is history.
    """
    years = period_years_override()
    if not years or not len(n.investment_periods):
        return
    r = config["costs"]["social_discountrate"]
    base = n.investment_periods[0]
    for period in n.investment_periods:
        if int(period) in years:
            n.investment_period_weightings.at[period, "objective"] = sum(
                (1 + r) ** -(y - base) for y in years[int(period)]
            )
    logger.info(
        "Period weights from PF_PERIOD_YEARS: "
        f"{n.investment_period_weightings.objective.round(4).to_dict()}"
    )


def collect_kwargs(
    config: dict,
    solving: dict,
    planning_horizons: str | None = None,
    log_fn: str | None = None,
    mode: str = "single",
    horizon: int | None = None,
    overlap: int | None = None,
) -> tuple[dict, dict]:
    """
    Prepare keyword arguments separated for model creation and model solving.

    Parameters
    ----------
    config : dict
        Configuration dictionary containing solver settings
    solving : dict
        Dictionary of solving options and configuration
    planning_horizons : str, optional
        The current planning horizon year or None in perfect foresight
    log_fn : str, optional
        Path to solver log file
    mode : str, optional
        Optimization mode: 'single', 'rolling_horizon', or 'iterative'
        Default is 'single'

    Returns
    -------
    tuple[dict, dict]
        Two dictionaries: (model_kwargs, solve_kwargs)
        - model_kwargs: Arguments for n.optimize.create_model()
        - solve_kwargs: Arguments for n.optimize.solve_model()
        For 'rolling_horizon' and 'iterative' modes, returns merged kwargs
        with additional mode-specific parameters
    """
    set_of_options = solving["solver"]["options"]
    cf_solving = solving["options"]

    # Model creation kwargs
    model_kwargs = {}
    model_kwargs["multi_investment_periods"] = config["foresight"] == "perfect"
    model_kwargs["transmission_losses"] = cf_solving.get("transmission_losses", False)
    model_kwargs["linearized_unit_commitment"] = cf_solving.get(
        "linearized_unit_commitment", False
    )
    model_kwargs["include_objective_constant"] = False

    # Solve kwargs
    solver_name = solving["solver"]["name"]
    solver_options = solving["solver_options"][set_of_options] if set_of_options else {}

    solve_kwargs = {}
    solve_kwargs["solver_name"] = solver_name
    solve_kwargs["solver_options"] = solver_options
    solve_kwargs["assign_all_duals"] = cf_solving.get("assign_all_duals", False)
    solve_kwargs["io_api"] = cf_solving.get("io_api", None)
    solve_kwargs["keep_files"] = cf_solving.get("keep_files", False)

    if log_fn:
        solve_kwargs["log_fn"] = log_fn

    if solver_name == "gurobi":
        logging.getLogger("gurobipy").setLevel(logging.CRITICAL)

    # Handle special modes
    if mode == "rolling_horizon":
        all_kwargs = {**model_kwargs, **solve_kwargs}
        all_kwargs["horizon"] = (
            horizon if horizon is not None else cf_solving["horizon"]
        )
        all_kwargs["overlap"] = (
            overlap if overlap is not None else cf_solving["overlap"]
        )
        return all_kwargs, {}

    elif mode == "iterative":
        all_kwargs = {**model_kwargs, **solve_kwargs}
        all_kwargs["track_iterations"] = cf_solving["track_iterations"]
        all_kwargs["min_iterations"] = cf_solving["min_iterations"]
        all_kwargs["max_iterations"] = cf_solving["max_iterations"]

        if cf_solving["post_discretization"].get("enable", False):
            logger.info("Add post-discretization parameters.")
            cf_solving["post_discretization"].pop("enable", None)
            all_kwargs.update(cf_solving["post_discretization"])

        return all_kwargs, {}

    return model_kwargs, solve_kwargs


def create_optimization_model(
    n: pypsa.Network,
    config: dict,
    params: dict,
    model_kwargs: dict,
    solve_kwargs: dict,
    planning_horizons: str | None = None,
    snakemake=None,
) -> None:
    """
    Prepare optimization problem by creating model and adding extra functionality.

    This function:
    1. Attaches config and params to network for extra_functionality
    2. Creates the optimization model
    3. Adds extra functionality (custom constraints)

    Parameters
    ----------
    n : pypsa.Network
        The PyPSA network instance
    config : dict
        Configuration dictionary containing solver settings
    params : dict
        Dictionary of solving parameters
    model_kwargs : dict
        Arguments for n.optimize.create_model()
    solve_kwargs : dict
        Arguments for n.optimize.solve_model()
    planning_horizons : str, optional
        The current planning horizon year or None in perfect foresight
    """
    # Add config and params to network for extra_functionality
    n.config = config
    n.params = params

    # Create optimization model
    logger.info("Creating optimization model...")
    n.optimize.create_model(**model_kwargs)

    # Add extra functionality (custom constraints)
    logger.info("Adding extra functionality (custom constraints)...")
    extra_functionality(n, n.snapshots, planning_horizons, snakemake=snakemake)

    if path := os.environ.get("PYPSA_MODEL_STATS"):
        write_model_stats(n.model, path)


def write_model_stats(m, path: str) -> None:
    """
    Diagnostics for barrier ordering: per constraint group the number of rows,
    nonzeros and the longest row; per variable group the longest column and
    the number of columns with more than 200 nonzeros (dense for Gurobi).
    """
    n_vars = m._xCounter
    col_nnz = np.zeros(n_vars, dtype=np.int64)
    rows = []
    for name, con in m.constraints.items():
        labels = con.labels.values
        coeffs = con.vars.values
        valid = labels.reshape(-1) != -1
        terms = coeffs.reshape(len(valid), -1)[valid]
        nnz = (terms != -1).sum(axis=1)
        used = terms[terms != -1]
        col_nnz += np.bincount(used, minlength=n_vars)
        rows.append(
            ("con", name, int(valid.sum()), int(nnz.sum()), int(nnz.max(initial=0)), 0)
        )
    for name, var in m.variables.items():
        labels = var.labels.values.reshape(-1)
        labels = labels[labels != -1]
        cn = col_nnz[labels]
        rows.append(
            (
                "var",
                name,
                len(labels),
                int(cn.sum()),
                int(cn.max(initial=0)),
                int((cn > 200).sum()),
            )
        )
    pd.DataFrame(
        rows, columns=["kind", "name", "count", "nnz", "max_per_item", "over_200"]
    ).sort_values("max_per_item", ascending=False).to_csv(path, index=False)
    logger.info(f"Model statistics written to {path}")


def record_ets_results(n: pypsa.Network, condition) -> None:
    """
    Store the ETS results of a solve (allowance prices from the duals of the
    custom ETS constraints, credited removals, bank) in n.meta, which survives
    the netCDF export; the custom constraints' duals are otherwise lost (see
    data/custom_extra_functionality.py).
    """
    optimal = str(getattr(condition, "value", condition)) == "optimal"
    if optimal and os.environ.get("INDUSTRIAL_BANK"):
        n.meta["industrial_bank_avoided_mt"] = industrial_bank_avoided_mt(n)
        logger.info(
            f"Industrial bank: avoided emissions (Mt/yr) {n.meta['industrial_bank_avoided_mt']}"
        )
    if not optimal or n.model is None:
        return

    def dual(c: str) -> float:
        return float(n.model.dual[c].values)

    # single-period caps (myopic): EtsCap and the residual NonEtsCap
    for c, key in [
        ("EtsCap", "ets_cap_shadow_price_eur_per_t"),
        ("NonEtsCap", "non_ets_cap_shadow_price_eur_per_t"),
    ]:
        if c in n.model.constraints:
            n.meta[key] = -dual(c)
            logger.info(f"{c} shadow price: {-dual(c):.2f} EUR/t")

    def cap_prices(prefix: str) -> dict[str, float]:
        """
        Per-period caps <prefix>-[<country>-]<period>: the dual is in
        present-value objective units (the cap binds one representative year
        counted with the period's discounted weighting), so divide it out to
        get EUR/t in the period's own year.
        """
        prices = {}
        for c in n.model.constraints:
            if not c.startswith(prefix + "-"):
                continue
            key = c.removeprefix(prefix + "-")
            period = int(key.rsplit("-", 1)[-1])
            weights = n.investment_period_weightings.objective
            weight = float(weights[period]) if period in weights.index else 1.0
            prices[key] = -dual(c) / weight
        return prices

    # perfect foresight and windows: EtsCap-, NonEtsCap- (NON_ETS_CAP_MT), caps
    # outside the EU ETS (OUTSIDE_ETS_CAP_MT) and the Effort Sharing cap
    # (ESR_CAP_MT), see data/custom_extra_functionality.py
    for prefix, key in [
        ("EtsCap", "ets_cap_shadow_price_eur_per_t_by_year"),
        ("NonEtsCap", "non_ets_price_eur_per_t_by_year"),
        ("OutsideEtsCap", "outside_ets_price_eur_per_t_by_year"),
        ("EsrCap", "esr_price_eur_per_t_by_year"),
    ]:
        prices = cap_prices(prefix)
        if prices:
            n.meta[key] = prices
            logger.info(f"{prefix} shadow prices (EUR/t): {prices}")

    # Mt over the solved snapshots: removals credited against the cap
    # (ETS_CREDIT_REMOVALS) and zero-rated e-fuels
    # (ETS_EFUEL_ZERO_RATING) are subtracted from the gross ETS emissions,
    # fossil CO2 captured but not stored (always on) is added
    for pattern, key in [
        (r"EtsRemovalCredit.*", "ets_removal_credit_mt"),
        (r"EtsEfuelZeroRating(-\d{4})?", "ets_efuel_zero_rating_mt"),
        (r"EtsFossilCcuCharge(-\d{4})?", "ets_fossil_ccu_charge_mt"),
    ]:
        values = {
            c: float(n.model.solution[c]) / 1e6
            for c in n.model.variables
            if re.fullmatch(pattern, c)
        }
        if values:
            n.meta[key] = values
            logger.info(f"{key}: {values}")

    # Banking with explicit bank variables (TnacBalance-{period}, see
    # data/custom_extra_functionality.py). One more allowance per year in
    # period p raises that period's balance rhs by years_p; the dual of that
    # equality is the change in (discounted) objective, so the EUR/t price in
    # the period's own year is -dual * years_p / objective weighting.
    balance = [c for c in n.model.constraints if c.startswith("TnacBalance-")]
    if balance:
        weightings = n.investment_period_weightings
        years_override = period_years_override()
        duals, prices = {}, {}
        for cname in balance:
            period = int(cname.removeprefix("TnacBalance-"))
            duals[str(period)] = dual(cname)
            n_years = (
                len(years_override[period])
                if period in years_override
                else weightings.years[period]
            )
            prices[str(period)] = -dual(cname) * n_years / weightings.objective[period]
        n.meta["ets_tnac_balance_dual_by_year"] = duals
        n.meta["ets_tnac_price_eur_per_t_by_year"] = prices
        n.meta["ets_bank_mt_by_year"] = {
            p: float(n.model.solution[f"TNAC_model-{p}"]) / 1e6 for p in prices
        }
        logger.info(f"Allowance prices with banking (EUR/t): {prices}")
        logger.info(f"Bank at end of period (Mt): {n.meta['ets_bank_mt_by_year']}")


# component constraints per snapshot (nodal balances, dispatch limits): too
# large to dump and read through the bus prices instead
_PER_SNAPSHOT_COMPONENTS = (
    "Bus-",
    "Generator-",
    "Link-",
    "Store-",
    "StorageUnit-",
    "Line-",
    "Transformer-",
    "Kirchhoff",
)


def dump_duals(n: pypsa.Network, directory: str) -> None:
    """
    Diagnostic (env ETS_DUALS_DIR): write the non-zero duals of all
    constraints without a snapshot dimension (custom constraints, global
    constraints, capacity and energy bounds) and of the custom constraints
    with one (summed over snapshots) to <directory>/duals_<periods>.csv, in
    objective units (present value).
    """
    frames = []
    # each constraint's own dual: n.model.dual rebuilds and aligns the duals
    # of all constraints on every access
    for name, con in n.model.constraints.items():
        if "snapshot" in con.dims and name.startswith(_PER_SNAPSHOT_COMPONENTS):
            continue
        dual = con.dual
        if "snapshot" in dual.dims:
            dual = dual.sum("snapshot")
        s = dual.to_series() if dual.ndim else pd.Series([float(dual)], index=[""])
        s = s[s.abs() > 1e-6]
        if len(s):
            frames.append(
                pd.DataFrame(
                    {"constraint": name, "index": s.index.map(str), "dual": s.values}
                )
            )
    if not frames:
        return
    periods = "_".join(str(p) for p in n.investment_periods) or "single"
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, f"duals_{periods}.csv")
    pd.concat(frames).to_csv(path, index=False)
    logger.info(f"Constraint duals written to {path}")


if __name__ == "__main__":
    if "snakemake" not in globals():
        from scripts._helpers import mock_snakemake

        snakemake = mock_snakemake(
            "solve_network",
            configfiles="config/test/config.overnight.yaml",
            horizon=2030,
        )
    configure_logging(snakemake)  # pylint: disable=E0606
    set_scenario_config(snakemake)

    solve_opts = snakemake.params.solving["options"]
    cf_solving = snakemake.params.solving["options"]

    np.random.seed(solve_opts.get("seed", 123))

    # Load network
    n = pypsa.Network(snakemake.input.network)
    planning_horizons = snakemake.wildcards.horizon

    if snakemake.config["electricity"].get("transmission_model", "ac") == "transport":
        logger.info("Solving with the transport model (lines as lossy link pairs).")
        convert_lines_to_transport_links(n)

    # Prepare network (settings before solving)
    links_marginal_cost = n.links_t.marginal_cost.copy()
    links_capital_cost = n.links.capital_cost.copy()
    cost_noise = prepare_network(
        n,
        config=snakemake.config,
        solve_opts=snakemake.params.solving["options"],
        foresight=snakemake.params.foresight,
        planning_horizons=planning_horizons,
        co2_sequestration_potential=snakemake.params["co2_sequestration_potential"],
        limit_max_growth=snakemake.params["sector"]["limit_max_growth"],
        rolling_horizon=cf_solving["rolling_horizon"],
    )
    # ETS/MSR drivers: discount weights from the calendar years of each period
    apply_period_years(n, snakemake.config)

    # Determine solve mode
    rolling_horizon = cf_solving["rolling_horizon"]
    skip_iterations = cf_solving.get("skip_iterations", False)

    if not n.lines.s_nom_extendable.any():
        skip_iterations = True
        logger.info("No expandable lines found. Skipping iterative solving.")

    logging_frequency = snakemake.config.get("solving", {}).get(
        "mem_logging_frequency", 30
    )

    # Solve network based on mode
    with memory_logger(
        filename=getattr(snakemake.log, "memory", None), interval=logging_frequency
    ) as mem:
        if rolling_horizon:
            logger.info("Using rolling horizon optimization...")
            all_kwargs, _ = collect_kwargs(
                snakemake.config,
                snakemake.params.solving,
                planning_horizons,
                log_fn=snakemake.log.solver,
                mode="rolling_horizon",
            )

            n.config = snakemake.config
            n.params = snakemake.params
            all_kwargs["extra_functionality"] = partial(
                extra_functionality,
                planning_horizons=planning_horizons,
                snakemake=snakemake,
            )
            n.optimize.optimize_with_rolling_horizon(**all_kwargs)
            status, condition = "", ""

        elif skip_iterations:
            logger.info("Using single-pass optimization...")
            model_kwargs, solve_kwargs = collect_kwargs(
                snakemake.config,
                snakemake.params.solving,
                planning_horizons,
                log_fn=snakemake.log.solver,
                mode="single",
            )
            create_optimization_model(
                n,
                config=snakemake.config,
                params=snakemake.params,
                model_kwargs=model_kwargs,
                solve_kwargs=solve_kwargs,
                planning_horizons=planning_horizons,
                snakemake=snakemake,
            )

            logger.info("Solving model...")
            status, condition = n.optimize.solve_model(**solve_kwargs)

        else:
            logger.info("Using iterative transmission expansion optimization...")

            all_kwargs, _ = collect_kwargs(
                snakemake.config,
                snakemake.params.solving,
                planning_horizons,
                log_fn=snakemake.log.solver,
                mode="iterative",
            )

            n.config = snakemake.config
            n.params = snakemake.params
            all_kwargs["extra_functionality"] = partial(
                extra_functionality,
                planning_horizons=planning_horizons,
                snakemake=snakemake,
            )
            status, condition = n.optimize.optimize_transmission_expansion_iteratively(
                **all_kwargs
            )

    logger.info(f"Maximum memory usage: {mem.mem_usage}")

    # Check results
    if not rolling_horizon:
        if status != SolverStatus.ok:
            logger.warning(
                f"Solving status '{status}' with termination condition '{condition}'"
            )
        check_objective_value(n, snakemake.params.solving, snakemake.wildcards.horizon)

    if condition in [
        TerminationCondition.infeasible,
        TerminationCondition.infeasible_or_unbounded,
    ]:
        # PYPSA_SKIP_IIS: fail at once (an IIS of a large multi-period model can
        # take longer than the solve itself, e.g. for the ETS outer-loop drivers)
        if os.environ.get("PYPSA_SKIP_IIS"):
            raise RuntimeError(
                "Solving status 'infeasible' (IIS skipped, PYPSA_SKIP_IIS)."
            )
        labels = n.model.compute_infeasibilities()
        logger.info(f"Labels:\n{labels}")
        logger.info(n.model.constraints.format_labels(labels))
        raise RuntimeError("Solving status 'infeasible'. Infeasibilities computed.")

    if status == SolverStatus.warning:
        raise RuntimeError("Solving status 'warning'. Discarding solution.")

    # any other non-ok status (e.g. Gurobi "Numerical trouble": warning/other,
    # no solution) must not be exported
    if not rolling_horizon and str(getattr(status, "value", status)) != "ok":
        raise RuntimeError(
            f"Solving status '{status}' with termination condition '{condition}'. "
            "Discarding solution."
        )

    record_ets_results(n, condition)
    if (
        str(getattr(condition, "value", condition)) == "optimal"
        and n.model is not None
        and os.environ.get("ETS_DUALS_DIR")
    ):
        dump_duals(n, os.environ["ETS_DUALS_DIR"])

    remove_cost_noise(n, cost_noise)
    # rolling runs carry solved plants into the next window, which adds the
    # industrial bank premium and WACC cut itself: save the original costs
    n.links_t.marginal_cost = links_marginal_cost
    n.links.loc[links_capital_cost.index, "capital_cost"] = links_capital_cost
    n.meta["snakemake_config"] = dict(
        snakemake.config, wildcards=dict(snakemake.wildcards)
    )
    n.export_to_netcdf(snakemake.output.network)

    if snakemake.output.get("model"):
        n.model.to_netcdf(snakemake.output.model)

    config_output = getattr(snakemake.output, "config", None)
    if config_output:
        with open(config_output, "w") as file:
            yaml.dump(
                n.meta["snakemake_config"],
                file,
                default_flow_style=False,
                allow_unicode=True,
                sort_keys=False,
            )
