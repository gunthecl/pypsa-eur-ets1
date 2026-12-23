# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""
Solves optimal operation and capacity for a network with the option to
iteratively optimize while updating line reactances.

This script is used for optimizing the electrical network as well as the
sector coupled network.

Description
-----------

Total annual system costs are minimised with PyPSA. The full formulation of the
linear optimal power flow (plus investment planning
is provided in the
[documentation of PyPSA](https://docs.pypsa.org/latest/user-guide/network-optimization/).

The optimization is based on the `network.optimize` function.
Additionally, some extra constraints specified in [solve_network][] are added.
"""

import importlib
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
from linopy.remote.oetc import OetcCredentials, OetcHandler, OetcSettings
from pypsa.descriptors import get_activity_mask

from scripts._benchmark import memory_logger
from scripts._helpers import (
    PYPSA_V1,
    configure_logging,
    convert_lines_to_transport_links,
    get,
    set_scenario_config,
)
from scripts.add_electricity import calculate_annuity
from scripts.definitions.industry_heat import INDUSTRY_HEAT_BANDS, INDUSTRY_HEAT_CARRIERS

logger = logging.getLogger(__name__)

# Allow for PyPSA versions <0.35
if PYPSA_V1:
    pypsa.network.power_flow.logger.setLevel(logging.WARNING)
else:
    pypsa.pf.logger.setLevel(logging.WARNING)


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

    def check_p_min_p_max(p_nom_max):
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
    rename = {} if PYPSA_V1 else {"Generator-ext": "Generator"}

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
        (n.model["Generator-p_nom"].rename(rename).loc[solar] * land_use.squeeze())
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
        # PyPSA's own define_operational_limit scales the LHS (the actual
        # sequestered-CO2 level) by investment_period_weightings.years for
        # multi-period stores with e_initial_per_period=True (confirmed via
        # pypsa/optimization/global_constraints.py's stores_per_period branch
        # - real years per period, e.g. 5.0 for 5-year-spaced horizons here).
        # The RHS below must match that scaling, or the constraint becomes
        # years-times too tight - confirmed empirically: without this factor,
        # a real perfect-foresight solve's sequestration usage matched
        # limit_dict[period]/years almost exactly (5.0/25 Mt in 2025), not
        # the intended limit_dict[period] itself.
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


def add_carbon_constraint(n: pypsa.Network, snapshots: pd.DatetimeIndex) -> None:
    glcs = n.global_constraints.query('type == "co2_atmosphere"')
    if glcs.empty:
        return
    for name, glc in glcs.iterrows():
        carattr = glc.carrier_attribute
        emissions = n.carriers.query(f"{carattr} != 0")[carattr]

        if emissions.empty:
            continue

        stores = emission_stores(n, emissions.index)
        if not stores.empty:
            last = n.snapshot_weightings.reset_index().groupby("period").last()
            last_i = last.set_index([last.index, last.timestep]).index
            final_e = n.model["Store-e"].loc[last_i, stores.index]
            time_valid = int(glc.loc["investment_period"])
            time_i = pd.IndexSlice[time_valid, :]
            lhs = final_e.loc[time_i, :] - final_e.shift(snapshot=1).loc[time_i, :]

            rhs = glc.constant
            n.model.add_constraints(
                lhs, get_glc_sense(glc), rhs, name=f"GlobalConstraint-{name}"
            )


def add_carbon_budget_constraint(n: pypsa.Network, snapshots: pd.DatetimeIndex) -> None:
    glcs = n.global_constraints.query('type == "Co2Budget"')
    if glcs.empty:
        return
    for name, glc in glcs.iterrows():
        carattr = glc.carrier_attribute
        emissions = n.carriers.query(f"{carattr} != 0")[carattr]

        if emissions.empty:
            continue

        stores = emission_stores(n, emissions.index)
        if not stores.empty:
            last = n.snapshot_weightings.reset_index().groupby("period").last()
            last_i = last.set_index([last.index, last.timestep]).index
            final_e = n.model["Store-e"].loc[last_i, stores.index]
            time_valid = int(glc.loc["investment_period"])
            time_i = pd.IndexSlice[time_valid, :]
            weighting = n.investment_period_weightings.loc[time_valid, "years"]
            lhs = final_e.loc[time_i, :] * weighting

            rhs = glc.constant
            n.model.add_constraints(
                lhs, get_glc_sense(glc), rhs, name=f"GlobalConstraint-{name}"
            )


def add_max_growth(n: pypsa.Network, opts: dict) -> None:
    """
    Add maximum growth rates for different carriers.
    """

    # take maximum yearly difference between investment periods since historic growth is per year
    factor = n.investment_period_weightings.years.max() * opts["factor"]
    for carrier in opts["max_growth"].keys():
        max_per_period = opts["max_growth"][carrier] * factor
        logger.info(
            f"set maximum growth rate per investment period of {carrier} to {max_per_period} GW."
        )
        n.carriers.loc[carrier, "max_growth"] = max_per_period * 1e3

    for carrier in opts["max_relative_growth"].keys():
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

    Two real bugs, both confirmed via IIS on perfect-foresight solves, are
    fixed here relative to the original per-vintage version:

    1. Over-determination: the original pinned each vintage's dispatch
       independently (one equality per vintage), which is over-determined
       whenever more than one fixed vintage shares a bus (true at every
       historically-built heat bus) - confirmed infeasible at GB0 0 rural
       heat, the UK's DST-transition representative snapshot. Fixed by
       grouping into one equality per bus, covering the combined fleet.

    2. Capacity/demand mismatch: pinning to `profile * fleet_capacity`
       (profile=1 at the bus's own peak-demand snapshot) implicitly assumes
       the fixed fleet's rated heat-output capacity exactly equals that
       peak demand. Real historical capacity and demand come from different
       data sources and don't match exactly - at GB0 0 rural heat the fleet
       could put out ~14.9 GW while peak demand is ~12.3 GW, so pinning to
       full capacity at the peak hour force-feeds ~2.6 GW nowhere, with no
       heat storage/dump at this bus to absorb it - a second, independent
       infeasibility, confirmed via IIS after fix 1 alone. Fixed by capping
       the reference capacity used for scaling at that bus's own peak
       demand, which guarantees the pinned output can never exceed local
       demand at any snapshot (profile <= 1 always), while still preserving
       the demand-proportional must-run shape whenever the fleet has enough
       capacity to reach it.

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
    # demand within the period) plus the raw peak itself (needed below to
    # cap the fleet's reference capacity - see bug 2 in the docstring).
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
    link_dim = "name" if PYPSA_V1 else "Link"
    efficiency = n.links.loc[gas_i.union(h2_i), "efficiency"]

    bus_of_gas = n.links.loc[gas_i, "bus1"]
    # h2_i is assumed index-aligned with gas_i by vintage, exactly as the
    # previous implementation's elementwise `p_gas + p_h2` pairing relied on.
    h2_of_gas = pd.Series(h2_i.values, index=gas_i)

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
        # never exceed what the bus actually needs (bug 2).
        capacity_for_scaling = pd.concat(
            [fleet_heat_capacity_t, peak[bus]], axis=1
        ).min(axis=1)

        rhs = profile[bus].mul(capacity_for_scaling)
        rhs = rhs.where(active_here.any(axis=1))

        h2_vintages = pd.Index(h2_of_gas.loc[vintages].values)
        eff_gas = xr.DataArray(
            efficiency.loc[vintages].values, dims=link_dim, coords={link_dim: vintages}
        )
        eff_h2 = xr.DataArray(
            efficiency.loc[h2_vintages].values,
            dims=link_dim,
            coords={link_dim: h2_vintages},
        )
        p_gas_heat = (dispatch.sel({link_dim: vintages}) * eff_gas).sum(link_dim)
        p_h2_heat = (dispatch.sel({link_dim: h2_vintages}) * eff_h2).sum(link_dim)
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
    largest flow these components ever carry: the EU gas supply alone peaks at ~1.3e6 MW in the 730seg EU27 runs.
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
        if c == "Link":
            dynamic_min = n.links_t.p_min_pu
        else:
            dynamic_min = n.generators_t.p_min_pu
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


def add_load_balance_components(n, config, sign=1):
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
    "BF-BOF",
    "EAF",
    "DRI",
    "cement plant",
    "naphtha steam cracker",
    "electric steam cracker",
    "Haber-Bosch",
    "SMR",
    "SMR CC",
    "gas to methanol",
    "methanolisation",
]


def allow_industry_retirement(n: pypsa.Network) -> None:
    """
    The minimum load of industrial plants applies only in the period they are
    built in; later their output may fall to zero, i.e. they can retire early.
    Always for industrial heat plants (as in add_brownfield), for the others
    with INDUSTRY_EARLY_RETIREMENT=<first year> (run tag _er; plants older than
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
# "<share>[,<share 2030>]", run tag _itl): industrial decarbonisation cannot happen all at once. Per
# sector, the low-carbon routes built in a model year (new vintage, build_year
# = period) may serve at most <share> of the sector's size, 2030 at most
# <share 2030> (first-of-a-kind projects); default 0.25 per 5-year period (a
# whole sector takes at least 20 years, about one reinvestment cycle of large
# plants) and 0.10 in 2030. Size = the sector's demand in the model year
# (load of the product), for hydrogen the H2 for industry plus the H2 the
# Haber-Bosch plants need for the ammonia demand. A route's capacity counts
# in product served at full load: outputs by their efficiency (DRI's HBI as
# steel through the EAF ratio), capture units
# by the product whose process emissions they capture (the conventional
# route's emissions per product). Multi-period networks only, from 2030 on
# (PF and every rolling window); conventional plants and electrolysis are
# not limited.
INDUSTRY_TRANSITION_SHARES = (0.25, 0.10)
INDUSTRY_TRANSITION_FIRST_YEAR = 2030
# carrier: (sector, kind, detail) - kind "output": product made, "capture":
# conventional route whose process emissions the unit captures
INDUSTRY_TRANSITION_ROUTES = {
    "DRI": ("steel", "output", "HBI"),
    "steel process emissions CC": ("steel", "capture", "BF-BOF"),
    "cement process emissions CC": ("cement", "capture", "cement plant"),
    "HVC process emissions CC": ("HVC", "capture", "naphtha steam cracker"),
    "methanol-to-olefins/aromatics": ("HVC", "output", "HVC"),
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
            "electric furnace",
        ]
    },
}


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
            series = series.where(period >= n.links.build_year[series.columns].to_numpy())
        value.update(series.mean())
    return value


def _port_efficiency(n: pypsa.Network, links: pd.DataFrame, bus_carrier: str) -> pd.Series:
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


def industry_transition_terms(
    n: pypsa.Network, shares: tuple[float, float]
) -> list[tuple[str, int, pd.Series, float]]:
    """
    (sector, period, product served per unit of p_nom of each new extendable
    route link, limit in product per hour) for every sector and model year
    from INDUSTRY_TRANSITION_FIRST_YEAR on.
    """
    links = n.links
    factor = {}
    for carrier, (sector, kind, detail) in INDUSTRY_TRANSITION_ROUTES.items():
        route = links[links.carrier == carrier]
        if route.empty:
            continue
        if kind == "output":
            a = _port_efficiency(n, route, detail)
            if detail == "HBI":
                eaf = links[links.carrier == "EAF"]
                ratio = (
                    _port_efficiency(n, eaf, "steel") / -_port_efficiency(n, eaf, "HBI")
                ).replace([np.inf, -np.inf], np.nan).dropna()
                if ratio.empty:
                    logger.warning(f"IndustryTransition: no EAF, {carrier} not limited")
                    continue
                a = a * float(ratio.mean())
        else:
            conv = links[links.carrier == detail]
            emitted = route.bus0.map(n.buses.carrier).iloc[0]
            per_product = _port_efficiency(n, conv, emitted) / _port_efficiency(
                n, conv, sector
            )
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
            sector = INDUSTRY_TRANSITION_ROUTES[carrier][0]
            new = links.loc[a.index]
            new = new[new.p_nom_extendable & (new.build_year == period)]
            if not new.empty:
                sectors.setdefault(sector, []).append(a[new.index])
        for sector, parts in sectors.items():
            if sector == "H2":
                size = _period_load(n, "H2 for industry", period) + h2_per_nh3 * (
                    _period_load(n, "NH3", period)
                )
            else:
                size = _period_load(n, sector, period)
            if size <= 0:
                continue
            terms.append((sector, int(period), pd.concat(parts), share * size))
    return terms


def add_industry_transition_limit(n: pypsa.Network) -> None:
    """Industry transition limit (INDUSTRY_TRANSITION_LIMIT), see above."""
    shares = industry_transition_shares()
    if shares is None or not n._multi_invest:
        return
    p_nom = n.model["Link-p_nom"]
    dim = "name" if PYPSA_V1 else "Link-ext"
    for sector, period, a, limit in industry_transition_terms(n, shares):
        coef = xr.DataArray(a.values, coords={dim: a.index}, dims=dim)
        lhs = (p_nom.loc[a.index] * coef).sum()
        n.model.add_constraints(
            lhs <= limit, name=f"IndustryTransition-{sector}-{period}"
        )
        logger.info(
            f"IndustryTransition-{sector}-{period}: new low-carbon routes serve at "
            f"most {limit:.1f} (product per hour; {len(a)} links)"
        )


def add_low_temperature_heat_pump_limit(n: pypsa.Network) -> None:
    """Below 100 °C, see add_industry_heat_pump_limit."""
    max_share = n.config["sector"]["industry_heat"]["heat_pump_max_share_below_100"]
    pumps = n.links.index[n.links.carrier == "heat0-100 industry heat pump"]
    if max_share >= 1 or pumps.empty:
        return
    dim = "name" if PYPSA_V1 else "Link"
    cop = n.get_switchable_as_dense("Link", "efficiency", inds=pumps)
    for bus, links in n.links.loc[pumps].groupby("bus1"):
        loads = n.loads.index[n.loads.bus == bus]
        demand = n.get_switchable_as_dense("Load", "p_set", inds=loads).sum(axis=1)
        coef = xr.DataArray(
            cop[links.index].values,
            coords={"snapshot": n.model["Link-p"].coords["snapshot"], dim: links.index},
            dims=["snapshot", dim],
        )
        limit = xr.DataArray(max_share * demand.values, coords={"snapshot": coef["snapshot"]})
        n.model.add_constraints(
            (n.model["Link-p"].sel({dim: links.index}) * coef).sum(dim) <= limit,
            name=f"IndustryHeatPump-{bus}",
        )


def add_industry_heat_pump_limit(n: pypsa.Network) -> None:
    """
    Heat pumps supply at most sector.industry_heat.heat_pump_max_share of the
    heat demand at 100-200 °C per node (and period): not every process has
    waste heat to use. Standing heat pumps stay if the demand falls below them.
    Below 100 °C (heat_pump_max_share_below_100, off at 1) the limit holds for
    the heat output in every snapshot, as the COP varies over the year.
    """
    add_low_temperature_heat_pump_limit(n)
    max_share = n.config["sector"]["industry_heat"]["heat_pump_max_share"]
    pumps = n.links[n.links.carrier == "heat100-200 industry heat pump"]
    if not pumps.p_nom_extendable.any():
        return
    p_nom = n.model["Link-p_nom"]
    dim = "name" if PYPSA_V1 else "Link-ext"
    loads = n.loads.index[n.loads.bus.isin(pumps.bus1)]
    demand = n.get_switchable_as_dense("Load", "p_set", inds=loads)
    for period in n.investment_periods if n._multi_invest else [None]:
        load = (demand if period is None else demand.loc[period]).mean()
        load = load.groupby(n.loads.bus[loads]).sum()
        active = pumps[n.get_active_assets("Link", period)[pumps.index]]
        standing = active[~active.p_nom_extendable]
        standing_heat = (standing.p_nom * standing.efficiency).groupby(standing.bus1).sum()
        for bus, links in active[active.p_nom_extendable].groupby("bus1"):
            limit = max_share * load[bus] - standing_heat.get(bus, 0.0)
            coef = xr.DataArray(
                links.efficiency.values, coords={dim: links.index}, dims=dim
            )
            n.model.add_constraints(
                (p_nom.loc[links.index] * coef).sum() <= max(limit, 0.0),
                name=f"IndustryHeatPump-{bus}" + (f"-{period}" if period else ""),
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
# (NH3 from H2, HBI) avoid nothing themselves; hydrogen from electrolysis is
# not an industrial plant here.
INDUSTRIAL_BANK_ROUTES = {
    "steel": "BF-BOF",
    "cement": "cement plant",
    "HVC": "naphtha steam cracker",
    "H2": "SMR",
    "methanol": "gas to methanol",
    "gas for industry": "gas for industry",
    # process heat: per temperature band the gas plant
    **{f"{band} industry": f"{band} industry gas" for band in INDUSTRY_HEAT_BANDS},
}
INDUSTRIAL_BANK_CARRIERS = INDUSTRY_RETIREMENT_CARRIERS + ["gas for industry CC"]


def _emission_bus(carrier: str) -> bool:
    return carrier == "co2" or carrier.endswith("process emissions")


def industrial_bank_coefficients(n: pypsa.Network) -> pd.Series:
    """Avoided direct emissions (t CO2 per unit of bus0 flow) of the industry
    links (INDUSTRIAL_BANK_CARRIERS, process heat plants and the process
    emissions capture units); time-varying efficiencies by their mean, see
    _industrial_bank_profile."""
    # the conventional routes themselves avoid nothing (whatever their vintage)
    links = n.links[
        (
            n.links.carrier.isin(INDUSTRIAL_BANK_CARRIERS)
            | n.links.carrier.str.fullmatch(INDUSTRY_HEAT_CARRIERS)
            | n.links.carrier.str.endswith("process emissions CC")
        )
        & ~n.links.carrier.isin(INDUSTRIAL_BANK_ROUTES.values())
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
        return sum(eff.where(bus.map(_emission_bus), 0.0) for bus, eff in outputs(frame))

    benchmark = {}
    for product, route in INDUSTRIAL_BANK_ROUTES.items():
        conventional = n.links[n.links.carrier == route]
        made = sum(eff.where(bus == product, 0.0) for bus, eff in outputs(conventional))
        rate = (emissions(conventional) / made)[made > 0]
        if not rate.empty:
            benchmark[product] = float(rate.median())
    credit = sum(
        eff * bus.map(benchmark).fillna(0.0) for bus, eff in outputs(links)
    ) + links.bus0.map(n.buses.carrier).map(_emission_bus).astype(float)
    avoided = credit - emissions(links)
    # plants: no charge above the benchmark; shared steps: charge only
    avoided = avoided.clip(lower=0).where(
        np.isfinite(links.lifetime), avoided.clip(upper=0)
    )
    return avoided[avoided.abs() > 1e-6]


def _industrial_bank_profile(n: pypsa.Network, links: pd.Index) -> pd.DataFrame:
    """Efficiency of links with a time-varying one (heat pumps below 100 °C)
    relative to its mean, so that they avoid emissions per heat delivered in
    every hour."""
    eff = n.links_t.efficiency
    eff = eff[eff.columns.intersection(links)]
    mean = _mean_efficiency(n, n.links.loc[eff.columns], "efficiency")
    return (eff / mean).reindex(columns=links, fill_value=1.0)


def _industrial_bank_setting(n: pypsa.Network) -> tuple[int, dict[int, float], float] | None:
    """INDUSTRIAL_BANK of a multi-period solve: contract years, premium (EUR/t)
    per vintage and WACC cut (as a fraction); None if off."""
    setting = json.loads(os.environ.get("INDUSTRIAL_BANK", "{}"))
    if not setting or n.investment_periods.empty:
        return None
    premiums = {int(v): p for v, p in setting["premium_eur_per_t"].items()}
    return setting["contract_years"], premiums, setting.get("wacc_cut", 0.0)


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
                rates.loc[period == p, cols], premium * a[cols].to_numpy()
            )
        if active:
            rates.loc[period == p, shared] = np.mean(list(active.values())) * a[shared].to_numpy()
    rates *= _industrial_bank_profile(n, a.index)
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


# fixed costs (share of the investment per year, cost data) of the routes the
# bank pays a premium to
INDUSTRIAL_BANK_FOM = {
    "EAF": 0.30,
    "SMR CC": 0.05,
    "methanolisation": 0.03,
    "cement process emissions CC": 0.07,
    "gas for industry CC": 0.03,
    "electric steam cracker": 0.0,  # as the naphtha cracker (no fixed costs)
}
INDUSTRIAL_BANK_HEAT_FOM = {  # "heat<band> industry <plant>"
    "heat pump": 0.001,
    "electric boiler": 0.014,
    "electric furnace": 0.0,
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
    fom = links.carrier.map(INDUSTRIAL_BANK_FOM)
    heat_plant = links.carrier.str.extract(r"^heat\S+ industry (.+)$")[0]
    fom = fom.fillna(heat_plant.map(INDUSTRIAL_BANK_HEAT_FOM))
    capture = links.carrier.str.endswith("process emissions CC")
    fom = fom.where(fom.notna() | ~capture, CAPTURE_FOM)
    if fom.isna().any():
        raise ValueError(f"no fixed costs for {set(links.carrier[fom.isna()])}")
    factor = (calculate_annuity(links.lifetime, wacc - cut) + fom) / (
        calculate_annuity(links.lifetime, wacc) + fom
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
    flows = n.links_t.p0.reindex(columns=a.index, fill_value=0.0).mul(weight, axis=0) * a
    flows *= _industrial_bank_profile(n, a.index)
    by_period = flows.groupby(level=0).sum().T / 1e6  # links x period
    vintaged = np.isfinite(n.links.lifetime[a.index])
    build = n.links.build_year[a.index]
    out = {}
    for v in premiums:
        cols = a.index[vintaged & (build == v)]
        periods = [p for p in n.investment_periods if _under_contract(v, p, contract)]
        routes = by_period.loc[cols, periods].groupby(n.links.carrier[cols]).sum()
        out[str(v)] = {
            r: {str(p): float(x) for p, x in row.items()} for r, row in routes.iterrows()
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
            noise = (
                1e-1 + 2e-2 * (np.random.random(len(t.static)) - 0.5)
            ) * t.static["length"]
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

    if not PYPSA_V1:
        gens = gens.rename_axis(index="Generator-ext")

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


def add_EQ_constraints(n, o, scaling=1e-1):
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
        n.snapshot_weightings.generators
        @ n.loads_t.p_set.groupby(lgrouper, axis=1).sum()
    )
    inflow = (
        n.snapshot_weightings.stores
        @ n.storage_units_t.inflow.groupby(sgrouper, axis=1).sum()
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
            (spillage * (-n.snapshot_weightings.stores * scaling))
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
    if not PYPSA_V1:
        ext_carrier_i = ext_carrier_i.rename_axis("Generator-ext")
    lhs = p_nom.groupby(ext_carrier_i).sum()
    rhs = mincaps[lhs.indexes["carrier"]].rename_axis("carrier")
    n.model.add_constraints(lhs >= rhs, name="bau_mincaps")


# TODO: think about removing or make per country
def add_SAFE_constraints(n, config):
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


def add_operational_reserve_margin(n, sns, config):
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
    generator_dim = "Generator" if not PYPSA_V1 else "name"

    gen_i = n.generators.query("carrier != 'load'").index  # exclude load shedding
    fix_i = n.generators.loc[gen_i].query("not p_nom_extendable").index
    ext_i = n.generators.loc[gen_i].query("p_nom_extendable").index
    vres_i = n.generators.loc[gen_i].query("carrier in @vres_carriers").index

    # Reserve Variables
    n.model.add_variables(0, np.inf, coords=[sns, gen_i], name="Generator-r")
    reserve = n.model["Generator-r"]
    lhs = reserve.sum(generator_dim)

    # Share of extendable renewable capacities
    if not ext_i.empty and not vres_i.empty:
        capacity_factor = n.generators_t.p_max_pu[vres_i.intersection(ext_i)]
        p_nom_vres = n.model["Generator-p_nom"].loc[vres_i.intersection(ext_i)]
        if not PYPSA_V1:
            p_nom_vres = p_nom_vres.rename({"Generator-ext": "Generator"})
        lhs += (p_nom_vres * (-EPSILON_VRES * xr.DataArray(capacity_factor))).sum(
            generator_dim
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
        if not PYPSA_V1:
            capacity_variable = capacity_variable.rename({"Generator-ext": "Generator"})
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
    ValueError
        If no valid TES storage or charger links are found.
    RuntimeError
        If the TES storage and charger indices do not align.
    """
    indices_charger_p_nom_extendable = n.links.index[
        n.links.index.str.contains("water tanks charger|water pits charger")
        & n.links.p_nom_extendable
    ]
    indices_stores_e_nom_extendable = n.stores.index[
        n.stores.index.str.contains("water tanks|water pits")
        & n.stores.e_nom_extendable
    ]

    if indices_charger_p_nom_extendable.empty or indices_stores_e_nom_extendable.empty:
        logger.warning(
            "No valid extendable charger links or stores found for TES energy-to-power constraints.Not enforcing TES energy-to-power ratio constraints!"
        )
        return

    energy_to_power_ratio_values = n.links.loc[
        indices_charger_p_nom_extendable, "energy to power ratio"
    ].values

    linear_expr_list = []
    for charger, tes, energy_to_power_value in zip(
        indices_charger_p_nom_extendable,
        indices_stores_e_nom_extendable,
        energy_to_power_ratio_values,
    ):
        charger_var = n.model["Link-p_nom"].loc[charger]
        if not tes == charger.replace(" charger", ""):
            # e.g. "DE0 0 urban central water tanks charger-2050" -> "DE0 0 urban central water tanks-2050"
            raise RuntimeError(
                f"Charger {charger} and TES {tes} do not match. "
                "Ensure that the charger and TES are in the same location and refer to the same technology."
            )
        store_var = n.model["Store-e_nom"].loc[tes]
        linear_expr = store_var - energy_to_power_value * charger_var
        linear_expr_list.append(linear_expr)

    # Merge the individual expressions
    dim = "Store-ext, Link-ext" if PYPSA_V1 else "name"
    merged_expr = linopy.expressions.merge(
        linear_expr_list, dim=dim, cls=type(linear_expr_list[0])
    )

    n.model.add_constraints(merged_expr == 0, name="TES_energy_to_power_ratio")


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
    ValueError
        If no valid TES discharger or charger links are found.
    RuntimeError
        If the charger and discharger indices do not align.
    """
    indices_charger_p_nom_extendable = n.links.index[
        n.links.index.str.contains(
            "water tanks charger|water pits charger|aquifer thermal energy storage charger"
        )
        & n.links.p_nom_extendable
    ]
    indices_discharger_p_nom_extendable = n.links.index[
        n.links.index.str.contains(
            "water tanks discharger|water pits discharger|aquifer thermal energy storage discharger"
        )
        & n.links.p_nom_extendable
    ]

    if (
        indices_charger_p_nom_extendable.empty
        or indices_discharger_p_nom_extendable.empty
    ):
        logger.warning(
            "No valid extendable TES discharger or charger links found for TES charger ratio constraints. Not enforcing TES charger_ratio constraints."
        )
        return

    for charger, discharger in zip(
        indices_charger_p_nom_extendable, indices_discharger_p_nom_extendable
    ):
        if not charger.replace(" charger", " ") == discharger.replace(
            " discharger", " "
        ):
            # e.g. "DE0 0 urban central water tanks charger-2050" -> "DE0 0 urban central water tanks-2050"
            raise RuntimeError(
                f"Charger {charger} and discharger {discharger} do not match. "
                "Ensure that the charger and discharger are in the same location and refer to the same technology."
            )

    eff_discharger = n.links.efficiency[indices_discharger_p_nom_extendable].values
    lhs = (
        n.model["Link-p_nom"].loc[indices_charger_p_nom_extendable]
        - n.model["Link-p_nom"].loc[indices_discharger_p_nom_extendable]
        * eff_discharger
    )

    n.model.add_constraints(lhs == 0, name="TES_charger_ratio")


def add_battery_constraints(n):
    """
    Add constraint ensuring that charger = discharger, i.e.
    1 * charger_size - efficiency * discharger_size = 0
    """
    if not n.links.p_nom_extendable.any():
        return

    discharger_bool = n.links.index.str.contains("battery discharger")
    charger_bool = n.links.index.str.contains("battery charger")

    dischargers_ext = n.links[discharger_bool].query("p_nom_extendable").index
    chargers_ext = n.links[charger_bool].query("p_nom_extendable").index

    eff = n.links.efficiency[dischargers_ext].values
    lhs = (
        n.model["Link-p_nom"].loc[chargers_ext]
        - n.model["Link-p_nom"].loc[dischargers_ext] * eff
    )

    n.model.add_constraints(lhs == 0, name="Link-charger_ratio")


def add_lossy_bidirectional_link_constraints(n):
    if not n.links.p_nom_extendable.any() or not any(n.links.get("reversed", [])):
        return

    carriers = n.links.loc[n.links.reversed, "carrier"].unique()  # noqa: F841
    backwards = n.links.query(
        "carrier in @carriers and p_nom_extendable and reversed and active"
    ).index
    forwards = backwards.str.replace("-reversed", "")
    lhs = n.model["Link-p_nom"].loc[backwards]
    rhs = n.model["Link-p_nom"].loc[forwards]
    n.model.add_constraints(lhs == rhs, name="Link-bidirectional_sync")


def add_chp_constraints(n):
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

        rename = {} if PYPSA_V1 else {"Link-ext": "Link"}
        lhs = (
            p.loc[:, electric_ext]
            + p.loc[:, heat_ext]
            - p_nom.rename(rename).loc[electric_ext]
        )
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

    dim = "name" if PYPSA_V1 else "Link-ext"
    groups = xr.DataArray(
        corridor.values, coords={dim: corridor.index}, dims=dim, name="corridor"
    )
    lhs = n.model["Link-p_nom"].loc[corridor.index].groupby(groups).sum()
    rhs = xr.DataArray(p_nom_max.rename_axis("corridor"))

    n.model.add_constraints(lhs <= rhs, name="Link-DC_vintage_expansion_limit")
    logger.info(f"Capped combined vintage capacity for {len(p_nom_max)} DC corridors.")


def add_pipe_retrofit_constraint(n):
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

    p_nom = n.model["Link-p_nom"]

    config = n.config
    CH4_per_H2 = 1 / config["sector"]["H2_retrofit_capacity_per_CH4"]
    lhs = p_nom.loc[gas_pipes_i] + CH4_per_H2 * p_nom.loc[h2_retrofitted_i]
    rhs = n.links.p_nom[gas_pipes_i]
    if not PYPSA_V1:
        rhs = rhs.rename_axis("Link-ext")

    n.model.add_constraints(lhs == rhs, name="Link-pipe_retrofit")


def add_flexible_egs_constraint(n):
    """
    Upper bounds the charging capacity of the geothermal reservoir according to
    the well capacity.
    """
    well_index = n.links.loc[n.links.carrier == "geothermal heat"].index
    storage_index = n.storage_units.loc[
        n.storage_units.carrier == "geothermal heat"
    ].index

    p_nom_rhs = n.model["Link-p_nom"].loc[well_index]
    p_nom_lhs = n.model["StorageUnit-p_nom"].loc[storage_index]

    n.model.add_constraints(
        p_nom_lhs <= p_nom_rhs,
        name="upper_bound_charging_capacity_of_geothermal_reservoir",
    )


def add_import_limit_constraint(n: pypsa.Network, sns: pd.DatetimeIndex):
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


def add_co2_atmosphere_constraint(n, snapshots):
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
        add_operational_reserve_margin(n, snapshots, config)

    if EQ_o := constraints["EQ"]:
        add_EQ_constraints(n, EQ_o.replace("EQ", ""))

    if {"solar-hsat", "solar"}.issubset(
        config["electricity"]["renewable_carriers"]
    ) and {"solar-hsat", "solar"}.issubset(
        config["electricity"]["extendable_carriers"]["Generator"]
    ):
        add_solar_potential_constraints(n, config)

    if n.config.get("sector", {}).get("tes", False):
        if n.buses.index.str.contains(
            r"urban central heat|urban decentral heat|rural heat",
            case=False,
            na=False,
        ).any():
            add_TES_energy_to_power_ratio_constraints(n)
            add_TES_charger_ratio_constraints(n)

    add_battery_constraints(n)
    add_lossy_bidirectional_link_constraints(n)
    add_pipe_retrofit_constraint(n)
    if config["sector"]["industry_heat"]["enable"]:
        add_industry_heat_pump_limit(n)
    if n._multi_invest:
        add_carbon_constraint(n, snapshots)
        add_carbon_budget_constraint(n, snapshots)
        if config.get("perfect_foresight", {}).get("retrofit_gas_boilers", True):
            add_retrofit_gas_boiler_constraint(n, snapshots)
        add_dc_vintage_expansion_limit(n)
        add_industry_transition_limit(n)
    else:
        add_co2_atmosphere_constraint(n, snapshots)

    if config["sector"]["enhanced_geothermal"]["enable"]:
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
    Check if objective value matches expected value within tolerance.

    Parameters
    ----------
    n : pypsa.Network
        Network with solved objective
    solving : Dict
        Dictionary containing objective checking parameters
    horizon : str
        Planning horizon of the current solve, used to select the expected
        value for myopic foresight (per-horizon mapping)

    Raises
    ------
    ObjectiveValueError
        If objective value differs from expected value beyond tolerance
    """
    check_objective = solving["check_objective"]
    if not check_objective["enable"]:
        return
    atol = check_objective["atol"]
    rtol = check_objective["rtol"]
    expected_value = check_objective["expected_value"]
    if isinstance(expected_value, dict):
        expected_value = expected_value[int(horizon)]
    if not np.isclose(n.objective, expected_value, atol=atol, rtol=rtol):
        raise ObjectiveValueError(
            f"Objective value {n.objective} differs from expected value "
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

    oetc = solving.get("oetc", None)
    if oetc:
        oetc["credentials"] = OetcCredentials(
            email=os.environ["OETC_EMAIL"], password=os.environ["OETC_PASSWORD"]
        )
        oetc["solver"] = solver_name
        oetc["solver_options"] = solver_options
        oetc_settings = OetcSettings(**oetc)
        oetc_handler = OetcHandler(oetc_settings)
        solve_kwargs["remote"] = oetc_handler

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
            ("var", name, len(labels), int(cn.sum()), int(cn.max(initial=0)), int((cn > 200).sum()))
        )
    pd.DataFrame(
        rows, columns=["kind", "name", "count", "nnz", "max_per_item", "over_200"]
    ).sort_values("max_per_item", ascending=False).to_csv(path, index=False)
    logger.info(f"Model statistics written to {path}")


def record_ets_results(n: pypsa.Network, config: dict, condition) -> None:
    """
    Store the ETS results of a solve (allowance prices from the duals of the
    custom ETS constraints, credited removals, bank) in config, which becomes
    n.meta and so survives the netCDF export; the custom constraints' duals
    are otherwise lost (see data/custom_extra_functionality.py).
    """
    optimal = str(getattr(condition, "value", condition)) == "optimal"
    # Capture the EtsCap constraint's shadow price (EUR/t) - PyPSA auto-assigns
    # duals for its own GlobalConstraints (e.g. CO2Limit, visible via
    # n.global_constraints["mu"] after reload) but NOT for custom constraints
    # added via extra_functionality/custom_extra_functionality, which are
    # otherwise lost on export (confirmed: n.model isn't persisted to netCDF).
    # Mutating `config` in-place here propagates into n.meta at export time
    # (n.meta = dict(snakemake.config, ...) in __main__ below), and n.meta DOES
    # round-trip through netCDF export/reload (verified empirically - contrary
    # to an earlier assumption that it was write-only).
    if optimal and n.model is not None and "EtsCap" in n.model.constraints:
        ets_dual = n.model.dual["EtsCap"]
        ets_price = (
            float(ets_dual.values) if hasattr(ets_dual, "values") else float(ets_dual)
        )
        config["ets_cap_shadow_price_eur_per_t"] = -ets_price
        logger.info(f"EtsCap shadow price captured: {-ets_price:.2f} EUR/t")

    # NonEtsCap: the residual "old total cap - ETS1 cap" constraint applying
    # only to non-ETS-covered emissions (see data/custom_extra_functionality.py).
    # Same capture mechanism as EtsCap above.
    if optimal and n.model is not None and "NonEtsCap" in n.model.constraints:
        non_ets_dual = n.model.dual["NonEtsCap"]
        non_ets_price = (
            float(non_ets_dual.values)
            if hasattr(non_ets_dual, "values")
            else float(non_ets_dual)
        )
        config["non_ets_cap_shadow_price_eur_per_t"] = -non_ets_price
        logger.info(f"NonEtsCap shadow price captured: {-non_ets_price:.2f} EUR/t")

    # Perfect-foresight variant: one EtsCap-{period} constraint per investment
    # period (see data/custom_extra_functionality.py's ETS_CAP_MT_BY_YEAR block).
    # Same round-trip-via-config approach as the myopic case above, but storing a
    # {period: price} dict instead of one scalar.
    if optimal and n.model is not None:
        period_prices = {}
        for cname in n.model.constraints:
            if not cname.startswith("EtsCap-"):
                continue
            period = cname.removeprefix("EtsCap-")
            dual = n.model.dual[cname]
            price = float(dual.values) if hasattr(dual, "values") else float(dual)
            # The dual is in present-value objective units: the cap binds one
            # representative year that the objective counts with the period's
            # discounted weighting. Divide it out to get EUR/t in that year.
            weighting = n.investment_period_weightings.objective[int(period)]
            period_prices[period] = -price / weighting
        if period_prices:
            config["ets_cap_shadow_price_eur_per_t_by_year"] = period_prices
            logger.info(f"EtsCap-by-year shadow prices captured: {period_prices}")

    # Carbon removals credited against the ETS cap (ETS_CREDIT_REMOVALS, see
    # data/custom_extra_functionality.py): surrendered allowances are the gross
    # ETS emissions minus this credit, so drivers need it for TNAC accounting.
    if optimal and n.model is not None:
        credits = {
            c: float(n.model.solution[c]) / 1e6
            for c in n.model.variables
            if c.startswith("EtsRemovalCredit")
        }
        if credits:
            config["ets_removal_credit_mt"] = credits
            logger.info(
                f"ETS removal credit (Mt, over the solved snapshots): {credits}"
            )
        # e-fuels from DAC/biogenic CO2 zero-rated in the ETS
        # (ETS_EFUEL_ZERO_RATING): also subtracted from the gross ETS emissions
        zero_rated = {
            c: float(n.model.solution[c]) / 1e6
            for c in n.model.variables
            if re.fullmatch(r"EtsEfuelZeroRating(-\d{4})?", c)
        }
        if zero_rated:
            config["ets_efuel_zero_rating_mt"] = zero_rated
            logger.info(
                f"ETS e-fuel zero-rating (Mt, over the solved snapshots): {zero_rated}"
            )
        # fossil CO2 captured but not stored, charged at the source
        # (ETS_FOSSIL_CCU_CHARGE): added to the gross ETS emissions
        charged = {
            c: float(n.model.solution[c]) / 1e6
            for c in n.model.variables
            if re.fullmatch(r"EtsFossilCcuCharge(-\d{4})?", c)
        }
        if charged:
            config["ets_fossil_ccu_charge_mt"] = charged
            logger.info(
                f"ETS fossil CCU source charge (Mt, over the solved snapshots): {charged}"
            )

    # Non-ETS cap (NonEtsCap-{period}, NON_ETS_CAP_MT in
    # data/custom_extra_functionality.py): EUR/t in the period's own year
    if optimal and n.model is not None:
        non_ets = {
            c.removeprefix("NonEtsCap-"): -float(n.model.dual[c].values)
            / n.investment_period_weightings.objective[
                int(c.removeprefix("NonEtsCap-"))
            ]
            for c in n.model.constraints
            if c.startswith("NonEtsCap-")
        }
        if non_ets:
            config["non_ets_price_eur_per_t_by_year"] = non_ets
            logger.info(f"Non-ETS cap shadow prices (EUR/t): {non_ets}")

    # Caps outside the EU ETS (OutsideEtsCap-[<country>-]<period>,
    # OUTSIDE_ETS_CAP_MT) and the Effort Sharing cap (EsrCap-<period>,
    # ESR_CAP_MT): EUR/t in the period's own year, keyed "[<country>-]<period>"
    def cap_prices(prefix: str) -> dict[str, float]:
        prices = {}
        for c in n.model.constraints:
            if not c.startswith(prefix + "-"):
                continue
            key = c.removeprefix(prefix + "-")
            period = int(key.rsplit("-", 1)[-1])
            weights = n.investment_period_weightings.objective
            weight = float(weights[period]) if period in weights.index else 1.0
            prices[key] = -float(n.model.dual[c].values) / weight
        return prices

    if optimal and n.model is not None:
        outside = cap_prices("OutsideEtsCap")
        if outside:
            config["outside_ets_price_eur_per_t_by_year"] = outside
            logger.info(f"Outside-ETS cap shadow prices (EUR/t): {outside}")
        esr = cap_prices("EsrCap")
        if esr:
            config["esr_price_eur_per_t_by_year"] = esr
            logger.info(f"Effort Sharing cap shadow prices (EUR/t): {esr}")

    # Banking with explicit bank variables (TnacBalance-{period}, see
    # data/custom_extra_functionality.py). One more allowance per year in
    # period p raises that period's balance rhs by years_p; the dual of that
    # equality is the change in (discounted) objective, so the EUR/t price in
    # the period's own year is -dual * years_p / objective weighting.
    if optimal and n.model is not None:
        balance = [c for c in n.model.constraints if c.startswith("TnacBalance-")]
        if balance:
            weightings = n.investment_period_weightings
            years_override = period_years_override()
            duals, prices = {}, {}
            for cname in balance:
                period = int(cname.removeprefix("TnacBalance-"))
                dual = float(n.model.dual[cname].values)
                duals[str(period)] = dual
                n_years = (
                    len(years_override[period])
                    if period in years_override
                    else weightings.years[period]
                )
                prices[str(period)] = -dual * n_years / weightings.objective[period]
            config["ets_tnac_balance_dual_by_year"] = duals
            config["ets_tnac_price_eur_per_t_by_year"] = prices
            config["ets_bank_mt_by_year"] = {
                p: float(n.model.solution[f"TNAC_model-{p}"]) / 1e6 for p in prices
            }
            logger.info(f"Allowance prices with banking (EUR/t): {prices}")
            logger.info(f"Bank at end of period (Mt): {config['ets_bank_mt_by_year']}")

    if optimal and os.environ.get("INDUSTRIAL_BANK"):
        config["industrial_bank_avoided_mt"] = industrial_bank_avoided_mt(n)
        logger.info(
            f"Industrial bank: avoided emissions (Mt/yr) {config['industrial_bank_avoided_mt']}"
        )

# component constraints per snapshot (nodal balances, dispatch limits): too
# large to dump and read through the bus prices instead
_PER_SNAPSHOT_COMPONENTS = (
    "Bus-", "Generator-", "Link-", "Store-", "StorageUnit-", "Line-",
    "Transformer-", "Kirchhoff",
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
        n.model.print_infeasibilities()
        raise RuntimeError("Solving status 'infeasible'. Infeasibilities computed.")

    if status == SolverStatus.warning:
        raise RuntimeError("Solving status 'warning'. Discarding solution.")

    # Catch-all for any other non-ok status (e.g. status="warning" with
    # condition="other" - the pattern Gurobi returns after "Numerical trouble
    # encountered": 0 primals, 0 duals, objective=nan). The two checks above
    # only match specific termination conditions by substring, so a network
    # that never actually solved could previously fall through both and get
    # exported as if it were a valid result - confirmed to happen for real
    # via a genuinely infeasible model that Gurobi's barrier method couldn't
    # certify cleanly (an ill-conditioned/hard-to-detect infeasibility, not a
    # numerics bug).
    if not rolling_horizon and str(getattr(status, "value", status)) != "ok":
        raise RuntimeError(
            f"Solving status '{status}' with termination condition '{condition}'. "
            "Discarding solution."
        )

    record_ets_results(n, snakemake.config, condition)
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
    n.meta = dict(snakemake.config, **dict(wildcards=dict(snakemake.wildcards)))
    n.export_to_netcdf(snakemake.output.network)

    if snakemake.output.get("model"):
        n.model.to_netcdf(snakemake.output.model)

    config_output = getattr(snakemake.output, "config", None)
    if config_output:
        with open(config_output, "w") as file:
            yaml.dump(
                n.meta,
                file,
                default_flow_style=False,
                allow_unicode=True,
                sort_keys=False,
            )
