# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""
Concats pypsa networks of single investment periods to one network.
"""

import logging
import os

import numpy as np
import pandas as pd
import pypsa
from six import iterkeys

from scripts._helpers import (
    PYPSA_V1,
    configure_logging,
    convert_lines_to_transport_links,
    sanitize_custom_columns,
    set_scenario_config,
    update_config_from_wildcards,
)
from scripts.add_electricity import sanitize_carriers
from scripts.add_existing_baseyear import add_build_year_to_new_assets

# Allow for PyPSA versions <0.35
if PYPSA_V1:
    from pypsa.common import expand_series
else:
    from pypsa.descriptors import expand_series

logger = logging.getLogger(__name__)

logger.warning(
    "Running perfect foresight is not properly tested and may not work as expected. "
    "Use at your own risk!"
)

if PYPSA_V1 and not os.environ.get("ETS_MSR_ALLOW_PYPSA1_PERFECT"):
    msg = "PyPSA versions >=1.0 are not supported for perfect foresight."
    raise UserWarning(msg)
elif PYPSA_V1:
    logger.warning(
        "PyPSA versions >=1.0 are not officially supported for perfect foresight "
        "(upstream PyPSA-Eur disabled this - commit 39d924d1, PR #1853, 'not stable', "
        "no documented fix). Proceeding anyway because ETS_MSR_ALLOW_PYPSA1_PERFECT is "
        "set - this is a deliberate, explicit opt-in for investigation, not a claim "
        "that this is officially supported. See the real, confirmed gap "
        "found and fixed below (adjust_stores()'s non_cyclic_store list was missing "
        "the 'co2 sequestered' carrier) before trusting results from this path."
    )


# helper functions ---------------------------------------------------
def get_missing(df: pd.DataFrame, n: pypsa.Network, c: str) -> pd.DataFrame:
    """
    Get missing assets in network n compared to df for component c.

    Parameters
    ----------
    df : pd.DataFrame
        Static values of pypsa components
    n : pypsa.Network
        Network to which new assets should be added
    c : str
        pypsa component.list_name (e.g. "generators")

    Returns
    -------
    pd.DataFrame
        Static values of missing assets
    """
    df_final = getattr(n, c)
    missing_i = df.index.difference(df_final.index)
    return df.loc[missing_i]


def get_social_discount(t: int, r: float = 0.01) -> float:
    """
    Calculate social discount for given time and rate.

    Parameters
    ----------
    t : int
        Time period in years
    r : float, default 0.01
        Social discount rate per unit

    Returns
    -------
    float
        Social discount factor
    """
    return 1 / (1 + r) ** t


def get_investment_weighting(time_weighting: pd.Series, r: float = 0.01) -> pd.Series:
    """
    Define cost weighting for investment periods.

    Parameters
    ----------
    time_weighting : pd.Series
        Time weightings for each period
    r : float, default 0.01
        Social discount rate per unit

    Returns
    -------
    pd.Series
        Cost weightings for each investment period
    """
    end = time_weighting.cumsum()
    start = time_weighting.cumsum().shift().fillna(0)
    return pd.concat([start, end], axis=1).apply(
        lambda x: sum(
            get_social_discount(t, r) for t in range(int(x.iloc[0]), int(x.iloc[1]))
        ),
        axis=1,
    )


def add_year_to_constraints(n: pypsa.Network, baseyear: int) -> None:
    """
    Add investment period to global constraints and rename index.

    Parameters
    ----------
    n : pypsa.Network
    baseyear : int
        year in which optimized assets are built
    """

    for c in n.iterate_components(["GlobalConstraint"]):
        c.df["investment_period"] = baseyear
        c.df.rename(index=lambda x: x + "-" + str(baseyear), inplace=True)


def hvdc_transport_model(n: pypsa.Network) -> None:
    """
    Convert AC lines to DC links for multi-decade optimisation with line
    expansion.

    Uses the same transport model as myopic runs with
    ``electricity: transmission_model: transport``, so both foresight modes
    share one grid representation. Existing DC links keep their efficiencies.
    """
    logger.info("Convert AC lines to DC links to perform multi-decade optimisation.")
    convert_lines_to_transport_links(n)


def adjust_electricity_grid(n: pypsa.Network, year: int, years: list[int]) -> None:
    """
    Adjust electricity grid for multi-decade optimization.

    Parameters
    ----------
    n : pypsa.Network
        Network to adjust
    year : int
        Year in which optimized assets are built
    years : list[int]
        List of investment periods

    Returns
    -------
    None
        Modifies network in place
    """
    n.lines["carrier"] = "AC"
    links_i = n.links[n.links.carrier == "DC"].index
    # convert whenever lines exist, so every period gets the same grid model even
    # if one period's lines are fixed (e.g. a frozen first period)
    if not n.lines.empty or n.links.loc[links_i, "p_nom_extendable"].any():
        hvdc_transport_model(n)
        links_i = n.links[n.links.carrier == "DC"].index
        n.links.loc[links_i, "lifetime"] = 100
        if year != years[0]:
            n.links.loc[links_i, "p_nom_min"] = 0
            n.links.loc[links_i, "p_nom"] = 0


# static attributes that may differ by period on one shared asset; they are
# written as time series with each period's value (e.g. fuel prices of the
# EU gas/coal/oil supply generators, which change by planning horizon)
PER_PERIOD_TIME_SERIES = ["marginal_cost"]


def get_period_marginal_costs(
    networks: list[pypsa.Network], years: list[int]
) -> dict[str, pd.DataFrame]:
    """
    Static marginal costs of assets shared by all periods that differ between
    periods, as {list_name: DataFrame(index=years, columns=assets)}. Assets
    with a time-varying marginal cost in any period are left alone.
    """
    out = {}
    for list_name in ["generators", "links", "stores", "storage_units"]:
        frames = [getattr(nw, list_name) for nw in networks]
        if any("marginal_cost" not in f for f in frames):
            continue
        shared = frames[0].index
        for f in frames[1:]:
            shared = shared.intersection(f.index)
        for nw in networks:
            pnl = getattr(nw, f"{list_name}_t")
            if "marginal_cost" in pnl and not pnl["marginal_cost"].empty:
                shared = shared.difference(pnl["marginal_cost"].columns)
        values = pd.DataFrame(
            {
                y: f.loc[shared, "marginal_cost"].astype(float)
                for y, f in zip(years, frames)
            }
        ).T
        varying = values.columns[~np.isclose(values, values.iloc[0]).all(axis=0)]
        if len(varying):
            out[list_name] = values[varying]
    return out


def set_period_marginal_costs(n: pypsa.Network, costs: dict[str, pd.DataFrame]) -> None:
    """Write per-period marginal costs as time series on the concatenated network."""
    periods = n.snapshots.get_level_values("period")
    for list_name, values in costs.items():
        values = values[values.columns.intersection(getattr(n, list_name).index)]
        if values.empty:
            continue
        pnl = getattr(n, f"{list_name}_t")
        ts = pd.DataFrame(
            values.loc[periods].values, index=n.snapshots, columns=values.columns
        )
        if "marginal_cost" in pnl and not pnl["marginal_cost"].empty:
            pnl["marginal_cost"] = pd.concat(
                [pnl["marginal_cost"].drop(columns=ts.columns, errors="ignore"), ts],
                axis=1,
            )
        else:
            pnl["marginal_cost"] = ts
        logger.info(
            f"Per-period marginal costs for {list_name}: {values.round(2).to_dict()}"
        )


def get_period_specific_assets(
    networks: list[pypsa.Network],
) -> dict[str, pd.Index]:
    """
    Find assets shared across periods whose static values differ by period.

    concat_networks adds an asset that exists under the same name in several
    periods only once, with the first period's values. That is right for
    physical assets that persist, but wrong for annual quantities such as
    e_sum_max/e_sum_min budgets or a store's yearly e_initial stock: these
    would become one horizon-wide quantity sized for the first period. The
    returned non-extendable assets are instead added once per period (see
    make_assets_period_specific), matching the myopic pathway year by year.

    Raises if an asset differs by period but cannot be split this way
    (extendable, or with a finite lifetime), so such a mismatch never passes
    silently. Marginal costs are excluded here: they can differ by period on a
    single asset via time series (see get_period_marginal_costs).
    """
    period_specific = {}
    unsupported = []
    for list_name in ["generators", "links", "stores"]:
        first = getattr(networks[0], list_name)
        ext_col = "e_nom_extendable" if list_name == "stores" else "p_nom_extendable"
        numeric = first.select_dtypes("number").columns.drop(
            PER_PERIOD_TIME_SERIES, errors="ignore"
        )
        differs = pd.Index([])
        shared_all = pd.Index([])
        for network in networks[1:]:
            other = getattr(network, list_name)
            shared = first.index.intersection(other.index)
            shared_all = shared_all.union(shared)
            cols = numeric.intersection(other.columns)
            x = first.loc[shared, cols].astype(float).values
            y = other.loc[shared, cols].astype(float).values
            row_differs = ~np.isclose(x, y, rtol=1e-6, equal_nan=True).all(axis=1)
            differs = differs.union(shared[row_differs])

        # Annual budgets are period-specific even when their values happen to
        # be equal in every period (e.g. data held constant after 2050):
        # shared, they would be one budget for the whole horizon. Only the
        # splittable ones are added; others keep their previous treatment.
        budgets = first.loc[shared_all]
        is_budget = pd.Series(False, index=budgets.index)
        if "e_sum_max" in budgets:
            is_budget |= np.isfinite(budgets["e_sum_max"].astype(float))
        if "e_sum_min" in budgets:
            e_sum_min = budgets["e_sum_min"].astype(float)
            is_budget |= np.isfinite(e_sum_min) & (e_sum_min != 0)
        if list_name == "stores":
            is_budget |= (budgets["e_initial"] != 0) & ~budgets["e_cyclic"].astype(bool)
        budgets = budgets[is_budget]
        budgets = budgets[
            (budgets.lifetime == np.inf) & (budgets.build_year == 0) & ~budgets[ext_col]
        ]
        differs = differs.union(budgets.index)

        static = first.loc[differs]
        # assets with a finite lifetime and no build year are suffixed per period
        # by add_build_year_to_new_assets anyway; DC links are handled separately
        suffixed = (static.lifetime != np.inf) & (static.build_year == 0)
        static = static[~suffixed & (static.carrier != "DC")]
        splittable = (
            (static.lifetime == np.inf) & (static.build_year == 0) & ~static[ext_col]
        )
        period_specific[list_name] = static.index[splittable]
        unsupported += static.index[~splittable].tolist()

    if unsupported:
        raise ValueError(
            "Assets differ between investment periods but cannot be made "
            f"period-specific (extendable or finite lifetime): {unsupported}"
        )
    for list_name, names in period_specific.items():
        if not names.empty:
            logger.info(f"Adding {list_name} once per period: {names.tolist()}")
    return period_specific


def make_assets_period_specific(
    n: pypsa.Network,
    period_specific: dict[str, pd.Index],
    year: int,
    years: list[int],
) -> None:
    """
    Give the period-specific assets a lifetime of one investment period, so
    add_build_year_to_new_assets suffixes them with the year and each copy is
    only active in its own period.
    """
    i = years.index(year)
    length = years[i + 1] - year if i + 1 < len(years) else year - years[i - 1]
    for list_name, names in period_specific.items():
        df = getattr(n, list_name)
        df.loc[names.intersection(df.index), "lifetime"] = length


# --------------------------------------------------------------------
def concat_networks(
    years: list[int], network_paths: list[str], social_discountrate: float
) -> pypsa.Network:
    """
    Concat given pypsa networks and add build years.

    Parameters
    ----------
    years : list[int]
        List of years representing investment periods
    network_paths : list[str]
        List of paths to network files for each investment period

    Returns
    -------
    pypsa.Network
        Network for the whole planning horizon
    """
    n = pypsa.Network()

    networks = [pypsa.Network(network_path) for network_path in network_paths]
    period_specific = get_period_specific_assets(networks)
    period_marginal_costs = get_period_marginal_costs(networks, years)

    # Loop over each input network and its corresponding investment year
    for i, network in enumerate(networks):
        year = years[i]
        if i == 0:
            # existing fleets run in the first period, as in the myopic pathway
            extend_expired_assets_to_first_period(network, years)
        adjust_electricity_grid(network, year, years)
        make_assets_period_specific(network, period_specific, year, years)
        add_build_year_to_new_assets(network, year)

        # static ----------------------------------
        for component in network.iterate_components(
            [
                "Bus",
                "Carrier",
                "Generator",
                "Link",
                "Store",
                "Load",
                "Line",
                "StorageUnit",
            ]
        ):
            df_year = component.df.copy()
            missing = get_missing(df_year, n, component.list_name)

            n.add(component.name, missing.index, **missing)

        # time variant --------------------------------------------------
        network_sns = pd.MultiIndex.from_product([[year], network.snapshots])
        snapshots = n.snapshots.drop("now", errors="ignore").union(network_sns)
        n.set_snapshots(snapshots)

        # Iterate all component types in the loaded network
        for component in network.iterate_components():
            pnl = getattr(n, component.list_name + "_t")
            for k in iterkeys(component.pnl):
                pnl_year = component.pnl[k].copy().reindex(snapshots, level=1)
                if pnl_year.empty and (not (component.name == "Load" and k == "p_set")):
                    continue
                if k not in pnl:
                    # TODO: for some reason efficiency2 isn't available, used this workaround:
                    #  initialize an empty time-series DataFrame for any missing key in pnl (e.g., 'efficiency2')
                    pnl[k] = pd.DataFrame(index=snapshots)
                if component.name == "Load":
                    static_load = network.loads.loc[network.loads.p_set != 0]
                    static_load_t = expand_series(static_load.p_set, network_sns).T
                    pnl_year = pd.concat(
                        [pnl_year.reindex(network_sns), static_load_t], axis=1
                    )
                    columns = (pnl[k].columns.union(pnl_year.columns)).unique()
                    pnl[k] = pnl[k].reindex(columns=columns)
                    pnl[k].loc[pnl_year.index, pnl_year.columns] = pnl_year

                else:
                    # For components that aren't new, we just extend
                    # time-varying data from the previous investment
                    # period.
                    if i > 0:
                        pnl[k].loc[(year,)] = pnl[k].loc[(years[i - 1],)].values

                    # Now, add time-varying data for new components.
                    cols = pnl_year.columns.difference(pnl[k].columns)
                    pnl[k] = pd.concat([pnl[k], pnl_year[cols]], axis=1)

        n.snapshot_weightings.loc[year, :] = network.snapshot_weightings.values

        # (3) global constraints
        for component in network.iterate_components(["GlobalConstraint"]):
            add_year_to_constraints(network, year)
            n.add(component.name, component.df.index, **component.df)

    set_period_marginal_costs(n, period_marginal_costs)

    # set investment periods
    n.investment_periods = n.snapshots.levels[0]
    # weighting of the investment period -> assuming last period same weighting as the period before
    time_w = n.investment_periods.to_series().diff().shift(-1).ffill()
    n.investment_period_weightings["years"] = time_w
    # set objective weightings
    objective_w = get_investment_weighting(
        n.investment_period_weightings["years"], social_discountrate
    )
    n.investment_period_weightings["objective"] = objective_w
    # all former static loads are now time-dependent -> set static = 0
    n.loads["p_set"] = 0
    n.loads_t.p_set.fillna(0, inplace=True)

    return n


def adjust_stores(n: pypsa.Network) -> None:
    """
    Adjust store behavior for multi-year optimization.

    Ensures stores behave cyclically over one year and not whole modeling horizon.
    Sets appropriate flags for different types of stores.

    Parameters
    ----------
    n : pypsa.Network
        Network to adjust

    Returns
    -------
    pypsa.Network
        Network with adjusted store settings
    """
    # cyclic constraint
    cyclic_i = n.stores[n.stores.e_cyclic].index
    n.stores.loc[cyclic_i, "e_cyclic_per_period"] = True
    n.stores.loc[cyclic_i, "e_cyclic"] = False
    # same for storage units (hydro reservoirs, PHS): otherwise their state of
    # charge carries over between periods and water is shifted across them
    su = n.storage_units
    cyclic_i = su.index[su.cyclic_state_of_charge]
    su.loc[cyclic_i, "cyclic_state_of_charge_per_period"] = True
    su.loc[cyclic_i, "cyclic_state_of_charge"] = False
    # non cyclic store assumptions
    # "co2 sequestered" and "non-sequestered HVC" added: real gaps
    # found by auditing every store carrier this fork's network actually uses
    # (n.stores.carrier.unique()) against this list and each carrier's e_cyclic
    # flag. Both have e_cyclic=False (like "co2 atmosphere") and were covered by
    # NEITHER this list nor the generic e_cyclic-based rule above - i.e. under
    # PyPSA <1.0 they'd have silently defaulted to e_cyclic_per_period=True
    # (wrong, resets each period), and under PyPSA >=1.0 they now default to
    # False (right, by luck of the new default rather than by explicit design).
    # Listed here explicitly so behavior doesn't depend on which PyPSA version's
    # default happens to be in effect. Every other unlisted carrier checked
    # (H2 Store, battery, fuel stores, ...) already has e_cyclic=True for 100%
    # of its instances, so the generic rule above already handles them.
    non_cyclic_store = [
        "co2",
        "co2 stored",
        "co2 sequestered",
        "non-sequestered HVC",
        "solid biomass",
        "biogas",
        "EV battery",
    ]
    co2_i = n.stores[n.stores.carrier.isin(non_cyclic_store)].index
    n.stores.loc[co2_i, "e_cyclic_per_period"] = False
    n.stores.loc[co2_i, "e_cyclic"] = False
    # e_initial at beginning of each investment period
    e_initial_store = ["solid biomass", "biogas"]
    co2_i = n.stores[n.stores.carrier.isin(e_initial_store)].index
    n.stores.loc[co2_i, "e_initial_per_period"] = True
    # n.stores.loc[co2_i, "e_initial"] *= 10
    # n.stores.loc[co2_i, "e_nom"] *= 10
    # "co2 sequestered" added: real solve confirmed this was the
    # actual missing piece (not just e_cyclic_per_period) - PyPSA's own
    # define_operational_limit raised NotImplementedError for the
    # co2_sequestration_limit constraint ("Found non-cyclic stores with
    # continuous depletion over multiple investment periods combined with
    # investment period year weightings != 1... Please consider setting
    # e_initial_per_period to True") until this was added alongside the
    # already-present "co2 stored".
    e_initial_store = ["co2 stored", "co2 sequestered"]
    co2_i = n.stores[n.stores.carrier.isin(e_initial_store)].index
    n.stores.loc[co2_i, "e_initial_per_period"] = True


def set_phase_out(
    n: pypsa.Network, carrier: list[str], ct: str, phase_out_year: int
) -> None:
    """
    Set planned phase outs for given assets.

    Parameters
    ----------
    n : pypsa.Network
        Network to adjust
    carrier : list[str]
        List of carrier names to phase out
    ct : str
        Two-letter country code
    phase_out_year : int
        Year when phase out should be complete

    Returns
    -------
    None
        Modifies network in place
    """
    df = n.links[(n.links.carrier.isin(carrier)) & (n.links.bus1.str[:2] == ct)]
    # assets which are going to be phased out before end of their lifetime
    assets_i = df[df[["build_year", "lifetime"]].sum(axis=1) > phase_out_year].index
    build_year = n.links.loc[assets_i, "build_year"]
    # adjust lifetime
    n.links.loc[assets_i, "lifetime"] = (phase_out_year - build_year).astype(float)


def set_all_phase_outs(n: pypsa.Network, years: list[int]) -> None:
    # TODO move this to a csv or to the config
    planned = [
        (["nuclear"], "DE", 2022),
        (["nuclear"], "BE", 2025),
        (["nuclear"], "ES", 2027),
        (["coal", "lignite"], "DE", 2030),
        (["coal", "lignite"], "ES", 2027),
        (["coal", "lignite"], "FR", 2022),
        (["coal", "lignite"], "GB", 2024),
        (["coal", "lignite"], "IT", 2025),
        (["coal", "lignite"], "DK", 2030),
        (["coal", "lignite"], "FI", 2030),
        (["coal", "lignite"], "HU", 2030),
        (["coal", "lignite"], "SK", 2030),
        (["coal", "lignite"], "GR", 2030),
        (["coal", "lignite"], "IE", 2030),
        (["coal", "lignite"], "NL", 2030),
        (["coal", "lignite"], "RS", 2030),
    ]
    for carrier, ct, phase_out_year in planned:
        set_phase_out(n, carrier, ct, phase_out_year)
    # remove assets which are already phased out
    remove_i = n.links[n.links[["build_year", "lifetime"]].sum(axis=1) < years[0]].index
    n.remove("Link", remove_i)


def set_carbon_constraints(
    n: pypsa.Network, co2_budget: float | None, sector_opts: str
) -> None:
    """
    Add global constraints for carbon emissions.

    Parameters
    ----------
    n : pypsa.Network
        Network to add constraints to
    co2_budget : float or None
        CO2 budget in Gt CO2; if float, converted to t CO2
    sector_opts : str
        String of sector options separated by "-"

    Returns
    -------
    pypsa.Network
        Network with carbon constraints added
    """
    if co2_budget is not None and isinstance(co2_budget, float):
        budget = co2_budget * 1e9  # convert to t CO2

        logger.info(f"add carbon budget of {budget}")
        n.add(
            "GlobalConstraint",
            "Budget",
            type="Co2Budget",
            carrier_attribute="co2_emissions",
            sense="<=",
            constant=budget,
            investment_period=n.investment_periods[-1],
        )

        # drop other CO2 limits
        drop_i = n.global_constraints[n.global_constraints.type == "co2_limit"].index
        n.remove("GlobalConstraint", drop_i)

        n.add(
            "GlobalConstraint",
            "carbon_neutral",
            type="co2_limit",
            carrier_attribute="co2_emissions",
            sense="<=",
            constant=0,
            investment_period=n.investment_periods[-1],
        )

    # set minimum CO2 emission constraint to avoid too fast reduction
    if "co2min" in sector_opts.split("-"):
        emissions_1990 = 4.53693
        emissions_2019 = 3.344096
        target_2030 = 0.45 * emissions_1990
        annual_reduction = (emissions_2019 - target_2030) / 11
        first_year = n.snapshots.levels[0][0]
        time_weightings = n.investment_period_weightings.loc[first_year, "years"]
        co2min = emissions_2019 - ((first_year - 2019) * annual_reduction)
        logger.info(f"add minimum emissions for {first_year} of {co2min} t CO2/a")
        n.add(
            "GlobalConstraint",
            f"Co2Min-{first_year}",
            type="Co2min",
            carrier_attribute="co2_emissions",
            sense=">=",
            investment_period=first_year,
            constant=co2min * 1e9 * time_weightings,
        )


def adjust_lvlimit(n: pypsa.Network) -> None:
    """
    Convert global constraints for single investment period to one uniform if
    all attributes stay the same.
    """
    c = "GlobalConstraint"
    cols = ["carrier_attribute", "sense", "constant", "type"]
    glc_type = "transmission_volume_expansion_limit"
    if (n.df(c)[n.df(c).type == glc_type][cols].nunique() == 1).all():
        glc = n.df(c)[n.df(c).type == glc_type][cols].iloc[[0]]
        glc.index = pd.Index(["lv_limit"])
        remove_i = n.df(c)[n.df(c).type == glc_type].index
        n.remove(c, remove_i)
        n.add(c, glc.index, **glc)


def adjust_CO2_glc(n: pypsa.Network) -> None:
    c = "GlobalConstraint"
    glc_name = "CO2Limit"
    glc_type = "primary_energy"
    mask = (n.df(c).index.str.contains(glc_name)) & (n.df(c).type == glc_type)
    n.df(c).loc[mask, "type"] = "co2_limit"


def add_H2_boilers(n: pypsa.Network) -> None:
    """
    Gas boilers can be retrofitted to run with H2.

    Add H2 boilers for heating for all existing gas boilers.
    """
    c = "Link"
    logger.info("Add H2 boilers.")
    # existing gas boilers
    mask = n.links.carrier.str.contains("gas boiler") & ~n.links.p_nom_extendable
    gas_i = n.links[mask].index
    df = n.links.loc[gas_i]
    # adjust bus 0
    df["bus0"] = df.bus1.map(n.buses.location) + " H2"
    # rename carrier and index
    df["carrier"] = df.carrier.apply(
        lambda x: x.replace("gas boiler", "retrofitted H2 boiler")
    )
    df.rename(
        index=lambda x: x.replace("gas boiler", "retrofitted H2 boiler"), inplace=True
    )
    # todo, costs for retrofitting
    df["capital_costs"] = 100
    # set existing capacity to zero
    df["p_nom"] = 0
    df["p_nom_extendable"] = True
    # add H2 boilers to network
    n.add(c, df.index, **df)


def apply_time_segmentation_perfect(
    n: pypsa.Network, segments: int, solver_name: str = "cbc"
) -> None:
    """
    Aggregate time series to segments with different lengths.

    Parameters
    ----------
    n : pypsa.Network
        Network to segment
    segments : int
        Number of segments for typical period subdivision
    solver_name : str, default "cbc"
        Name of solver to use for segmentation

    Returns
    -------
    pypsa.Network
        Network with segmented time series
    """
    try:
        import tsam.timeseriesaggregation as tsam
    except ImportError:
        raise ModuleNotFoundError(
            "Optional dependency 'tsam' not found.Install via 'pip install tsam'"
        )

    # get all time-dependent data
    columns = pd.MultiIndex.from_tuples([], names=["component", "key", "asset"])
    raw = pd.DataFrame(index=n.snapshots, columns=columns)
    for c in n.iterate_components():
        for attr, pnl in c.pnl.items():
            # exclude e_min_pu which is used for SOC of EVs in the morning
            if not pnl.empty and attr != "e_min_pu":
                df = pnl.copy()
                df.columns = pd.MultiIndex.from_product([[c.name], [attr], df.columns])
                raw = pd.concat([raw, df], axis=1)
    raw = raw.dropna(axis=1)
    sn_weightings = {}

    for year in raw.index.levels[0]:
        logger.info(f"Find representative snapshots for {year}.")
        raw_t = raw.loc[year]
        # normalise all time-dependent data
        annual_max = raw_t.max().replace(0, 1)
        raw_t = raw_t.div(annual_max, level=0)
        # get representative segments
        agg = tsam.TimeSeriesAggregation(
            raw_t,
            hoursPerPeriod=len(raw_t),
            noTypicalPeriods=1,
            noSegments=int(segments),
            segmentation=True,
            solver=solver_name,
        )
        segmented = agg.createTypicalPeriods()

        weightings = segmented.index.get_level_values("Segment Duration")
        offsets = np.insert(np.cumsum(weightings[:-1]), 0, 0)
        timesteps = [raw_t.index[0] + pd.Timedelta(f"{offset}h") for offset in offsets]
        snapshots = pd.DatetimeIndex(timesteps)
        sn_weightings[year] = pd.Series(
            weightings, index=snapshots, name="weightings", dtype="float64"
        )

    sn_weightings = pd.concat(sn_weightings)
    n.set_snapshots(sn_weightings.index)
    n.snapshot_weightings = n.snapshot_weightings.mul(sn_weightings, axis=0)


def update_heat_pump_efficiency(n: pypsa.Network, years: list[int]) -> None:
    """
    Update the efficiency of heat pumps from previous years to current year
    (e.g. 2030 heat pumps receive 2040 heat pump COPs in 2030).

    Note: this also updates the efficiency of heat pumps in preceding years for previous years, which should have no effect (e.g. 2040 heat pumps receive 2030 COPs in 2030).

    Parameters
    ----------
    n : pypsa.Network
        The concatenated network.
    years : list[int]
        List of planning horizon years.

    Returns
    -------
    None
        This function updates the efficiency in place and does not return a value.
    """

    # get names of all heat pumps
    heat_pump_idx = n.links.index[n.links.index.str.contains("heat pump")]
    for year in years:
        # for each heat pump type, correct efficiency is the efficiency of that technology built in <year>
        correct_efficiency = n.links_t["efficiency"].loc[
            (year, slice(None)), heat_pump_idx.str[:-4] + str(year)
        ]
        # in <year>, set the efficiency of all heat pumps to the correct efficiency
        n.links_t["efficiency"].loc[(year, slice(None)), heat_pump_idx] = (
            correct_efficiency.values
        )


def extend_expired_assets_to_first_period(n: pypsa.Network, years: list[int]) -> None:
    """
    Make existing assets active in the first period, as in the myopic pathway.

    add_existing_baseyear dates some existing fleets (e.g. steel and cement
    plants) by their start year, so a few have build_year + lifetime before the
    base year, and some steel plants a build_year after it. The myopic pathway
    runs all of them in its first horizon - a single-period solve ignores build
    years - then add_brownfield drops the expired ones. In a multi-period
    network they would instead be inactive in the first period (and the
    expired ones in every period). Expired assets are kept for the first
    period only; future-dated ones are moved to the first period, keeping
    their end of life.
    """
    for c, nom in [
        ("Generator", "p_nom"),
        ("Link", "p_nom"),
        ("Store", "e_nom"),
        ("StorageUnit", "p_nom"),
    ]:
        df = n.static(c)
        future = df.index[
            (df.build_year > years[0]) & (df[nom] > 0) & ~df[f"{nom}_extendable"]
        ]
        if future.empty:
            continue
        end = df.loc[future, "build_year"] + df.loc[future, "lifetime"]
        df.loc[future, "build_year"] = years[0]
        df.loc[future, "lifetime"] = end - years[0]
        logger.info(
            f"Moving {len(future)} future-dated existing {c}s to {years[0]}: "
            f"{sorted(df.loc[future, 'carrier'].unique())}"
        )

    for c, nom in [
        ("Generator", "p_nom"),
        ("Link", "p_nom"),
        ("Store", "e_nom"),
        ("StorageUnit", "p_nom"),
    ]:
        df = n.static(c)
        # build year 0 means "no build year": add_build_year_to_new_assets dates
        # these to the period afterwards (e.g. BEV chargers, lifetime 1), so they
        # are not expired - extending them gave lifetime = years[0] + 1 and kept
        # them active in every later period
        expired = df.index[
            (df.build_year > 0)
            & (df.build_year + df.lifetime <= years[0])
            & (df[nom] > 0)
            & ~df[f"{nom}_extendable"]
        ]
        if expired.empty:
            continue
        df.loc[expired, "lifetime"] = years[0] + 1 - df.loc[expired, "build_year"]
        logger.info(
            f"Keeping {len(expired)} expired existing {c}s active in {years[0]} only: "
            f"{sorted(df.loc[expired, 'carrier'].unique())}"
        )


def reduce_capacities_perfect(n: pypsa.Network) -> None:
    """
    Perfect-foresight-aware equivalent of add_brownfield.reduce_capacities().

    The myopic pathway re-derives a fresh brownfield network at every horizon
    and re-applies add_brownfield.reduce_capacities() each time, so an old
    vintage's fixed (non-extendable) industrial capacity gets continuously
    re-validated against whatever that horizon's own demand turns out to be.
    Perfect foresight instead concatenates every period's network once, so a
    fixed vintage's capacity must stay reasonable simultaneously across every
    period it survives in - concat_networks() never re-checks this (a gap
    flagged but never resolved: the commit that first made perfect foresight
    work for this fork, upstream/perfect_foresight@d814ea19, carried a
    "TONI TODO: adjust the existing industry plants because of decreasing
    demand!" comment right after the update_heat_pump_efficiency() call,
    which was silently dropped in later refactoring without being addressed).

    Confirmed via a real solved network (base_s_39___brownfield_all_years.nc,
    2025+2030): ~34/39 cement-plant buses carry pre-2025 fixed capacity that
    exceeds even the larger of the two periods' own regional demand by up to
    ~15%, and the resulting model shows Gurobi bounds/rhs spanning 9e-02 to
    2e+11 - the same "large rhs"/"large bounds" numerical-conditioning
    warning add_brownfield.reduce_capacities()'s own docstring says it exists
    to avoid. Uses the MINIMUM demand across the investment periods after the
    first (rather than a single year's demand, as the myopic version does) so
    the one fixed capacity value stays valid for every later period it
    operates in. The first period is left out, as in the myopic pathway:
    add_existing_baseyear already scales the existing fleet to first-period
    demand, and fixed first-period capacity has no new build to fall back on
    if it were scaled below that demand.
    """
    later_periods = n.investment_periods[1:]
    if later_periods.empty:
        return

    load_dict = {
        "Haber-Bosch": ["NH3"],
        "methanolisation": ["shipping methanol", "industry methanol"],
        "naphtha steam cracker": ["HVC"],
        "cement plant": ["cement"],
    }

    def min_period_load(load_carriers):
        loads_i = n.loads.index[n.loads.carrier.isin(load_carriers)]
        if loads_i.empty:
            return 0.0
        p_set = n.loads_t.p_set.reindex(columns=loads_i)
        per_period = p_set.groupby(level="period").mean().sum(axis=1)
        return float(per_period.loc[later_periods].min())

    def min_period_load_by_bus(carrier):
        loads = n.loads[n.loads.carrier == carrier]
        if loads.empty:
            return pd.Series(dtype=float)
        p_set = n.loads_t.p_set.reindex(columns=loads.index)
        per_period_by_load = p_set.groupby(level="period").mean()
        by_bus = per_period_by_load.T.groupby(loads.bus).sum().T
        return by_bus.loc[later_periods].min(axis=0)

    # only plants still running in a later period count against its demand
    fixed = ~n.links.p_nom_extendable & (
        n.links.build_year + n.links.lifetime > later_periods.min()
    )

    for carrier, load_carriers in load_dict.items():
        plants = n.links.index[(n.links.carrier == carrier) & fixed]
        if plants.empty:
            continue
        installed_cap = (
            n.links.loc[plants, "p_nom"].mul(n.links.loc[plants, "efficiency"]).sum()
        )
        min_load = min_period_load(load_carriers)
        if min_load > 0 and installed_cap > min_load:
            cap_decrease = installed_cap / min_load * 1.1
            logger.info(
                f"[perfect foresight] Scaling down {carrier} capacity by factor "
                f"{cap_decrease:.3f} to avoid numerical issues - installed "
                f"{installed_cap:.1f} MW exceeds the tightest period's demand "
                f"({min_load:.1f} MW)."
            )
            n.links.loc[plants, "p_nom"] /= cap_decrease

    # special case steel - same EU-wide + per-region logic as the myopic
    # version, but using the minimum across periods rather than one year.
    steel_plants = n.links.index[n.links.carrier.isin(["BF-BOF", "DRI-EAF"]) & fixed]
    if not steel_plants.empty:
        installed_cap = (
            n.links.loc[steel_plants, "p_nom"]
            .mul(n.links.loc[steel_plants, "efficiency"])
            .sum()
        )
        min_steel_load = min_period_load(["steel"])
        if min_steel_load > 0 and installed_cap > min_steel_load:
            cap_decrease = installed_cap / min_steel_load * 1.1
            logger.info(
                f"[perfect foresight] Scaling down BOF and EAF capacity by "
                f"factor {cap_decrease:.3f} - installed {installed_cap:.1f} MW "
                f"exceeds the tightest period's steel demand "
                f"({min_steel_load:.1f} MW)."
            )
            n.links.loc[steel_plants, "p_nom"] /= cap_decrease

        steel_min_by_bus = min_period_load_by_bus("steel")
        for plant in steel_plants:
            steel_bus = n.links.loc[plant, "bus1"]
            regional_min = steel_min_by_bus.get(steel_bus, 0.0)
            if regional_min <= 0.0:
                logger.info(
                    f"[perfect foresight] Zeroing fixed steel capacity "
                    f"'{plant}' at {steel_bus}: regional demand is zero in "
                    f"at least one period, min-part-load would make that "
                    f"period's bus balance infeasible."
                )
                n.links.loc[plant, "p_nom"] = 0.0


if __name__ == "__main__":
    if "snakemake" not in globals():
        from scripts._helpers import mock_snakemake

        snakemake = mock_snakemake(
            "prepare_perfect_foresight",
            opts="",
            clusters="37",
            sector_opts="1p7-4380H-T-H-B-I-A-dist1",
        )
    configure_logging(snakemake)  # pylint: disable=E0606
    set_scenario_config(snakemake)

    update_config_from_wildcards(snakemake.config, snakemake.wildcards)
    # parameters -----------------------------------------------------------
    years = snakemake.config["scenario"]["planning_horizons"]
    social_discountrate = snakemake.params.costs["social_discountrate"]

    logger.info(
        f"Concat networks of investment period {years} with social discount rate of {social_discountrate * 100}%"
    )

    # concat prepared networks of planning horizon to single network ------------
    network_paths = [snakemake.input.brownfield_network] + [
        snakemake.input[f"network_{year}"] for year in years[1:]
    ]
    n = concat_networks(years, network_paths, social_discountrate)

    # temporal aggregate
    solver_name = snakemake.config["solving"]["solver"]["name"]
    segments = snakemake.params.time_resolution
    if isinstance(segments, (int, float)):
        apply_time_segmentation_perfect(n, segments, solver_name=solver_name)

    # adjust global constraints lv limit if the same for all years
    adjust_lvlimit(n)
    # adjust global constraints CO2 limit
    adjust_CO2_glc(n)
    # adjust stores to multi period investment
    adjust_stores(n)

    # set phase outs
    if snakemake.config.get("perfect_foresight", {}).get("phase_outs", True):
        set_all_phase_outs(n, years)

    # add H2 boiler
    if snakemake.config.get("perfect_foresight", {}).get("retrofit_gas_boilers", True):
        add_H2_boilers(n)

    # set carbon constraints
    set_carbon_constraints(
        n,
        co2_budget=snakemake.config["co2_budget"],
        sector_opts=snakemake.wildcards.sector_opts,
    )

    # update meta
    n.meta = dict(snakemake.config, **dict(wildcards=dict(snakemake.wildcards)))

    # update heat pump efficiency
    update_heat_pump_efficiency(n=n, years=years)

    # scale down fixed industrial capacity that's oversized relative to
    # demand in any period it spans (see reduce_capacities_perfect's
    # docstring for why this has no myopic-pathway equivalent to reuse as-is)
    reduce_capacities_perfect(n)

    # export network
    sanitize_custom_columns(n)
    sanitize_carriers(n, snakemake.config)
    n.export_to_netcdf(snakemake.output[0])
