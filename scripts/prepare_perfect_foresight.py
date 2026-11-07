# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""
Perfect foresight utility functions for multi-period optimization.
"""

import logging

import numpy as np
import pandas as pd
import pypsa

from scripts._helpers import convert_lines_to_transport_links
from scripts.add_brownfield import STEEL_CARRIERS
from scripts.add_existing_baseyear import add_build_year_to_new_assets

logger = logging.getLogger(__name__)

logger.warning(
    "Running perfect foresight is not properly tested and may not work as expected. "
    "Use at your own risk!"
)


# helper functions ---------------------------------------------------


def extend_snapshot_multiindex(
    existing_snapshots: pd.MultiIndex,
    new_timesteps: pd.Index,
    period: int,
) -> pd.MultiIndex:
    if not isinstance(existing_snapshots, pd.MultiIndex):
        raise TypeError("existing_snapshots must be a MultiIndex")

    if list(existing_snapshots.names) != ["period", "timestep"]:
        raise ValueError(
            f"existing_snapshots must have levels ['period', 'timestep'], "
            f"but has {existing_snapshots.names}"
        )

    if isinstance(new_timesteps, pd.MultiIndex):
        raise TypeError("new_timesteps must be a single-level Index, not a MultiIndex")

    new_snapshots = pd.MultiIndex.from_product(
        [[period], new_timesteps], names=["period", "timestep"]
    )

    combined = pd.MultiIndex.from_tuples(
        list(existing_snapshots) + list(new_snapshots), names=["period", "timestep"]
    )

    return combined


def set_ended_loads_to_zero(
    n: pypsa.Network, n_current: pypsa.Network, current_horizon: int
) -> None:
    """
    A load absent from the current horizon has ended (e.g. land transport oil
    once its share reaches 0); unlike an asset, it must not keep the level of
    the previous period.
    """
    c = n.c["Load"]
    ended = c.static.index.difference(n_current.c["Load"].static.index)
    if ended.empty:
        return
    p_set = c.dynamic["p_set"]
    dynamic = ended.intersection(p_set.columns)
    static = ended.difference(dynamic)
    p_set.loc[current_horizon, dynamic] = 0.0
    expanded = pd.DataFrame(index=n.snapshots, columns=static, dtype=float)
    expanded.loc[:] = c.static.loc[static, "p_set"].to_numpy()
    expanded.loc[current_horizon] = 0.0
    c.dynamic["p_set"] = pd.concat([p_set, expanded], axis=1)
    logger.info(f"{len(ended)} loads ended by horizon {current_horizon}")


def concatenate_network_with_previous(
    n_previous: pypsa.Network,
    n_current: pypsa.Network,
    current_horizon: int,
) -> pypsa.Network:
    logger.info(
        f"Concatenating network for horizon {current_horizon} with previous periods"
    )

    n = n_previous.copy()

    if n.investment_periods.empty:
        raise ValueError("Previous network must have investment periods")
    if n_current.investment_periods.empty:
        raise ValueError("Current network must have investment periods")

    combined_snapshots = list(n.snapshots) + list(n_current.snapshots)
    extended_snapshots = pd.MultiIndex.from_tuples(combined_snapshots)

    n.set_snapshots(extended_snapshots)
    n.snapshot_weightings.loc[current_horizon] = n_current.snapshot_weightings
    n.set_investment_periods(list(n.investment_periods))

    previous_horizon = n_previous.investment_periods[-1]

    for c_current in n_current.components.values():
        c = n.c[c_current.name]
        existing_comps = c.static.index
        overlap_comps = c_current.static.index.intersection(existing_comps)
        new_comps = c_current.static.index.difference(existing_comps)
        new_static = c_current.static.loc[new_comps]
        n.add(c_current.name, new_static.index, **new_static)

        for attr, df in c_current.dynamic.items():
            twin_updated = pd.Index([], dtype=object)

            if not df.empty:
                default = c.attrs.default[attr]
                c.dynamic[attr].loc[current_horizon] = (
                    c.dynamic[attr].loc[previous_horizon].values
                )
                c.dynamic[attr].loc[current_horizon, df.columns] = df.values

                persisting = c.dynamic[attr].columns.difference(df.columns)
                twins = persisting.str.replace(
                    r"-\d{4}$", f"-{current_horizon}", regex=True
                )
                has_twin = twins.isin(df.columns)
                if has_twin.any():
                    twin_updated = persisting[has_twin]
                    c.dynamic[attr].loc[current_horizon, twin_updated] = df[
                        twins[has_twin]
                    ].values

                c.dynamic[attr] = c.dynamic[attr].fillna(default)

            if attr not in c_current.static.columns:
                continue

            static_only = overlap_comps.difference(df.columns).difference(twin_updated)
            current_values = c_current.static.loc[static_only, attr]

            already_dynamic = static_only.intersection(c.dynamic[attr].columns)
            if not already_dynamic.empty:
                c.dynamic[attr].loc[current_horizon, already_dynamic] = current_values[
                    already_dynamic
                ].to_numpy()

            to_densify = static_only.difference(already_dynamic)
            previous_values = c.static.loc[to_densify, attr]
            to_densify = to_densify[current_values[to_densify].ne(previous_values)]
            if not to_densify.empty:
                expanded = pd.DataFrame(
                    index=n.snapshots, columns=to_densify, dtype=float
                )
                expanded.loc[:] = previous_values[to_densify].to_numpy()
                expanded.loc[current_horizon] = current_values[to_densify].to_numpy()
                c.dynamic[attr] = pd.concat([c.dynamic[attr], expanded], axis=1)

    set_ended_loads_to_zero(n, n_current, current_horizon)

    n.meta = {**n_previous.meta, **n_current.meta}

    snapshot_periods = list(n.snapshots.get_level_values("period").unique())
    investment_periods_list = list(n.investment_periods)

    assert snapshot_periods == investment_periods_list, (
        "Investment periods do not match snapshot periods after concatenation"
    )

    logger.info(
        f"Successfully concatenated network: {len(n.investment_periods)} investment periods"
    )
    return n


def get_investment_weighting(time_weighting: pd.Series, r: float = 0.01) -> pd.Series:
    """
    Calculate investment period objective weightings based on social discounting.

    This function computes the present value weightings for each investment period
    using a social discount rate. The weightings ensure that costs in different
    periods are properly compared in net present value terms.

    Uses closed-form formula for efficiency instead of iterative summation.

    Parameters
    ----------
    time_weighting : pd.Series
        Time weightings (duration in years) for each investment period.
        Index should match investment periods.
    r : float, default 0.01
        Social discount rate per unit (e.g., 0.02 for 2% discount rate)

    Returns
    -------
    pd.Series
        Objective weightings for each investment period that account for
        social discounting over the planning horizon

    Notes
    -----
    The weighting formula accounts for:
    - The time value of money through discounting
    - The duration of each investment period
    - The cumulative time from present to each period

    For a period starting at year `start` and ending at year `end`,
    the weighting is the sum of discount factors for all years in that period,
    calculated using a closed-form geometric series formula.

    Examples
    --------
    >>> periods = pd.Series([10, 10, 10], index=[2030, 2040, 2050])
    >>> weights = get_investment_weighting(periods, r=0.02)
    >>> # Earlier periods get higher weights due to discounting
    """
    end = time_weighting.cumsum()
    start = time_weighting.cumsum().shift().fillna(0)

    # Calculate social discount factor for each period using closed-form formula
    # This sums the discount factors from start to end of each period
    if r == 0:
        # With zero discount rate, weight equals the duration
        delta = end - start
    else:
        # Geometric series sum: sum of (1/(1+r)^t) for t from start to end-1
        # Using closed form: (1/(1+r)^start) * (1 - (1/(1+r))^duration) / (1 - 1/(1+r))
        # Simplified: ((1/(1+r)^start) - (1/(1+r)^end)) / (1 - 1/(1+r))
        # Further: ((1/(1+r)^start) - (1/(1+r)^end)) * (1+r) / r
        discount_start = 1 / ((1 + r) ** start)
        discount_end = 1 / ((1 + r) ** end)
        delta = (discount_start - discount_end) * (1 + r) / r

    return delta


def apply_investment_period_weightings(
    n: pypsa.Network, social_discountrate: float
) -> None:
    """
    Apply investment period weightings for perfect foresight optimization.

    Sets both time-based weightings (years) and objective weightings (with social
    discounting) for each investment period in a multi-period network.

    Parameters
    ----------
    n : pypsa.Network
        Multi-period network with investment periods defined
    social_discountrate : float
        Social discount rate per unit (e.g., 0.02 for 2%)

    Notes
    -----
    Modifies n.investment_period_weightings in-place by setting:
    - "years": Duration of each investment period in years
    - "objective": Social-discounted objective weighting for optimization

    The function assumes the last period has the same duration as the
    period before it (using fillna forward fill).

    Only applies to multi-invest networks with defined investment periods.

    Raises
    ------
    ValueError
        If network has no investment periods defined

    Examples
    --------
    >>> n = pypsa.Network()
    >>> n.set_snapshots(pd.MultiIndex.from_product([[2030, 2040, 2050],
    ...     pd.date_range('2030-01-01', periods=3, freq='h')]))
    >>> apply_investment_period_weightings(n, 0.02)
    >>> n.investment_period_weightings
              years  objective
    2030       10.0   9.526279
    2040       10.0   7.829213
    2050       10.0   6.436916
    """
    if n.investment_periods.empty:
        raise ValueError(
            "Cannot apply investment period weightings: network has no investment periods"
        )

    # Calculate time weightings (duration of each period in years)
    # For single period, use 5 years as conservative default
    # For multiple periods, each period lasts until next, last uses same as previous
    if len(n.investment_periods) == 1:
        time_w = pd.Series([5], index=n.investment_periods)
    else:
        time_w = n.investment_periods.to_series().diff().shift(-1).ffill()
    n.investment_period_weightings["years"] = time_w

    # Calculate objective weightings with social discounting
    objective_w = get_investment_weighting(time_w, social_discountrate)
    n.investment_period_weightings["objective"] = objective_w

    logger.info(
        f"Applied investment period weightings with social discount rate {social_discountrate:.1%}"
    )
    logger.debug(f"Time weightings (years): {time_w.to_dict()}")
    logger.debug(f"Objective weightings: {objective_w.to_dict()}")


def adjust_stores_for_perfect_foresight(n: pypsa.Network) -> None:
    """
    Adjust store cycling behavior for perfect foresight multi-period optimization.

    For perfect foresight, stores need different cycling constraints than single-period
    optimization:
    - Most stores should cycle per investment period (not over entire horizon)
    - Some stores (CO2, biomass, biogas, EV) should not cycle at all
    - Biomass, biogas, and CO2 storage stores should reset initial energy at each period

    Parameters
    ----------
    n : pypsa.Network
        Multi-period network to adjust

    Notes
    -----
    Modifies n.stores attributes in-place:
    - Sets e_cyclic_per_period=True for most cyclic stores
    - Sets e_cyclic=False for stores that cycle per period
    - Sets e_cyclic_per_period=False for non-cyclic stores (CO2, biomass, etc.)
    - Sets e_initial_per_period=True for biomass, biogas, and co2 stored stores

    Modifies n.storage_units attributes in-place:
    - Sets cyclic_state_of_charge_per_period=True and cyclic_state_of_charge=False
      for cyclic storage units (hydro reservoirs, PHS)

    This ensures proper storage behavior across investment periods in
    perfect foresight optimization.
    """
    # Storage units (hydro reservoirs, PHS) cycle per investment period, like
    # stores. Cycling over the whole horizon would shift water between periods
    # and chain the state of charge through all periods (2060 back to the first).
    su = n.storage_units
    cyclic_i = su.index[su.cyclic_state_of_charge]
    if not cyclic_i.empty:
        su.loc[cyclic_i, "cyclic_state_of_charge_per_period"] = True
        su.loc[cyclic_i, "cyclic_state_of_charge"] = False
        logger.info(
            f"Set {len(cyclic_i)} storage units to cycle per period instead of over entire horizon"
        )

    if n.stores.empty:
        logger.debug("No stores in network, skipping store adjustments")
        return

    # Stores that should cycle within each period (not over entire horizon)
    # These are typical energy storage that should start/end each period balanced
    cyclic_i = n.stores[n.stores.e_cyclic].index
    if not cyclic_i.empty:
        n.stores.loc[cyclic_i, "e_cyclic_per_period"] = True
        n.stores.loc[cyclic_i, "e_cyclic"] = False
        logger.info(
            f"Set {len(cyclic_i)} stores to cycle per period instead of over entire horizon"
        )

    # Stores that should NOT cycle (accumulate over entire horizon)
    # - CO2: accumulates or depletes over planning horizon
    # - solid biomass/biogas: limited annual resource availability
    # - EV battery: daily charging patterns, not cyclic over long periods
    # - non-sequestered HVC: accumulates over the horizon; listed explicitly
    #   so the behaviour does not rely on the PyPSA default
    non_cyclic_carriers = [
        "co2",
        "co2 stored",
        "co2 sequestered",
        "non-sequestered HVC",
        "solid biomass",
        "biogas",
        "EV battery",
    ]

    for carrier in non_cyclic_carriers:
        store_i = n.stores[n.stores.carrier == carrier].index
        if not store_i.empty:
            n.stores.loc[store_i, "e_cyclic"] = False
            n.stores.loc[store_i, "e_cyclic_per_period"] = False
            logger.debug(f"Set {len(store_i)} '{carrier}' stores to non-cyclic")

    # Stores that should reset to initial energy at start of each period
    # Biomass and biogas: annual resource availability is renewed each year
    # CO2 stored: sequestration storage resets each period
    e_initial_carriers = ["solid biomass", "biogas", "co2 stored", "co2 sequestered"]
    for carrier in e_initial_carriers:
        if carrier == "solid biomass":
            store_i = n.stores[n.stores.carrier.str.contains("solid biomass")].index
        else:
            store_i = n.stores[n.stores.carrier == carrier].index

        if not store_i.empty:
            n.stores.loc[store_i, "e_initial_per_period"] = True
            logger.info(
                f"Set {len(store_i)} '{carrier}' stores to reset initial energy per period"
            )

    logger.info("Completed store cycling adjustments for perfect foresight")


def apply_phase_outs(
    n: pypsa.Network, phase_outs: list[dict], horizons: list[int]
) -> None:
    """
    Cap conventional asset lifetimes to enforce national policy phase-outs.

    For each phase-out rule, assets of the listed carriers located in the listed
    countries that would otherwise operate beyond the phase-out year have their
    lifetime shortened so they retire by that year. Assets retired before the
    first planning horizon are removed. Applies to both generators
    (electricity-only) and links (sector-coupled).
    """

    def cap_lifetimes(static: pd.DataFrame, bus: str) -> None:
        for rule in phase_outs:
            country = static[bus].str[:2]
            in_scope = static.carrier.isin(rule["carriers"]) & country.isin(
                rule["countries"]
            )
            retires_late = static.build_year + static.lifetime > rule["year"]
            assets = static.index[in_scope & retires_late]
            static.loc[assets, "lifetime"] = (
                rule["year"] - static.loc[assets, "build_year"]
            ).astype(float)

    cap_lifetimes(n.generators, "bus")
    cap_lifetimes(n.links, "bus1")

    for component, static in [("Generator", n.generators), ("Link", n.links)]:
        retired = static.index[static.build_year + static.lifetime < horizons[0]]
        n.remove(component, retired)


def add_H2_boilers(n: pypsa.Network) -> None:
    """
    Add retrofitting option of existing gas boilers to H2 boilers.

    For every existing (non-extendable) gas boiler an extendable link with the
    same heat output bus is added, fed from the H2 bus at the same location.
    The retrofitted capacity is tied to the gas boiler fleet by the
    `gas_retrofit` constraint in `solve_network.py`.
    """
    existing_gas_boilers = n.links.index[
        n.links.carrier.str.contains("gas boiler") & ~n.links.p_nom_extendable
    ]
    if existing_gas_boilers.empty:
        logger.info("No existing gas boilers found, skipping H2 boiler retrofitting")
        return

    logger.info(f"Adding {len(existing_gas_boilers)} retrofitted H2 boilers")

    df = n.links.loc[existing_gas_boilers]
    df["bus0"] = df.bus1.map(n.buses.location) + " H2"
    df["carrier"] = df.carrier.str.replace("gas boiler", "retrofitted H2 boiler")
    df = df.rename(index=lambda x: x.replace("gas boiler", "retrofitted H2 boiler"))
    df["p_nom"] = 0.0
    df["p_nom_extendable"] = True

    n.add("Link", df.index, **df)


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

    # static or time-dependent p_set (period-independent loads stay static)
    p_set_all = n.get_switchable_as_dense("Load", "p_set")

    def min_period_load(load_carriers):
        loads_i = n.loads.index[n.loads.carrier.isin(load_carriers)]
        if loads_i.empty:
            return 0.0
        p_set = p_set_all[loads_i]
        per_period = p_set.groupby(level="period").mean().sum(axis=1)
        return float(per_period.loc[later_periods].min())

    def min_period_load_by_bus(carrier):
        loads = n.loads[n.loads.carrier == carrier]
        if loads.empty:
            return pd.Series(dtype=float)
        p_set = p_set_all[loads.index]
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
    steel_plants = n.links.index[n.links.carrier.isin(STEEL_CARRIERS) & fixed]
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


def add_grid_vintages(n: pypsa.Network, is_first_horizon: bool) -> None:
    """
    One transmission vintage per investment period (transport model).

    The lines become transport links (as solve_network does for
    ``electricity: transmission_model: transport``) and all DC links get a
    finite lifetime, so add_build_year_to_new_assets names them
    ``<name>-<period>``: the first period's vintage holds the existing grid,
    later periods' vintages start at zero and add that period's expansion.
    Without vintages a link shared by all periods has one capacity, which
    must already exist in the first period. The vintages of a corridor are
    capped together by solve_network.add_dc_vintage_expansion_limit, and the
    grid path (GridPath) counts all vintages active in a period.
    """
    if not n.lines.empty:
        convert_lines_to_transport_links(n)
    dc = n.links.index[n.links.carrier == "DC"]
    n.links.loc[dc, "lifetime"] = 100.0
    n.links.loc[dc, "build_year"] = 0
    if not is_first_horizon:
        n.links.loc[dc, ["p_nom", "p_nom_min"]] = 0.0


def make_budgets_period_specific(
    n: pypsa.Network, current_horizon: int, horizons: list[int]
) -> None:
    """
    Turn annual budgets into assets of their own period.

    Non-extendable assets without lifetime and build year whose e_sum_max or
    e_sum_min is a budget (e.g. the yearly biomass potentials) would otherwise
    persist through all periods under one name, and concatenation would keep a
    single horizon-wide budget sized for one year. They are renamed with the
    horizon as suffix and live for this period only, so every period gets its
    own budget, as in the myopic pathway.
    """
    i = horizons.index(current_horizon)
    length = (
        horizons[i + 1] - current_horizon
        if i + 1 < len(horizons)
        else (current_horizon - horizons[i - 1] if i > 0 else 1)
    )
    for c in ("Generator", "Link", "Store"):
        df = n.static(c)
        if df.empty:
            continue
        ext = "e_nom_extendable" if c == "Store" else "p_nom_extendable"
        budget = pd.Series(False, index=df.index)
        if "e_sum_max" in df:
            budget |= np.isfinite(df.e_sum_max.astype(float))
        if "e_sum_min" in df:
            e_sum_min = df.e_sum_min.astype(float)
            budget |= np.isfinite(e_sum_min) & (e_sum_min != 0)
        budget &= (df.lifetime == np.inf) & (df.build_year == 0) & ~df[ext]
        names = df.index[budget]
        if names.empty:
            continue
        df.loc[names, "build_year"] = current_horizon
        df.loc[names, "lifetime"] = length
        # renamed as in add_build_year_to_new_assets (static and time-dependent)
        rename = {name: f"{name}-{current_horizon}" for name in names}
        n.static(c).rename(index=rename, inplace=True)
        for attr in n.dynamic(c):
            n.dynamic(c)[attr] = n.dynamic(c)[attr].rename(columns=rename)
        logger.info(f"{c} budgets made specific to {current_horizon}: {names.tolist()}")


def main(
    n: pypsa.Network,
    n_previous: pypsa.Network | None,
    params,
    current_horizon: int,
) -> pypsa.Network:
    is_first_horizon = current_horizon == params.horizons[0]

    if is_first_horizon:
        # existing fleets run in the first period, as in the myopic pathway
        extend_expired_assets_to_first_period(n, list(params.horizons))

    if params.electricity.get("transmission_model", "ac") == "transport":
        add_grid_vintages(n, is_first_horizon)

    add_build_year_to_new_assets(n, current_horizon)

    make_budgets_period_specific(n, current_horizon, list(params.horizons))

    # retrofit option of the existing gas boilers, tied to the gas boiler fleet
    # by solve_network.add_retrofit_gas_boiler_constraint (same switch)
    if params.perfect_foresight["retrofit_gas_boilers"]:
        add_H2_boilers(n)

    adjust_stores_for_perfect_foresight(n)

    logger.info(f"Converting horizon {current_horizon} to multi-period structure")
    n.set_investment_periods([current_horizon])

    if not is_first_horizon:
        logger.info(
            "Concatenating with previous composed network for perfect foresight"
        )
        n = concatenate_network_with_previous(
            n_previous=n_previous,
            n_current=n,
            current_horizon=current_horizon,
        )

        social_discountrate = params.costs["social_discountrate"]
        apply_investment_period_weightings(n, social_discountrate)

        if current_horizon == params.horizons[-1]:
            reduce_capacities_perfect(n)
        logger.info(
            f"Investment period weightings applied for {len(n.investment_periods)} periods"
        )

    return n
