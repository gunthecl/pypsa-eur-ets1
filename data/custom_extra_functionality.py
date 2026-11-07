# SPDX-FileCopyrightText: : 2023- The PyPSA-Eur Authors
#
# SPDX-License-Identifier: MIT
"""
EU ETS1 constraints for PyPSA-Eur, added through the solving option
``custom_extra_functionality``: solve_network.py calls
custom_extra_functionality(n, snapshots, snakemake) while building the LP.

Which emissions count: links of the carriers in ETS_CO2_PORTS located in
ETS_COUNTRIES; EU-level links (no country) count with the ETS countries' share
of the demand they serve (ETS_EU_LEVEL_SHARE).

Each block is switched on by an environment variable set by the drivers
(scripts/run_rolling_msr.py, cluster/run_perfect_msr_2060.py, ...):

    ETS_CAP_MT          EtsCap: annual ETS cap of a single-year solve, with
                        NonEtsCap for the rest of the economy
    ETS_CAP_MT_BY_YEAR  EtsCap-<period>: annual ETS cap per period
                        (multi-period solves)
    ETS_TNAC_WINDOW     TnacBalance-<period>: allowance bank (TNAC) over the
                        periods, supply per period given, bank >= 0
    ETS_FIXED_PRICE     fixed allowance price for periods outside the bank
    NON_ETS_CAP_MT      NonEtsCap-<period>: cap on all non-ETS emissions
    OUTSIDE_ETS_CAP_MT  OutsideEtsCap-<period>: cap on the emissions of the
                        ETS-covered carriers outside the ETS countries
    ETS_CREDIT_REMOVALS removals (DAC, BECCS) credited against the ETS, from
                        ETS_CREDIT_REMOVALS_FROM_YEAR, at most ETS_CREDIT_MAX_MT
    GRID_PATH_FILE      GridPath-<period>-<corridor>: transmission capacity path
                        (GRID_PATH_IDLE_FIX: inactive projects kept at 0)
    FIRST_HORIZON_BUILD_CAP
                        BuildCap-<component>-<country>-<carrier>: power and heat
                        capacity built in a single-period solve (the 2025 seed) at
                        most this fraction of the existing capacity

Further switches: ETS_SPARSE_EMISSIONS (one emission variable per snapshot,
easier for the barrier solver), PF_PERIOD_YEARS (calendar years per period in
the bank balance), ETS_CAP_SLACK_EUR (diagnostic: the cap may be exceeded at
this penalty). Quantities in model units (Mt/yr of the modelled coverage).
"""

import json
import logging
import os
import re

import pandas as pd
import pypsa
import xarray as xr

PYPSA_V1 = bool(re.match(r"^1\.\d", pypsa.__version__))
LINK_DIM = "name" if PYPSA_V1 else "Link"

# carrier -> (bus port that connects to the 'co2' atmosphere bus, matching efficiency attribute)
INDUSTRY_CO2_PORTS = {
    "steel process emissions": ("bus1", "efficiency"),
    "cement process emissions": ("bus1", "efficiency"),
    "cement process emissions CC": ("bus1", "efficiency"),
    "HVC to air": ("bus1", "efficiency"),
    "gas for industry": ("bus2", "efficiency2"),
    "coal for industry": ("bus2", "efficiency2"),
    # solid biomass for industry has no co2 port (treated carbon-neutral) - excluded
}


# ETS1-covered carriers -> (port to the co2 atmosphere bus, efficiency attribute):
# industry (INDUSTRY_CO2_PORTS), fossil power generation and gas CHP (the only CHP
# fuel configured), hydrogen production and the remaining industrial process
# emissions. Deliberately excluded (not ETS1-covered in reality, or the model
# cannot separate the ETS-covered part):
#   - all transport carriers (land transport oil, shipping, agriculture machinery oil)
#   - kerosene for aviation: real EU ETS only covers intra-EEA flights: this model has
#     no intra-EEA/international split, so including it would overstate ETS aviation
#   - individual/rural heating boilers, agriculture - not ETS1-covered
#   - solid biomass (CHP or industry) - biogenic, already carbon-neutral by convention
#   - waste CHP (+CC) - fossil-emitting in-model but arguably not real-world
#     ETS-covered; left out here, add "waste CHP": ("bus3", "efficiency3") (+ CC) to
#     include it
ETS_CO2_PORTS = {
    **INDUSTRY_CO2_PORTS,
    "CCGT": ("bus2", "efficiency2"),
    "OCGT": ("bus2", "efficiency2"),
    "coal": ("bus2", "efficiency2"),
    "lignite": ("bus2", "efficiency2"),
    "oil": ("bus2", "efficiency2"),
    "coal CC": ("bus2", "efficiency2"),
    "urban central gas CHP": ("bus3", "efficiency3"),
    "urban central gas CHP CC": ("bus3", "efficiency3"),
    "micro gas CHP": ("bus3", "efficiency3"),
    # hydrogen production is ETS1-covered (Directive 2003/87/EC Annex I, > 25 t
    # H2/day); SMR vents its CO2 via bus2, SMR CC only the uncaptured residual
    # (its captured CO2 goes to co2 stored and counts as fossil capture in the
    # removal-credit permanence constraint)
    "SMR": ("bus2", "efficiency2"),
    "SMR CC": ("bus2", "efficiency2"),
    # remaining industrial process emissions (chemicals, lime, glass, ceramics,
    # non-ferrous metals, ...), ETS1 activities 25-44
    "process emissions": ("bus1", "efficiency"),
    "process emissions CC": ("bus1", "efficiency"),
    # steam cracker: only the furnace (process) emissions are ETS (activity 42),
    # 0.819 tCO2/t HVC; the crackers route them to an "HVC process emissions"
    # bus, from where they are vented or captured (prepare_sector_network.py,
    # add_hvc). The rest of the naphtha carbon (embedded plastics carbon) is
    # vented by the cracker itself and stays outside the ETS.
    "HVC process emissions": ("bus1", "efficiency"),
    "HVC process emissions CC": ("bus1", "efficiency"),
}


# EU ETS1 countries: the EU member states and, via the EEA agreement, Norway
# (Iceland and Liechtenstein are not modelled). Only emitters located in these
# countries count in the ETS. Emitters of the other modelled countries (e.g. CH
# with its own linked ETS, GB with the UK ETS) fall under the non-ETS cap
# (NON_ETS_CAP_MT); EU-level links (one link serving every country, e.g. gas for
# industry, process emissions) count with the ETS countries' share of the demand
# they serve.
ETS_COUNTRIES = {
    "AT",
    "BE",
    "BG",
    "CY",
    "CZ",
    "DE",
    "DK",
    "EE",
    "ES",
    "FI",
    "FR",
    "GR",
    "HR",
    "HU",
    "IE",
    "IT",
    "LT",
    "LU",
    "LV",
    "MT",
    "NL",
    "NO",
    "PL",
    "PT",
    "RO",
    "SE",
    "SI",
    "SK",
}


def link_countries(n, links):
    """
    Country of each link: that of the first of its buses located at a node
    (bus0, bus1, ...); NaN for EU-level links.
    """
    node_country = n.buses.location.map(n.buses.country.replace("", pd.NA))
    country = pd.Series(pd.NA, index=links.index, dtype=object)
    for col in sorted(
        (c for c in links.columns if re.fullmatch(r"bus\d+", c)),
        key=lambda c: int(c[3:]),
    ):
        country = country.fillna(links[col].map(node_country))
    return country


def ets_scope(n, links, periods):
    """
    Share of each link's emissions that is ETS-covered, per period (DataFrame
    periods x links): 1 for links in ETS countries, 0 in other countries, and
    for EU-level links the ETS countries' share of the demand they serve, from
    ETS_EU_LEVEL_SHARE (JSON {"year": {carrier: share}}; not needed when every
    modelled country is an ETS country).
    """
    country = link_countries(n, links)
    scope = pd.DataFrame(
        [country.isin(ETS_COUNTRIES).astype(float)] * len(periods), index=list(periods)
    )
    eu_level = country.index[country.isna()]
    if eu_level.empty:
        return scope
    modelled = set(n.buses.country.replace("", pd.NA).dropna())
    if modelled <= ETS_COUNTRIES:
        scope[eu_level] = 1.0
        return scope
    shares = json.loads(os.environ.get("ETS_EU_LEVEL_SHARE", "{}"))
    for period in periods:
        if str(period) not in shares:
            raise ValueError(
                f"ETS_EU_LEVEL_SHARE has no shares for {period} (non-ETS countries modelled)"
            )
        for link in eu_level:
            carrier = links.at[link, "carrier"]
            if carrier not in shares[str(period)]:
                raise ValueError(
                    f"ETS_EU_LEVEL_SHARE has no share for EU-level carrier '{carrier}' ({link})"
                )
            scope.at[period, link] = shares[str(period)][carrier]
    return scope


def _scope_array(n, links, snapshot_index, horizon=None):
    """
    ets_scope as a DataArray over (snapshot, link) for the given snapshot
    index (a single-period model takes its planning horizon).
    """
    if isinstance(snapshot_index, pd.MultiIndex):
        periods = snapshot_index.get_level_values("period")
        values = ets_scope(n, links, sorted(set(periods))).loc[periods].values
    else:
        values = ets_scope(n, links, [horizon]).values.repeat(
            len(snapshot_index), axis=0
        )
    return xr.DataArray(
        values,
        dims=("snapshot", LINK_DIM),
        coords={"snapshot": snapshot_index, LINK_DIM: links.index},
    )


def port_efficiency(links, eff_col):
    """
    CO2 per unit of link flow at an ETS port: the link's efficiency column,
    or a fixed factor (tCO2/MWh) where only part of a port's CO2 is ETS.
    """
    if isinstance(eff_col, str):
        return links[eff_col]
    return pd.Series(float(eff_col), index=links.index)


def _sparse_emissions_enabled():
    return os.environ.get("ETS_SPARSE_EMISSIONS") == "1"


def _emission_rate_variable(n, port_map, name, horizon=None):
    """
    One auxiliary variable per snapshot holding sum(Link-p * co2_efficiency *
    ETS scope) over the port map, defined by one equality per snapshot. Annual
    or per-period emissions then sum only these per-snapshot variables, so the
    cap/bank rows carry one entry per snapshot instead of one per emitting
    link and snapshot - mathematically identical, but without very long rows,
    which the barrier solver handles badly. Created once per model.
    """
    if name in n.model.variables:
        return n.model[name]
    terms = []
    for carrier, (bus_col, eff_col) in port_map.items():
        links = n.links[n.links.carrier == carrier]
        links = links[links[bus_col].map(n.buses.carrier) == "co2"]
        if links.empty:
            continue
        p = n.model["Link-p"].sel({LINK_DIM: links.index})
        eff = xr.DataArray(
            port_efficiency(links, eff_col).values,
            dims=LINK_DIM,
            coords={LINK_DIM: links.index},
        )
        scope = _scope_array(n, links, p.indexes["snapshot"], horizon)
        terms.append((p * (eff * scope)).sum(LINK_DIM))
    if not terms:
        return None
    expr = terms[0]
    for t in terms[1:]:
        expr = expr + t
    rate = n.model.add_variables(
        coords=[n.model["Link-p"].indexes["snapshot"]], name=name
    )
    n.model.add_constraints(rate - expr == 0, name=f"{name}-definition")
    return rate


def _removal_credit_enabled(period=None):
    """
    Carbon removals are credited against the ETS cap if ETS_CREDIT_REMOVALS
    is set. For multi-period models, ETS_CREDIT_REMOVALS_FROM_YEAR restricts
    the credit to periods from that year on (the year the cap reaches 0);
    single-year (myopic) drivers switch it per horizon instead.
    """
    if os.environ.get("ETS_CREDIT_REMOVALS") != "1":
        return False
    from_year = os.environ.get("ETS_CREDIT_REMOVALS_FROM_YEAR")
    return period is None or from_year is None or int(period) >= int(from_year)


def _outside_ets_rate_variable(n):
    """
    One variable per snapshot holding the emissions of the ETS-covered carriers
    outside the ETS: 1 - ets_scope, so links in other countries and the
    remaining share of EU-level links. Same form as _emission_rate_variable.
    """
    name = "OutsideEtsRate"
    if name in n.model.variables:
        return n.model[name]
    terms = []
    for carrier, (bus_col, eff_col) in ETS_CO2_PORTS.items():
        links = n.links[n.links.carrier == carrier]
        links = links[links[bus_col].map(n.buses.carrier) == "co2"]
        if links.empty:
            continue
        p = n.model["Link-p"].sel({LINK_DIM: links.index})
        outside = 1 - _scope_array(n, links, p.indexes["snapshot"])
        keep = links.index[(outside > 0).any("snapshot").values]
        if keep.empty:
            continue
        eff = xr.DataArray(
            port_efficiency(links.loc[keep], eff_col).values,
            dims=LINK_DIM,
            coords={LINK_DIM: keep},
        )
        terms.append(
            (p.sel({LINK_DIM: keep}) * (eff * outside.sel({LINK_DIM: keep}))).sum(
                LINK_DIM
            )
        )
    if not terms:
        return None
    expr = terms[0]
    for t in terms[1:]:
        expr = expr + t
    rate = n.model.add_variables(
        coords=[n.model["Link-p"].indexes["snapshot"]], name=name
    )
    n.model.add_constraints(rate - expr == 0, name=f"{name}-definition")
    return rate


def _co2_port_rate(n, snapshots, select, target_carrier, sign, scoped, horizon):
    """
    Per-snapshot sum(sign * Link-p * efficiency) over every link port that
    ends at a bus of target_carrier, for links where select(links) is True;
    scoped: only the ETS-covered share (ets_scope). None if no port matches.
    """
    links = n.links[select(n.links)]
    expr = None
    for col in [c for c in links.columns if re.fullmatch(r"bus\d*", c) and c != "bus0"]:
        eff_col = "efficiency" if col == "bus1" else f"efficiency{col[3:]}"
        if eff_col not in links:
            continue
        sel = links[(links[col].map(n.buses.carrier) == target_carrier)]
        sel = sel[sign * sel[eff_col] > 0]
        if sel.empty:
            continue
        p = n.model["Link-p"].sel({LINK_DIM: sel.index, "snapshot": snapshots})
        eff = xr.DataArray(
            sign * sel[eff_col].values, dims=LINK_DIM, coords={LINK_DIM: sel.index}
        )
        if scoped:
            eff = eff * _scope_array(n, sel, p.indexes["snapshot"], horizon)
        term = (p * eff).sum(LINK_DIM)
        expr = term if expr is None else expr + term
    return expr


def _credit_snapshots(n):
    """
    Snapshots of the periods with a removal credit (all snapshots of a
    single-period model): the per-snapshot rates of the credit are only
    defined there.
    """
    snapshots = n.model["Link-p"].indexes["snapshot"]
    if not isinstance(snapshots, pd.MultiIndex):
        return snapshots
    periods = snapshots.get_level_values("period")
    active = [p for p in sorted(set(periods)) if _removal_credit_enabled(p)]
    selected = snapshots[periods.isin(active)]
    selected.name = snapshots.name
    return selected


def _co2_port_flows(
    n, snapshots, select, target_carrier, sign, scoped=False, horizon=None, rate_name=None
):
    """
    sum(sign * Link-p * efficiency * weighting) over every link port that
    ends at a bus of target_carrier, for links where select(links) is True;
    scoped: only the ETS-covered share (ets_scope).

    With ETS_SPARSE_EMISSIONS and a rate_name, the per-snapshot flow is an
    auxiliary variable, as for EtsRate: the per-period sum then has one entry
    per snapshot instead of one per link and snapshot (up to ~7*10^5 entries
    per row on the full perfect-foresight model). The variable is created once,
    over the snapshots of the credit periods only (_credit_snapshots).
    """
    weighting = n.snapshot_weightings.generators.loc[snapshots]
    w = xr.DataArray(weighting.values, dims="snapshot", coords={"snapshot": snapshots})
    if rate_name is None or not _sparse_emissions_enabled():
        expr = _co2_port_rate(n, snapshots, select, target_carrier, sign, scoped, horizon)
        return None if expr is None else (expr * w).sum()
    if rate_name not in n.model.variables:
        credit_snapshots = _credit_snapshots(n)
        expr = _co2_port_rate(
            n, credit_snapshots, select, target_carrier, sign, scoped, horizon
        )
        if expr is None:
            return None
        rate = n.model.add_variables(coords=[credit_snapshots], name=rate_name)
        n.model.add_constraints(rate - expr == 0, name=f"{rate_name}-definition")
    rate = n.model[rate_name].sel(snapshot=snapshots)
    return (rate * w).sum()


def _is_removal(links):
    # direct air capture and biogenic carbon capture (BECCS) take CO2 out of
    # the atmosphere; fuels made from biomass without capture (biogas,
    # biomass-to-liquid) re-emit their carbon when burned and are excluded
    return (links.carrier == "DAC") | (
        links.carrier.str.contains("bio", case=False) & links.carrier.str.endswith("CC")
    )


def _removal_credit(n, snapshots, name, horizon=None):
    """
    Carbon removals credited against an ETS cap, as a non-negative variable
    (tCO2 over the snapshots). It is bounded by
      - the CO2 actually taken out of the atmosphere by DAC/BECCS in ETS
        countries (ets_scope), and
      - permanence: removals plus fossil CO2 captured into storage cannot
        exceed what is sequestered (captured CO2 used for e-fuels is
        re-emitted later and earns no credit); this one is checked over all
        modelled countries, which share the CO2 storage.
    The caller subtracts it from the ETS emissions; whatever is not credited
    to the ETS stays with the non-ETS sectors, so no tonne counts twice.
    The variable is created once per name and reused by later callers.
    """
    if name in n.model.variables:
        return n.model[name]
    removals = _co2_port_flows(
        n,
        snapshots,
        _is_removal,
        "co2",
        -1,
        scoped=True,
        horizon=horizon,
        rate_name="EtsRemovalRate",
    )
    if removals is None:
        return None
    seq_links = n.links.carrier == "co2 sequestered"
    sequestered = (
        _co2_port_flows(
            n,
            snapshots,
            lambda L: L.carrier == "co2 sequestered",
            "co2 sequestered",
            1,
            rate_name="Co2SequesteredRate",
        )
        if seq_links.any()
        else None
    )
    fossil_capture = _co2_port_flows(
        n,
        snapshots,
        lambda L: ~_is_removal(L) & (L.carrier != "co2 sequestered"),
        "co2 stored",
        1,
        rate_name="FossilCaptureRate",
    )
    credit = n.model.add_variables(lower=0, name=name)
    # tiny cost so only the credit actually needed is taken (otherwise any
    # value up to the bound is optimal whenever the cap does not bind, and the
    # reported net emissions would be arbitrary)
    n.model.objective = n.model.objective + 0.01 * credit
    n.model.add_constraints(credit - removals <= 0, name=f"{name}-removals")
    # optional policy cap on credited removals (ETS_CREDIT_MAX_MT, model Mt/yr):
    # one number for every period, or JSON {"period": Mt/yr} (period = the
    # suffix of name, EtsRemovalCredit-<period>)
    max_mt = os.environ.get("ETS_CREDIT_MAX_MT")
    if max_mt is not None:
        if max_mt.lstrip().startswith("{"):
            max_mt = json.loads(max_mt)[name.rsplit("-", 1)[1]]
        nyears = n.snapshot_weightings.generators.loc[snapshots].sum() / 8760
        n.model.add_constraints(
            credit <= float(max_mt) * 1e6 * nyears, name=f"{name}-max"
        )
    if sequestered is not None:
        lhs = credit - sequestered
        if fossil_capture is not None:
            lhs = lhs + fossil_capture
        n.model.add_constraints(lhs <= 0, name=f"{name}-permanence")
    return credit


def _co2_emissions_expression(n, snapshots, port_map, horizon=None):
    """
    Build sum(Link-p * co2_efficiency * ETS scope * snapshot_weighting) over
    the given carrier->port map, i.e. ETS-covered atmosphere-bound emissions
    (tCO2) of a single-period model with planning horizon `horizon`. Returns
    None if none of the carriers are present.
    """
    weighting = n.snapshot_weightings.generators.loc[snapshots]
    if _sparse_emissions_enabled() and port_map is ETS_CO2_PORTS:
        rate = _emission_rate_variable(n, port_map, "EtsRate", horizon)
        if rate is None:
            return None
        w = xr.DataArray(
            weighting.values, dims="snapshot", coords={"snapshot": snapshots}
        )
        return (rate.sel(snapshot=snapshots) * w).sum()
    terms = []
    for carrier, (bus_col, eff_col) in port_map.items():
        links = n.links[n.links.carrier == carrier]
        links = links[links[bus_col].map(n.buses.carrier) == "co2"]
        if links.empty:
            continue
        p = n.model["Link-p"].sel({LINK_DIM: links.index, "snapshot": snapshots})
        eff = xr.DataArray(
            port_efficiency(links, eff_col).values,
            dims=LINK_DIM,
            coords={LINK_DIM: links.index},
        )
        eff = eff * _scope_array(n, links, p.indexes["snapshot"], horizon)
        w = xr.DataArray(
            weighting.values, dims="snapshot", coords={"snapshot": snapshots}
        )
        terms.append((p * eff * w).sum())
    if not terms:
        return None
    expr = terms[0]
    for t in terms[1:]:
        expr = expr + t
    return expr


def _co2_emissions_expression_by_period(n, port_map, period):
    """
    Multi-period variant of _co2_emissions_expression: ETS-covered emissions
    (tCO2) of one investment period (snapshots are a MultiIndex with levels
    "period" and "timestep"). The period's snapshots are selected by filtering
    on the level values, which keeps the full (period, timestep) tuples
    (pd.IndexSlice[period, :] would drop the period level and no longer match
    n.snapshot_weightings).
    """
    period_snapshots = n.snapshot_weightings.index[
        n.snapshot_weightings.index.get_level_values("period") == period
    ]
    weighting = n.snapshot_weightings.generators.loc[period_snapshots]
    if _sparse_emissions_enabled() and port_map is ETS_CO2_PORTS:
        rate = _emission_rate_variable(n, port_map, "EtsRate")
        if rate is None:
            return None
        rate_p = rate.sel(snapshot=period_snapshots)
        w = xr.DataArray(
            weighting.values,
            dims="snapshot",
            coords={"snapshot": rate_p.indexes["snapshot"]},
        )
        return (rate_p * w).sum()
    terms = []
    for carrier, (bus_col, eff_col) in port_map.items():
        links = n.links[n.links.carrier == carrier]
        links = links[links[bus_col].map(n.buses.carrier) == "co2"]
        if links.empty:
            continue
        p = n.model["Link-p"].loc[pd.IndexSlice[period, :], links.index]
        eff = xr.DataArray(
            port_efficiency(links, eff_col).values,
            dims=LINK_DIM,
            coords={LINK_DIM: links.index},
        )
        eff = eff * _scope_array(n, links, p.indexes["snapshot"])
        w = xr.DataArray(
            weighting.values,
            dims="snapshot",
            coords={"snapshot": p.indexes["snapshot"]},
        )
        terms.append((p * eff * w).sum())
    if not terms:
        return None
    expr = terms[0]
    for t in terms[1:]:
        expr = expr + t
    return expr


def _add_grid_path(n, snakemake):
    """
    GridPath-<period>-<corridor>: in every period, the summed capacity of the
    active forward transmission links (carrier DC, i.e. HVDC links and lines in
    the transport model) of a corridor (sorted pair of buses) is at most the
    path value in GRID_PATH_FILE (scripts/build_grid_path.py: existing grid in
    2025, then the TYNDP/NEP projects by commissioning year). Fixed links count
    with their p_nom; reversed halves are tied to the forward ones elsewhere.
    """
    path_file = os.environ.get("GRID_PATH_FILE")
    if not path_file:
        return
    path = pd.read_csv(path_file).set_index(["corridor", "period"]).cap_mw
    links = n.links[
        (n.links.carrier == "DC") & ~n.links.index.str.contains("-reversed")
    ]
    if links.empty:
        return
    corridor = pd.Series(
        [" | ".join(sorted(p)) for p in zip(links.bus0, links.bus1)], index=links.index
    )
    if n.investment_periods.empty:
        periods = [solve_horizon(snakemake)]
    else:
        periods = [int(p) for p in n.investment_periods]
    p_nom = n.model["Link-p_nom"]
    added = 0
    for period in periods:
        if n.investment_periods.empty:
            active = links.index
        else:
            active_all = n.get_active_assets("Link", period)
            active = links.index[
                active_all.reindex(links.index, fill_value=False).values
            ]
        for c, idx in corridor[active].groupby(corridor[active]).groups.items():
            if (c, period) not in path.index:
                continue
            ext = [l for l in idx if links.at[l, "p_nom_extendable"]]
            fixed = float(links.loc[[l for l in idx if l not in ext], "p_nom"].sum())
            cap = float(path[(c, period)])
            if not ext:
                continue
            # never below what the model must keep anyway (minimum capacities
            # carried over, e.g. the 2025 fleet fixed at its optimum + 1 %)
            must_keep = float(links.loc[ext, "p_nom_min"].sum())
            rhs = max(cap - fixed, must_keep, 0.0)
            name = f"GridPath-{period}-{c.replace(' ', '')}"
            n.model.add_constraints(p_nom.loc[ext].sum() <= rhs, name=name)
            added += 1
    # transmission assets active in no period of this network (e.g. a project
    # commissioned after a rolling window) cost nothing here, so the solver could
    # give them any capacity, which later windows would inherit: keep them at 0
    # (switched on by the drivers with GRID_PATH_IDLE_FIX=1)
    if os.environ.get("GRID_PATH_IDLE_FIX") == "1" and not n.investment_periods.empty:
        ever = pd.Series(False, index=links.index)
        for period in periods:
            ever |= n.get_active_assets("Link", period).reindex(
                links.index, fill_value=False
            )
        idle = links.index[~ever.values & links.p_nom_extendable.values]
        if len(idle):
            n.model.add_constraints(
                p_nom.loc[list(idle)] <= 0, name="GridPath-inactive"
            )
    logging.getLogger(__name__).info(
        f"GridPath: {added} corridor constraints from {path_file}"
    )


# power and heat technologies whose additions FIRST_HORIZON_BUILD_CAP limits;
# batteries and electrolysers stay uncapped (hardly any existing fleet to scale)
BUILD_CAP_GENERATORS = {
    "onwind",
    "offwind-ac",
    "offwind-dc",
    "offwind-float",
    "solar",
    "solar rooftop",
    "solar-hsat",
    "ror",
}
BUILD_CAP_LINKS = (
    r"^(CCGT|OCGT|coal|lignite|oil|nuclear)$"
    r"|CHP|heat pump|boiler|resistive heater"
)


def _add_first_horizon_build_cap(n, horizon):
    """
    BuildCap-<component>-<country>-<carrier>: in a single-period solve (the
    2025 seed, whose period stands for 2026-27), the power and heat capacity
    built in that horizon is at most FIRST_HORIZON_BUILD_CAP times the existing
    capacity of the same country and carrier, on top of the p_nom_min the
    base-year assets carry from the latest additions (counted as existing too).
    Links count on bus0, like their p_nom. A technology without an existing fleet in a country cannot be built
    there in that period.
    """
    fraction = os.environ.get("FIRST_HORIZON_BUILD_CAP")
    if fraction is None or horizon is None or not n.investment_periods.empty:
        return
    fraction = float(fraction)
    node_country = n.buses.location.map(n.buses.country.replace("", pd.NA))
    gens = n.generators[n.generators.carrier.isin(BUILD_CAP_GENERATORS)]
    links = n.links[n.links.carrier.str.contains(BUILD_CAP_LINKS)]
    added = 0
    for component, df, country in [
        ("Generator", gens, gens.bus.map(node_country)),
        ("Link", links, link_countries(n, links)),
    ]:
        new = df.p_nom_extendable & (df.build_year == horizon)
        # existing fleet: fixed assets plus the p_nom_min of the extendable
        # base-year assets, which hold the additions of the last grouping bin
        # (e.g. 2021-24; add_existing_baseyear sets them as p_nom_min there)
        existing_mw = df.p_nom.where(~df.p_nom_extendable, 0.0) + df.p_nom_min.where(
            new, 0.0
        )
        existing_cap = existing_mw.groupby([country, df.carrier]).sum()
        p_nom = n.model[f"{component}-p_nom"]
        groups = df[new].groupby([country[new], df.carrier[new]]).groups
        for (ct, carrier), idx in groups.items():
            idx = list(idx)
            rhs = df.p_nom_min[idx].sum() + fraction * float(
                existing_cap.get((ct, carrier), 0.0)
            )
            n.model.add_constraints(
                p_nom.loc[idx].sum() <= rhs,
                name=f"BuildCap-{component}-{ct}-{carrier}",
            )
            added += 1
    logging.getLogger(__name__).info(
        f"BuildCap: {added} constraints, additions <= {fraction:.0%} of existing"
    )


def solve_horizon(snakemake) -> int | None:
    """
    Planning horizon of a single-period solve from the {horizon} wildcard
    (the PyPSA-Eur workflow before v2026.09 called it planning_horizons).
    """
    wildcards = dict(getattr(snakemake, "wildcards", {}))
    horizon = str(wildcards.get("horizon", wildcards.get("planning_horizons", "")))
    return int(horizon) if horizon.isdigit() else None


def custom_extra_functionality(n, snapshots, snakemake):
    """
    Add the constraints switched on by the environment (see module docstring).
    Every block has its own top-level gate, so one switched-off block never
    skips the ones below it.
    """
    # --- transmission path (existing grid 2025, then TYNDP) ---
    _add_grid_path(n, snakemake)

    # planning horizon of a single-period (myopic) solve, for the ETS scope of
    # EU-level links; multi-period models take each snapshot's period
    horizon = solve_horizon(snakemake)

    # --- capped additions in the first period (2025 seed) ---
    _add_first_horizon_build_cap(n, horizon)

    # --- ETS cap, single-year solve (ETS_CAP_MT, Mt/yr) ---
    # Bounds the ETS-covered emissions (net of credited removals) of the solved
    # year. The allowance supply behind the cap is set outside the LP (the MSR
    # is non-convex); the economy-wide CO2Limit stays in place.
    ets_cap_str = os.environ.get("ETS_CAP_MT")
    if ets_cap_str is not None:
        ets_cap_mt = float(ets_cap_str)
        weighting = n.snapshot_weightings.generators.loc[snapshots]
        nyears = weighting.sum() / 8760

        ets_expr = _co2_emissions_expression(n, snapshots, ETS_CO2_PORTS, horizon)
        if ets_expr is not None:
            rhs = ets_cap_mt * 1e6 * nyears
            if _removal_credit_enabled():
                credit = _removal_credit(n, snapshots, "EtsRemovalCredit", horizon)
                if credit is not None:
                    ets_expr = ets_expr - credit
            # diagnostic: ETS_CAP_SLACK_EUR lets emissions exceed the cap at
            # that penalty (EUR/t), turning an infeasible cap into a solvable
            # model that shows which emitters cannot be avoided
            slack_penalty = os.environ.get("ETS_CAP_SLACK_EUR")
            if slack_penalty is not None:
                slack = n.model.add_variables(lower=0, name="EtsCapSlack")
                n.model.objective = n.model.objective + float(slack_penalty) * slack
                ets_expr = ets_expr - slack
            n.model.add_constraints(ets_expr <= rhs, name="EtsCap")
            print(
                f"EtsCap: bound ETS-covered emissions at {ets_cap_mt:.2f} Mt/yr",
                flush=True,
            )

            # --- non-ETS cap of the single-year solve ---
            # Splits the economy-wide CO2Limit into two disjoint caps, like the
            # ETS1 / Effort-Sharing split in EU law: the rest of the economy gets
            # "economy-wide cap - ETS cap". Its emissions are taken as the
            # final level of the "co2 atmosphere" store (the quantity CO2Limit
            # binds) minus the ETS emissions, so no carrier has to be listed and
            # none counts twice. CO2Limit stays as an implied, redundant bound.
            if (
                "co2 atmosphere" in n.stores.index
                and "CO2Limit" in n.global_constraints.index
            ):
                old_total_cap_t = float(
                    n.global_constraints.loc["CO2Limit", "constant"]
                )
                # floored at 0: when the ETS cap reaches the economy-wide cap
                # (e.g. 0 at climate neutrality), the non-ETS sectors must be
                # net zero rather than net negative
                residual_cap_t = max(old_total_cap_t - rhs, 0.0)

                total_expr = (
                    n.model["Store-e"].loc[[snapshots[-1]], ["co2 atmosphere"]].sum()
                )
                non_ets_expr = total_expr - ets_expr
                n.model.add_constraints(
                    non_ets_expr <= residual_cap_t, name="NonEtsCap"
                )
                print(
                    f"NonEtsCap: bound non-ETS emissions at "
                    f"{residual_cap_t / 1e6 / nyears:.2f} Mt/yr "
                    f"(old total cap {old_total_cap_t / 1e6 / nyears:.2f} Mt/yr "
                    f"- ETS1 cap {ets_cap_mt:.2f} Mt/yr)",
                    flush=True,
                )

    # --- ETS cap per period, multi-period solve (ETS_CAP_MT_BY_YEAR, JSON
    # {"year": Mt/yr}) ---
    ets_cap_by_year_str = os.environ.get("ETS_CAP_MT_BY_YEAR")
    if ets_cap_by_year_str is not None:
        ets_cap_by_year = {
            int(y): float(v) for y, v in json.loads(ets_cap_by_year_str).items()
        }
        for period in n.investment_periods:
            if period not in ets_cap_by_year:
                continue
            period_snapshots = n.snapshot_weightings.index[
                n.snapshot_weightings.index.get_level_values("period") == period
            ]
            nyears = n.snapshot_weightings.generators.loc[period_snapshots].sum() / 8760

            ets_expr = _co2_emissions_expression_by_period(n, ETS_CO2_PORTS, period)
            if ets_expr is not None:
                if _removal_credit_enabled(period):
                    credit = _removal_credit(
                        n, period_snapshots, f"EtsRemovalCredit-{period}"
                    )
                    if credit is not None:
                        ets_expr = ets_expr - credit
                rhs = ets_cap_by_year[period] * 1e6 * nyears
                n.model.add_constraints(ets_expr <= rhs, name=f"EtsCap-{period}")
                print(
                    f"EtsCap-{period}: bound ETS-covered emissions at "
                    f"{ets_cap_by_year[period]:.2f} Mt/yr",
                    flush=True,
                )

    # --- allowance bank (TNAC), multi-period solve (rolling window or full
    # perfect foresight; ETS_TNAC_WINDOW, JSON {"initial_tnac_mt": Mt,
    # "supply_by_year": {"year": Mt/yr}}) ---
    # The supply per period is given (set by the MSR loop outside the LP);
    # emissions can be shifted between periods through the bank, which must
    # never be negative (no borrowing). Same emissions expression as the
    # per-period cap above.
    tnac_window_str = os.environ.get("ETS_TNAC_WINDOW")
    if tnac_window_str is not None:
        tnac_window = json.loads(tnac_window_str)
        initial_tnac_mt = float(tnac_window["initial_tnac_mt"])
        supply_by_year = {
            int(y): float(v) for y, v in tnac_window["supply_by_year"].items()
        }
        # one bank variable per period (TNAC at the period's end, >= 0) linked
        # by a balance constraint: equivalent to a cumulative surplus >= 0,
        # but each period's emissions enter only one row (fewer nonzeros, no
        # long dense rows for the barrier solver)
        periods = [p for p in sorted(n.investment_periods) if p in supply_by_year]
        # calendar years each period stands for (PF_PERIOD_YEARS, set by the MSR
        # drivers for the centred mapping); default: the period's year weighting
        period_years_override = {
            int(p): len(v)
            for p, v in json.loads(os.environ.get("PF_PERIOD_YEARS", "{}")).items()
        }
        bank = {p: n.model.add_variables(lower=0, name=f"EtsBank-{p}") for p in periods}
        previous = None
        for period in periods:
            period_snapshots = n.snapshot_weightings.index[
                n.snapshot_weightings.index.get_level_values("period") == period
            ]
            nyears = n.snapshot_weightings.generators.loc[period_snapshots].sum() / 8760
            # the representative year stands for every year of the period, so
            # its annual surplus (or deficit) enters the bank that many times
            period_years = period_years_override.get(
                int(period), n.investment_period_weightings.years[period]
            )

            ets_expr = _co2_emissions_expression_by_period(n, ETS_CO2_PORTS, period)
            if ets_expr is None:
                raise ValueError(f"No ETS emissions found for period {period}.")
            if _removal_credit_enabled(period):
                credit = _removal_credit(
                    n, period_snapshots, f"EtsRemovalCredit-{period}"
                )
                if credit is not None:
                    ets_expr = ets_expr - credit
            lhs = bank[period] + ets_expr * period_years
            rhs = supply_by_year[period] * 1e6 * nyears * period_years
            if previous is None:
                rhs += initial_tnac_mt * 1e6
            else:
                lhs = lhs - bank[previous]
            n.model.add_constraints(lhs == rhs, name=f"TnacBalance-{period}")
            previous = period
            print(
                f"TnacBalance-{period}: bank (starting from {initial_tnac_mt:.2f} Mt) "
                f"+ {supply_by_year[period]:.2f} Mt/yr supply - emissions, over "
                f"{period_years:g} years, must stay >= 0",
                flush=True,
            )

        # ETS_FIXED_PRICE (JSON {"period": EUR/t}): periods outside the bank
        # balance whose ETS emissions carry a fixed allowance price instead (for
        # history-near years); objective weight as for operating costs
        for p, price in json.loads(os.environ.get("ETS_FIXED_PRICE", "{}")).items():
            period = int(p)
            if period not in n.investment_periods or period in supply_by_year:
                continue
            ets_expr = _co2_emissions_expression_by_period(n, ETS_CO2_PORTS, period)
            weight = float(n.investment_period_weightings.objective[period])
            n.model.objective = n.model.objective + float(price) * weight * ets_expr
            print(
                f"EtsFixedPrice-{period}: {float(price):.1f} EUR/t on ETS emissions (weight {weight:.3f})",
                flush=True,
            )

    # --- non-ETS cap per period, multi-period solve (NON_ETS_CAP_MT, JSON
    # {"year": Mt/yr}) ---
    # Bounds every emission outside the ETS: the net emissions to the
    # atmosphere of all modelled countries (read off the "co2 atmosphere"
    # store) minus the ETS-covered emissions net of the credited removals - a
    # credited removal leaves the non-ETS side, so no tonne counts twice.
    # Emitters of non-ETS countries and the non-ETS share of EU-level links
    # fall under this cap.
    non_ets_caps = json.loads(os.environ.get("NON_ETS_CAP_MT", "{}"))
    if non_ets_caps:
        if n.investment_periods.empty:
            raise ValueError(
                "NON_ETS_CAP_MT is only implemented for multi-period models"
            )
        for p, cap_mt in non_ets_caps.items():
            period = int(p)
            if period not in n.investment_periods:
                continue
            period_snapshots = n.snapshot_weightings.index[
                n.snapshot_weightings.index.get_level_values("period") == period
            ]
            nyears = n.snapshot_weightings.generators.loc[period_snapshots].sum() / 8760
            # store dispatch is positive when the store discharges, so the
            # atmosphere fills with -p
            store_p = n.model["Store-p"].loc[
                pd.IndexSlice[period, :], ["co2 atmosphere"]
            ]
            w = xr.DataArray(
                n.snapshot_weightings.stores.loc[period_snapshots].values,
                dims="snapshot",
                coords={"snapshot": store_p.indexes["snapshot"]},
            )
            lhs = -(store_p * w).sum() - _co2_emissions_expression_by_period(
                n, ETS_CO2_PORTS, period
            )
            if _removal_credit_enabled(period):
                credit = _removal_credit(
                    n, period_snapshots, f"EtsRemovalCredit-{period}"
                )
                if credit is not None:
                    lhs = lhs + credit
            n.model.add_constraints(
                lhs <= float(cap_mt) * 1e6 * nyears, name=f"NonEtsCap-{period}"
            )
            print(
                f"NonEtsCap-{period}: bound non-ETS emissions at {float(cap_mt):.2f} Mt/yr",
                flush=True,
            )

    # --- cap on ETS-covered carriers outside the ETS countries, multi-period
    # solve (OUTSIDE_ETS_CAP_MT, JSON {"year": Mt/yr}) ---
    # Stands in for the UK and Swiss ETS: gross emissions per period, no bank,
    # no removal credit, one cap for all non-ETS countries together.
    outside_caps = json.loads(os.environ.get("OUTSIDE_ETS_CAP_MT", "{}"))
    if outside_caps:
        rate = _outside_ets_rate_variable(n)
        for p, cap_mt in outside_caps.items():
            period = int(p)
            if period not in n.investment_periods or rate is None:
                continue
            period_snapshots = n.snapshot_weightings.index[
                n.snapshot_weightings.index.get_level_values("period") == period
            ]
            weighting = n.snapshot_weightings.generators.loc[period_snapshots]
            rate_p = rate.sel(snapshot=period_snapshots)
            w = xr.DataArray(
                weighting.values,
                dims="snapshot",
                coords={"snapshot": rate_p.indexes["snapshot"]},
            )
            n.model.add_constraints(
                (rate_p * w).sum() <= float(cap_mt) * 1e6 * weighting.sum() / 8760,
                name=f"OutsideEtsCap-{period}",
            )
            print(
                f"OutsideEtsCap-{period}: bound outside-ETS emissions at {float(cap_mt):.2f} Mt/yr",
                flush=True,
            )
