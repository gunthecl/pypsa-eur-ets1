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
    ETS_FIXED_PRICE     fixed allowance price (EUR/t) of periods outside the
                        bank balance
    NON_ETS_CAP_MT      NonEtsCap-<period>: cap on all non-ETS emissions
    OUTSIDE_ETS_CAP_MT  OutsideEtsCap-<period> (or -<country>-<period>): cap on
                        the emissions of the ETS-covered carriers outside the
                        ETS countries (UK, Swiss ETS), jointly or per country
                        (OUTSIDE_ETS_COUNTRY_SHARE: their share of EU-level links)
    ETS_LINKED_EXTRA_COUNTRIES
                        further countries linked to the EU ETS (JSON list,
                        e.g. ["GB"]), added to ETS_COUNTRIES
    ESR_CAP_MT          EsrCap-<period>: Effort Sharing-like cap (all countries
                        in one pool, without the ETS-covered carriers, aviation,
                        shipping and the cracker plastics carbon)
    ESR_NO_REMOVALS     EsrUncreditedRemoval-<period>: stored removals not
                        credited to an ETS do not lower the EsrCap emissions
    ETS_CREDIT_REMOVALS removals (DAC, BECCS) credited against the ETS, from
                        ETS_CREDIT_REMOVALS_FROM_YEAR, at most ETS_CREDIT_MAX_MT
    ETS_EFUEL_ZERO_RATING
                        EtsEfuelZeroRating-<period>: e-fuels (and biomethane)
                        burnt by ETS users zero-rated
    GRID_PATH_FILE      GridPath-<period>-<corridor>: transmission capacity path
                        (GRID_PATH_IDLE_FIX: inactive projects kept at 0)
    FIRST_HORIZON_BUILD_CAP
                        BuildCap-<component>-<country>-<carrier>: power and
                        decentral heating capacity built in a single-period
                        solve (the 2025 seed) at most this fraction of the
                        existing capacity
    FIRST_HORIZON_OIL_HEAT
                        OilHeatMin-<country>: decentral oil boilers burn at
                        least the oil of households and services in this CSV,
                        in the year FIRST_HORIZON_OIL_HEAT_YEAR (the 2025 seed
                        and the 2025 period of multi-period solves; without
                        it, every single-period solve)
    FIRST_HORIZON_BIOMASS_PLANTS
                        BiomassPlantMin-<country>: solid biomass power and
                        district heating plants burn at least the solid biomass
                        of this CSV in the same year
    OBSERVED_FOSSIL_POWER
                        FossilPowerMin/Max-<country>-<fuel>: coal, lignite and
                        gas power of one period of a multi-period solve within
                        a range of the observed output (JSON: file, period,
                        range)

Always on wherever the ETS deductions are added (ETS, non-ETS and Effort
Sharing caps): EtsFossilCcuCharge-<period> (fossil CO2 captured but not
stored, charged at the source). Further switches: ETS_SPARSE_EMISSIONS (one
emission variable per snapshot, easier for the barrier solver),
PF_PERIOD_YEARS (calendar years per period in the bank balance). Quantities
in model units (Mt/yr of the modelled coverage).
"""

import json
import logging
import os
import re

import numpy as np
import pandas as pd
import pypsa
import xarray as xr

PYPSA_V1 = bool(re.match(r"^1\.\d", pypsa.__version__))
LINK_DIM = "name" if PYPSA_V1 else "Link"

# as in scripts/definitions/industry_heat.py (the ETS drivers load this file alone)
INDUSTRY_HEAT_BANDS = ["heat100-200", "heat200-500", "heat500+"]

# carrier -> (bus port that connects to the 'co2' atmosphere bus, matching efficiency attribute)
INDUSTRY_CO2_PORTS = {
    # endogenous steel and cement (sector.endogenous_sectors): the plants send
    # their CO2 to "<node> BOF emission", "<node> gas DRI emission" and
    # "<node> cement emission" buses, vented ("steel emission", "cement
    # emission") or captured (" CC", uncaptured share via bus3)
    "steel emission": ("bus1", "efficiency"),
    "steel emission CC": ("bus3", "efficiency3"),
    "cement emission": ("bus1", "efficiency"),
    "cement emission CC": ("bus3", "efficiency3"),
    # the biomass CO2 of the kilns has a bus of its own, outside the ETS
    # (prepare_sector_network.separate_cement_biogenic_co2); its capture
    # "cement biogenic emission CC" is a removal (_is_removal)
    # "HVC to air" (end-of-life plastics, waste incineration) is outside ETS1:
    # only emissions at the installation count, not carbon leaving in products
    # liquid fuels of the non-HVC subsectors (with sector.endo_industry.endo_hvc;
    # otherwise the naphtha carbon goes to process emissions and plastic waste)
    "naphtha for industry": ("bus2", "efficiency2"),
    "gas for industry": ("bus2", "efficiency2"),
    "gas for industry CC": ("bus2", "efficiency2"),
    "coal for industry": ("bus2", "efficiency2"),
    # industrial process heat (sector.industry_heat); coal and oil: existing plants
    **{
        f"{band} industry {fuel}": ("bus2", "efficiency2")
        for band in INDUSTRY_HEAT_BANDS
        for fuel in ["gas", "gas CC", "coal", "oil"]
    },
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
    # district-heating heat-only boilers (> 20 MW: ETS1 combustion installations);
    # existing coal, lignite and oil boilers: add_existing_baseyear.add_existing_heat_only_plants
    "urban central gas boiler": ("bus2", "efficiency2"),
    "urban central oil boiler": ("bus2", "efficiency2"),
    "urban central coal boiler": ("bus2", "efficiency2"),
    "urban central lignite boiler": ("bus2", "efficiency2"),
    # existing fossil CHPs (add_existing_baseyear.split_existing_chp)
    "urban central coal CHP": ("bus3", "efficiency3"),
    "urban central lignite CHP": ("bus3", "efficiency3"),
    "urban central oil CHP": ("bus3", "efficiency3"),
    "micro gas CHP": ("bus3", "efficiency3"),
    # hydrogen production is ETS1-covered (Directive 2003/87/EC Annex I, > 25 t
    # H2/day); SMR vents its CO2 via bus2, SMR CC only the uncaptured residual
    # (its captured CO2 goes to co2 stored and counts as fossil capture in the
    # removal-credit permanence constraint)
    "SMR": ("bus2", "efficiency2"),
    "SMR CC": ("bus2", "efficiency2"),
    # existing gas-based methanol plants (add_existing_baseyear): the gas carbon
    # not bound in the methanol (ETS1 activity "bulk organic chemicals")
    "grey methanol": ("bus2", "efficiency2"),
    # fuel supply (industry.oil_refining_emissions, gas_upstream_emissions):
    # refineries (ETS1 activity 21) and oil and gas production installations
    # (combustion, activity 20, e.g. Norwegian offshore); EU-level links
    "oil refining": ("bus2", "efficiency2"),
    "gas upstream": ("bus2", "efficiency2"),
    # remaining industrial process emissions (chemicals, glass, ceramics,
    # non-ferrous metals, ...), ETS1 activities 25-44
    "process emissions": ("bus1", "efficiency"),
    "process emissions CC": ("bus1", "efficiency"),
    # process emissions from the inventories (industry.additional_process_emissions)
    "ferroalloys process emissions": ("bus1", "efficiency"),
    "ferroalloys process emissions CC": ("bus1", "efficiency"),
    # steam cracker: only the furnace (process) emissions are ETS (activity 42);
    # the crackers route them to an "HVC process emissions" bus, from where they
    # are vented or captured (prepare_sector_network.add_hvc). The carbon of the
    # products leaves as plastic waste (add_waste) or, without that chain, is
    # vented by the cracker itself, outside the ETS.
    "HVC process emissions": ("bus1", "efficiency"),
    "HVC process emissions CC": ("bus1", "efficiency"),
    # aviation and shipping (vent links of prepare_sector_network.
    # add_transport_emission_buses): only their EU ETS coverage share
    # (ETS_TRANSPORT_COVERAGE, ets_scope), in EU ETS countries; in GB and CH
    # with their own UK/Swiss ETS coverage (OUTSIDE_ETS_TRANSPORT_COVERAGE,
    # per-country caps only)
    "aviation emissions": ("bus1", "efficiency"),
    "shipping emissions": ("bus1", "efficiency"),
    # methanol and LNG ships (sector.shipping_endogenous), maritime coverage
    "shipping methanol emissions": ("bus1", "efficiency"),
    "shipping LNG emissions": ("bus1", "efficiency"),
}
SHIPPING_ETS_CARRIERS = {
    "shipping emissions",
    "shipping methanol emissions",
    "shipping LNG emissions",
}
TRANSPORT_ETS_CARRIERS = {"aviation emissions"} | SHIPPING_ETS_CARRIERS


# EU ETS1 countries: the EU member states and, via the EEA agreement, Norway
# (Iceland and Liechtenstein are not modelled), and Switzerland, whose ETS is
# linked to the EU ETS since 1 January 2020 (mutual recognition of
# allowances, one allowance pool; the Swiss cap is added to the pool's cap
# in run_rolling_msr.pool_cap_mt). Only emitters located in these
# countries count in the ETS. Emitters of the other modelled countries (GB
# with the UK ETS) fall under the non-ETS cap
# (NON_ETS_CAP_MT); EU-level links (one link serving every country, e.g. gas for
# industry, process emissions) count with the ETS countries' share of the demand
# they serve.
ETS_COUNTRIES = {
    "AT",
    "BE",
    "BG",
    "CH",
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
} | set(json.loads(os.environ.get("ETS_LINKED_EXTRA_COUNTRIES", "[]")))
# ETS_LINKED_EXTRA_COUNTRIES (JSON list, e.g. ["GB"]): further countries whose
# carbon market is linked to the EU ETS (one allowance pool, run_rolling_msr
# --uk-linked). They count in the ETS like CH, with their own aviation and
# maritime coverage (OUTSIDE_ETS_TRANSPORT_COVERAGE), and leave the
# per-country caps of OUTSIDE_ETS_CAP_MT.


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


def _apply_transport_coverage(scope, links, periods, country):
    """
    Aviation and shipping (TRANSPORT_ETS_CARRIERS) count only with their EU ETS
    coverage share per year, ETS_TRANSPORT_COVERAGE (JSON {"year": {carrier:
    share}}): intra-EEA flights, intra-EU and half of the extra-EU voyages with
    the maritime phase-in. Without the variable they are not covered (0).
    ETS countries with their own linked system (CH) use their own coverage
    from OUTSIDE_ETS_TRANSPORT_COVERAGE (JSON {"<country>": {"year": {carrier:
    share}}}) instead.
    """
    transport = links.index[links.carrier.isin(TRANSPORT_ETS_CARRIERS)]
    if transport.empty:
        return
    coverage = json.loads(os.environ.get("ETS_TRANSPORT_COVERAGE", "{}"))
    own = json.loads(os.environ.get("OUTSIDE_ETS_TRANSPORT_COVERAGE", "{}"))
    linked = [c for c in own if c in ETS_COUNTRIES]
    carriers = links.loc[transport, "carrier"]
    location = country.reindex(transport)
    for period in periods:
        shares = coverage.get(str(period), {})
        factor = carriers.map(lambda c: float(shares.get(c, 0.0)))
        for c in linked:
            local = own[c].get(str(period), {})
            sel = location.eq(c).fillna(False)
            factor[sel] = carriers[sel].map(lambda k: float(local.get(k, 0.0)))
        scope.loc[period, transport] = scope.loc[period, transport] * factor.values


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
    modelled = set(n.buses.country.replace("", pd.NA).dropna())
    if not eu_level.empty and modelled <= ETS_COUNTRIES:
        scope[eu_level] = 1.0
    elif not eu_level.empty:
        _apply_eu_level_shares(scope, links, periods, eu_level)
    # last, so that EU-level aviation and shipping keep their coverage share
    _apply_transport_coverage(scope, links, periods, country)
    return scope


def _apply_eu_level_shares(scope, links, periods, eu_level):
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
    """CO2 per unit of link flow at an ETS port (tCO2/MWh): the efficiency column."""
    return links[eff_col]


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
    the credit to periods from that year on (set by the drivers: 2040, the
    year the current-law cap reaches 0, or 2030 with the review rules);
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
        if carrier in TRANSPORT_ETS_CARRIERS:  # EU ETS only
            continue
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
    n,
    snapshots,
    select,
    target_carrier,
    sign,
    scoped=False,
    horizon=None,
    rate_name=None,
    all_periods=False,
):
    """
    sum(sign * Link-p * efficiency * weighting) over every link port that
    ends at a bus of target_carrier, for links where select(links) is True;
    scoped: only the ETS-covered share (ets_scope).

    With ETS_SPARSE_EMISSIONS and a rate_name, the per-snapshot flow is an
    auxiliary variable, as for EtsRate: the per-period sum then has one entry
    per snapshot instead of one per link and snapshot (up to ~7*10^5 entries
    per row on the full perfect-foresight model). The variable is created once,
    over the snapshots of the credit periods (_credit_snapshots) or, with
    all_periods, over all snapshots; a rate_name always comes with the same
    all_periods.
    """
    weighting = n.snapshot_weightings.generators.loc[snapshots]
    w = xr.DataArray(weighting.values, dims="snapshot", coords={"snapshot": snapshots})
    if rate_name is None or not _sparse_emissions_enabled():
        expr = _co2_port_rate(
            n, snapshots, select, target_carrier, sign, scoped, horizon
        )
        return None if expr is None else (expr * w).sum()
    if rate_name not in n.model.variables:
        if all_periods:
            rate_snapshots = n.model["Link-p"].indexes["snapshot"]
        else:
            rate_snapshots = _credit_snapshots(n)
        expr = _co2_port_rate(
            n, rate_snapshots, select, target_carrier, sign, scoped, horizon
        )
        if expr is None:
            return None
        rate = n.model.add_variables(coords=[rate_snapshots], name=rate_name)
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


def _is_fossil_capture(links):
    # every other link feeding "co2 stored": fossil (and process) CO2 captured
    # at its source
    return ~_is_removal(links) & (links.carrier != "co2 sequestered")


def _is_ets1_fossil_capture(links):
    # fossil capture at EU ETS1 installations: capture links of ETS-covered
    # carriers ("<carrier> CC" or the carrier itself in ETS_CO2_PORTS)
    base = links.carrier.str.removesuffix(" CC")
    return _is_fossil_capture(links) & (
        links.carrier.isin(ETS_CO2_PORTS) | base.isin(ETS_CO2_PORTS)
    )


def _sequestered(n, snapshots):
    """tCO2 sequestered in the snapshots (all modelled countries)."""
    return _co2_port_flows(
        n,
        snapshots,
        lambda L: L.carrier == "co2 sequestered",
        "co2 sequestered",
        1,
        rate_name="Co2SequesteredRate",
        all_periods=True,
    )


def _fossil_capture(n, snapshots, ets1=False, horizon=None):
    """
    tCO2 of fossil (and process) CO2 captured into "co2 stored" in the
    snapshots: all of it, or with ets1 only the ETS-covered share captured at
    EU ETS1 installations.
    """
    if ets1:
        return _co2_port_flows(
            n,
            snapshots,
            _is_ets1_fossil_capture,
            "co2 stored",
            1,
            scoped=True,
            horizon=horizon,
            rate_name="Ets1FossilCaptureRate",
            all_periods=True,
        )
    return _co2_port_flows(
        n,
        snapshots,
        _is_fossil_capture,
        "co2 stored",
        1,
        rate_name="FossilCaptureRate",
        all_periods=True,
    )


def _removal_credit(n, snapshots, name, horizon=None):
    """
    Carbon removals credited against an ETS cap, as a non-negative variable
    (tCO2 over the snapshots). It is bounded by
      - the CO2 actually taken out of the atmosphere by DAC/BECCS in ETS
        countries (ets_scope), and
      - permanence: at most what is sequestered (all modelled countries,
        which share the CO2 storage) beyond the fossil CO2 captured outside
        ETS1: the storage backs that CO2 first, as it has no source charge;
        fossil CO2 captured at ETS1 installations but not stored is charged
        at its source (_fossil_ccu_constraints). So a credited tonne cannot
        be passed on for fuels.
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
    sequestered = _sequestered(n, snapshots)
    credit = n.model.add_variables(lower=0, name=name)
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
        fossil = _fossil_capture(n, snapshots)
        if fossil is not None:
            lhs = lhs + fossil
            ets1 = _fossil_capture(n, snapshots, ets1=True, horizon=horizon)
            if ets1 is not None:
                lhs = lhs - ets1
        n.model.add_constraints(lhs <= 0, name=f"{name}-permanence")
    return credit


# E-fuel zero-rating (ETS_EFUEL_ZERO_RATING=1): synthetic fuel pool ->
# (synthesis links drawing CO2 from "co2 stored", ETS-covered carriers burning
# that pool's fuel). RFNBOs are zero-rated in the EU ETS (MRR as amended by
# Implementing Regulation (EU) 2024/2493); the CO2 they are made from is
# counted where it was captured. Zero-rated fuel must be backed by CO2 of
# direct air capture or biogenic capture, or by fossil CO2 already charged at
# its capturing installation (EtsFossilCcuCharge, _efuel_origin_constraints).
EFUEL_POOLS = {
    "oil": (
        ["Fischer-Tropsch"],
        [
            "aviation emissions",
            "shipping emissions",
            "naphtha for industry",
            "oil",
            "urban central oil boiler",
            "urban central oil CHP",
            *[f"{band} industry oil" for band in INDUSTRY_HEAT_BANDS],
        ],
    ),
    "gas": (
        ["Sabatier"],
        [
            "CCGT",
            "OCGT",
            "urban central gas CHP",
            "urban central gas CHP CC",
            "urban central gas boiler",
            "micro gas CHP",
            "gas for industry",
            "gas for industry CC",
            *[
                f"{band} industry gas{cc}"
                for band in INDUSTRY_HEAT_BANDS
                for cc in ["", " CC"]
            ],
            "SMR",
            "SMR CC",
            "grey methanol",
            "shipping LNG emissions",
        ],
    ),
    "methanol": (["methanolisation"], ["shipping methanol emissions"]),
}
# users of a pool whose CO2 goes to an emission bus shared with other CO2
# (kiln: calcination and other fuels; gas DRI: its capture choice), fuel link
# carrier -> its port to that bus (_mixed_bus_use)
EFUEL_MIXED_BUS_USERS = {"gas": {"cement heat gas": "bus2", "gas DRI": "bus2"}}


def _efuel_zero_rating_enabled():
    return os.environ.get("ETS_EFUEL_ZERO_RATING") == "1"


# Biomethane zero-rating (with the e-fuel zero-rating; on by default, off with
# ETS_BIOMETHANE_ZERO_RATING=0): biomass meeting the RED sustainability criteria has an emission
# factor of zero in the EU ETS (Monitoring and Reporting Regulation (EU)
# 2018/2066 as amended); biomethane injected into the gas grid can be claimed
# by ETS gas users via purchase records.
# The carbon of the gas made by biogas upgrading (gas output x the CO2
# intensity of natural gas) may be zero-rated at the users of the gas pool.
BIOMETHANE_CARRIERS = ["biogas to gas", "biogas to gas CC"]


def _biomethane_zero_rating_enabled():
    return os.environ.get("ETS_BIOMETHANE_ZERO_RATING", "1") == "1"


def _biomethane_carbon(n, snapshots):
    """tCO2 in the gas made from biogas in the snapshots, None if off or absent."""
    if not _biomethane_zero_rating_enabled():
        return None
    links = n.links[n.links.carrier.isin(BIOMETHANE_CARRIERS)]
    if links.empty:
        return None
    # both upgrading links take the carbon of their gas output out of the
    # atmosphere ("biogas to gas CC": efficiency3 net of the captured CO2)
    plain = links[links.carrier == "biogas to gas"]
    if not plain.empty:
        intensity = float(-plain.efficiency2.iloc[0])
    else:
        cc = links.iloc[0]
        intensity = float(-(cc.efficiency3 + cc.efficiency2))
    gas = _co2_port_flows(
        n, snapshots, lambda L: L.carrier.isin(BIOMETHANE_CARRIERS), "gas", 1
    )
    return None if gas is None else gas * intensity


def _imported_carbon(n, snapshots, pool):
    """tCO2 in the imported synthetic fuel of a pool (sector.imports), which its
    links take out of the atmosphere; None without imports."""
    links = n.links[n.links.carrier == f"import {pool}"]
    if links.empty:
        return None
    fuel = _co2_port_flows(
        n, snapshots, lambda L: L.carrier == f"import {pool}", pool, 1
    )
    return None if fuel is None else fuel / float(links.efficiency.iloc[0])


def _esr_unclaimed_imports(n, period, snapshots):
    """
    Carbon of imported synthetic fuels that must not lower the Effort Sharing
    emissions, as a non-negative variable per fuel pool: the import beyond what
    is zero-rated in the ETS and what Effort Sharing sectors burn of that fuel
    (e.g. fuel for flights and ships outside every cap). Added to EsrCap.
    """
    unclaimed = []
    for pool in EFUEL_POOLS:
        carbon = _imported_carbon(n, snapshots, pool)
        if carbon is None:
            continue
        rest = n.model.add_variables(
            lower=0, name=f"EsrUnclaimedImport-{pool}-{period}"
        )
        lhs = rest - carbon
        claimed = f"EtsEfuelZeroRating-{period}-import-{pool}"
        if claimed in n.model.variables:
            lhs = lhs + n.model[claimed]
        burnt = _co2_port_flows(
            n,
            snapshots,
            lambda L, pool=pool: (
                (L.bus0.map(n.buses.carrier) == pool)
                & ~L.carrier.isin([*ETS_CO2_PORTS, *ESR_EXCLUDED_CARRIERS])
            ),
            "co2",
            1,
        )
        if burnt is not None:
            lhs = lhs + burnt
        n.model.add_constraints(
            lhs >= 0, name=f"EsrUnclaimedImport-{pool}-{period}-bound"
        )
        unclaimed.append(rest)
    return sum(unclaimed) if unclaimed else None


def _mixed_bus_use(n, snapshots, users, name, horizon=None):
    """
    ETS emissions of a pool's fuel burnt into shared emission buses
    (EFUEL_MIXED_BUS_USERS), one non-negative variable per bus, at most the
    fuel's CO2 into the bus and at most the ETS-covered emissions out of it
    (captured CO2 is not emitted, so not zero-rated). None if there are none.
    """
    terms = []
    for carrier, col in users.items():
        links = n.links[n.links.carrier == carrier]
        for bus in links[col].unique():
            fuel = _co2_port_flows(
                n,
                snapshots,
                lambda L, c=carrier, k=col, b=bus: (L.carrier == c) & (L[k] == b),
                n.buses.at[bus, "carrier"],
                1,
                scoped=True,
                horizon=horizon,
            )
            emitted = _co2_port_flows(
                n,
                snapshots,
                lambda L, b=bus: (L.bus0 == b) & L.carrier.isin(list(ETS_CO2_PORTS)),
                "co2",
                1,
                scoped=True,
                horizon=horizon,
            )
            if fuel is None or emitted is None:
                continue
            u = n.model.add_variables(lower=0, name=f"{name}-{bus}")
            n.model.add_constraints(u - fuel <= 0, name=f"{name}-{bus}-fuel")
            n.model.add_constraints(u - emitted <= 0, name=f"{name}-{bus}-emitted")
            terms.append(u)
    return sum(terms) if terms else None


def _efuel_zero_rating(n, snapshots, name, horizon=None):
    """
    ETS emissions of e-fuels zero-rated in the snapshots (tCO2), a
    non-negative variable `name` (EtsEfuelZeroRating[-<period>]) = sum over
    the fuel pools (EFUEL_POOLS) of one variable per pool, each at most
      - the CO2 the pool's synthesis links took from "co2 stored" (what went
        into the fuel), and
      - the ETS-covered emissions (ets_scope) of the carriers burning that
        pool's fuel (mass balance: the zero-rated fuel is claimed by ETS
        users; biogenic oil is already zero-rated on its own links), users
        on shared emission buses through _mixed_bus_use.
    The joint bound with the removal credit - zero-rated tonnes plus the
    credited removal at most the CO2 captured by DAC and BECCS plus the
    fossil CCU charge, so no tonne counts both as removal and as e-fuel - is
    added once all credits exist (_efuel_origin_constraints). The gas pool
    has one more variable for biomethane (_biomethane_carbon), kept out of
    that bound and sharing the pool's user bound. Imported synthetic fuels
    (_imported_carbon) are treated in the same way. None if no pool has
    synthesis links, biomethane or imports.
    """
    if name in n.model.variables:
        return n.model[name]
    weighting = n.snapshot_weightings.generators.loc[snapshots]
    w = None
    pools = []
    for pool, (synthesis, users) in EFUEL_POOLS.items():
        ccu = _co2_port_flows(
            n, snapshots, lambda L, s=synthesis: L.carrier.isin(s), "co2 stored", -1
        )
        bio = _biomethane_carbon(n, snapshots) if pool == "gas" else None
        imported = _imported_carbon(n, snapshots, pool)
        if ccu is None and bio is None and imported is None:
            continue
        port_map = {c: ETS_CO2_PORTS[c] for c in users if c in ETS_CO2_PORTS}
        rate = _emission_rate_variable(n, port_map, f"EfuelUserRate-{pool}", horizon)
        if rate is None:
            continue
        if w is None:
            w = xr.DataArray(
                weighting.values, dims="snapshot", coords={"snapshot": snapshots}
            )
        use = (rate.sel(snapshot=snapshots) * w).sum()
        mixed = _mixed_bus_use(
            n, snapshots, EFUEL_MIXED_BUS_USERS.get(pool, {}), f"{name}-{pool}", horizon
        )
        if mixed is not None:
            use = use + mixed
        claimed = []
        if ccu is not None:
            z = n.model.add_variables(lower=0, name=f"{name}-{pool}")
            n.model.add_constraints(z - ccu <= 0, name=f"{name}-{pool}-ccu")
            claimed.append(z)
        if bio is not None:
            # biogenic carbon of biomethane, not backed by captured CO2 (kept
            # out of the origin bound, _efuel_origin_constraints)
            zb = n.model.add_variables(lower=0, name=f"{name}-biomethane")
            n.model.add_constraints(zb - bio <= 0, name=f"{name}-biomethane-carbon")
            claimed.append(zb)
        if imported is not None:
            zi = n.model.add_variables(lower=0, name=f"{name}-import-{pool}")
            n.model.add_constraints(
                zi - imported <= 0, name=f"{name}-import-{pool}-carbon"
            )
            claimed.append(zi)
        pools += claimed
        n.model.add_constraints(sum(claimed) - use <= 0, name=f"{name}-{pool}-use")
    if not pools:
        return None
    total = n.model.add_variables(lower=0, name=name)
    n.model.add_constraints(total - sum(pools) == 0, name=f"{name}-definition")
    return total


# Fossil CCU source charge: in the EU ETS, CO2
# captured at an installation counts as not emitted only if it is stored
# permanently or chemically bound for good (Directive 2003/87/EC Art. 12(3a),
# (3b)); fossil CO2 passed on for synthetic fuels is charged at the
# capturing installation, and the fuel (RFNBO) is zero-rated where it is
# burnt (MRR as amended by Implementing Regulation (EU) 2024/2493). On in
# every ETS solve.
def _fossil_ccu_charge(n, name):
    """
    Fossil CO2 captured but not stored, charged to the ETS in the snapshots
    (tCO2): a non-negative variable `name` (EtsFossilCcuCharge[-<period>]),
    bounded once all credits exist (_fossil_ccu_constraints).
    """
    if name in n.model.variables:
        return n.model[name]
    return n.model.add_variables(lower=0, name=name)


def _fossil_ccu_constraints(n, horizon=None):
    """
    Per period (or once for a single-year solve): the charge is at most the
    fossil CO2 captured at EU ETS1 installations (ETS1 carriers, ETS-covered
    share, ets_scope), as only it backs zero-rated fuel
    (_efuel_origin_constraints; RFNBO fossil CO2 must come from ETS1
    activities), and at least the part of it that is not stored. The storage,
    shared by all modelled countries, backs in this order: in periods with a
    removal credit the fossil CO2 captured outside ETS1 (no source charge,
    _removal_credit), then the credited removals, then ETS1 capture; in the
    other periods ETS1 capture.
    """
    for name in [
        v for v in n.model.variables if re.fullmatch(r"EtsFossilCcuCharge(-\d{4})?", v)
    ]:
        suffix = name.removeprefix("EtsFossilCcuCharge")
        snapshots = n.model["Link-p"].indexes["snapshot"]
        if suffix:
            period = int(suffix[1:])
            snapshots = snapshots[snapshots.get_level_values("period") == period]
        fossil = _fossil_capture(n, snapshots, ets1=True, horizon=horizon)
        seq = _sequestered(n, snapshots)
        charge = n.model[name]
        n.model.add_constraints(
            charge - (0 if fossil is None else fossil) <= 0, name=f"{name}-ets1"
        )
        # the credit and the capture outside ETS1 stay within what is
        # sequestered (_removal_credit)
        credit = f"EtsRemovalCredit{suffix}"
        rhs = fossil
        if credit in n.model.variables:
            rhs = _fossil_capture(n, snapshots)
            rhs = n.model[credit] if rhs is None else rhs + n.model[credit]
        if rhs is None:
            continue
        if seq is not None:
            rhs = rhs - seq
        n.model.add_constraints(charge - rhs >= 0, name=f"{name}-bound")
        print(
            f"{name}: fossil CO2 captured at ETS1 installations but not stored "
            "charged at the source",
            flush=True,
        )


# Removals outside the Effort Sharing scope (ESR_NO_REMOVALS=1, test option):
# by default every removal not credited to an ETS stays in the "co2
# atmosphere" balance of EsrCap and lowers the Effort Sharing emissions, so
# credited and uncredited removals are interchangeable and the ETS price is
# tied to the Effort Sharing price. The Effort Sharing Regulation counts no
# technical removals (only a limited LULUCF flexibility), so with this option
# stored removals not credited to an ETS count nowhere. E-fuels from DAC or
# biogenic CO2 burnt in non-ETS sectors stay carbon-neutral there: only CO2
# that is sequestered is taken out.
def _esr_no_removals_enabled():
    return os.environ.get("ESR_NO_REMOVALS") == "1"


def _esr_removal_constraints(n):
    """
    Per period: EsrUncreditedRemoval-<period> (added to the Effort Sharing
    emissions) at least the CO2 sequestered beyond the credited removals and
    the fossil CO2 stored - the storage backs the credits first, then fossil
    capture (as _fossil_ccu_constraints: fossil CO2 not stored is the
    charge), the rest is uncredited removal. All modelled countries, which
    share the storage.
    """
    all_snapshots = n.model["Link-p"].indexes["snapshot"]
    for name in [
        v for v in n.model.variables if re.fullmatch(r"EsrUncreditedRemoval-\d{4}", v)
    ]:
        period = int(name.rsplit("-", 1)[1])
        snapshots = all_snapshots[all_snapshots.get_level_values("period") == period]
        seq = _sequestered(n, snapshots)
        if seq is None:
            continue
        rhs = seq
        fossil = _fossil_capture(n, snapshots)
        if fossil is not None:
            rhs = rhs - fossil
            if f"EtsFossilCcuCharge-{period}" in n.model.variables:
                rhs = rhs + n.model[f"EtsFossilCcuCharge-{period}"]
        if f"EtsRemovalCredit-{period}" in n.model.variables:
            rhs = rhs - n.model[f"EtsRemovalCredit-{period}"]
        n.model.add_constraints(n.model[name] - rhs >= 0, name=f"{name}-bound")
        print(
            f"{name}: stored removals not credited to an ETS left out of EsrCap",
            flush=True,
        )


def _ets_deductions(n, snapshots, period=None, horizon=None):
    """
    What is subtracted from the gross ETS emissions of one period (or of a
    single-year solve, period None): the removal credit (ETS_CREDIT_REMOVALS)
    and the e-fuel zero-rating (ETS_EFUEL_ZERO_RATING), less the fossil CCU
    source charge.
    """
    suffix = "" if period is None else f"-{period}"
    terms = [-_fossil_ccu_charge(n, f"EtsFossilCcuCharge{suffix}")]
    if _removal_credit_enabled(period):
        credit = _removal_credit(n, snapshots, f"EtsRemovalCredit{suffix}", horizon)
        if credit is not None:
            terms.append(credit)
    if _efuel_zero_rating_enabled():
        z = _efuel_zero_rating(n, snapshots, f"EtsEfuelZeroRating{suffix}", horizon)
        if z is not None:
            terms.append(z)
    return sum(terms)


def _charge_outside_ets(n, snapshots, name, suffix, excluded=()):
    """
    Correction of a cap on emissions outside the ETS that subtracts the ETS
    deductions (_ets_deductions): the fossil CCU charge leaves that side only
    for the charged CO2 that is burnt there. Returns charge - `name`, with
    `name` a non-negative variable at most the charge and at most the CO2
    burnt from the fuel pools (EFUEL_POOLS) by carriers outside the ETS and
    outside `excluded` (mass balance, as the e-fuel zero-rating). With the
    zero-rating, charged CO2 backing zero-rated fuel leaves this side too (its
    +Z here already cancels the -charge). Charged CO2 burnt by ETS carriers
    without zero-rating or by `excluded` ones (aviation, shipping) is not
    taken off. Simplifications: on NonEtsCap the share of ETS carriers outside
    the ETS scope and kerosene and shipping fuel (burnt into the transport
    emission buses) are never claimed (conservative); which captured tonnes
    back Z (charge or DAC/BECCS) is not tracked.
    """
    charge = _fossil_ccu_charge(n, f"EtsFossilCcuCharge{suffix}")
    claimed = n.model.add_variables(lower=0, name=name)
    n.model.add_constraints(claimed - charge <= 0, name=f"{name}-charge")
    burnt = _co2_port_flows(
        n,
        snapshots,
        lambda L: (
            L.bus0.map(n.buses.carrier).isin(list(EFUEL_POOLS))
            & ~L.carrier.isin([*ETS_CO2_PORTS, *excluded])
        ),
        "co2",
        1,
        rate_name=f"{name.split('-')[0]}BurntRate",
        all_periods=True,
    )
    n.model.add_constraints(
        claimed - (0 if burnt is None else burnt) <= 0, name=f"{name}-burnt"
    )
    zname = f"EtsEfuelZeroRating{suffix}"
    if not (_efuel_zero_rating_enabled() and zname in n.model.variables):
        return charge - claimed
    backing = n.model.add_variables(lower=0, name=f"{name}-zero-rated")
    n.model.add_constraints(backing - n.model[zname] <= 0, name=f"{name}-zero-rated-z")
    n.model.add_constraints(
        backing + claimed - charge <= 0, name=f"{name}-zero-rated-charge"
    )
    return charge - claimed - backing


def _efuel_origin_constraints(n):
    """
    Per period (or once for a single-year solve): e-fuel zero-rating plus the
    removal credit at most the CO2 that DAC and BECCS captured into "co2
    stored" (all modelled countries, which share the storage pool) plus the
    fossil CCU charge minus the charge claimed outside the ETS
    (_charge_outside_ets); each captured tonne backs either a credited removal
    or a zero-rated fuel, never both.
    """
    for name in [
        v for v in n.model.variables if re.fullmatch(r"EtsEfuelZeroRating(-\d{4})?", v)
    ]:
        suffix = name.removeprefix("EtsEfuelZeroRating")
        snapshots = n.model["Link-p"].indexes["snapshot"]
        if suffix:
            period = int(suffix[1:])
            snapshots = snapshots[snapshots.get_level_values("period") == period]
        captured = _co2_port_flows(n, snapshots, _is_removal, "co2 stored", 1)
        lhs = n.model[name]
        for v in [f"{name}-biomethane", *[f"{name}-import-{p}" for p in EFUEL_POOLS]]:
            if v in n.model.variables:
                lhs = lhs - n.model[v]
        # fossil CO2 already charged at its source backs zero-rated fuel too
        lhs = lhs - _fossil_ccu_charge(n, f"EtsFossilCcuCharge{suffix}")
        for v in [f"EsrChargedFuel{suffix}", f"NonEtsChargedFuel{suffix}"]:
            if v in n.model.variables:
                lhs = lhs + n.model[v]
        if f"EtsRemovalCredit{suffix}" in n.model.variables:
            lhs = lhs + n.model[f"EtsRemovalCredit{suffix}"]
        if captured is None:
            n.model.add_constraints(lhs <= 0, name=f"{name}-origin")
        else:
            n.model.add_constraints(lhs - captured <= 0, name=f"{name}-origin")
        print(f"{name}: e-fuels zero-rated in the ETS", flush=True)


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


# Emissions outside the Effort Sharing scope although outside the ETS:
# aviation and shipping (in the model mostly international; ESR covers neither
# international aviation nor shipping) and the plastics carbon the crackers
# vent ("naphtha/electric steam cracker") or that leaves as plastic waste ("HVC
# to air"), which is no inventory emission of the year (EsrCap)
ESR_EXCLUDED_CARRIERS = [
    "kerosene for aviation",
    "shipping oil",
    "bio kerosene for aviation",
    "bio shipping oil",
    "shipping methanol",
    "shipping LNG",
    "naphtha steam cracker",
    "electric steam cracker",
    "HVC to air",
]


def _flow_rate_variable(n, name, terms):
    """
    One variable per snapshot holding sum(Link-p * coefficient) over ``terms``
    (list of (links index, coefficient DataArray over link or (snapshot, link))),
    defined by one equality per snapshot (sparse rows, as EtsRate). Created
    once per model; None if no term has links.
    """
    if name in n.model.variables:
        return n.model[name]
    expr = None
    for idx, coef in terms:
        if len(idx) == 0:
            continue
        p = n.model["Link-p"].sel({LINK_DIM: idx})
        term = (p * coef).sum(LINK_DIM)
        expr = term if expr is None else expr + term
    if expr is None:
        return None
    rate = n.model.add_variables(
        coords=[n.model["Link-p"].indexes["snapshot"]], name=name
    )
    n.model.add_constraints(rate - expr == 0, name=f"{name}-definition")
    return rate


def _esr_excluded_rate_variable(n):
    """
    Per-snapshot emissions that do not count under the Effort Sharing cap:
    all emissions of the ETS-covered carriers (ETS_CO2_PORTS, in every country:
    EU ETS, UK and Swiss ETS sectors and the non-ETS share of EU-level links),
    plus the atmosphere-bound ports of ESR_EXCLUDED_CARRIERS.
    """
    terms = []
    for carrier, (bus_col, eff_col) in ETS_CO2_PORTS.items():
        links = n.links[n.links.carrier == carrier]
        links = links[links[bus_col].map(n.buses.carrier) == "co2"]
        if links.empty:
            continue
        terms.append(
            (
                links.index,
                xr.DataArray(
                    port_efficiency(links, eff_col).values,
                    dims=LINK_DIM,
                    coords={LINK_DIM: links.index},
                ),
            )
        )
    links = n.links[n.links.carrier.isin(ESR_EXCLUDED_CARRIERS)]
    for col in [c for c in links.columns if re.fullmatch(r"bus\d+", c) and c != "bus0"]:
        eff_col = "efficiency" if col == "bus1" else f"efficiency{col[3:]}"
        if eff_col not in links:
            continue
        sel = links[(links[col].map(n.buses.carrier) == "co2") & (links[eff_col] > 0)]
        if sel.empty:
            continue
        terms.append(
            (
                sel.index,
                xr.DataArray(
                    sel[eff_col].values, dims=LINK_DIM, coords={LINK_DIM: sel.index}
                ),
            )
        )
    return _flow_rate_variable(n, "EsrExcludedRate", terms)


def _outside_ets_country_rate_variable(n, country, shares, horizon=None):
    """
    Per-snapshot emissions of the ETS-covered carriers of one country outside
    the EU ETS (e.g. GB: UK ETS sectors): its links in full, EU-level links
    with the country's share of the demand they serve (``shares``: {"year":
    {carrier: share}}, per period; single-period models take ``horizon``).
    Aviation and shipping (TRANSPORT_ETS_CARRIERS) count with the country's own
    coverage share OUTSIDE_ETS_TRANSPORT_COVERAGE (JSON {"<country>": {"year":
    {carrier: share}}}; not covered without it).
    """
    name = f"OutsideEtsRate-{country}"
    if name in n.model.variables:
        return n.model[name]
    snapshots = n.model["Link-p"].indexes["snapshot"]
    if isinstance(snapshots, pd.MultiIndex):
        periods = snapshots.get_level_values("period")
    else:
        periods = [horizon] * len(snapshots)
    transport_coverage = json.loads(
        os.environ.get("OUTSIDE_ETS_TRANSPORT_COVERAGE", "{}")
    ).get(country, {})
    all_links = n.links[n.links.carrier.isin(ETS_CO2_PORTS)]
    location = link_countries(n, all_links)
    terms = []
    for carrier, (bus_col, eff_col) in ETS_CO2_PORTS.items():
        links = all_links[all_links.carrier == carrier]
        links = links[links[bus_col].map(n.buses.carrier) == "co2"]
        if links.empty:
            continue
        own = links.index[location[links.index] == country]
        eu_level = links.index[location[links.index].isna()]
        if carrier in TRANSPORT_ETS_CARRIERS:
            share = np.array(
                [
                    float(transport_coverage.get(str(p), {}).get(carrier, 0.0))
                    for p in periods
                ]
            )
            if len(own) and share.any():
                eff = port_efficiency(links.loc[own], eff_col).values
                terms.append(
                    (
                        own,
                        xr.DataArray(
                            np.outer(share, eff),
                            dims=("snapshot", LINK_DIM),
                            coords={"snapshot": snapshots, LINK_DIM: own},
                        ),
                    )
                )
            continue
        if len(own):
            terms.append(
                (
                    own,
                    xr.DataArray(
                        port_efficiency(links.loc[own], eff_col).values,
                        dims=LINK_DIM,
                        coords={LINK_DIM: own},
                    ),
                )
            )
        if len(eu_level) and shares:
            share = np.array(
                [float(shares.get(str(p), {}).get(carrier, 0.0)) for p in periods]
            )
            if not share.any():
                continue
            eff = port_efficiency(links.loc[eu_level], eff_col).values
            terms.append(
                (
                    eu_level,
                    xr.DataArray(
                        np.outer(share, eff),
                        dims=("snapshot", LINK_DIM),
                        coords={"snapshot": snapshots, LINK_DIM: eu_level},
                    ),
                )
            )
    return _flow_rate_variable(n, name, terms)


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


# technologies whose additions FIRST_HORIZON_BUILD_CAP limits; other heat
# technologies and CHPs, batteries and electrolysers stay uncapped (no or
# incomplete existing fleet: a per-carrier cap of 0 made heat infeasible)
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
BUILD_CAP_LINKS = r"^(?:CCGT|OCGT|coal|lignite|oil|nuclear)$"
# decentral heating, one cap per country and technology, rural and urban
# together; air and ground heat pumps share one cap (the existing stock puts
# all air heat pumps in urban and all ground heat pumps in rural areas).
# Resistive heaters stay uncapped as peak backup: with the cap, the capped
# fleet could not cover the heat peak
BUILD_CAP_DECENTRAL_HEAT = (
    r"^(?:rural|urban decentral) (air heat pump|ground heat pump|gas boiler)$"
)


def _add_first_horizon_build_cap(n, horizon):
    """
    BuildCap-<component>-<country>-<carrier>: in a single-period solve (the
    2025 seed, whose period stands for 2026-27), the power and decentral
    heating capacity (heat pumps, gas boilers) built in that
    horizon is at most FIRST_HORIZON_BUILD_CAP times the existing capacity of
    the same country and carrier (decentral heating grouped as in
    BUILD_CAP_DECENTRAL_HEAT), on top of the p_nom_min the base-year assets
    carry from the latest additions (counted as existing too).
    Links count on bus0, like their p_nom. A technology without an existing
    fleet in a country cannot be built there in that period.
    """
    fraction = os.environ.get("FIRST_HORIZON_BUILD_CAP")
    if fraction is None or horizon is None or not n.investment_periods.empty:
        return
    fraction = float(fraction)
    node_country = n.buses.location.map(n.buses.country.replace("", pd.NA))
    gens = n.generators[n.generators.carrier.isin(BUILD_CAP_GENERATORS)]
    heat_tech = n.links.carrier.str.extract(BUILD_CAP_DECENTRAL_HEAT)[0]
    heat_group = "decentral " + heat_tech.str.replace(r"^(air|ground) ", "", regex=True)
    links = n.links[n.links.carrier.str.contains(BUILD_CAP_LINKS) | heat_tech.notna()]
    links = links.assign(carrier=heat_group[links.index].fillna(links.carrier))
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


SEED_OIL_BOILERS = ["rural oil boiler", "urban decentral oil boiler"]
SEED_OIL_BOILER_MAX_LOAD = 0.5
SEED_BIOMASS_PLANTS = [
    "solid biomass power",
    "urban central solid biomass CHP",
    "urban central solid biomass boiler",
]
SEED_BIOMASS_PLANT_MAX_LOAD = 0.8


def _add_first_horizon_oil_heat(n, horizon):
    """
    OilHeatMin-<country>: in the base year FIRST_HORIZON_OIL_HEAT_YEAR (the
    2025 seed, and the 2025 period of a multi-period solve), the decentral oil
    boilers of each country burn at least the oil that households and services
    used for energy (CSV FIRST_HORIZON_OIL_HEAT, TWh/yr). Without the year the
    minimum applies to any single-period solve. The model has no buildings
    without a gas connection, so without this the existing gas boilers, whose
    fuel is cheaper, take over the heat of the existing oil boilers. The
    minimum is capped at SEED_OIL_BOILER_MAX_LOAD of the existing boilers'
    full-load fuel use (in some countries, e.g. NL, PT, RO, the model's oil
    boiler stock is too small for the Eurostat oil, which includes LPG).
    Countries missing in the CSV get no minimum.
    """
    _add_first_horizon_fuel_use(
        n,
        horizon,
        "OilHeatMin",
        os.environ.get("FIRST_HORIZON_OIL_HEAT"),
        SEED_OIL_BOILERS,
        SEED_OIL_BOILER_MAX_LOAD,
    )


def _add_first_horizon_biomass_plants(n, horizon):
    """
    BiomassPlantMin-<country>: as OilHeatMin, the solid biomass power plants,
    CHPs and district heating boilers burn at least the biomass of the Eurostat
    balance (CSV FIRST_HORIZON_BIOMASS_PLANTS, TWh/yr), capped at
    SEED_BIOMASS_PLANT_MAX_LOAD of the existing plants' full load. The base
    year's unsustainable biomass must be used in full (e_sum_min), and without
    this the existing boilers in buildings burn most of it.
    """
    _add_first_horizon_fuel_use(
        n,
        horizon,
        "BiomassPlantMin",
        os.environ.get("FIRST_HORIZON_BIOMASS_PLANTS"),
        SEED_BIOMASS_PLANTS,
        SEED_BIOMASS_PLANT_MAX_LOAD,
    )


def _add_first_horizon_fuel_use(n, horizon, name, path, carriers, max_load):
    """Minimum fuel use per country of the existing plants in the base year."""
    year = os.environ.get("FIRST_HORIZON_OIL_HEAT_YEAR")
    if path is None:
        return
    weighting = n.snapshot_weightings.generators
    plants = n.links[n.links.carrier.isin(carriers)]
    if n.investment_periods.empty:
        if horizon is None or (year is not None and horizon != int(year)):
            return
    else:
        if year is None or int(year) not in n.investment_periods:
            return
        period = weighting.index.get_level_values("period") == int(year)
        weighting = weighting[period]
        plants = plants[n.get_active_assets("Link", int(year))[plants.index]]
    data = pd.read_csv(path, comment="#", index_col="country")
    fuel_twh = data.sum(axis=1)
    country = link_countries(n, plants)
    hours = weighting.sum()
    existing = ~plants.p_nom_extendable
    if year is not None:
        # p_nom_min: existing part of the plants the seed expanded
        existing &= plants.build_year < int(year)
    existing_mw = plants.p_nom.where(existing, plants.p_nom_min)
    for ct, idx in plants.groupby(country).groups.items():
        if ct not in fuel_twh.index:
            continue
        idx = list(idx)
        target = fuel_twh[ct] * 1e6 * hours / 8760
        limit = max_load * existing_mw[idx].sum() * hours
        if limit < target:
            logging.getLogger(__name__).info(
                f"{name} {ct}: {target / 1e6:.2f} TWh capped at {limit / 1e6:.2f}"
            )
        p = n.model["Link-p"].sel({LINK_DIM: idx, "snapshot": weighting.index})
        w = xr.DataArray(
            weighting.values,
            dims="snapshot",
            coords={"snapshot": p.indexes["snapshot"]},
        )
        n.model.add_constraints(
            (p * w).sum() >= min(target, limit), name=f"{name}-{ct}"
        )


FOSSIL_POWER_MIN_RANGE_TWH = 0.5
# cost of leaving the range (EUR/MWh), so that a fleet that cannot reach the
# observed output does not make the solve infeasible; far above the cost
# difference between the fuels
FOSSIL_POWER_SLACK_COST = 300.0


def _add_observed_fossil_power(n):
    """
    FossilPowerMin/Max-<country>-<fuel>: in the period of OBSERVED_FOSSIL_POWER
    (JSON: file, period, range), the electricity from coal, lignite and gas
    (CHP included) of each country in the CSV (TWh/yr) stays within +-range of the
    observed output, at least +-FOSSIL_POWER_MIN_RANGE_TWH. Only in
    multi-period solves; the allowance price stays a result.
    """
    option = json.loads(os.environ.get("OBSERVED_FOSSIL_POWER", "null"))
    if option is None or option["period"] not in n.investment_periods:
        return
    period = option["period"]
    observed = pd.read_csv(option["file"], comment="#", index_col="country")
    weighting = n.snapshot_weightings.generators
    weighting = weighting[weighting.index.get_level_values("period") == period]
    links = n.links[n.get_active_assets("Link", period)[n.links.index]]
    fuel = links.bus0.map(n.buses.carrier)
    plants = links[
        fuel.isin(observed.columns)
        & links.bus1.map(n.buses.carrier).isin(["AC", "low voltage"])
    ]
    country = plants.bus1.map(n.buses.country)
    groups = plants.groupby([country, fuel[plants.index]]).groups
    groups = {k: list(v) for k, v in groups.items() if k[0] in observed.index}
    names = pd.Index([f"{ct}-{f}" for ct, f in groups], name="fossil_power")
    slack = n.model.add_variables(lower=0, coords=[names], name="FossilPowerSlack")
    # GWh/yr
    per_year = weighting / weighting.sum() * 8.76
    w = xr.DataArray(
        per_year.values,
        dims="snapshot",
        coords={
            "snapshot": n.model["Link-p"]
            .sel(snapshot=weighting.index)
            .indexes["snapshot"]
        },
    )
    for name, ((ct, f), idx) in zip(names, groups.items()):
        p = n.model["Link-p"].sel({LINK_DIM: idx, "snapshot": weighting.index})
        eff = xr.DataArray(
            plants.efficiency[idx].astype(float).values,
            dims=LINK_DIM,
            coords={LINK_DIM: idx},
        )
        output = (p * (eff * w)).sum()
        twh = float(observed.at[ct, f])
        width = max(option["range"] * twh, FOSSIL_POWER_MIN_RANGE_TWH)
        out = slack.loc[[name]].sum()
        if twh > width:
            n.model.add_constraints(
                output + out >= (twh - width) * 1e3, name=f"FossilPowerMin-{name}"
            )
        n.model.add_constraints(
            output - out <= (twh + width) * 1e3, name=f"FossilPowerMax-{name}"
        )
    weight = float(n.investment_period_weightings.objective[period])
    n.model.objective = (
        n.model.objective + FOSSIL_POWER_SLACK_COST * 1e3 * weight * slack.sum()
    )
    print(
        f"FossilPower-{period}: {len(groups)} country and fuel ranges, "
        f"+-{option['range']:.0%} of {option['file']}",
        flush=True,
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
    _add_first_horizon_oil_heat(n, horizon)
    _add_first_horizon_biomass_plants(n, horizon)
    _add_observed_fossil_power(n)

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
            ets_expr = ets_expr - _ets_deductions(n, snapshots, None, horizon)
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
                non_ets_expr = non_ets_expr + _charge_outside_ets(
                    n, snapshots, "NonEtsChargedFuel", ""
                )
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
                ets_expr = ets_expr - _ets_deductions(n, period_snapshots, period)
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
        bank = {
            p: n.model.add_variables(lower=0, name=f"TNAC_model-{p}") for p in periods
        }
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
            ets_expr = ets_expr - _ets_deductions(n, period_snapshots, period)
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

    # ETS_FIXED_PRICE (JSON {"period": EUR/t}): periods outside the bank balance
    # whose net ETS emissions pay a fixed allowance price instead (a year with a
    # known price); objective weight as for operating costs
    for p, price in json.loads(os.environ.get("ETS_FIXED_PRICE", "{}")).items():
        period = int(p)
        if period not in n.investment_periods:
            continue
        if f"TnacBalance-{period}" in n.model.constraints:
            raise ValueError(f"{period} has a fixed allowance price and a bank balance")
        period_snapshots = n.snapshot_weightings.index[
            n.snapshot_weightings.index.get_level_values("period") == period
        ]
        ets_expr = _co2_emissions_expression_by_period(n, ETS_CO2_PORTS, period)
        ets_expr = ets_expr - _ets_deductions(n, period_snapshots, period)
        weight = float(n.investment_period_weightings.objective[period])
        n.model.objective = n.model.objective + float(price) * weight * ets_expr
        print(
            f"EtsFixedPrice-{period}: {float(price):.2f} EUR/t on net ETS emissions",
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
            lhs = lhs + _ets_deductions(n, period_snapshots, period)
            lhs = lhs + _charge_outside_ets(
                n, period_snapshots, f"NonEtsChargedFuel-{period}", f"-{period}"
            )
            n.model.add_constraints(
                lhs <= float(cap_mt) * 1e6 * nyears, name=f"NonEtsCap-{period}"
            )
            print(
                f"NonEtsCap-{period}: bound non-ETS emissions at {float(cap_mt):.2f} Mt/yr",
                flush=True,
            )

    # --- cap on ETS-covered carriers outside the ETS countries, multi-period
    # solve (OUTSIDE_ETS_CAP_MT, JSON {"year": Mt/yr} for one cap over all
    # non-ETS countries, or {"year": {"<country>": Mt/yr}} for one cap per
    # country, e.g. GB (UK ETS) and CH (Swiss ETS); per country, EU-level links
    # count with the country's demand share OUTSIDE_ETS_COUNTRY_SHARE, JSON
    # {"<country>": {"year": {carrier: share}}}) ---
    # Stands in for the UK and Swiss ETS: gross emissions per period, no bank,
    # no removal credit.
    # Single-year solves take the entry of their horizon (per-country caps only).
    outside_caps = json.loads(os.environ.get("OUTSIDE_ETS_CAP_MT", "{}"))
    country_shares = json.loads(os.environ.get("OUTSIDE_ETS_COUNTRY_SHARE", "{}"))
    for p, cap in outside_caps.items():
        period = int(p)
        if n.investment_periods.empty:
            if period != horizon or not isinstance(cap, dict):
                continue
            period_snapshots = snapshots
        elif period in n.investment_periods:
            period_snapshots = n.snapshot_weightings.index[
                n.snapshot_weightings.index.get_level_values("period") == period
            ]
        else:
            continue
        weighting = n.snapshot_weightings.generators.loc[period_snapshots]
        caps = cap if isinstance(cap, dict) else {None: cap}
        for country, cap_mt in caps.items():
            if country is None:
                rate = _outside_ets_rate_variable(n)
                name = f"OutsideEtsCap-{period}"
            else:
                rate = _outside_ets_country_rate_variable(
                    n, country, country_shares.get(country, {}), horizon
                )
                name = f"OutsideEtsCap-{country}-{period}"
            if rate is None:
                continue
            rate_p = rate.sel(snapshot=period_snapshots)
            w = xr.DataArray(
                weighting.values,
                dims="snapshot",
                coords={"snapshot": rate_p.indexes["snapshot"]},
            )
            n.model.add_constraints(
                (rate_p * w).sum() <= float(cap_mt) * 1e6 * weighting.sum() / 8760,
                name=name,
            )
            print(
                f"{name}: bound outside-ETS emissions at {float(cap_mt):.2f} Mt/yr",
                flush=True,
            )

    # --- Effort Sharing cap per period, multi-period solve (ESR_CAP_MT, JSON
    # {"year": Mt/yr}) ---
    # Bounds the emissions in an Effort Sharing-like scope, all modelled
    # countries in one pool: net emissions to the atmosphere (the "co2
    # atmosphere" store) minus every emission of the ETS-covered carriers (EU
    # ETS, UK and Swiss ETS sectors) and of ESR_EXCLUDED_CARRIERS (aviation,
    # shipping, cracker plastics carbon); credited removals leave this side, as
    # in NonEtsCap. Replaces NonEtsCap (do not set both).
    esr_caps = json.loads(os.environ.get("ESR_CAP_MT", "{}"))
    if esr_caps and n.investment_periods.empty:
        print("EsrCap: only for multi-period models, skipped", flush=True)
    elif esr_caps:
        excluded = _esr_excluded_rate_variable(n)
        for p, cap_mt in esr_caps.items():
            period = int(p)
            if period not in n.investment_periods:
                continue
            period_snapshots = n.snapshot_weightings.index[
                n.snapshot_weightings.index.get_level_values("period") == period
            ]
            nyears = n.snapshot_weightings.generators.loc[period_snapshots].sum() / 8760
            store_p = n.model["Store-p"].loc[
                pd.IndexSlice[period, :], ["co2 atmosphere"]
            ]
            ws = xr.DataArray(
                n.snapshot_weightings.stores.loc[period_snapshots].values,
                dims="snapshot",
                coords={"snapshot": store_p.indexes["snapshot"]},
            )
            lhs = -(store_p * ws).sum()
            if excluded is not None:
                exc_p = excluded.sel(snapshot=period_snapshots)
                wg = xr.DataArray(
                    n.snapshot_weightings.generators.loc[period_snapshots].values,
                    dims="snapshot",
                    coords={"snapshot": exc_p.indexes["snapshot"]},
                )
                lhs = lhs - (exc_p * wg).sum()
            # credited removals and zero-rated e-fuels (whose DAC/BECCS CO2
            # would otherwise stay here as a removal) leave this side
            lhs = lhs + _ets_deductions(n, period_snapshots, period)
            lhs = lhs + _charge_outside_ets(
                n,
                period_snapshots,
                f"EsrChargedFuel-{period}",
                f"-{period}",
                ESR_EXCLUDED_CARRIERS,
            )
            unclaimed = _esr_unclaimed_imports(n, period, period_snapshots)
            if unclaimed is not None:
                lhs = lhs + unclaimed
            # ESR_NO_REMOVALS: bounded in _esr_removal_constraints
            if _esr_no_removals_enabled():
                lhs = lhs + n.model.add_variables(
                    lower=0, name=f"EsrUncreditedRemoval-{period}"
                )
            n.model.add_constraints(
                lhs <= float(cap_mt) * 1e6 * nyears, name=f"EsrCap-{period}"
            )
            print(
                f"EsrCap-{period}: bound Effort Sharing emissions at {float(cap_mt):.2f} Mt/yr",
                flush=True,
            )

    # --- e-fuel zero-rating: joint bound with the removal credits, once every
    # credit variable exists ---
    if _efuel_zero_rating_enabled():
        _efuel_origin_constraints(n)
    # --- fossil CCU source charge: bounds, once every credit exists ---
    _fossil_ccu_constraints(n, horizon)
    # --- ESR_NO_REMOVALS bound: after all credit and fossil CCU variables exist ---
    if _esr_no_removals_enabled():
        _esr_removal_constraints(n)
    # --- transport fuel mandates (TRANSPORT_FUEL_MANDATES, test) ---
    _transport_fuel_mandates(n)


# Transport fuel mandates (TRANSPORT_FUEL_MANDATES, JSON {"year": {"saf": share,
# "synthetic": share, "shipping": share}}), multi-period solves, test:
# ReFuelEU Aviation (SAF and synthetic sub-share of the kerosene
# uplifted, Regulation (EU) 2023/2405 Annex I) and FuelEU Maritime (GHG
# intensity cut, Regulation (EU) 2023/1805 Art. 4, as a share of non-fossil
# shipping energy, times the covered share) as book-and-claim on the pools:
# per period, bio kerosene + claimed Fischer-Tropsch fuel >= saf x kerosene for
# aviation, claimed FT fuel >= synthetic x kerosene; bio shipping oil + claimed
# FT fuel + ammonia and methanol ships >= shipping x shipping fuel (oil, LNG,
# ammonia, methanol); the FT claims together at most the FT output. Simplified:
# every modelled country, ammonia and methanol counted as compliant whatever
# their origin, LNG as fossil.
def _transport_fuel_mandates(n):
    mandates = json.loads(os.environ.get("TRANSPORT_FUEL_MANDATES", "{}"))
    if not mandates:
        return
    if n.investment_periods.empty:
        print(
            "TransportFuelMandates: only for multi-period models, skipped", flush=True
        )
        return
    p = n.model["Link-p"]
    sw = n.snapshot_weightings.generators

    def energy(carriers, sns, output=False):
        idx = n.links.index[n.links.carrier.isin(carriers)]
        if idx.empty:
            return None
        flow = p.sel({LINK_DIM: idx, "snapshot": sns})
        w = xr.DataArray(
            sw.loc[sns].values,
            dims="snapshot",
            coords={"snapshot": flow.indexes["snapshot"]},
        )
        term = flow * w
        if output:
            term = term * xr.DataArray(
                n.links.loc[idx, "efficiency"].values,
                dims=LINK_DIM,
                coords={LINK_DIM: idx},
            )
        return term.sum()

    for y, shares in mandates.items():
        period = int(y)
        if period not in n.investment_periods:
            continue
        sns = sw.index[sw.index.get_level_values("period") == period]
        kerosene = energy(["kerosene for aviation"], sns)
        bio_kero = energy(["bio kerosene for aviation"], sns)
        ft = energy(["Fischer-Tropsch"], sns, output=True)
        ship_all = energy(
            ["shipping oil", "shipping LNG", "shipping ammonia", "shipping methanol"],
            sns,
        )
        ship_ok = energy(["shipping ammonia", "shipping methanol"], sns)
        bio_ship = energy(["bio shipping oil"], sns)
        x_av = n.model.add_variables(lower=0, name=f"FtClaimAviation-{period}")
        x_sh = n.model.add_variables(lower=0, name=f"FtClaimShipping-{period}")
        n.model.add_constraints(
            x_av + x_sh - (ft if ft is not None else 0) <= 0, name=f"FtClaims-{period}"
        )
        if kerosene is not None:
            saf, syn = (
                float(shares.get("saf", 0.0)),
                float(shares.get("synthetic", 0.0)),
            )
            lhs = x_av + (bio_kero if bio_kero is not None else 0) - saf * kerosene
            n.model.add_constraints(lhs >= 0, name=f"SafMandate-{period}")
            n.model.add_constraints(
                x_av - syn * kerosene >= 0, name=f"SyntheticMandate-{period}"
            )
        if ship_all is not None:
            r = float(shares.get("shipping", 0.0))
            lhs = x_sh - r * ship_all
            for t in (ship_ok, bio_ship):
                if t is not None:
                    lhs = lhs + t
            n.model.add_constraints(lhs >= 0, name=f"ShippingMandate-{period}")
        print(f"TransportFuelMandates-{period}: {shares}", flush=True)
