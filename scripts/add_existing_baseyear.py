# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""
Adds existing power and heat generation capacities for initial planning
horizon.
"""

import logging
import re
from types import SimpleNamespace

import country_converter as coco
import numpy as np
import pandas as pd
import powerplantmatching as pm
import pypsa
import xarray as xr

from scripts.build_energy_totals import cartesian
from scripts.definitions.heat_system import HeatSystem
from scripts.definitions.industry_heat import BOILER_BANDS, INDUSTRY_HEAT_CARRIERS
from scripts.prepare_sector_network import (
    calculate_steel_parameters,
    cement_plant_flows,
    cluster_heat_buses,
    define_spatial,
    industry_heat_demand,
    industry_heat_technology,
    latest_statistics,
)

logger = logging.getLogger(__name__)
cc = coco.CountryConverter()
idx = pd.IndexSlice


def add_build_year_to_new_assets(n: pypsa.Network, baseyear: int) -> None:
    """
    Add build year to new assets in the network.

    Parameters
    ----------
    n : pypsa.Network
        Network to modify
    baseyear : int
        Year in which optimized assets are built
    """
    # Give assets with lifetimes and no build year the build year baseyear
    for c in n.components[["Link", "Generator", "Store"]]:
        if c.static.empty:
            continue
        assets = c.static.index[
            (c.static.lifetime != np.inf) & (c.static.build_year == 0)
        ]
        c.static.loc[assets, "build_year"] = baseyear

        # add -baseyear to name
        rename = pd.Series(c.static.index, c.static.index)
        rename[assets] += f"-{str(baseyear)}"
        c.static.rename(index=rename, inplace=True)

        # rename time-dependent
        selection = n.component_attrs[c.name].type.str.contains(
            "series"
        ) & n.component_attrs[c.name].status.str.contains("Input")
        for attr in n.component_attrs[c.name].index[selection]:
            c.dynamic[attr] = c.dynamic[attr].rename(columns=rename)


def add_existing_renewables(
    n: pypsa.Network,
    costs: pd.DataFrame,
    df_agg: pd.DataFrame,
    countries: list[str],
    renewable_carriers: list[str],
    baseyear: int | None = None,
    baseyear_share: float = 1.0,
) -> None:
    """
    Add existing renewable capacities to conventional power plant data.

    ``baseyear_share`` of the capacity added in ``baseyear`` is kept (0.5: the
    base year's additions run on average half of the year, so the base year
    dispatches its mid-year fleet; the rest is left to later horizons).

    Parameters
    ----------
    df_agg : pd.DataFrame
        DataFrame containing conventional power plant data
    costs : pd.DataFrame
        Technology cost data with 'lifetime' column indexed by technology
    n : pypsa.Network
        Network containing topology and generator data
    countries : list
        List of country codes to consider
    renewable_carriers: list
        List of renewable carriers in the network

    Returns
    -------
    None
        Modifies df_agg in-place
    """
    tech_map = {"solar": "PV", "onwind": "Onshore", "offwind-ac": "Offshore"}

    irena = pm.data.IRENASTAT().powerplant.convert_country_to_alpha2()
    irena = irena.query("Country in @countries")
    irena = irena.groupby(["Technology", "Country", "Year"]).Capacity.sum()

    irena = irena.unstack().reset_index()

    for carrier, tech in tech_map.items():
        if carrier not in renewable_carriers:
            continue
        df = (
            irena[irena.Technology.str.contains(tech)]
            .drop(columns=["Technology"])
            .set_index("Country")
            # IRENASTAT >= 2026 H1 omits rows without capacity: missing = 0
            .fillna(0.0)
        )
        df.columns = df.columns.astype(int)

        # calculate yearly differences
        df.insert(loc=0, value=0.0, column="1999")
        df = df.diff(axis=1).drop("1999", axis=1).clip(lower=0)
        if baseyear in df.columns and baseyear_share != 1.0:
            logger.info(
                f"Existing {carrier}: {baseyear} additions "
                f"{df[baseyear].sum() / 1e3:.1f} GW, kept x {baseyear_share}"
            )
            df[baseyear] *= baseyear_share

        # distribute capacities among generators potential (p_nom_max)
        gen_i = n.generators.query("carrier == @carrier").index
        carrier_gens = n.generators.loc[gen_i]
        res_capacities = []
        for country, group in carrier_gens.groupby(
            carrier_gens.bus.map(n.buses.country)
        ):
            fraction = group.p_nom_max / group.p_nom_max.sum()
            if country not in df.index:  # no capacity of this carrier reported
                continue
            res_capacities.append(cartesian(df.loc[country], fraction))
        res_capacities = pd.concat(res_capacities, axis=1).T

        for year in res_capacities.columns:
            for gen in res_capacities.index:
                bus_bin = re.sub(f" {carrier}.*", "", gen)
                bus, bin_id = bus_bin.rsplit(" ", maxsplit=1)
                name = f"{bus_bin} {carrier}-{year}"
                capacity = res_capacities.loc[gen, year]
                if capacity > 0.0:
                    cost_key = carrier.split("-", maxsplit=1)[0]
                    df_agg.at[name, "Fueltype"] = carrier
                    df_agg.at[name, "Capacity"] = capacity
                    df_agg.at[name, "DateIn"] = year
                    df_agg.at[name, "lifetime"] = costs.at[cost_key, "lifetime"]
                    df_agg.at[name, "DateOut"] = (
                        year + costs.at[cost_key, "lifetime"] - 1
                    )
                    df_agg.at[name, "bus"] = bus
                    df_agg.at[name, "resource_class"] = bin_id

    df_agg["resource_class"] = df_agg["resource_class"].fillna(0)


GAS_FUELTYPES = ["CCGT", "OCGT"]

# plausible electric efficiencies of existing plants; list values outside are
# treated as missing (e.g. CHP total efficiencies or misclassified units)
EFFICIENCY_BOUNDS = {
    "CCGT": (0.35, 0.62),
    "OCGT": (0.25, 0.42),
    "coal": (0.30, 0.47),
    "lignite": (0.28, 0.44),
    "oil": (0.25, 0.45),
}


# existing CHPs of the power plant list (Set == "CHP"): fuel type -> fuel, and
# fuel -> cost data entry for the heat ratio (c_b) and default efficiency
CHP_FUELTYPES = {"CCGT": "gas", "OCGT": "gas", "coal": "coal", "lignite": "lignite", "oil": "oil"}
CHP_COST_KEY = {
    "gas": "central gas CHP",
    "coal": "central coal CHP",
    "lignite": "central coal CHP",
    "oil": "central gas CHP",
}
CHP_GENERATORS = {f"urban central {fuel} CHP": fuel for fuel in CHP_COST_KEY}
CHP_MAX_TOTAL_EFFICIENCY = 0.9


def chp_heat_efficiency(eff_el, fuel: str, costs: pd.DataFrame):
    """Heat per unit fuel of a backpressure CHP: power / c_b, total at most 0.9."""
    c_b = costs.at[CHP_COST_KEY[fuel], "c_b"]
    return np.minimum(eff_el / c_b, CHP_MAX_TOTAL_EFFICIENCY - eff_el)


def split_existing_chp(
    df_agg: pd.DataFrame,
    n: pypsa.Network,
    costs: pd.DataFrame,
    statistics: pd.DataFrame | None = None,
    full_load_hours: float = 4000,
) -> pd.DataFrame:
    """
    Turn the existing fossil CHPs of the power plant list into district-heating
    CHPs (power and heat).

    Plants with Set == "CHP" (gas, coal, lignite, oil) at nodes with an urban
    central heat bus become "urban central <fuel> CHP". The flag also covers
    industrial CHPs, so their heat is capped and, where the plants exceed the
    cap, every plant is scaled by the same share; the rest of its capacity
    stays power-only.

    Cap per country and fuel: with ``statistics`` (district heating statistics,
    Eurostat; rows item == "chp": CHP heat of the latest year by fuel), the
    heat capacity twh / full_load_hours. Biomass CHPs are capped the same way, the capacity
    above the cap is removed (there is no existing biomass power-only plant).
    Countries without data: the peak district-heat demand minus the biomass
    CHP heat, shared by all fossil fuels.
    """
    df_agg = df_agg.copy()
    heat_bus = df_agg.bus.astype(str) + " urban central heat"
    chp = df_agg.index[
        (df_agg.get("Set") == "CHP")
        & df_agg.Fueltype.isin(CHP_FUELTYPES)
        & heat_bus.isin(n.buses.index)
    ]
    if chp.empty:
        return df_agg
    fuel = df_agg.loc[chp, "Fueltype"].map(CHP_FUELTYPES)
    default_eff = fuel.map(lambda f: costs.at[CHP_COST_KEY[f], "efficiency"])
    eff_el = df_agg.loc[chp].get("eff_el", default_eff).fillna(default_eff)
    heat_eff = pd.Series(
        [chp_heat_efficiency(e, f, costs) for e, f in zip(eff_el, fuel)], index=chp
    )
    heat_capacity = df_agg.loc[chp, "Capacity"] * heat_eff / eff_el
    country = df_agg.loc[chp, "Country"]

    biomass = df_agg.index[df_agg.Fueltype == "urban central solid biomass CHP"]
    key = "central solid biomass CHP"
    heat_per_el = costs.at[key, "efficiency-heat"] / costs.at[key, "efficiency"]

    cap = pd.Series(dtype=float)
    if statistics is not None:
        latest = latest_statistics(statistics)
        latest = latest[latest.item == "chp"]
        cap = latest.set_index(["country", "fuel"]).twh * 1e6 / full_load_hours  # MW heat
        # biomass CHPs: scaled down to the cap of their country
        b_country = df_agg.loc[biomass, "Country"]
        b_heat = (df_agg.loc[biomass, "Capacity"] * heat_per_el).groupby(b_country).sum()
        b_cap = cap.xs("biomass", level="fuel").reindex(b_heat.index)
        b_share = (b_cap / b_heat).clip(upper=1).fillna(1)
        removed = (df_agg.loc[biomass, "Capacity"] * (1 - b_country.map(b_share))).sum()
        df_agg.loc[biomass, "Capacity"] *= b_country.map(b_share).values
        logger.info(f"Existing biomass CHPs capped to CHP heat statistics: -{removed / 1e3:.1f} GW_el")

    # countries with data: per fuel; others: peak minus biomass CHP heat
    data_countries = cap.index.get_level_values("country") if not cap.empty else []
    with_data = country.isin(data_countries)
    share = pd.Series(0.0, index=chp)
    fuel_heat = heat_capacity.groupby([country, fuel]).sum()
    fuel_cap = cap.reindex(fuel_heat.index).fillna(0) if not cap.empty else fuel_heat * 0
    fuel_share = (fuel_cap / fuel_heat).clip(upper=1)
    share[with_data] = [
        fuel_share.get((c, f), 0.0) for c, f in zip(country[with_data], fuel[with_data])
    ]

    dh = n.buses.index[n.buses.carrier == "urban central heat"]
    loads = n.loads[n.loads.bus.isin(dh)]
    demand = n.loads_t.p_set.reindex(columns=loads.index).fillna(loads.p_set)
    peak = demand.T.groupby(loads.bus).sum().T.max()
    peak.index = peak.index.str.replace(" urban central heat", "")
    biomass_heat = (df_agg.loc[biomass, "Capacity"] * heat_per_el).groupby(
        df_agg.loc[biomass, "bus"]
    ).sum()
    room = (peak - biomass_heat.reindex(peak.index).fillna(0)).clip(lower=0)
    rest = chp[~with_data]
    bus = df_agg.loc[rest, "bus"]
    share[rest] = (
        (room / heat_capacity[rest].groupby(bus).sum()).clip(upper=1).reindex(bus).fillna(0).values
    )

    part = df_agg.loc[chp].copy()
    part["Capacity"] *= share
    part["Fueltype"] = "urban central " + fuel + " CHP"
    part.index = part.index.astype(str) + " CHP"
    df_agg.loc[chp, "Capacity"] *= 1 - share
    df_agg = pd.concat([df_agg[df_agg.Capacity > 0], part[part.Capacity > 0]])
    logger.info(
        "Existing CHPs: "
        + ", ".join(
            f"{k} {v / 1e3:.1f} GW_el"
            for k, v in part.groupby("Fueltype").Capacity.sum().items()
        )
        + f" for district heating; {heat_capacity.mul(share).sum() / 1e3:.1f} GW heat"
    )
    return df_agg


# heat-only plants of district heating: Eurostat fuel -> (carrier, cost data
# entry for efficiency, lifetime and VOM, fuel carrier); gas boilers and air
# heat pumps copy the node's new extendable asset (efficiency, COP profile)
HEAT_ONLY = {
    "gas": ("urban central gas boiler", "central gas boiler", "gas"),
    "oil": ("urban central oil boiler", "decentral oil boiler", "oil"),
    "coal": ("urban central coal boiler", "central gas boiler", "coal"),
    "lignite": ("urban central lignite boiler", "central gas boiler", "lignite"),
    "biomass": ("urban central solid biomass boiler", "biomass boiler", "biomass"),
    "heat_pump": ("urban central air heat pump", "central air-sourced heat pump", None),
}
SOLID_FUEL_BOILER_EFFICIENCY = 0.85  # coal and lignite heat-only boilers


def add_existing_heat_only_plants(
    n: pypsa.Network,
    statistics: pd.DataFrame,
    costs: pd.DataFrame,
    spatial: SimpleNamespace,
    baseyear: int,
    full_load_hours: float,
) -> None:
    """
    Existing heat-only plants of district heating from the heat-only production
    per country and fuel of the latest year of ``statistics`` (Eurostat; waste
    and other sources are not covered here).

    Heat capacity = production / full_load_hours at the urban central heat
    bus, split over a country's nodes by their district-heat demand. The age
    is unknown: the plants get half of their lifetime left (build year
    baseyear - lifetime / 2), as the residual gas plants.
    """
    data = latest_statistics(statistics)
    data = data[data.item == "heat_only"].set_index(["country", "fuel"]).twh
    dh = n.buses[n.buses.carrier == "urban central heat"]
    loads = n.loads[n.loads.bus.isin(dh.index)]
    demand = (
        n.loads_t.p_set.reindex(columns=loads.index)
        .fillna(loads.p_set)
        .mul(n.snapshot_weightings.generators, axis=0)
        .sum()
        .groupby(loads.bus)
        .sum()
    )
    node = dh.location
    country = node.str[:2]
    node_share = demand.reindex(dh.index).fillna(0) / demand.groupby(country).transform("sum")
    added = {}
    for fuel, (carrier, key, fuel_carrier) in HEAT_ONLY.items():
        twh = country.map(data.xs(fuel, level="fuel")) if fuel in data.index.get_level_values("fuel") else None
        if twh is None:
            continue
        heat = (twh * node_share * 1e6 / full_load_hours).fillna(0)  # MW heat
        heat = heat[heat > 1]
        if heat.empty:
            continue
        lifetime = float(costs.at[key, "lifetime"])
        build_year = int(baseyear - lifetime / 2)
        names = node[heat.index] + f" {carrier}-{build_year}"
        if fuel in ["gas", "heat_pump"]:
            # copy the node's new extendable asset with its profiles; heat pumps
            # run from the heat bus (bus0, p_nom in heat, efficiency 1/COP)
            new = n.links.index[(n.links.carrier == carrier) & n.links.p_nom_extendable]
            heat_side = "bus0" if fuel == "heat_pump" else "bus1"
            src = pd.Series(new, index=n.links.loc[new, heat_side]).reindex(heat.index).dropna()
            dyn = n.links_t.efficiency
            eff = pd.Series(
                [dyn[s].mean() if s in dyn.columns else n.links.at[s, "efficiency"] for s in src],
                index=src.index,
            )
            static = n.links.loc[src.values].drop(
                columns=["p_nom", "p_nom_extendable", "build_year", "lifetime"]
            )
            p_nom = heat[src.index] if fuel == "heat_pump" else heat[src.index] / eff
            n.add(
                "Link",
                names[src.index].values,
                **{k: static[k].values for k in static.columns},
                p_nom=p_nom.values,
                p_nom_extendable=False,
                build_year=build_year,
                lifetime=lifetime,
            )
            for attr, df in n.links_t.items():
                for s, name in zip(src, names[src.index]):
                    if s in df.columns and not df.empty:
                        df[name] = df[s].values
            heat = heat[src.index]
        else:
            if carrier not in n.carriers.index:
                n.add("Carrier", carrier)
            eff = (
                SOLID_FUEL_BOILER_EFFICIENCY
                if fuel in ["coal", "lignite"]
                else float(costs.at[key, "efficiency"])
            )
            fuel_nodes = vars(spatial)[fuel_carrier].nodes
            fuel_bus = (
                [fuel_nodes[0]] * len(heat)
                if len(fuel_nodes) == 1
                else (node[heat.index] + f" {fuel_carrier}").values
            )
            n.add(
                "Link",
                names.values,
                bus0=fuel_bus,
                bus1=heat.index,
                bus2="co2 atmosphere",
                carrier=carrier,
                p_nom=(heat / eff).values,
                efficiency=eff,
                efficiency2=0.0
                if fuel == "biomass"
                else costs.at[fuel_carrier, "CO2 intensity"],
                marginal_cost=eff * costs.at[key, "VOM"],
                build_year=build_year,
                lifetime=lifetime,
            )
        added[fuel] = heat.sum() / 1e3
    logger.info(
        "Existing heat-only district heating plants (GW heat): "
        + ", ".join(f"{k} {v:.1f}" for k, v in added.items())
    )


def read_district_heat_statistics(
    path: str | None, separate_biogas: bool
) -> pd.DataFrame | None:
    """
    District heating statistics (scripts/retrieve_eurostat_district_heat.py).

    Biogas plants are a fuel of their own in the file. Without the existing
    biogas fleet (``separate_biogas`` False) they count as biomass, as in
    Eurostat's bioenergy; with it, their heat comes from the biogas CHPs of
    add_existing_biogas_plants and must not cap or size solid biomass plants.
    """
    if not path:
        return None
    statistics = pd.read_csv(path, comment="#")
    if not separate_biogas:
        statistics["fuel"] = statistics.fuel.replace({"biogas": "biomass"})
        statistics = statistics.groupby(
            ["country", "item", "fuel", "year"], as_index=False
        ).twh.sum()
    return statistics


# Eurostat energy balance (nrg_bal_c) rows of biogas (R5300) used to split the
# existing biogas use: power and CHP plants vs. everything that the model
# serves through upgrading to the gas grid (blended into natural gas, final
# consumption, energy sector own use)
BIOGAS_PLANT_INPUT = "TI_EHG_E"
BIOGAS_GAS_USES = ["TI_BNG_E", "FC_E", "NRG_E"]


def add_existing_biogas_plants(
    n: pypsa.Network,
    balances: pd.DataFrame,
    biomass_potentials: pd.DataFrame,
    costs: pd.DataFrame,
    spatial: SimpleNamespace,
    baseyear: int,
    full_load_hours: float,
) -> None:
    """
    Existing biogas plants for today's biogas production.

    The base year's unsustainable biogas (``biomass_potentials``, a share of
    today's use) must be used in full (e_sum_min), but PyPSA-Eur has no
    existing plant that can take it: its only outlet is the extendable
    "biogas to gas" upgrading. The existing plants are sized for the full
    production of the country (Eurostat ``balances``, latest year with
    production up to the base year), spread over its nodes like the
    unsustainable biogas; the forced share fits, sustainable biogas can use
    the rest. Per country, that production is split by its use:

    - biogas CHP (new carrier, existing plants only): biogas -> electricity
      at the node (efficiency = gross electricity / plant input) and heat
      sold to the node's urban central heat (gross heat / plant input); unsold
      heat is lost, as in the statistics. No CO2: biogenic, as biogas upgrading.
    - existing biogas upgrading for the rest (biomethane, direct use, own
      use), a copy of the extendable "biogas to gas" link.

    Capacity (biogas input) = annual production / full_load_hours. The age is
    unknown: half of the lifetime left (build year baseyear - lifetime / 2).
    """
    bal = balances[(balances.siec == "R5300") & (balances.year <= baseyear)]
    # latest year with production, as build_biomass_potentials (GB: 2019)
    produced = bal[(bal.nrg_bal == "PPRD") & (bal.value > 0)]
    bal = bal[bal.year == bal.country.map(produced.groupby("country").year.max())]
    bal = bal.pivot_table(index="country", columns="nrg_bal", values="value")
    bal = bal.reindex(
        columns=["PPRD", BIOGAS_PLANT_INPUT, "GEP", "GHP"] + BIOGAS_GAS_USES
    ).fillna(0)
    plant_input = bal[BIOGAS_PLANT_INPUT]
    use = plant_input + bal[BIOGAS_GAS_USES].sum(axis=1)
    plant_share = (plant_input / use).where(use > 0, 0.0)
    eff_el = (bal.GEP / plant_input).where(plant_input > 0, 0.0)
    eff_heat = (bal.GHP / plant_input).where(plant_input > 0, 0.0)

    forced = biomass_potentials["unsustainable biogas"]  # MWh/a per node
    forced = forced[forced > 0]
    if forced.empty:
        return
    nodes = forced.index
    country = nodes.str[:2]
    node_share = forced / forced.groupby(country).transform("sum")
    biogas = node_share * country.map(bal.PPRD).fillna(0).values * 1e6  # MWh/a
    biogas_bus = pd.Series(
        spatial.gas.biogas[0]
        if len(spatial.gas.biogas) == 1
        else (nodes + " biogas").values,
        index=nodes,
    )
    lifetime = float(costs.at["biogas", "lifetime"])
    build_year = int(baseyear - lifetime / 2)

    plant = biogas * country.map(plant_share).fillna(0).values / full_load_hours
    plant = plant[plant > 1]
    if not plant.empty:
        carrier = "biogas CHP"
        if carrier not in n.carriers.index:
            n.add("Carrier", carrier)
        heat_bus = plant.index + " urban central heat"
        has_heat = heat_bus.isin(n.buses.index)
        key = "central gas CHP"  # engine VOM per MWh electricity
        el = plant.index.str[:2].map(eff_el).values
        n.add(
            "Link",
            plant.index + f" {carrier}-{build_year}",
            bus0=biogas_bus[plant.index].values,
            bus1=plant.index,
            bus2=np.where(has_heat, heat_bus, ""),
            carrier=carrier,
            p_nom=plant.values,
            efficiency=el,
            efficiency2=np.where(
                has_heat, plant.index.str[:2].map(eff_heat).values, 0.0
            ),
            marginal_cost=el * costs.at[key, "VOM"],
            build_year=build_year,
            lifetime=lifetime,
        )

    gas_use = biogas * (1 - country.map(plant_share).fillna(0).values) / full_load_hours
    # copy the extendable upgrading link that serves each node's biogas bus
    new = n.links.index[(n.links.carrier == "biogas to gas") & n.links.p_nom_extendable]
    src = pd.Series(new, index=n.links.loc[new, "bus0"])
    src = biogas_bus.map(src)
    upgrading = gas_use.groupby(src).sum()
    upgrading = upgrading[upgrading > 1]
    if not upgrading.empty:
        static = n.links.loc[upgrading.index].drop(
            columns=["p_nom", "p_nom_extendable", "build_year", "lifetime"]
        )
        n.add(
            "Link",
            upgrading.index.str.removesuffix(f"-{baseyear}") + f"-{build_year}",
            **{k: static[k].values for k in static.columns},
            p_nom=upgrading.values,
            p_nom_extendable=False,
            build_year=build_year,
            lifetime=lifetime,
        )
    logger.info(
        f"Existing biogas plants for today's {biogas.sum() / 1e6:.1f} TWh/a "
        f"(forced {forced.sum() / 1e6:.1f}): CHP "
        f"{plant.sum() * full_load_hours / 1e6:.1f} TWh/a "
        f"({plant.sum() / 1e3:.1f} GW input), upgrading "
        f"{upgrading.sum() * full_load_hours / 1e6:.1f} TWh/a "
        f"({upgrading.sum() / 1e3:.1f} GW input), build year {build_year}"
    )


SOLID_BIOFUELS = "R5110-5150_W6000RI"  # Eurostat primary solid biofuels


def add_existing_biomass_power(
    n: pypsa.Network,
    balances: pd.DataFrame,
    costs: pd.DataFrame,
    spatial: SimpleNamespace,
    baseyear: int,
    full_load_hours: float,
    efficiency: float,
    chp_full_load_hours: float,
) -> None:
    """
    Existing solid-biomass power-only plants for the solid-biomass electricity
    of the Eurostat energy balance that the existing district-heating biomass
    CHPs do not produce.

    Per country (latest year with production up to the base year): gross
    electricity from primary solid biofuels (GEP: power and CHP plants, main
    activity and autoproducers) minus the electricity of the existing
    "urban central solid biomass CHP" links at ``chp_full_load_hours``. The
    rest becomes power-only plants (new carrier "solid biomass power", existing
    only): electric capacity = rest / ``full_load_hours``, electric efficiency
    ``efficiency``, no CO2 (biogenic, as the CHPs), lifetime of the cost entry
    "biomass" with half of it left. Industrial autoproducer CHPs are part of
    it; their process heat is not modelled. A country's nodes split it by
    their electricity demand.
    """
    bal = balances[(balances.siec == SOLID_BIOFUELS) & (balances.nrg_bal == "GEP")]
    bal = bal[(bal.year <= baseyear) & (bal.value > 0)]
    gep = bal[bal.year == bal.groupby("country").year.transform("max")]
    gep = gep.set_index("country").value * 1e6  # MWh/a
    ac = n.buses.index[n.buses.carrier == "AC"]
    gep = gep[gep.index.isin(ac.str[:2])]  # model countries (no EU aggregates)

    chp = n.links[
        (n.links.carrier == "urban central solid biomass CHP") & ~n.links.p_nom_extendable
    ]
    chp_el = (chp.p_nom * chp.efficiency * chp_full_load_hours).groupby(chp.bus1.str[:2]).sum()
    rest = (gep - chp_el.reindex(gep.index).fillna(0)).clip(lower=0)

    loads = n.loads[n.loads.bus.isin(ac)]
    demand = (
        n.loads_t.p_set.reindex(columns=loads.index).fillna(loads.p_set).sum().groupby(loads.bus).sum()
    ).reindex(ac).fillna(0)
    country = pd.Series(ac.str[:2], index=ac)
    nodes_per_country = country.map(country.value_counts())
    share = (demand / demand.groupby(country).transform("sum")).fillna(1 / nodes_per_country)
    p_el = country.map(rest).fillna(0) * share / full_load_hours  # MW el
    p_el = p_el[p_el > 1]
    if p_el.empty:
        return

    carrier = "solid biomass power"
    if carrier not in n.carriers.index:
        n.add("Carrier", carrier)
    lifetime = float(costs.at["biomass", "lifetime"])
    build_year = int(baseyear - lifetime / 2)
    fuel_nodes = spatial.biomass.nodes
    n.add(
        "Link",
        p_el.index + f" {carrier}-{build_year}",
        bus0=[fuel_nodes[0]] * len(p_el)
        if len(fuel_nodes) == 1
        else (p_el.index + " solid biomass").values,
        bus1=p_el.index,
        carrier=carrier,
        p_nom=(p_el / efficiency).values,  # biomass input
        efficiency=efficiency,
        marginal_cost=efficiency * costs.at["biomass", "VOM"],
        build_year=build_year,
        lifetime=lifetime,
    )
    logger.info(
        f"Existing solid biomass power-only plants: {p_el.sum() / 1e3:.1f} GW el for "
        f"{rest.sum() / 1e6:.1f} TWh/a (Eurostat {gep.sum() / 1e6:.1f} TWh/a minus "
        f"district-heating CHP {chp_el.sum() / 1e6:.1f} TWh/a), build year {build_year}"
    )


def existing_plant_efficiency(df_agg: pd.DataFrame) -> pd.Series:
    """
    Electric efficiency of each existing conventional plant: the power plant
    list's value where plausible (EFFICIENCY_BOUNDS), otherwise the
    capacity-weighted mean of the same fuel and vintage (built before or from
    2000; the list's values are too sparse for finer steps and mostly of
    modern units), otherwise of the same fuel. NaN for other fuel types (they
    keep the cost data).
    """
    fuel = df_agg.Fueltype
    eff = pd.to_numeric(df_agg.get("Efficiency"), errors="coerce")
    eff = eff.where(fuel.isin(EFFICIENCY_BOUNDS))
    for f, (lo, hi) in EFFICIENCY_BOUNDS.items():
        eff = eff.mask((fuel == f) & ~eff.between(lo, hi))
    known = eff.notna()
    weighted = (eff * df_agg.Capacity).where(known)
    capacity = df_agg.Capacity.where(known)
    vintage = df_agg.DateIn >= 2000
    for keys in [[fuel, vintage], [fuel]]:
        mean = weighted.groupby(keys).transform("sum") / capacity.groupby(keys).transform("sum")
        eff = eff.fillna(mean.where(fuel.isin(EFFICIENCY_BOUNDS)))
    return eff


def calibrate_existing_gas(
    df_agg: pd.DataFrame,
    reference: pd.DataFrame,
    n: pypsa.Network,
    baseyear: int,
    lifetime: float,
) -> pd.DataFrame:
    """
    Match the existing CCGT/OCGT capacity per country to a reference statistic.

    The power plant list misses part of the gas fleet (small and CHP units),
    and its age-based retirement removes plants still in operation. Per
    country of ``reference`` (columns country, gas_mw: capacity installed in
    the base year), the gas plants in ``df_agg`` (already without the plants
    retired before the base year) are matched to the reference:

    - shortfall: residual plants are added, split into CCGT/OCGT like the
      listed plants of the country (CCGT if there are none), at the bus of the
      listed gas plants (the country's first AC bus if there are none). Their
      age is unknown: they get the mean age of an evenly aged fleet, half the
      ``lifetime`` (start baseyear - lifetime / 2), so they retire together
      after the remaining half (baseyear + lifetime / 2)
    - surplus: the oldest listed plants are removed (the last one in part)
    """
    df_agg = df_agg.copy()
    gas = df_agg.Fueltype.isin(GAS_FUELTYPES)
    ac = n.buses[n.buses.carrier == "AC"]
    residual = []
    for row in reference.itertuples():
        country, target = row.country, float(row.gas_mw)
        plants = df_agg[gas & (df_agg.Country == country)]
        listed = plants.Capacity.sum()
        gap = target - listed
        if gap > 0:
            if plants.empty:
                buses = ac.index[ac.country == country]
                if buses.empty:
                    logger.warning(f"Gas calibration: no AC bus in {country}, skipped")
                    continue
                bus_share = pd.Series(1.0, index=buses[:1])
                fuel_share = pd.Series({"CCGT": 1.0})
            else:
                bus_share = plants.groupby("bus").Capacity.sum() / listed
                fuel_share = plants.groupby("Fueltype").Capacity.sum() / listed
            for bus, b_share in bus_share.items():
                for fuel, f_share in fuel_share.items():
                    residual.append(
                        {
                            "Name": f"residual gas {country}",
                            "Fueltype": fuel,
                            "Technology": fuel,
                            "Country": country,
                            "Capacity": gap * b_share * f_share,
                            "DateIn": baseyear - lifetime / 2,
                            "DateOut": baseyear + lifetime / 2,
                            "bus": bus,
                            "resource_class": 0,
                        }
                    )
        elif gap < 0:
            surplus = -gap
            for idx in plants.sort_values("DateIn").index:
                if surplus <= 0:
                    break
                cut = min(surplus, df_agg.at[idx, "Capacity"])
                df_agg.at[idx, "Capacity"] -= cut
                surplus -= cut
            df_agg.drop(
                df_agg.index[gas & (df_agg.Country == country) & (df_agg.Capacity <= 0)],
                inplace=True,
            )
            gas = df_agg.Fueltype.isin(GAS_FUELTYPES)
        logger.info(
            f"Gas calibration {country}: list {listed / 1e3:.1f} GW, "
            f"reference {target / 1e3:.1f} GW ({gap / 1e3:+.1f} GW)"
        )
    if residual:
        residual = pd.DataFrame(residual)
        residual.index = [f"residual gas {i}" for i in range(len(residual))]
        df_agg = pd.concat([df_agg, residual])
    gas = df_agg.Fueltype.isin(GAS_FUELTYPES)
    missing = sorted(set(df_agg.Country[gas].dropna()) - set(reference.country))
    if missing:
        logger.info(f"Gas calibration: no reference for {missing}, left as listed")
    return df_agg


def nuclear_fleet_vintages(fleet: pd.DataFrame) -> pd.DataFrame:
    """
    Nuclear vintages (country, build_year, end_year, capacity_mw) of a fleet table.

    A reactor runs in the periods p with start_year <= p <= end_year (first and
    last full year of operation): build_year is the start year rounded up to a
    multiple of 5 (the 5-year power grouping bins for existing plants, the
    first planning period for new ones), independent of the horizon, so the
    vintage names stay the same in every horizon and rolling window.
    """
    fleet = fleet.copy()
    fleet["build_year"] = 5 * np.ceil(fleet.start_year / 5).astype(int)
    fleet = fleet[fleet.end_year >= fleet.build_year]
    return (
        fleet.groupby(["country", "build_year", "end_year"], as_index=False)
        .capacity_mw.sum()
        .astype({"build_year": int, "end_year": int})
    )


def apply_nuclear_fleet(
    n: pypsa.Network,
    fleet_file: str,
    current_horizon: int,
) -> None:
    """
    Replace the nuclear generators of add_electricity by a policy fleet.

    add_electricity adds one nuclear generator per bus with the capacity of the
    power plant list, no build year and an unlimited lifetime, so the fleet
    never retires (add_brownfield drops unlimited assets of the previous
    horizon, and every horizon adds them again). They are removed here in every
    horizon and serve as template (marginal cost, availability) for the fleet
    vintages of ``fleet_file`` (see nuclear_fleet_vintages): generators
    "<bus> nuclear <end_year>-<build_year>", fixed, with lifetime
    end_year - build_year + 1. Vintages built by the current horizon and not
    retired before it are added unless already present (carried over by the
    brownfield of a previous horizon or window). A country's capacity is split
    over its template buses like the list capacity.
    """
    gens = n.generators
    base = gens.index[
        (gens.carrier == "nuclear") & (gens.build_year == 0) & np.isinf(gens.lifetime)
    ]
    template = gens.loc[base]
    p_max_pu = n.generators_t.p_max_pu.reindex(columns=base).dropna(axis=1, how="all")
    n.remove("Generator", base)

    fleet = pd.read_csv(fleet_file, comment="#")
    vintages = nuclear_fleet_vintages(fleet)
    vintages = vintages[
        (vintages.build_year <= current_horizon) & (vintages.end_year >= current_horizon)
    ]
    if template.empty:
        if not vintages.empty:
            logger.warning("Nuclear fleet: no nuclear generator as template, skipped")
        return

    country = template.bus.map(n.buses.country)
    ac = n.buses[n.buses.carrier == "AC"]
    added = 0.0
    for v in vintages.itertuples():
        tmpl = template[country == v.country]
        if tmpl.empty:
            buses = ac.index[ac.country == v.country]
            if buses.empty:
                logger.warning(f"Nuclear fleet: {v.country} not in the network, skipped")
                continue
            # no nuclear today: attributes of another country's generator
            tmpl = template.iloc[[0]].assign(bus=buses[0], p_nom=1.0)
        share = tmpl.p_nom / tmpl.p_nom.sum()
        names = tmpl.bus + f" nuclear {v.end_year}-{v.build_year}"
        new = names.index[~names.isin(n.generators.index)]
        if new.empty:
            continue
        static = tmpl.loc[new].drop(
            columns=["p_nom", "p_nom_extendable", "build_year", "lifetime"]
        )
        n.add(
            "Generator",
            names[new].values,
            **{k: static[k].values for k in static.columns},
            p_nom=(v.capacity_mw * share[new]).values,
            p_nom_extendable=False,
            build_year=v.build_year,
            lifetime=float(v.end_year - v.build_year + 1),
        )
        for old, name in zip(new, names[new]):
            if old in p_max_pu.columns:
                n.generators_t.p_max_pu[name] = p_max_pu[old].values
        added += v.capacity_mw
    logger.info(
        f"Nuclear fleet: replaced {template.p_nom.sum() / 1e3:.1f} GW without "
        f"retirement; added {added / 1e3:.1f} GW of vintages for {current_horizon}"
    )


def add_power_capacities_installed_before_baseyear(
    n: pypsa.Network,
    costs: pd.DataFrame,
    grouping_years: list[int],
    baseyear: int,
    powerplants_file: str,
    countries: list[str],
    capacity_threshold: float,
    lifetime_values: dict[str, float],
    renewable_carriers: list[str],
    spatial: SimpleNamespace,
    solar_rooftop_ratio: float = 0.5,
    gas_calibration: str | None = None,
    skip_nuclear: bool = False,
    plant_efficiencies: bool = False,
    existing_chp: bool = False,
    district_heat_statistics: pd.DataFrame | None = None,
    renewable_baseyear_share: float = 1.0,
    chp_full_load_hours: float = 4000,
) -> None:
    """
    Add power generation capacities installed before base year.

    Parameters
    ----------
    n : pypsa.Network
        Network to modify
    costs : pd.DataFrame
        Technology costs
    grouping_years : list
        Intervals to group existing capacities
    baseyear : int
        Base year for analysis
    powerplants_file : str
        Path to powerplants CSV file
    countries : list
        List of countries to consider
    capacity_threshold : float
        Minimum capacity threshold
    lifetime_values : dict
        Default values for missing data
    renewable_carriers: list
        List of renewable carriers in the network
    spatial: SimpleNamespace
        Container of spatial data
    solar_rooftop_ratio: float
        Ratio of solar capacity to assign to rooftop vs utility-scale (between 0 and 1)
    gas_calibration: str, optional
        CSV with the base-year gas capacity per country (see
        calibrate_existing_gas)
    skip_nuclear: bool
        Leave out nuclear plants (added as generators by apply_nuclear_fleet)
    plant_efficiencies: bool
        Existing gas, coal, lignite and oil plants get the efficiency of the
        power plant list (existing_plant_efficiency) instead of the cost data
    existing_chp: bool
        Fossil CHPs of the power plant list supply district heat
        (split_existing_chp)
    district_heat_statistics: pd.DataFrame, optional
        District heating statistics (Eurostat, read_district_heat_statistics);
        its CHP heat per country and fuel caps the CHPs
    chp_full_load_hours: float
        Full-load hours converting that heat into heat capacity
    """
    logger.debug(f"Adding power capacities installed before {baseyear}")

    df_agg = pd.read_csv(powerplants_file, index_col=0)

    rename_fuel = {
        "Hard Coal": "coal",
        "Lignite": "lignite",
        "Nuclear": "nuclear",
        "Oil": "oil",
        "OCGT": "OCGT",
        "CCGT": "CCGT",
        "Bioenergy": "urban central solid biomass CHP",
    }

    # Replace Fueltype "Natural Gas" with the respective technology (OCGT or CCGT)
    df_agg.loc[df_agg["Fueltype"] == "Natural Gas", "Fueltype"] = df_agg.loc[
        df_agg["Fueltype"] == "Natural Gas", "Technology"
    ]

    fueltype_to_drop = [
        "Hydro",
        "Wind",
        "Solar",
        "Geothermal",
        "Waste",
        "Other",
        "CCGT, Thermal",
        "Battery",
        "Heat Storage",
    ]

    technology_to_drop = ["Pv", "Storage Technologies"]

    # drop unused fueltypes and technologies
    df_agg.drop(df_agg.index[df_agg.Fueltype.isin(fueltype_to_drop)], inplace=True)
    df_agg.drop(df_agg.index[df_agg.Technology.isin(technology_to_drop)], inplace=True)
    df_agg.Fueltype = df_agg.Fueltype.map(rename_fuel)
    if skip_nuclear:
        df_agg.drop(df_agg.index[df_agg.Fueltype == "nuclear"], inplace=True)

    # Fill missing DateIn
    df_agg["DateIn"] = df_agg.groupby("Fueltype")["DateIn"].transform(
        lambda x: x.fillna(x.mean() // 1)
    )
    df_agg.dropna(subset="DateIn", inplace=True)

    # Estimate missing DateOut
    df_agg["DateOut"] = df_agg.DateOut.combine_first(
        df_agg.DateIn + df_agg.Fueltype.map(costs.lifetime).fillna(30)
    )

    # include renewables in df_agg
    add_existing_renewables(
        df_agg=df_agg,
        costs=costs,
        n=n,
        countries=countries,
        renewable_carriers=renewable_carriers,
        baseyear=baseyear,
        baseyear_share=renewable_baseyear_share,
    )
    # drop assets which are already phased out / decommissioned
    phased_out = df_agg[df_agg["DateOut"] < baseyear].index
    df_agg.drop(phased_out, inplace=True)

    if gas_calibration:
        df_agg = calibrate_existing_gas(
            df_agg,
            pd.read_csv(gas_calibration, comment="#"),
            n,
            baseyear,
            float(costs.at["CCGT", "lifetime"]),
        )

    if plant_efficiencies:
        df_agg["eff_el"] = existing_plant_efficiency(df_agg)
    if existing_chp:
        df_agg = split_existing_chp(
            df_agg,
            n,
            costs,
            district_heat_statistics,
            chp_full_load_hours,
        )

    newer_assets = (df_agg.DateIn > max(grouping_years)).sum()
    if newer_assets:
        logger.warning(
            f"There are {newer_assets} assets with build year "
            f"after last power grouping year {max(grouping_years)}. "
            "These assets are dropped and not considered."
            "Consider to redefine the grouping years to keep them."
        )
        to_drop = df_agg[df_agg.DateIn > max(grouping_years)].index
        df_agg.drop(to_drop, inplace=True)

    df_agg["grouping_year"] = pd.cut(
        df_agg.DateIn,
        bins=grouping_years,
        labels=grouping_years[1:],
        right=True,
        include_lowest=True,
    ).astype(int)

    # calculate (adjusted) remaining lifetime before phase-out (+1 because assuming
    # phase out date at the end of the year)
    df_agg["lifetime"] = df_agg.DateOut - df_agg["grouping_year"] + 1

    df = df_agg.pivot_table(
        index=["grouping_year", "Fueltype", "resource_class"],
        columns="bus",
        values="Capacity",
        aggfunc="sum",
    )

    has_solar_rooftop = (n.generators.carrier == "solar rooftop").any()
    if solar_rooftop_ratio != 0 and has_solar_rooftop:
        mask = df.index.get_level_values("Fueltype") == "solar"
        solar = df.loc[mask] * (1 - solar_rooftop_ratio)
        solar_rooftop = df.loc[mask] * solar_rooftop_ratio
        rest = df.loc[~mask]

        # Rename column of MultiIndex to add "solar rooftop" as Fueltype
        pos = solar_rooftop.index.names.index("Fueltype")
        arrays = [
            solar_rooftop.index.get_level_values(n) for n in solar_rooftop.index.names
        ]
        arrays[pos] = ["solar rooftop"] * len(solar_rooftop)
        solar_rooftop.index = pd.MultiIndex.from_arrays(
            arrays, names=solar_rooftop.index.names
        )

        df = pd.concat([rest, solar, solar_rooftop]).sort_index()

    lifetime = df_agg.pivot_table(
        index=["grouping_year", "Fueltype", "resource_class"],
        columns="bus",
        values="lifetime",
        aggfunc="mean",  # currently taken mean for clustering lifetimes
    )

    # capacity-weighted electric efficiency of each existing group
    efficiency = None
    if plant_efficiencies:
        df_agg["eff_x_cap"] = df_agg.eff_el * df_agg.Capacity
        keys = dict(index=["grouping_year", "Fueltype", "resource_class"], columns="bus", aggfunc="sum")
        efficiency = df_agg.pivot_table(values="eff_x_cap", **keys) / df_agg[
            df_agg.eff_x_cap.notna()
        ].pivot_table(values="Capacity", **keys)

    carrier = {
        "OCGT": "gas",
        "CCGT": "gas",
        "coal": "coal",
        "oil": "oil",
        "lignite": "lignite",
        "nuclear": "uranium",
        "urban central solid biomass CHP": "biomass",
        **CHP_GENERATORS,
    }

    cost_key_dict = {
        "solar": "solar",
        "solar rooftop": "solar-rooftop",
        "onwind": "onwind",
        "offwind-ac": "offwind",
    }

    for grouping_year, generator, resource_class in df.index:
        # capacity is the capacity in MW at each node for this
        capacity = df.loc[grouping_year, generator, resource_class]
        capacity = capacity[~capacity.isna()]
        capacity = capacity[capacity > capacity_threshold]
        suffix = "-ac" if generator == "offwind" else ""
        name_suffix = f" {generator}{suffix}-{grouping_year}"
        asset_i = capacity.index + name_suffix
        if generator in ["solar", "solar rooftop", "onwind", "offwind-ac"]:
            asset_i = capacity.index + " " + resource_class + name_suffix
            name_suffix = " " + resource_class + name_suffix
            cost_key = cost_key_dict[generator]
            # to consider electricity grid connection costs or a split between
            # solar utility and rooftop as well, rather take cost assumptions
            # from existing network than from the cost database
            capital_cost = n.generators.loc[
                n.generators.carrier == generator + suffix, "capital_cost"
            ].mean()
            marginal_cost = n.generators.loc[
                n.generators.carrier == generator + suffix, "marginal_cost"
            ].mean()
            # check if assets are already in network (e.g. for 2020)
            already_build = n.generators.index.intersection(asset_i)
            new_build = asset_i.difference(n.generators.index)

            # this is for the year 2020
            if not already_build.empty:
                n.generators.loc[already_build, "p_nom"] = n.generators.loc[
                    already_build, "p_nom_min"
                ] = capacity.loc[already_build.str.replace(name_suffix, "")].values
            new_capacity = capacity.loc[new_build.str.replace(name_suffix, "")]

            name_suffix_by = f" {resource_class} {generator}{suffix}-{baseyear}"
            p_max_pu = n.generators_t.p_max_pu[capacity.index + name_suffix_by]

            if not new_build.empty:
                n.add(
                    "Generator",
                    new_capacity.index,
                    suffix=name_suffix,
                    bus=n.generators.bus[p_max_pu.columns].values,
                    carrier=generator,
                    p_nom=new_capacity,
                    marginal_cost=marginal_cost,
                    capital_cost=capital_cost,
                    efficiency=costs.at[cost_key, "efficiency"],
                    p_max_pu=p_max_pu.values,
                    build_year=grouping_year,
                    lifetime=costs.at[cost_key, "lifetime"],
                )

        else:
            bus0 = vars(spatial)[carrier[generator]].nodes
            if "EU" not in vars(spatial)[carrier[generator]].locations:
                bus0 = bus0.intersection(capacity.index + " " + carrier[generator])

            # check for missing bus
            missing_bus = pd.Index(bus0).difference(n.buses.index)
            if not missing_bus.empty:
                logger.info(f"add buses {missing_bus}")
                spatial_carrier = vars(spatial)[carrier[generator]]
                locations = pd.Series(
                    list(spatial_carrier.locations), index=list(spatial_carrier.nodes)
                )
                n.add(
                    "Bus",
                    missing_bus,
                    carrier=generator,
                    location=locations[missing_bus].values,
                    unit="MWh_el",
                )

            already_build = n.links.index.intersection(asset_i)
            new_build = asset_i.difference(n.links.index)
            lifetime_assets = lifetime.loc[
                grouping_year, generator, resource_class
            ].dropna()

            # this is for the year 2020
            if not already_build.empty:
                # p_nom is on bus0 (fuel input): MW_el / efficiency, as for new_build
                key = (
                    "central solid biomass CHP"
                    if generator == "urban central solid biomass CHP"
                    else CHP_COST_KEY[CHP_GENERATORS[generator]]
                    if generator in CHP_GENERATORS
                    else generator
                )
                n.links.loc[already_build, "p_nom_min"] = (
                    capacity.loc[already_build.str.replace(name_suffix, "")].values
                    / costs.at[key, "efficiency"]
                )

            if not new_build.empty:
                new_capacity = capacity.loc[new_build.str.replace(name_suffix, "")]

                if generator in CHP_GENERATORS:
                    fuel = CHP_GENERATORS[generator]
                    key = CHP_COST_KEY[fuel]
                    eff = pd.Series(costs.at[key, "efficiency"], new_capacity.index)
                    if efficiency is not None:
                        group = efficiency.loc[grouping_year, generator, resource_class]
                        eff = group.reindex(new_capacity.index).fillna(eff)
                    n.add(
                        "Link",
                        new_capacity.index,
                        suffix=name_suffix,
                        bus0=bus0,
                        bus1=new_capacity.index,
                        bus2=new_capacity.index + " urban central heat",
                        bus3="co2 atmosphere",
                        carrier=generator,
                        marginal_cost=eff * costs.at[key, "VOM"],  # NB: VOM is per MWel
                        capital_cost=eff * costs.at[key, "capital_cost"],
                        p_nom=new_capacity / eff,
                        efficiency=eff,
                        efficiency2=chp_heat_efficiency(eff, fuel, costs),
                        efficiency3=costs.at[fuel, "CO2 intensity"],
                        build_year=grouping_year,
                        lifetime=lifetime_assets.loc[new_capacity.index],
                    )
                elif generator != "urban central solid biomass CHP":
                    eff = pd.Series(costs.at[generator, "efficiency"], new_capacity.index)
                    if efficiency is not None and generator in EFFICIENCY_BOUNDS:
                        group = efficiency.loc[grouping_year, generator, resource_class]
                        eff = group.reindex(new_capacity.index).fillna(eff)
                    n.add(
                        "Link",
                        new_capacity.index,
                        suffix=name_suffix,
                        bus0=bus0,
                        bus1=new_capacity.index,
                        bus2="co2 atmosphere",
                        carrier=generator,
                        marginal_cost=eff * costs.at[generator, "VOM"],  # NB: VOM is per MWel
                        capital_cost=eff
                        * costs.at[generator, "capital_cost"],  # NB: fixed cost is per MWel
                        p_nom=new_capacity / eff,
                        efficiency=eff,
                        efficiency2=costs.at[carrier[generator], "CO2 intensity"],
                        build_year=grouping_year,
                        lifetime=lifetime_assets.loc[new_capacity.index],
                    )
                else:
                    key = "central solid biomass CHP"
                    central_heat = n.buses.query(
                        "carrier == 'urban central heat'"
                    ).location.unique()
                    heat_buses = new_capacity.index.map(
                        lambda i: i + " urban central heat" if i in central_heat else ""
                    )

                    n.add(
                        "Link",
                        new_capacity.index,
                        suffix=name_suffix,
                        bus0=spatial.biomass.df.loc[new_capacity.index]["nodes"].values,
                        bus1=new_capacity.index,
                        bus2=heat_buses,
                        carrier=generator,
                        p_nom=new_capacity / costs.at[key, "efficiency"],
                        capital_cost=costs.at[key, "capital_cost"]
                        * costs.at[key, "efficiency"],
                        marginal_cost=costs.at[key, "efficiency"]
                        * costs.at[key, "VOM"],  # NB: VOM is per MWel
                        efficiency=costs.at[key, "efficiency"],
                        build_year=grouping_year,
                        efficiency2=costs.at[key, "efficiency-heat"],
                        lifetime=lifetime_assets.loc[new_capacity.index],
                    )
        # check if existing capacities are larger than technical potential
        existing_large = n.generators[
            n.generators["p_nom_min"] > n.generators["p_nom_max"]
        ].index
        if len(existing_large):
            logger.warning(
                f"Existing capacities larger than technical potential for {existing_large},\
                           adjust technical potential to existing capacities"
            )
            n.generators.loc[existing_large, "p_nom_max"] = n.generators.loc[
                existing_large, "p_nom_min"
            ]


def get_efficiency(
    heat_system: HeatSystem,
    carrier: str,
    nodes: pd.Index,
    efficiencies: dict[str, float],
    costs: pd.DataFrame,
) -> pd.Series | float:
    """
    Computes the heating system efficiency based on the sector and carrier
    type.

    Parameters
    ----------
    heat_system : object
    carrier : str
        The type of fuel or energy carrier (e.g., 'gas', 'oil').
    nodes : pandas.Series
        A pandas Series containing node information used to match the heating efficiency data.
    efficiencies : dict
        A dictionary containing efficiency values for different carriers and sectors.
    costs : pandas.DataFrame
        A DataFrame containing boiler cost and efficiency data for different heating systems.

    Returns
    -------
    efficiency : pandas.Series or float
        A pandas Series mapping the efficiencies based on nodes for residential and services sectors, or a single
        efficiency value for other heating systems (e.g., urban central).

    Notes
    -----
    - For residential and services sectors, efficiency is mapped based on the nodes.
    - For other sectors, the default boiler efficiency is retrieved from the `costs` database.
    """

    if heat_system.value == "urban central":
        boiler_costs_name = getattr(heat_system, f"{carrier}_boiler_costs_name")
        efficiency = costs.at[boiler_costs_name, "efficiency"]
    elif heat_system.sector.value == "residential":
        key = f"{carrier} residential space efficiency"
        efficiency = nodes.str[:2].map(efficiencies[key])
    elif heat_system.sector.value == "services":
        key = f"{carrier} services space efficiency"
        efficiency = nodes.str[:2].map(efficiencies[key])
    else:
        raise ValueError(f"Heat system {heat_system} not defined.")

    return efficiency


def add_heating_capacities_installed_before_baseyear(
    n: pypsa.Network,
    costs: pd.DataFrame,
    baseyear: int,
    grouping_years: list[int],
    existing_capacities: pd.DataFrame,
    heat_pump_cop: xr.DataArray,
    heat_pump_source_types: dict[str, list[str]],
    efficiency_file: str,
    use_time_dependent_cop: bool,
    default_lifetime: int,
    energy_totals_year: int,
    capacity_threshold: float,
    use_electricity_distribution_grid: bool,
    spatial: SimpleNamespace,
) -> None:
    """
    Add heating capacities installed before base year.

    Parameters
    ----------
    n : pypsa.Network
        Network to modify
    costs : pd.DataFrame
        Technology costs
    baseyear : int
        Base year for analysis
    grouping_years : list
        Intervals to group capacities
    heat_pump_cop : xr.DataArray
        Heat pump coefficients of performance
    use_time_dependent_cop : bool
        Use time-dependent COPs
    default_lifetime : int
        Default lifetime for heating systems.
    existing_capacities : pd.DataFrame
        Existing heating capacity distribution
    heat_pump_source_types : dict
        Heat pump sources by system type
    efficiency_file : str
        Path to heating efficiencies file
    energy_totals_year : int
        Year for energy totals
    capacity_threshold : float
        Minimum capacity threshold
    use_electricity_distribution_grid : bool
        Whether to use electricity distribution grid
    spatial : SimpleNamespace
        Container of spatial data
    """
    logger.debug(f"Adding heating capacities installed before {baseyear}")

    # Load heating efficiencies
    heating_efficiencies = pd.read_csv(efficiency_file, index_col=[1, 0]).loc[
        energy_totals_year
    ]

    ratios = []
    valid_grouping_years = []

    for heat_system in existing_capacities.columns.get_level_values(0).unique():
        heat_system = HeatSystem(heat_system)

        nodes = pd.Index(
            n.buses.location[n.buses.index.str.contains(f"{heat_system} heat")]
        )

        if (
            not heat_system == HeatSystem.URBAN_CENTRAL
        ) and use_electricity_distribution_grid:
            nodes_elec = nodes + " low voltage"
        else:
            nodes_elec = nodes

            too_large_grouping_years = [
                gy for gy in grouping_years if gy >= int(baseyear)
            ]
            if too_large_grouping_years:
                logger.warning(
                    f"Grouping years >= baseyear are ignored. Dropping {too_large_grouping_years}."
                )
            valid_grouping_years = pd.Series(
                [
                    int(grouping_year)
                    for grouping_year in grouping_years
                    if int(grouping_year) + default_lifetime > int(baseyear)
                    and int(grouping_year) < int(baseyear)
                ]
            )

            assert valid_grouping_years.is_monotonic_increasing

            if len(valid_grouping_years) == 0:
                logger.warning(
                    f"No valid grouping years found for {heat_system}. "
                    "No existing capacities will be added."
                )
                ratios = []
            else:
                # get number of years of each interval
                _years = valid_grouping_years.diff()
                # Fill NA from .diff() with value for the first interval
                _years[0] = valid_grouping_years[0] - baseyear + default_lifetime
                # Installation is assumed to be linear for the past
                ratios = _years / _years.sum()

        for ratio, grouping_year in zip(ratios, valid_grouping_years):
            # Add heat pumps
            for heat_source in heat_pump_source_types[heat_system.system_type.value]:
                costs_name = heat_system.heat_pump_costs_name(heat_source)

                efficiency = (
                    heat_pump_cop.sel(
                        heat_system=heat_system.system_type.value,
                        heat_source=heat_source,
                        name=nodes,
                    )
                    .to_pandas()
                    .reindex(index=n.snapshots)
                    if use_time_dependent_cop
                    else costs.at[costs_name, "efficiency"]
                )

                n.add(
                    "Link",
                    nodes,
                    suffix=f" {heat_system} {heat_source} heat pump-{grouping_year}",
                    bus0=nodes + " " + heat_system.value + " heat",
                    bus1=nodes_elec,
                    carrier=f"{heat_system} {heat_source} heat pump",
                    efficiency=1 / efficiency.clip(lower=0.001),
                    capital_cost=costs.at[costs_name, "capital_cost"],
                    p_nom=existing_capacities.loc[
                        nodes, (heat_system.value, f"{heat_source} heat pump")
                    ]
                    * ratio,
                    p_max_pu=0,
                    p_min_pu=-1 * efficiency / efficiency.clip(lower=0.001),
                    build_year=int(grouping_year),
                    lifetime=costs.at[costs_name, "lifetime"],
                )

            # add resistive heater, gas boilers and oil boilers
            n.add(
                "Link",
                nodes,
                suffix=f" {heat_system} resistive heater-{grouping_year}",
                bus0=nodes_elec,
                bus1=nodes + " " + heat_system.value + " heat",
                carrier=heat_system.value + " resistive heater",
                efficiency=costs.at[
                    heat_system.resistive_heater_costs_name, "efficiency"
                ],
                capital_cost=(
                    costs.at[heat_system.resistive_heater_costs_name, "efficiency"]
                    * costs.at[heat_system.resistive_heater_costs_name, "capital_cost"]
                ),
                p_nom=(
                    existing_capacities.loc[
                        nodes, (heat_system.value, "resistive heater")
                    ]
                    * ratio
                    / costs.at[heat_system.resistive_heater_costs_name, "efficiency"]
                ),
                build_year=int(grouping_year),
                lifetime=costs.at[heat_system.resistive_heater_costs_name, "lifetime"],
            )

            efficiency = get_efficiency(
                heat_system, "gas", nodes, heating_efficiencies, costs
            )

            n.add(
                "Link",
                nodes,
                suffix=f" {heat_system} gas boiler-{grouping_year}",
                bus0="EU gas" if "EU gas" in spatial.gas.nodes else nodes + " gas",
                bus1=nodes + " " + heat_system.value + " heat",
                bus2="co2 atmosphere",
                carrier=heat_system.value + " gas boiler",
                efficiency=efficiency,
                efficiency2=costs.at["gas", "CO2 intensity"],
                capital_cost=(
                    costs.at[heat_system.gas_boiler_costs_name, "efficiency"]
                    * costs.at[heat_system.gas_boiler_costs_name, "capital_cost"]
                ),
                p_nom=(
                    existing_capacities.loc[nodes, (heat_system.value, "gas boiler")]
                    * ratio
                    / costs.at[heat_system.gas_boiler_costs_name, "efficiency"]
                ),
                build_year=int(grouping_year),
                lifetime=costs.at[heat_system.gas_boiler_costs_name, "lifetime"],
            )

            efficiency = get_efficiency(
                heat_system, "oil", nodes, heating_efficiencies, costs
            )

            n.add(
                "Link",
                nodes,
                suffix=f" {heat_system} oil boiler-{grouping_year}",
                bus0=spatial.oil.nodes,
                bus1=nodes + " " + heat_system.value + " heat",
                bus2="co2 atmosphere",
                carrier=heat_system.value + " oil boiler",
                efficiency=efficiency,
                efficiency2=costs.at["oil", "CO2 intensity"],
                capital_cost=costs.at[heat_system.oil_boiler_costs_name, "efficiency"]
                * costs.at[heat_system.oil_boiler_costs_name, "capital_cost"],
                p_nom=(
                    existing_capacities.loc[nodes, (heat_system.value, "oil boiler")]
                    * ratio
                    / costs.at[heat_system.oil_boiler_costs_name, "efficiency"]
                ),
                build_year=int(grouping_year),
                lifetime=costs.at[
                    f"{heat_system.central_or_decentral} gas boiler", "lifetime"
                ],
            )

            efficiency = get_efficiency(
                heat_system, "biomass", nodes, heating_efficiencies, costs
            )

            # prevents redundant addition of urban central biomass boiler which tends to crash
            if (
                existing_capacities.loc[
                    nodes, (heat_system.value, "biomass boiler")
                ].sum()
                > 0
            ):
                n.add(
                    "Link",
                    nodes,
                    suffix=f" {heat_system} biomass boiler-{grouping_year}",
                    bus0=spatial.biomass.nodes,
                    bus1=nodes + " " + heat_system.value + " heat",
                    carrier=heat_system.value + " biomass boiler",
                    efficiency=efficiency,
                    capital_cost=efficiency
                    * costs.at["biomass boiler", "capital_cost"],
                    p_nom=(
                        existing_capacities.loc[
                            nodes, (heat_system.value, "biomass boiler")
                        ]
                        * ratio
                        / efficiency
                    ),
                    build_year=int(grouping_year),
                    lifetime=costs.at["biomass boiler", "lifetime"],
                )

            # delete links with p_nom=nan corresponding to extra nodes in country
            n.remove(
                "Link",
                [
                    index
                    for index in n.links.index.to_list()
                    if str(grouping_year) in index and np.isnan(n.links.p_nom[index])
                ],
            )

            # delete links with capacities below threshold
            n.remove(
                "Link",
                [
                    index
                    for index in n.links.index.to_list()
                    if str(grouping_year) in index
                    and n.links.p_nom[index] < capacity_threshold
                ],
            )


# t HVC per t ethylene of a naphtha steam cracker: typical yields per t naphtha
# ethylene ~30 %, propylene ~16 %, butadiene ~5 %, aromatics ~12 % -> HVC ~63 %
# (e.g. Ren, Patel, Blok 2006, Energy 31, 425-451)
HVC_PER_ETHYLENE = 2.1

# fixed industry plants: carrier -> load carriers of their product
INDUSTRY_PRODUCT_LOADS = {
    "BF-BOF": ["steel"],
    "EAF": ["steel"],
    "cement plant": ["cement"],
    "Haber-Bosch": ["NH3"],
    "naphtha steam cracker": ["HVC"],
    "electric steam cracker": ["HVC"],
    "gas to methanol": ["shipping methanol", "industry methanol"],
    "methanolisation": ["shipping methanol", "industry methanol"],
}
# minimum output of the fixed plants of a product at most this share of demand
MIN_LOAD_HEADROOM = 0.95


def limit_fixed_industry_to_min_load(
    n: pypsa.Network, plants: pd.Index, load_p: pd.Series, label
) -> None:
    """
    Scale down fixed industry plants only where their minimum part load would
    force more output than their product's demand.

    Existing plants keep their real capacity (spare capacity is free: fixed
    plants carry no cost in the objective). Per product bus (the loads at the
    plants' output bus; methanol: its total load, the EU methanol bus has none),
    the minimum output sum(p_nom x efficiency x p_min_pu) of ``plants`` must not
    exceed MIN_LOAD_HEADROOM x demand (``load_p``: MW per load, lowest value of
    the period), otherwise the bus balance is infeasible. Where it does, the
    plants with a minimum part load there are scaled down to meet it; plants
    without one (e.g. existing EAF) stay.
    """
    links = n.links.loc[plants]
    links = links[links.carrier.isin(INDUSTRY_PRODUCT_LOADS)]
    if links.empty:
        return
    loads = n.loads.assign(p=load_p.reindex(n.loads.index).fillna(0.0))
    min_out = links.p_nom * links.efficiency * links.p_min_pu
    group, demand = pd.Series(index=links.index, dtype=object), {}
    for carrier, members in links.groupby("carrier"):
        product = loads[loads.carrier.isin(INDUSTRY_PRODUCT_LOADS[carrier])]
        if product.bus.isin(members.bus1).any():  # demand at the output buses
            group[members.index] = members.bus1
            demand.update(
                product.groupby("bus").p.sum().reindex(members.bus1.unique()).fillna(0.0)
            )
        else:  # product consumed downstream of the output bus (methanol)
            key = "+".join(INDUSTRY_PRODUCT_LOADS[carrier])
            group[members.index] = key
            demand[key] = product.p.sum()
    for key, members in group.groupby(group).groups.items():
        required = min_out[members].sum()
        limit = MIN_LOAD_HEADROOM * demand[key]
        if required <= limit:
            continue
        scaled = links.loc[members].index[links.loc[members, "p_min_pu"] > 0]
        factor = limit / required
        n.links.loc[scaled, "p_nom"] *= factor
        logger.info(
            f"{label}: fixed {', '.join(sorted(links.loc[scaled, 'carrier'].unique()))} "
            f"at {key} scaled by {factor:.3f}: minimum output {required:.1f} > "
            f"{MIN_LOAD_HEADROOM} x demand {demand[key]:.1f} MW"
        )


# existing SMR supplies the existing plants of these carriers (integrated plants);
# the existing methanol plants ("gas to methanol") have their own reformer
SMR_FED_CARRIERS = ["Haber-Bosch"]
# name part of the existing SMR, "<node> SMR existing-<build year>"
EXISTING_SMR_TAG = " SMR existing-"


def h2_input_by_bus(n: pypsa.Network, plants: pd.Index) -> pd.Series:
    """Hydrogen input capacity (MW H2) of the fixed SMR_FED_CARRIERS plants per H2 bus."""
    links = n.links.loc[plants]
    links = links[links.carrier.isin(SMR_FED_CARRIERS)]
    h2_buses = n.buses.index[n.buses.carrier == "H2"]
    rows = {}
    for name, link in links.iterrows():
        if link.bus0 in h2_buses:
            rows[name] = (link.bus0, link.p_nom)
            continue
        for i in range(1, 10):
            if f"bus{i}" in link and link[f"bus{i}"] in h2_buses:
                rows[name] = (link[f"bus{i}"], -link.p_nom * link[f"efficiency{i}"])
                break
    if not rows:
        return pd.Series(dtype=float)
    df = pd.DataFrame.from_dict(rows, orient="index", columns=["bus", "h2"])
    return df.groupby("bus").h2.sum()


def add_existing_smr(
    n: pypsa.Network, costs: pd.DataFrame, baseyear: int, min_part_load: float
) -> None:
    """
    Existing steam methane reformers for the existing ammonia plants (the
    existing methanol plants are gas to methanol with their own reformer): per
    H2 bus, hydrogen capacity = hydrogen input of the fixed Haber-Bosch plants
    there (integrated plants), a copy of the extendable SMR with minimum part
    load ``min_part_load`` (that of the plants), built baseyear - lifetime / 2 and retiring with the last plant it
    supplies at its bus (at the latest after its own lifetime).
    """
    fixed = n.links.index[n.links.carrier.isin(SMR_FED_CARRIERS) & ~n.links.p_nom_extendable]
    h2 = h2_input_by_bus(n, fixed)
    new = n.links.index[(n.links.carrier == "SMR") & n.links.p_nom_extendable]
    src = pd.Series(new, index=n.links.loc[new, "bus1"]).reindex(h2.index).dropna()
    h2 = h2[src.index]
    h2 = h2[h2 > 1]
    if h2.empty:
        return
    smr_lifetime = float(costs.at["SMR", "lifetime"])
    build_year = int(baseyear - smr_lifetime / 2)
    plants = n.links.loc[fixed]
    plant_bus = plants.bus0.where(plants.bus0.isin(h2.index), plants.bus2)
    end = (plants.build_year + plants.lifetime).groupby(plant_bus).max()
    lifetime = (end.reindex(h2.index) - build_year).clip(upper=smr_lifetime).values
    static = n.links.loc[src[h2.index].values].drop(
        columns=["p_nom", "p_nom_extendable", "build_year", "lifetime", "p_min_pu"]
    )
    efficiency = static.efficiency.values
    n.add(
        "Link",
        (h2.index.str.removesuffix(" H2") + f"{EXISTING_SMR_TAG}{build_year}"),
        **{k: static[k].values for k in static.columns},
        p_nom=h2.values / efficiency,
        p_nom_extendable=False,
        p_min_pu=min_part_load,
        build_year=build_year,
        lifetime=lifetime,
    )
    logger.info(
        f"Existing SMR for the existing ammonia plants: "
        f"{h2.sum() / 1e3:.1f} GW H2 ({h2.sum() * 8760 / 1e6:.0f} TWh/a at full load), "
        f"build year {build_year}, retiring {sorted(set((build_year + lifetime).astype(int)))}"
    )


def limit_existing_smr(n: pypsa.Network, plants: pd.Index, label) -> None:
    """
    Keep the existing SMR of a H2 bus (add_existing_smr, named by
    EXISTING_SMR_TAG) at most at the hydrogen input of the fixed ammonia
    plants it was built for (``plants``: those active), so that its minimum
    output fits when those plants are scaled down. SMR built by the model is
    not touched.
    """
    smr = n.links.loc[plants]
    smr = smr[(smr.carrier == "SMR") & smr.index.str.contains(EXISTING_SMR_TAG, regex=False)]
    if smr.empty:
        return
    h2 = h2_input_by_bus(n, plants).reindex(smr.bus1.unique()).fillna(0.0)
    cap = (smr.p_nom * smr.efficiency).groupby(smr.bus1).sum()
    factor = (h2 / cap).clip(upper=1.0)
    factor = factor[factor < 1 - 1e-6]
    for bus, f in factor.items():
        names = smr.index[smr.bus1 == bus]
        n.links.loc[names, "p_nom"] *= f
        logger.info(f"{label}: fixed SMR at {bus} scaled by {f:.3f} to its plants' H2 input")


def add_steel_industry_existing(
    n, inputs, costs, options, spatial, pop_layout, nhours, baseyear
):
    # Steel capacities in Europe in kton per year: EAF and BOF in steel, DRI in
    # sponge iron (operating and under construction, Global Steel Plant Tracker)
    capacities = pd.read_csv(inputs.endoindustry_capacities, index_col=0)
    capacities = capacities[["EAF", "DRI + EAF", "Integrated steelworks"]]
    start_dates = pd.read_csv(inputs.endoindustry_start_dates, index_col=0)
    keys = pd.read_csv(inputs.industrial_distribution_key, index_col=0)

    capacities_bof = capacities["Integrated steelworks"] * keys["Integrated steelworks"]
    capacities_eaf = capacities["EAF"] * keys["EAF"]
    capacities_dri = capacities["DRI + EAF"] * keys["DRI + EAF"]

    # Average age of assets in Iron and steel in Europe: 21-28 years, so I assume they are starting in 2000 in case https://www.energimyndigheten.se/4a9556/globalassets/energieffektivisering_/jag-ar-saljare-eller-tillverkare/dokument/produkter-med-krav/ugnar-industriella-och-laboratorie/annex-b_lifetime_energy.pdf
    start_dates_dri = (
        start_dates["DRI + EAF"]
        .where(
            (start_dates["DRI + EAF"] >= 1000) & np.isfinite(start_dates["DRI + EAF"]),
            2000,
        )
        .round()
    )

    nodes = pop_layout.index

    # hourly production capacities in t/h
    p_nom_bof = capacities_bof * 1e3 / nhours
    p_nom_eaf = capacities_eaf * 1e3 / nhours
    p_nom_dri = capacities_dri * 1e3 / nhours

    # PARAMETERS
    nyears = n.snapshot_weightings.generators.sum() / 8760.0
    bof, eaf_ng, eaf_h2, tgr, min_part_load_steel = calculate_steel_parameters(
        options, nyears
    )

    # Existing blast furnaces retire evenly over 2030-2040, standing in for the
    # relining decisions: half leaves after the 2030 period, half after 2035.
    for suffix, end_year in [(" BF-BOF-2020", 2035), (" BF-BOF-2021", 2040)]:
        n.add(
            "Link",
            nodes,
            suffix=suffix,
            bus0=spatial.iron.nodes,
            bus1=spatial.steel.nodes,
            bus2=spatial.coal.nodes,
            bus3=nodes,
            bus4=spatial.co2.bof,
            carrier="BF-BOF",
            p_nom=0.5 * p_nom_bof * bof["iron input"],
            p_nom_extendable=False,
            p_min_pu=min_part_load_steel,
            capital_cost=costs.at["blast furnace-basic oxygen furnace", "capital_cost"]
            / costs.at["blast furnace-basic oxygen furnace", "ore-input"],
            efficiency=1 / bof["iron input"],
            efficiency2=-bof["coal input"]
            / bof["iron input"],  # MWhth coal per kt iron
            efficiency3=-bof["elec input"]
            / bof["iron input"],  # MWh electricity per kt iron
            efficiency4=bof["emission factor"]
            / bof["iron input"],  # t CO2 per kt iron
            lifetime=end_year - baseyear,
            build_year=baseyear,
        )

    electricity_input = costs.at[
        "natural gas direct iron reduction furnace", "electricity-input"
    ]  # MWh/t
    if pd.isna(electricity_input):
        raise ValueError(
            "Cost data for 'natural gas direct iron reduction furnace' lacks "
            "'electricity-input' - a NaN efficiency3 would silently default to +1 "
            "(electricity output). Set it in data/custom_costs.csv."
        )

    ore_input = costs.at["natural gas direct iron reduction furnace", "ore-input"]  # t ore/t HBI
    n.add(
        "Link",
        nodes,
        suffix=" DRI-2020",
        carrier="DRI",
        p_nom_extendable=False,
        p_nom=p_nom_dri * ore_input,
        capital_cost=costs.at[
            "natural gas direct iron reduction furnace", "capital_cost"
        ]
        / ore_input,
        bus0=spatial.iron.nodes,
        bus1="EU HBI",
        bus2=spatial.syngas_dri.nodes,
        bus3=nodes,
        efficiency=1 / ore_input,
        efficiency2=-1 / ore_input,  # one unit of dri gas per t HBI
        efficiency3=-electricity_input / ore_input,
        lifetime=costs.at[
            "natural gas direct iron reduction furnace", "economic_lifetime"
        ],
        build_year=start_dates_dri,
    )

    electricity_input = costs.at["electric arc furnace", "electricity-input"]

    n.add(
        "Link",
        nodes,
        suffix=" EAF-2020",
        carrier="EAF",
        capital_cost=costs.at["electric arc furnace", "capital_cost"]
        / electricity_input,
        p_nom_extendable=False,
        # electricity input in MW: steel t/h times MWh per t steel
        p_nom=p_nom_eaf * electricity_input,
        bus0=nodes,
        bus1=spatial.steel.nodes,
        bus2="EU HBI",
        efficiency=1 / electricity_input,
        efficiency2=-costs.at["electric arc furnace", "hbi-input"] / electricity_input,
        # Existing EAFs are relined rather than retired: they stay for a full
        # technical lifetime from the base year (with the start dates and the
        # 20-year economic lifetime most were gone after the first period).
        lifetime=costs.at["electric arc furnace", "lifetime"],
        build_year=baseyear,
    )


def add_cement_industry_existing(
    n, inputs, costs, options, spatial, pop_layout, nhours, baseyear
):
    # Cement capacities in Europe in kton of cement products per year
    capacities = pd.read_csv(inputs.endoindustry_capacities, index_col=0)
    capacities = capacities["Cement"]
    keys = pd.read_csv(inputs.industrial_distribution_key, index_col=0)

    capacities = capacities * keys["Cement"]

    nodes = pop_layout.index
    p_nom = pd.DataFrame(index=nodes, columns=(["value"]))

    p_nom = capacities * 1e3 / nhours  # get the hourly production capacity in t/h

    ########### Add existing cement production capacities ############

    # The plant databases give the year a site started (SFI, GEM: mostly before
    # 1975), not the age of today's kilns, so the existing fleet retires evenly
    # over the 30-year lifetime of new plants (own assumption): one sixth after
    # each period from the base year to 25 years later.
    lifetime_cement = 30
    n_groups = 6
    min_part_load_cement = options["min_part_load_cement"]
    gas_per_limestone, co2_per_limestone = cement_plant_flows(costs)

    for k in range(1, n_groups + 1):
        n.add(
            "Link",
            nodes,
            suffix=f" Cement Plant-existing-{k}",
            bus0=spatial.limestone.nodes,
            bus1=spatial.cement.nodes,
            bus2=spatial.gas.nodes,
            bus3=spatial.co2.cement,
            carrier="cement plant",
            p_nom=p_nom * 1.28 / n_groups,  # limestone input of the cement capacity
            p_nom_extendable=False,
            p_min_pu=min_part_load_cement,
            efficiency=1
            / 1.28,  # kt limestone/ kt clinker https://www.sciencedirect.com/science/article/pii/S2214157X22005974
            efficiency2=-gas_per_limestone,
            efficiency3=co2_per_limestone,
            lifetime=k * lifetime_cement / n_groups,
            build_year=baseyear,
        )


def add_chemicals_industry_existing(
    n, inputs, costs, options, spatial, pop_layout, nhours, cf_industry
):
    # Chemicals capacities in Europe in kton of cement products per year
    capacities = pd.read_csv(inputs.endoindustry_capacities, index_col=0)
    start_dates = pd.read_csv(inputs.endoindustry_start_dates, index_col=0)
    keys = pd.read_csv(inputs.industrial_distribution_key, index_col=0)

    # Ammonia
    capacities_nh3 = capacities["Ammonia"]
    start_dates_nh3 = start_dates["Ammonia"]
    capacities_nh3 = capacities_nh3 * keys["Ammonia"]
    capacities_nh3 = (
        capacities_nh3 * cf_industry["MWh_NH3_per_tNH3"] * 1e3
    )  # from ktNH3 to MWh NH3

    start_dates_nh3 = round(start_dates_nh3)
    start_dates_nh3 = start_dates_nh3.where(
        (start_dates_nh3 >= 1000) & np.isfinite(start_dates_nh3), 2000
    )
    # Fix bug with 2050 deindustrialization
    start_dates_nh3 = start_dates_nh3.where(start_dates_nh3 < 2020, 2019)

    nodes = pop_layout.index
    p_nom_nh3 = pd.DataFrame(index=nodes, columns=(["value"]))

    p_nom_nh3 = capacities_nh3 / nhours  # get the hourly production capacity

    ########### Add existing ammonia production capacities ############
    min_part_load_hb = options["min_part_load_hb"]

    n.add(
        "Link",
        nodes,
        suffix=" Haber-Bosch-2020",
        bus0=nodes,
        bus1=spatial.ammonia.nodes,
        bus2=nodes + " H2",
        p_nom_extendable=False,
        # electricity input of the NH3 capacity
        p_nom=p_nom_nh3 * costs.at["Haber-Bosch", "electricity-input"],
        p_min_pu=min_part_load_hb,
        carrier="Haber-Bosch",
        efficiency=1 / costs.at["Haber-Bosch", "electricity-input"],
        efficiency2=-costs.at["Haber-Bosch", "hydrogen-input"]
        / costs.at["Haber-Bosch", "electricity-input"],
        # capital_cost=costs.at["Haber-Bosch", "capital_cost"]
        # / costs.at["Haber-Bosch", "electricity-input"],
        marginal_cost=costs.at["Haber-Bosch", "VOM"]
        / costs.at["Haber-Bosch", "electricity-input"],
        lifetime=costs.at["Haber-Bosch", "lifetime"],
        build_year=start_dates_nh3,
    )

    # Methanol

    capacities_meth = capacities["Methanol"]
    start_dates_meth = start_dates["Methanol"]
    capacities_meth = (
        capacities_meth * keys["Chemical industry"]
    )  # ADB fix this with real methanol
    capacities_meth = (
        capacities_meth * cf_industry["MWh_MeOH_per_tMeOH"] * 1e3
    )  # from kt MeOH to MWh MeOH

    start_dates_meth = round(start_dates_meth)
    start_dates_meth = start_dates_meth.where(
        (start_dates_meth >= 1000) & np.isfinite(start_dates_meth), 2000
    )

    p_nom_meth = pd.DataFrame(index=nodes, columns=(["value"]))

    p_nom_meth = capacities_meth / nhours  # get the hourly production capacity

    ########### Add existing methanol production capacities ############

    # Existing European methanol plants are natural-gas based (steam reforming
    # and synthesis in one plant), not methanolisation of H2 with captured CO2:
    # gas -> methanol with the "grey methanol synthesis" data (technology-data):
    # 0.569 MWh MeOH/MWh gas, 0.0568 tCO2/MWh gas vented (the gas carbon not
    # bound in the methanol, ~0.55 tCO2/t MeOH, ETS1 activity "bulk organic
    # chemicals"). bus2 (electricity, no input in the data) locates the plant in
    # its country for the ETS scope. Lifetime of methanolisation.
    grey = "grey methanol synthesis"
    n.add(
        "Link",
        nodes,
        suffix=" gas to methanol-2020",
        bus0=spatial.gas.nodes,
        bus1=spatial.methanol.nodes,
        bus2=nodes,
        bus3="co2 atmosphere",
        carrier="gas to methanol",
        p_nom_extendable=False,
        p_nom=p_nom_meth / costs.at[grey, "efficiency"],  # gas input
        p_min_pu=options["min_part_load_methanolisation"],
        marginal_cost=costs.at[grey, "VOM"],
        lifetime=costs.at["methanolisation", "lifetime"],
        efficiency=costs.at[grey, "efficiency"],
        efficiency2=0.0,
        efficiency3=costs.at[grey, "carbondioxide-output"],
        build_year=start_dates_meth,
    )

    # HVC (Ethylene)

    if options["endo_industry"]["endo_hvc"]:
        # the plant data give ethylene; a naphtha cracker makes HVC (ethylene,
        # propylene, butadiene, aromatics) of about HVC_PER_ETHYLENE times that
        capacities_hvc = capacities["Ethylene"] * HVC_PER_ETHYLENE
        start_dates_hvc = start_dates["Ethylene"]
        capacities_hvc = capacities_hvc * keys["Chemical industry"]

        start_dates_hvc = round(start_dates_hvc)
        start_dates_hvc = start_dates_hvc.where(
            (start_dates_hvc >= 1000) & np.isfinite(start_dates_hvc), 2000
        )

        p_nom_hvc = (
            capacities_hvc * 1e3 / nhours
        )  # get the hourly production capacity in t HVC/h
        naphtha_to_hvc = 2.31 * 12.47  # t oil / t HVC * MWh/t oil = MWh oil / t HVC

        ########### Add existing HVC production capacities ############

        # we need to account for CO2 emissions from HVC decay
        decay_emis = costs.at["oil", "CO2 intensity"]  # tCO2/MWh_th oil
        min_part_load_hvc = options["min_part_load_hvc"]

        n.add(
            "Link",
            nodes,
            suffix=" naphtha steam cracker-2020",
            bus0=spatial.oil.nodes,
            bus1=spatial.hvc.nodes,
            bus2=nodes + " H2",
            bus3="co2 atmosphere",
            bus4=nodes,
            bus5=nodes + " HVC process emissions",
            carrier="naphtha steam cracker",
            p_nom_extendable=False,
            p_min_pu=min_part_load_hvc,
            # oil input in MW: t HVC/h times MWh oil per t HVC
            p_nom=p_nom_hvc * naphtha_to_hvc,
            # capital_cost=2050 * 1e3 * 0.8865 / naphtha_to_hvc,  # €/kt HVC
            efficiency=1 / naphtha_to_hvc,  # t HVC / MWh oil
            efficiency2=21 * 33.3 / 1e3 / naphtha_to_hvc,  # MWh H2 / MWh oil
            # as the new crackers (prepare_sector_network.add_hvc): all naphtha
            # carbon, the furnace share 0.819 tCO2/t HVC via the process bus
            # (before: furnace share on top of the full oil carbon, counted twice)
            efficiency3=decay_emis - 819 / 1e3 / naphtha_to_hvc,  # tCO2 / MWh oil
            efficiency4=-135 / 1e3 / naphtha_to_hvc,  # MWh electricity / MWh oil
            efficiency5=819 / 1e3 / naphtha_to_hvc,  # tCO2 / MWh oil
            lifetime=30,
            build_year=start_dates_hvc,
        )


def add_existing_industry_heat(
    n: pypsa.Network,
    costs: pd.DataFrame,
    industrial_demand_file: str,
    options: dict,
    spatial,
    baseyear: int,
) -> None:
    """
    Existing industrial heat plants (sector.industry_heat): today's fuels supply
    the base year's heat (1 % spare capacity for feasibility), in five equal
    vintages. New heat plants are removed in the base year, so that the fuel mix
    of the statistics is kept.
    """
    cf = options["industry_heat"]
    demand = industry_heat_demand(industrial_demand_file)
    nodes = demand.index
    fuels = {
        "methane": ("gas", spatial.gas.nodes),
        "biomass": ("solid biomass", spatial.biomass.nodes),
        "coke": ("coal", spatial.coal.nodes),
        "naphtha": ("oil", spatial.oil.nodes),
    }
    lifetime = cf["existing_lifetime"]
    ages = [round(lifetime * (i + 0.5) / 5) for i in range(5)]

    for band in cf["technologies"]:
        for fuel, (tech, bus0) in fuels.items():
            heat = demand[band, fuel]
            efficiency = cf["existing_efficiency"][fuel] if band in BOILER_BANDS else 1.0
            firing = industry_heat_technology(
                band, "solid biomass" if fuel in ["biomass", "coke"] else "gas"
            )
            carrier = f"{band} industry {tech}"
            link = dict(
                bus0=bus0,
                bus1=nodes + f" {band} industry",
                efficiency=efficiency,
                marginal_cost=costs.at[firing, "VOM"] * efficiency,
                p_nom=1.01 * heat.values / efficiency / len(ages),
                lifetime=lifetime,
            )
            if tech != "solid biomass":
                link |= dict(
                    bus2="co2 atmosphere",
                    efficiency2=costs.at[tech, "CO2 intensity"],
                )
            for age in ages:
                n.add(
                    "Link",
                    nodes,
                    suffix=f" {carrier}-{baseyear - age}",
                    carrier=carrier,
                    build_year=baseyear - age,
                    **link,
                )
            logger.info(
                f"Existing industrial heat plants, {carrier}: "
                f"{heat.sum() / 1e3:.1f} GW heat"
            )

    heat_plants = n.links.carrier.str.fullmatch(INDUSTRY_HEAT_CARRIERS)
    n.remove("Link", n.links.index[heat_plants & n.links.p_nom_extendable])


def main(
    n: pypsa.Network,
    inputs,
    params,
    costs: pd.DataFrame,
) -> None:
    logger.info("Adding existing capacities")
    baseyear = params.horizons[0]
    renewable_carriers = set(params.renewable_carriers)

    options = params.sector

    # define spatial resolution of carriers
    spatial = define_spatial(n.buses[n.buses.carrier == "AC"].index, options)
    add_build_year_to_new_assets(n, baseyear)

    grouping_years_power = params.existing_capacities["grouping_years_power"]
    grouping_years_heat = params.existing_capacities["grouping_years_heat"]
    existing_biogas = params.existing_capacities.get("existing_biogas", False)
    district_heat_statistics = read_district_heat_statistics(
        inputs.get("district_heat_statistics"), existing_biogas
    )
    add_power_capacities_installed_before_baseyear(
        n=n,
        costs=costs,
        grouping_years=grouping_years_power,
        baseyear=baseyear,
        powerplants_file=inputs.powerplants,
        countries=params.countries,
        capacity_threshold=params.existing_capacities["threshold_capacity"],
        lifetime_values=params.costs["fill_values"],
        renewable_carriers=renewable_carriers,
        spatial=spatial,
        solar_rooftop_ratio=params.existing_capacities["solar_rooftop_ratio"],
        gas_calibration=inputs.get("gas_calibration"),
        skip_nuclear=bool(inputs.get("nuclear_fleet")),
        plant_efficiencies=params.existing_capacities.get("plant_efficiencies", False),
        existing_chp=params.existing_capacities.get("existing_chp", False),
        district_heat_statistics=district_heat_statistics,
        chp_full_load_hours=params.existing_capacities.get("chp_full_load_hours", 4000),
        renewable_baseyear_share=params.existing_capacities.get(
            "renewable_baseyear_additions_share", 1.0
        ),
    )

    if (
        params.existing_capacities.get("existing_heat_only")
        and district_heat_statistics is not None
    ):
        add_existing_heat_only_plants(
            n,
            district_heat_statistics,
            costs,
            spatial,
            baseyear,
            params.existing_capacities.get("heat_only_full_load_hours", 2500),
        )

    if params.existing_capacities.get("existing_biomass_power"):
        add_existing_biomass_power(
            n,
            pd.read_csv(inputs.eurostat_balances),
            costs,
            spatial,
            baseyear,
            params.existing_capacities.get("biomass_power_full_load_hours", 6000),
            params.existing_capacities.get("biomass_power_efficiency", 0.38),
            params.existing_capacities.get("chp_full_load_hours", 4000),
        )

    if existing_biogas:
        add_existing_biogas_plants(
            n,
            pd.read_csv(inputs.eurostat_balances),
            pd.read_csv(inputs.biomass_potentials, index_col=0),
            costs,
            spatial,
            baseyear,
            params.existing_capacities.get("biogas_full_load_hours", 7500),
        )

    if options["heating"]:
        add_heating_capacities_installed_before_baseyear(
            n=n,
            costs=costs,
            baseyear=baseyear,
            grouping_years=grouping_years_heat,
            heat_pump_cop=xr.open_dataarray(inputs.cop_profiles),
            use_time_dependent_cop=options["time_dep_hp_cop"],
            default_lifetime=params.existing_capacities["default_heating_lifetime"],
            existing_capacities=pd.read_csv(
                inputs.existing_heating_distribution,
                header=[0, 1],
                index_col=0,
            ),
            heat_pump_source_types=params.heat_pump_sources,
            efficiency_file=inputs.heating_efficiencies,
            energy_totals_year=params["energy_totals_year"],
            capacity_threshold=params.existing_capacities["threshold_capacity"],
            use_electricity_distribution_grid=options["electricity_distribution_grid"],
            spatial=spatial,
        )

    # Set defaults for missing missing values

    if options.get("cluster_heat_buses", False):
        cluster_heat_buses(n)

    if options["industry_heat"]["enable"]:
        add_existing_industry_heat(
            n, costs, inputs.industrial_demand, options, spatial, baseyear
        )

    if options["endo_industry"].get("enable"):
        pop_layout = pd.read_csv(inputs.clustered_pop_layout, index_col=0)
        nhours = n.snapshot_weightings.generators.sum()
        industry_args = (n, inputs, costs, options, spatial, pop_layout, nhours)
        add_steel_industry_existing(*industry_args, baseyear)
        add_cement_industry_existing(*industry_args, baseyear)
        if options["endo_industry"].get("endo_chemicals"):
            add_chemicals_industry_existing(*industry_args, params.industry)
        fixed = n.links.index[
            n.links.carrier.isin(INDUSTRY_PRODUCT_LOADS) & ~n.links.p_nom_extendable
        ]
        limit_fixed_industry_to_min_load(
            n, fixed, n.get_switchable_as_dense("Load", "p_set").min(), baseyear
        )
        if params.existing_capacities.get("existing_smr") and options["SMR"]:
            add_existing_smr(n, costs, baseyear, options["min_part_load_hb"])
