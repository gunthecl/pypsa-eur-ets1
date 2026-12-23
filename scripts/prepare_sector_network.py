# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""
Adds all sector-coupling components to the network, including demand and supply
technologies for the buildings, transport and industry sectors.

.. note::

    This script's functionality has been integrated into :mod:`compose_network`
    in the streamlined workflow. This script is maintained for backwards compatibility.
"""

import logging
import os
from itertools import product
from types import SimpleNamespace

import country_converter as coco
import networkx as nx
import numpy as np
import pandas as pd
import pypsa
import xarray as xr
from networkx.algorithms import complement
from networkx.algorithms.connectivity.edge_augmentation import k_edge_augmentation
from pypsa.geo import haversine_pts

from scripts._helpers import (
    get,
    get_temporal_resolution,
)
from scripts.add_electricity import (
    attach_storageunits,
    attach_stores,
    calculate_annuity,
    flatten,
)
from scripts.build_co2_totals import build_co2_totals, build_eea_co2, build_eurostat_co2
from scripts.build_transport_demand import transport_degree_factor
from scripts.definitions.heat_sector import HeatSector
from scripts.definitions.heat_system import HeatSystem
from scripts.definitions.industry_heat import BOILER_BANDS, INDUSTRY_HEAT_CARRIERS

spatial = SimpleNamespace()
logger = logging.getLogger(__name__)


def define_spatial(nodes, options):
    """
    Namespace for spatial.

    Parameters
    ----------
    nodes : list-like
    """

    spatial.nodes = nodes

    # biomass

    spatial.biomass = SimpleNamespace()
    spatial.msw = SimpleNamespace()

    if options.get("biomass_spatial", options["biomass_transport"]):
        spatial.biomass.nodes = nodes + " solid biomass"
        spatial.biomass.nodes_unsustainable = nodes + " unsustainable solid biomass"
        spatial.biomass.bioliquids = nodes + " unsustainable bioliquids"
        spatial.biomass.locations = nodes
        spatial.msw.nodes = nodes + " municipal solid waste"
        spatial.msw.locations = nodes
    else:
        spatial.biomass.nodes = ["EU solid biomass"]
        spatial.biomass.nodes_unsustainable = ["EU unsustainable solid biomass"]
        spatial.biomass.bioliquids = ["EU unsustainable bioliquids"]
        spatial.biomass.locations = ["EU"]
        spatial.msw.nodes = ["EU municipal solid waste"]
        spatial.msw.locations = ["EU"]
    spatial.biomass.industry = nodes + " solid biomass for industry"
    spatial.biomass.industry_cc = nodes + " solid biomass for industry CC"
    spatial.biomass.industry.locations = nodes

    spatial.biomass.df = pd.DataFrame(vars(spatial.biomass), index=nodes)
    spatial.msw.df = pd.DataFrame(vars(spatial.msw), index=nodes)

    # co2

    spatial.co2 = SimpleNamespace()

    if options["co2_spatial"]:
        spatial.co2.nodes = nodes + " co2 stored"
        spatial.co2.locations = nodes
        spatial.co2.vents = nodes + " co2 vent"
        spatial.co2.process_emissions = nodes + " process emissions"
        spatial.co2.dense = nodes + " co2 dense"
    else:
        spatial.co2.nodes = ["co2 stored"]
        spatial.co2.locations = ["EU"]
        spatial.co2.vents = ["co2 vent"]
        spatial.co2.process_emissions = ["process emissions"]
        spatial.co2.dense = ["co2 dense"]

    spatial.co2.df = pd.DataFrame(vars(spatial.co2), index=nodes)

    # gas

    spatial.gas = SimpleNamespace()

    if options["gas_network"]:
        spatial.gas.nodes = nodes + " gas"
        spatial.gas.locations = nodes
        spatial.gas.biogas = nodes + " biogas"
        spatial.gas.biogas_to_gas = nodes + " biogas to gas"
        spatial.gas.biogas_to_gas_cc = nodes + " biogas to gas CC"
    else:
        spatial.gas.nodes = ["EU gas"]
        spatial.gas.locations = ["EU"]
        spatial.gas.biogas = ["EU biogas"]
        spatial.gas.biogas_to_gas = ["EU biogas to gas"]
        if options.get("biomass_spatial", options["biomass_transport"]):
            spatial.gas.biogas_to_gas_cc = nodes + " biogas to gas CC"
        else:
            spatial.gas.biogas_to_gas_cc = ["EU biogas to gas CC"]
    spatial.gas.industry = nodes + " gas for industry"
    spatial.gas.industry_cc = nodes + " gas for industry CC"
    spatial.gas.industry.locations = nodes

    spatial.gas.df = pd.DataFrame(vars(spatial.gas), index=nodes)

    # ammonia

    if options["ammonia"]:
        spatial.ammonia = SimpleNamespace()
        if options["ammonia"] == "regional":
            spatial.ammonia.nodes = nodes + " NH3"
            spatial.ammonia.locations = nodes
        else:
            spatial.ammonia.nodes = ["EU NH3"]
            spatial.ammonia.locations = ["EU"]

        spatial.ammonia.df = pd.DataFrame(vars(spatial.ammonia), index=nodes)

    # HVC

    if options["endo_industry"]["endo_hvc"]:
        spatial.hvc = SimpleNamespace()
        if options["endo_industry"]["regional_hvc"]:
            spatial.hvc.nodes = nodes + " HVC"
            spatial.hvc.locations = nodes
        else:
            spatial.hvc.nodes = ["EU HVC"]
            spatial.hvc.locations = ["EU"]

        spatial.hvc.df = pd.DataFrame(vars(spatial.hvc), index=nodes)

    # hydrogen
    spatial.h2 = SimpleNamespace()
    spatial.h2.nodes = nodes + " H2"
    spatial.h2.locations = nodes

    # methanol

    # beware: unlike other carriers, uses locations rather than locations+carriername
    # this allows to avoid separation between nodes and locations

    spatial.methanol = SimpleNamespace()

    spatial.methanol.nodes = ["EU methanol"]
    spatial.methanol.locations = ["EU"]

    methanol = options["methanol"]
    if methanol and methanol["regional_methanol_demand"]:
        spatial.methanol.demand_locations = nodes
        spatial.methanol.industry = nodes + " industry methanol"
        spatial.methanol.shipping = nodes + " shipping methanol"
    else:
        spatial.methanol.nodes = ["EU methanol"]
        spatial.methanol.locations = ["EU"]
        spatial.methanol.demand_locations = ["EU"]
        spatial.methanol.shipping = ["EU shipping methanol"]
        spatial.methanol.industry = ["EU industry methanol"]

    # oil
    spatial.oil = SimpleNamespace()

    spatial.oil.nodes = ["EU oil"]
    spatial.oil.locations = ["EU"]

    if options["regional_oil_demand"]:
        spatial.oil.demand_locations = nodes
        spatial.oil.naphtha = nodes + " naphtha for industry"
        spatial.oil.non_sequestered_hvc = nodes + " non-sequestered HVC"
        spatial.oil.kerosene = nodes + " kerosene for aviation"
        spatial.oil.shipping = nodes + " shipping oil"
        spatial.oil.agriculture_machinery = nodes + " agriculture machinery oil"
        spatial.oil.land_transport = nodes + " land transport oil"
    else:
        spatial.oil.demand_locations = ["EU"]
        spatial.oil.naphtha = ["EU naphtha for industry"]
        spatial.oil.non_sequestered_hvc = ["EU non-sequestered HVC"]
        spatial.oil.kerosene = ["EU kerosene for aviation"]
        spatial.oil.shipping = ["EU shipping oil"]
        spatial.oil.agriculture_machinery = ["EU agriculture machinery oil"]
        spatial.oil.land_transport = ["EU land transport oil"]

    # uranium
    spatial.uranium = SimpleNamespace()
    spatial.uranium.nodes = ["EU uranium"]
    spatial.uranium.locations = ["EU"]

    # coal
    spatial.coal = SimpleNamespace()
    spatial.coal.nodes = ["EU coal"]
    spatial.coal.locations = ["EU"]

    if options["regional_coal_demand"]:
        spatial.coal.demand_locations = nodes
        spatial.coal.industry = nodes + " coal for industry"
    else:
        spatial.coal.demand_locations = ["EU"]
        spatial.coal.industry = ["EU coal for industry"]

    # lignite
    spatial.lignite = SimpleNamespace()
    spatial.lignite.nodes = ["EU lignite"]
    spatial.lignite.locations = ["EU"]

    # deep geothermal
    spatial.geothermal_heat = SimpleNamespace()
    spatial.geothermal_heat.nodes = ["EU enhanced geothermal systems"]
    spatial.geothermal_heat.locations = ["EU"]

    if options["endo_industry"]["enable"]:
        # Iron and Steel
        # iron
        spatial.iron = SimpleNamespace()
        spatial.iron.nodes = ["EU iron"]
        spatial.iron.locations = ["EU"]

        if options["endo_industry"]["regional_steel_demand"]:
            # steel
            spatial.steel = SimpleNamespace()
            spatial.steel.nodes = nodes + " steel"
            spatial.steel.locations = nodes

            # Dri gas
            spatial.syngas_dri = SimpleNamespace()
            spatial.syngas_dri.nodes = nodes + " syn gas for DRI"
            spatial.syngas_dri.locations = nodes

        else:
            # steel
            spatial.steel = SimpleNamespace()
            spatial.steel.nodes = ["EU steel"]
            spatial.steel.locations = ["EU"]

            # Dri gas
            spatial.syngas_dri = SimpleNamespace()
            spatial.syngas_dri.nodes = ["EU syn gas for DRI"]
            spatial.syngas_dri.locations = ["EU"]

        # Adding CO2 for tracking CCS in steel industry
        spatial.co2.dri = nodes + " dri process emissions"
        spatial.co2.dri_locations = nodes
        spatial.co2.bof = nodes + " bof process emissions"
        spatial.co2.bof_locations = nodes

        if options["endo_industry"]["regional_cement_demand"]:
            # Cement
            spatial.cement = SimpleNamespace()
            spatial.cement.nodes = nodes + " cement"
            spatial.cement.locations = nodes

        else:
            spatial.cement = SimpleNamespace()
            spatial.cement.nodes = ["EU cement"]
            spatial.cement.locations = ["EU"]

        spatial.limestone = SimpleNamespace()
        spatial.limestone.nodes = ["EU limestone"]
        spatial.limestone.locations = ["EU"]

        # Adding CO2 for tracking CCS in cement industry
        spatial.co2.cement = nodes + " cement process emissions"
        spatial.co2.cement_locations = nodes
        spatial.co2.cement_cc = nodes + " cement process emissions CC"
        spatial.co2.cement_cc_locations = nodes

    return spatial


spatial = SimpleNamespace()


def determine_emission_sectors(options):
    sectors = ["electricity"]
    if options["transport"]:
        sectors += ["rail non-elec", "road non-elec"]
    if options["heating"]:
        sectors += ["residential non-elec", "services non-elec"]
    if options["industry"]:
        sectors += [
            "industrial non-elec",
            "industrial processes",
            "domestic aviation",
            "international aviation",
            "domestic navigation",
            "international navigation",
        ]
    if options["agriculture"]:
        sectors += ["agriculture"]

    return sectors


def co2_emissions_year(
    countries, input_eurostat, options, emissions_scope, input_co2, year
):
    """
    Calculate CO2 emissions in one specific year (e.g. 1990 or 2018).
    """
    eea_co2 = build_eea_co2(input_co2, year, emissions_scope)

    eurostat = pd.read_csv(input_eurostat)

    # this only affects the estimation of CO2 emissions for BA, RS, AL, ME, MK, XK
    eurostat_co2 = build_eurostat_co2(eurostat, year)

    co2_totals = build_co2_totals(countries, eea_co2, eurostat_co2)

    sectors = determine_emission_sectors(options)

    co2_emissions = co2_totals.loc[countries, sectors].sum().sum()

    # convert MtCO2 to GtCO2
    co2_emissions *= 0.001

    return co2_emissions


def haversine(p, n):
    coord0 = n.buses.loc[p.bus0, ["x", "y"]].values
    coord1 = n.buses.loc[p.bus1, ["x", "y"]].values
    return 1.5 * haversine_pts(coord0, coord1)


def create_network_topology(
    n, prefix, carriers=["DC"], connector=" -> ", bidirectional=True
):
    """
    Create a network topology from transmission lines and link carrier
    selection.

    Parameters
    ----------
    n : pypsa.Network
    prefix : str
    carriers : list-like
    connector : str
    bidirectional : bool, default True
        True: one link for each connection
        False: one link for each connection and direction (back and forth)

    Returns
    -------
    pd.DataFrame with columns bus0, bus1, length, underwater_fraction
    """

    ln_attrs = ["bus0", "bus1", "length"]
    lk_attrs = ["bus0", "bus1", "length", "underwater_fraction"]
    lk_attrs = n.links.columns.intersection(lk_attrs)

    candidates = pd.concat(
        [n.lines[ln_attrs], n.links.loc[n.links.carrier.isin(carriers), lk_attrs]]
    ).fillna(0)

    # base network topology purely on location not carrier
    candidates["bus0"] = candidates.bus0.map(n.buses.location)
    candidates["bus1"] = candidates.bus1.map(n.buses.location)

    positive_order = candidates.bus0 < candidates.bus1
    candidates_p = candidates[positive_order]
    swap_buses = {"bus0": "bus1", "bus1": "bus0"}
    candidates_n = candidates[~positive_order].rename(columns=swap_buses)
    candidates = pd.concat([candidates_p, candidates_n])

    def make_index(c):
        return prefix + c.bus0 + connector + c.bus1

    topo = candidates.groupby(["bus0", "bus1"], as_index=False).mean()
    topo.index = topo.apply(make_index, axis=1)

    if not bidirectional:
        topo_reverse = topo.copy()
        topo_reverse.rename(columns=swap_buses, inplace=True)
        topo_reverse.index = topo_reverse.apply(make_index, axis=1)
        topo = pd.concat([topo, topo_reverse])

    return topo


def add_carrier_buses(
    n: pypsa.Network,
    carrier: str,
    costs: pd.DataFrame,
    spatial: SimpleNamespace,
    options: dict,
    cf_industry: dict | None = None,
    nodes: pd.Index | list | set | None = None,
) -> None:
    """
    Add buses and associated components for a specific carrier to the network.

    Creates a new carrier type in the network and adds corresponding buses, stores,
    and potentially generators depending on the carrier type. Special handling is
    implemented for fossil fuels, particularly oil which may include refining processes.

    Parameters
    ----------
    n : pypsa.Network
        The PyPSA network container object
    carrier : str
        Name of the energy carrier (e.g., 'gas', 'oil', 'coal', 'nuclear')
    costs : pd.DataFrame
        DataFrame containing cost assumptions for different technologies and fuels
    spatial : SimpleNamespace
        Namespace containing spatial information for different carriers, including
        nodes and locations
    options : dict
        Configuration dictionary, must contain 'fossil_fuels' boolean
    cf_industry : dict, optional
        Dictionary of industrial conversion factors, must contain 'oil_refining_emissions'
        if carrier is 'oil'
    nodes : pd.Index or list or set, optional
        Nodes where the carrier should be added. If None, nodes are taken from
        spatial data for the carrier

    Returns
    -------
    None
        Modifies the network object in-place by adding new components

    Notes
    -----
    - For gas carriers, energy is tracked in MWh_LHV (Lower Heating Value)
    - For other carriers, energy is tracked in MWh_th (thermal)
    - Special handling is implemented for oil refining emissions
    - Storage costs are technology-specific and based on volumetric capacity
    """
    if nodes is None:
        nodes = vars(spatial)[carrier].nodes
    location = vars(spatial)[carrier].locations

    # skip if carrier already exists
    if carrier in n.carriers.index:
        return

    if not isinstance(nodes, pd.Index):
        nodes = pd.Index(nodes)

    n.add("Carrier", carrier)

    unit = "MWh_LHV" if carrier == "gas" else "MWh_th"

    # Calculate carrier-specific storage costs
    if carrier == "gas":
        capital_cost = costs.at["gas storage", "capital_cost"]
    elif carrier == "oil":
        # based on https://www.engineeringtoolbox.com/fuels-higher-calorific-values-d_169.html
        mwh_per_m3 = 44.9 * 724 * 0.278 * 1e-3  # MJ/kg * kg/m3 * kWh/MJ * MWh/kWh
        capital_cost = (
            costs.at["General liquid hydrocarbon storage (product)", "capital_cost"]
            / mwh_per_m3
        )
    elif carrier == "methanol":
        # based on https://www.engineeringtoolbox.com/fossil-fuels-energy-content-d_1298.html
        mwh_per_m3 = 5.54 * 791 * 1e-3  # kWh/kg * kg/m3 * MWh/kWh
        capital_cost = (
            costs.at["General liquid hydrocarbon storage (product)", "capital_cost"]
            / mwh_per_m3
        )
    else:
        capital_cost = 0.1

    n.add("Bus", nodes, location=location, carrier=carrier, unit=unit)

    n.add(
        "Store",
        nodes + " Store",
        bus=nodes,
        e_nom_extendable=True,
        e_cyclic=True,
        carrier=carrier,
        capital_cost=capital_cost,
    )

    fossils = ["coal", "gas", "oil", "lignite"]
    if options["fossil_fuels"] and carrier in fossils:
        suffix = ""

        # emissions of the fuel supply before use: oil refining and, for gas,
        # the production installations (industry.gas_upstream_emissions); the
        # supply then passes a link from a "<carrier> primary" bus that vents
        # them and uses up the energy of the carbon emitted
        supply_emissions = {
            "oil": ("refining", (cf_industry or {}).get("oil_refining_emissions", 0.0)),
            "gas": ("upstream", (cf_industry or {}).get("gas_upstream_emissions", 0.0)),
        }
        step, factor = supply_emissions.get(carrier, (None, 0.0))
        if factor > 0:
            n.add(
                "Bus",
                nodes + " primary",
                location=location,
                carrier=carrier + " primary",
                unit=unit,
            )

            n.add(
                "Link",
                nodes + " " + step,
                bus0=nodes + " primary",
                bus1=nodes,
                bus2="co2 atmosphere",
                location=location,
                carrier=carrier + " " + step,
                p_nom=1e6,
                efficiency=1 - (factor / costs.at[carrier, "CO2 intensity"]),
                efficiency2=factor,
            )

            suffix = " primary"

        n.add(
            "Generator",
            nodes + suffix,
            bus=nodes + suffix,
            p_nom_extendable=True,
            carrier=carrier + suffix,
            marginal_cost=costs.at[carrier, "fuel"],
        )


# TODO: PyPSA-Eur merge issue
def remove_elec_base_techs(n: pypsa.Network, carriers_to_keep: dict) -> None:
    """
    Remove conventional generators (e.g. OCGT) and storage units (e.g.
    batteries and H2) from base electricity-only network, since they're added
    here differently using links.

    Parameters
    ----------
    n : pypsa.Network
        Network to remove components from
    carriers_to_keep : dict
        Dictionary specifying which carriers to keep for each component type
        e.g. {'Generator': ['hydro'], 'StorageUnit': ['PHS']}
    """
    for c in n.components[list(carriers_to_keep.keys())]:
        if c.static.empty:
            continue
        to_keep = carriers_to_keep[c.name]
        to_remove = pd.Index(c.static.carrier.unique()).symmetric_difference(to_keep)
        if to_remove.empty:
            continue
        logger.info(f"Removing {c.list_name} with carrier {list(to_remove)}")
        names = c.static.index[c.static.carrier.isin(to_remove)]
        n.remove(c.name, names)
        n.carriers.drop(to_remove, inplace=True, errors="ignore")


# TODO: PyPSA-Eur merge issue
def remove_non_electric_buses(n):
    """
    Remove buses from pypsa-eur with carriers which are not AC buses.
    """
    if to_drop := list(n.buses.query("carrier not in ['AC', 'DC']").carrier.unique()):
        logger.info(f"Drop buses from PyPSA-Eur with carrier: {to_drop}")
        n.buses = n.buses[n.buses.carrier.isin(["AC", "DC"])]


def patch_electricity_network(n, carriers_to_keep):
    remove_elec_base_techs(n, carriers_to_keep)
    remove_non_electric_buses(n)


def add_eu_bus(n, x=-5.5, y=46):
    """
    Add EU bus to the network.

    This cosmetic bus serves as a reference point for the location of
    the EU buses in the plots and summaries.
    """
    n.add("Bus", "EU", location="EU", x=x, y=y, carrier="none")
    n.add("Carrier", "none")


def add_co2_tracking(
    n,
    costs,
    options,
    spatial,
    sequestration_potential_file=None,
    co2_price: float = 0.0,
    co2_liquefaction=False,
):
    """
    Add CO2 tracking components to the network including atmospheric CO2,
    CO2 storage, and sequestration infrastructure.

    Parameters
    ----------
    n : pypsa.Network
        The PyPSA network container object
    costs : pd.DataFrame
        Cost assumptions for different technologies, must include
        'CO2 storage tank' with 'capital_cost' column
    options : dict
        Configuration options containing at least:
        - regional_co2_sequestration_potential : dict
            Dict with keys ``enable`` (bool), ``max_size`` (float),
            ``years_of_storage`` (float).
        - co2_sequestration_cost: float
        - co2_sequestration_lifetime: float
        - co2_vent: bool
    spatial : SimpleNamespace
        Configuration options containing at least:
        - co2.df: DataFrame with CO2 network nodes, locations, vents (optional)
    sequestration_potential_file : str, optional
        Path to CSV file containing regional CO2 sequestration potentials.
        Required if ``options["regional_co2_sequestration_potential"]["enable"]`` is True.
    co2_price : float, optional
        CO2 price that needs to be paid for emitting into the atmosphere and which is
        gained by removing from the atmosphere.
    co2_liquefaction : bool, optional
        Whether to consider the liquefaction step with investment costs and electricity demand for compressors.

    Returns
    -------
    None
        Modifies the network object in-place by adding CO2-related components.

    Notes
    -----
    Adds several components to track CO2:
    - Atmospheric CO2 store
    - CO2 storage tanks
    - CO2 sequestration infrastructure
    - Optional CO2 venting facilities
    """
    # minus sign because opposite to how fossil fuels used:
    # CH4 burning puts CH4 down, atmosphere up
    n.add("Carrier", "co2", co2_emissions=-1.0)

    # this tracks CO2 in the atmosphere
    n.add("Bus", "co2 atmosphere", location="EU", carrier="co2", unit="t_co2")

    # can also be negative
    n.add(
        "Store",
        "co2 atmosphere",
        e_nom=np.inf,
        e_min_pu=-1,
        carrier="co2",
        bus="co2 atmosphere",
        marginal_cost=-co2_price,
    )

    # add CO2 tanks
    n.add(
        "Bus",
        spatial.co2.nodes,
        location=spatial.co2.locations,
        carrier="co2 stored",
        unit="t_co2",
    )

    n.add(
        "Store",
        spatial.co2.nodes,
        e_nom_extendable=True,
        capital_cost=costs.at["CO2 storage tank", "capital_cost"],
        carrier="co2 stored",
        e_cyclic=True,
        bus=spatial.co2.nodes,
    )
    n.add("Carrier", "co2 stored")

    # this tracks CO2 sequestered, e.g. underground
    sequestration_buses = pd.Index(spatial.co2.nodes).str.replace(
        " stored", " sequestered"
    )
    n.add(
        "Bus",
        sequestration_buses,
        location=spatial.co2.locations,
        carrier="co2 sequestered",
        unit="t_co2",
    )
    if co2_liquefaction:
        n.add("Carrier", "co2 dense")
        n.add(
            "Bus",
            spatial.co2.dense,
            x=n.buses.loc[spatial.co2.locations, "x"].values,
            y=n.buses.loc[spatial.co2.locations, "y"].values,
            location=spatial.co2.locations,
            carrier="co2 dense",
            unit="t_co2",
        )
        n.add("Carrier", "co2 compression")
        n.add(
            "Link",
            spatial.co2.dense,
            bus0=spatial.co2.nodes,
            bus1=spatial.co2.dense,
            bus2=spatial.nodes,
            capital_cost=costs.at["CO2 dense phase compression", "capital_cost"],
            efficiency=1.0,
            efficiency2=-costs.at["CO2 dense phase compression", "electricity-input"],
            p_nom_extendable=True,
            carrier="co2 compression",
            unit="t_co2",
        )
        n.add("Carrier", "co2 expansion")
        n.add(
            "Link",
            spatial.co2.nodes,
            suffix=" expansion",
            bus0=spatial.co2.dense,
            bus1=spatial.co2.nodes,
            efficiency=1.0,
            p_nom=1e7,
            carrier="co2 expansion",
            unit="t_co2",
        )
        n.add(
            "Link",
            sequestration_buses,
            bus0=spatial.co2.dense,
            bus1=sequestration_buses,
            carrier="co2 sequestered",
            marginal_cost=options["co2_sequestration_cost"],
            efficiency=1.0,
            p_nom=np.inf,
            p_nom_extendable=False,
        )

    else:
        n.add(
            "Link",
            sequestration_buses,
            bus0=spatial.co2.nodes,
            bus1=sequestration_buses,
            carrier="co2 sequestered",
            marginal_cost=options["co2_sequestration_cost"],
            efficiency=1.0,
            p_nom=np.inf,
            p_nom_extendable=False,
        )

    if options["regional_co2_sequestration_potential"]["enable"]:
        if sequestration_potential_file is None:
            raise ValueError(
                "sequestration_potential_file must be provided when "
                "regional_co2_sequestration_potential is enabled"
            )
        upper_limit = (
            options["regional_co2_sequestration_potential"]["max_size"] * 1e3
        )  # Mt
        annualiser = options["regional_co2_sequestration_potential"]["years_of_storage"]
        df = pd.read_csv(sequestration_potential_file, index_col=0)
        if df.shape == (1, 1):
            # if only one value, manually convert to a Series
            e_nom_max = pd.Series(df.iloc[0, 0], index=df.index)
        else:
            e_nom_max = df.squeeze()

        e_nom_max = (
            e_nom_max.reindex(spatial.co2.locations)
            .fillna(0.0)
            .clip(upper=upper_limit)
            .mul(1e6)
            / annualiser
        )  # t
        e_nom_max = e_nom_max.rename(index=lambda x: x + " co2 sequestered")
    else:
        e_nom_max = np.inf

    n.add(
        "Store",
        sequestration_buses,
        e_nom_extendable=True,
        e_nom_max=e_nom_max,
        marginal_cost=-0.1,
        bus=sequestration_buses,
        lifetime=options["co2_sequestration_lifetime"],
        carrier="co2 sequestered",
    )

    n.add("Carrier", "co2 sequestered")

    if options["co2_vent"]:
        n.add(
            "Link",
            spatial.co2.vents,
            bus0=spatial.co2.nodes,
            bus1="co2 atmosphere",
            carrier="co2 vent",
            efficiency=1.0,
            p_nom_extendable=True,
        )


def add_co2_network(n, costs, co2_network_cost_factor=1.0, co2_liquefaction=False):
    """
    Add CO2 transport network to the PyPSA network.

    Creates a CO2 pipeline network with both onshore and submarine pipeline segments,
    considering different costs for each type. The network allows bidirectional flow
    and is extendable.

    Parameters
    ----------
    n : pypsa.Network
        The PyPSA network container object
    costs : pd.DataFrame
        Cost assumptions for different technologies. Must contain entries for
        'CO2 pipeline' and 'CO2 submarine pipeline' with 'capital_cost' and 'lifetime'
        columns
    co2_network_cost_factor : float, optional
        Factor to scale the capital costs of the CO2 network, default 1.0
    co2_liquefaction : bool, optional
        Whether to consider the liquefaction step for CO2 transport in dense phase or not. If True, compressor investment costs and electricity demand for compression are considered.

    Returns
    -------
    None
        Modifies the network object in-place by adding CO2 pipeline links

    Notes
    -----
    The function creates bidirectional CO2 pipeline links between nodes, with costs
    depending on the underwater fraction of the pipeline. The network topology is
    created using the create_network_topology helper function.
    """
    logger.info("Adding CO2 network.")
    co2_links = create_network_topology(n, "CO2 pipeline ")

    if "underwater_fraction" not in co2_links.columns:
        co2_links["underwater_fraction"] = 0.0

    cost_onshore = (
        (1 - co2_links.underwater_fraction)
        * costs.at["CO2 pipeline", "capital_cost"]
        * co2_links.length
    )
    cost_submarine = (
        co2_links.underwater_fraction
        * costs.at["CO2 submarine pipeline", "capital_cost"]
        * co2_links.length
    )
    capital_cost = cost_onshore + cost_submarine
    capital_cost *= co2_network_cost_factor

    if co2_liquefaction:
        suffix = " co2 dense"
    else:
        suffix = " co2 stored"

    n.add(
        "Link",
        co2_links.index,
        bus0=co2_links.bus0.values + suffix,
        bus1=co2_links.bus1.values + suffix,
        p_min_pu=-1,
        p_nom_extendable=True,
        length=co2_links.length.values,
        capital_cost=capital_cost.values,
        carrier="CO2 pipeline",
        lifetime=costs.at["CO2 pipeline", "lifetime"],
    )


def add_allam_gas(
    n: pypsa.Network,
    costs: pd.DataFrame,
    pop_layout: pd.DataFrame,
    spatial: SimpleNamespace,
) -> None:
    """
    Add Allam cycle gas power plants to the network as Link components.

    Allam cycle plants are modeled as links with four buses:
    - Input: natural gas
    - Output: electricity
    - Output: CO2 for storage/usage (98% of emissions)
    - Output: CO2 to atmosphere (2% of emissions)

    Parameters
    ----------
    n : pypsa.Network
        The PyPSA network container object
    costs : pd.DataFrame
        Costs and parameters for different technologies. Must contain 'allam' and 'gas'
        entries with columns for 'fixed', 'VOM', 'efficiency', 'lifetime', and
        'CO2 intensity' parameters
    pop_layout : pd.DataFrame
        DataFrame containing population layout data with nodes as index
    spatial : SimpleNamespace
        Container for spatial data with attributes:
        - gas.df: DataFrame with gas network nodes
        - co2.df: DataFrame with CO2 network nodes
        Both DataFrames must have a 'nodes' column

    Returns
    -------
    None
        Modifies the network object in-place by adding Allam cycle plants as Links

    Notes
    -----
    The Allam cycle is a novel natural gas power plant design with integrated
    carbon capture. It captures approximately 98% of CO2 emissions, with 2%
    going to the atmosphere.
    """
    logger.info("Adding Allam cycle gas power plants.")

    nodes = pop_layout.index

    n.add(
        "Link",
        nodes,
        suffix=" allam gas",
        bus0=spatial.gas.df.loc[nodes, "nodes"].values,
        bus1=nodes,
        bus2=spatial.co2.df.loc[nodes, "nodes"].values,
        bus3="co2 atmosphere",
        carrier="allam gas",
        p_nom_extendable=True,
        capital_cost=costs.at["allam", "capital_cost"]
        * costs.at["allam", "efficiency"],
        marginal_cost=costs.at["allam", "VOM"] * costs.at["allam", "efficiency"],
        efficiency=costs.at["allam", "efficiency"],
        efficiency2=0.98 * costs.at["gas", "CO2 intensity"],
        efficiency3=0.02 * costs.at["gas", "CO2 intensity"],
        lifetime=costs.at["allam", "lifetime"],
    )


def add_biomass_to_methanol(n, costs, spatial):
    n.add(
        "Link",
        spatial.biomass.nodes,
        suffix=" biomass-to-methanol",
        bus0=spatial.biomass.nodes,
        bus1=spatial.methanol.nodes,
        bus2="co2 atmosphere",
        carrier="biomass-to-methanol",
        lifetime=costs.at["biomass-to-methanol", "lifetime"],
        efficiency=costs.at["biomass-to-methanol", "efficiency"],
        efficiency2=-costs.at["solid biomass", "CO2 intensity"]
        + costs.at["biomass-to-methanol", "CO2 stored"],
        p_nom_extendable=True,
        capital_cost=costs.at["biomass-to-methanol", "capital_cost"]
        * costs.at["biomass-to-methanol", "efficiency"],
        marginal_cost=costs.loc["biomass-to-methanol", "VOM"]
        * costs.at["biomass-to-methanol", "efficiency"],
    )


def add_biomass_to_methanol_cc(n, costs, spatial):
    n.add(
        "Link",
        spatial.biomass.nodes,
        suffix=" biomass-to-methanol CC",
        bus0=spatial.biomass.nodes,
        bus1=spatial.methanol.nodes,
        bus2="co2 atmosphere",
        bus3=spatial.co2.nodes,
        carrier="biomass-to-methanol CC",
        lifetime=costs.at["biomass-to-methanol", "lifetime"],
        efficiency=costs.at["biomass-to-methanol", "efficiency"],
        efficiency2=-costs.at["solid biomass", "CO2 intensity"]
        + costs.at["biomass-to-methanol", "CO2 stored"]
        * (1 - costs.at["biomass-to-methanol", "capture rate"]),
        efficiency3=costs.at["biomass-to-methanol", "CO2 stored"]
        * costs.at["biomass-to-methanol", "capture rate"],
        p_nom_extendable=True,
        capital_cost=costs.at["biomass-to-methanol", "capital_cost"]
        * costs.at["biomass-to-methanol", "efficiency"]
        + costs.at["biomass CHP capture", "capital_cost"]
        * costs.at["biomass-to-methanol", "CO2 stored"],
        marginal_cost=costs.loc["biomass-to-methanol", "VOM"]
        * costs.at["biomass-to-methanol", "efficiency"],
    )


def add_methanol_to_power(n, costs, pop_layout, spatial, options, types=None):
    if types is None:
        types = {}

    nodes = pop_layout.index

    if types["allam"]:
        logger.info("Adding Allam cycle methanol power plants.")

        n.add(
            "Link",
            nodes,
            suffix=" allam methanol",
            bus0=spatial.methanol.nodes,
            bus1=nodes,
            bus2=spatial.co2.df.loc[nodes, "nodes"].values,
            bus3="co2 atmosphere",
            carrier="allam methanol",
            p_nom_extendable=True,
            capital_cost=costs.at["allam", "capital_cost"]
            * costs.at["allam", "efficiency"],
            marginal_cost=costs.at["allam", "VOM"] * costs.at["allam", "efficiency"],
            efficiency=costs.at["allam", "efficiency"],
            efficiency2=0.98 * costs.at["methanolisation", "carbondioxide-input"],
            efficiency3=0.02 * costs.at["methanolisation", "carbondioxide-input"],
            lifetime=25,
        )

    if types["ccgt"]:
        logger.info("Adding methanol CCGT power plants.")

        # efficiency * EUR/MW * (annuity + FOM)
        capital_cost = costs.at["CCGT", "efficiency"] * costs.at["CCGT", "capital_cost"]

        n.add(
            "Link",
            nodes,
            suffix=" CCGT methanol",
            bus0=spatial.methanol.nodes,
            bus1=nodes,
            bus2="co2 atmosphere",
            carrier="CCGT methanol",
            p_nom_extendable=True,
            capital_cost=capital_cost,
            marginal_cost=costs.at["CCGT", "VOM"]
            * costs.at["CCGT", "efficiency"],  # NB: VOM is per MWel
            efficiency=costs.at["CCGT", "efficiency"],
            efficiency2=costs.at["methanolisation", "carbondioxide-input"],
            lifetime=costs.at["CCGT", "lifetime"],
        )

    if types["ccgt_cc"]:
        logger.info(
            "Adding methanol CCGT power plants with post-combustion carbon capture."
        )

        # efficiency * EUR/MW * (annuity + FOM)
        capital_cost = costs.at["CCGT", "efficiency"] * costs.at["CCGT", "capital_cost"]

        capital_cost_cc = (
            capital_cost
            + costs.at["cement capture", "capital_cost"]
            * options["cc_capital_cost_factor"]["gas"]
            * costs.at["methanolisation", "carbondioxide-input"]
        )
        efficiency_cc = (
            costs.at["CCGT", "efficiency"]
            - (
                costs.at["cement capture", "electricity-input"]
                + costs.at["cement capture", "compression-electricity-input"]
            )
            * costs.at["methanolisation", "carbondioxide-input"]
        )

        n.add(
            "Link",
            nodes,
            suffix=" CCGT methanol CC",
            bus0=spatial.methanol.nodes,
            bus1=nodes,
            bus2=spatial.co2.df.loc[nodes, "nodes"].values,
            bus3="co2 atmosphere",
            carrier="CCGT methanol CC",
            p_nom_extendable=True,
            capital_cost=capital_cost_cc,
            marginal_cost=costs.at["CCGT", "VOM"]
            * costs.at["CCGT", "efficiency"],  # NB: VOM is per MWel
            efficiency=efficiency_cc,
            efficiency2=costs.at["cement capture", "capture_rate"]
            * costs.at["methanolisation", "carbondioxide-input"],
            efficiency3=(1 - costs.at["cement capture", "capture_rate"])
            * costs.at["methanolisation", "carbondioxide-input"],
            lifetime=costs.at["CCGT", "lifetime"],
        )

    if types["ocgt"]:
        logger.info("Adding methanol OCGT power plants.")

        n.add(
            "Link",
            nodes,
            suffix=" OCGT methanol",
            bus0=spatial.methanol.nodes,
            bus1=nodes,
            bus2="co2 atmosphere",
            carrier="OCGT methanol",
            p_nom_extendable=True,
            capital_cost=costs.at["OCGT", "capital_cost"]
            * costs.at["OCGT", "efficiency"],
            marginal_cost=costs.at["OCGT", "VOM"] * costs.at["OCGT", "efficiency"],
            efficiency=costs.at["OCGT", "efficiency"],
            efficiency2=costs.at["methanolisation", "carbondioxide-input"],
            lifetime=costs.at["OCGT", "lifetime"],
        )


def add_methanol_to_hvc(n, costs, spatial):
    nodes = spatial.nodes
    nhours = n.snapshot_weightings.generators.sum()
    nyears = nhours / 8760

    tech = "methanol-to-olefins/aromatics"

    logger.info(f"Adding {tech}.")

    co2_release = (
        costs.at[tech, "carbondioxide-output"] / costs.at[tech, "methanol-input"]
        + costs.at["methanolisation", "carbondioxide-input"]
    )
    decay_emis = costs.at["methanol", "CO2 intensity"]
    # To endogenize the co2 emissions from methanol
    # CO2 intensity methanol based on stoichiometric calculation with 22.7 GJ/t methanol (32 g/mol), CO2 (44 g/mol), 277.78 MWh/TJ = 0.218 t/MWh

    n.add(
        "Link",
        nodes,
        suffix=" methanol-to-hvc",
        carrier=tech,
        capital_cost=costs.at[tech, "capital_cost"] / costs.at[tech, "methanol-input"],
        marginal_cost=costs.at[tech, "VOM"] / costs.at[tech, "methanol-input"],
        p_nom_extendable=True,
        bus0=spatial.methanol.nodes,
        bus1=spatial.hvc.nodes,
        bus2=nodes,
        bus3="co2 atmosphere",
        p_min_pu=1,
        efficiency=1 / costs.at[tech, "methanol-input"],
        efficiency2=-costs.at[tech, "electricity-input"]
        / costs.at[tech, "methanol-input"],
        efficiency3=decay_emis,
    )


def add_methanol_reforming(n, costs, spatial):
    logger.info("Adding methanol steam reforming.")

    tech = "Methanol steam reforming"

    capital_cost = costs.at[tech, "capital_cost"] / costs.at[tech, "methanol-input"]

    n.add(
        "Link",
        spatial.h2.locations,
        suffix=f" {tech}",
        bus0=spatial.methanol.nodes,
        bus1=spatial.h2.nodes,
        bus2="co2 atmosphere",
        p_nom_extendable=True,
        capital_cost=capital_cost,
        efficiency=1 / costs.at[tech, "methanol-input"],
        efficiency2=costs.at["methanolisation", "carbondioxide-input"],
        carrier=tech,
        lifetime=costs.at[tech, "lifetime"],
    )


def add_methanol_reforming_cc(n, costs, spatial, options):
    logger.info("Adding methanol steam reforming with carbon capture.")

    tech = "Methanol steam reforming"

    # TODO: heat release and electricity demand for process and carbon capture
    # but the energy demands for carbon capture have not yet been added for other CC processes
    # 10.1016/j.rser.2020.110171: 0.129 kWh_e/kWh_H2, -0.09 kWh_heat/kWh_H2

    capital_cost = costs.at[tech, "capital_cost"] / costs.at[tech, "methanol-input"]

    capital_cost_cc = (
        capital_cost
        + costs.at["cement capture", "capital_cost"]
        * options["cc_capital_cost_factor"]["gas"]
        * costs.at["methanolisation", "carbondioxide-input"]
    )
    electricity_cc = (
        costs.at["cement capture", "electricity-input"]
        + costs.at["cement capture", "compression-electricity-input"]
    ) * costs.at["methanolisation", "carbondioxide-input"]

    n.add(
        "Link",
        spatial.h2.locations,
        suffix=f" {tech} CC",
        bus0=spatial.methanol.nodes,
        bus1=spatial.h2.nodes,
        bus2="co2 atmosphere",
        bus3=spatial.co2.nodes,
        bus4=spatial.h2.locations,
        p_nom_extendable=True,
        capital_cost=capital_cost_cc,
        efficiency=1 / costs.at[tech, "methanol-input"],
        efficiency2=(1 - costs.at["cement capture", "capture_rate"])
        * costs.at["methanolisation", "carbondioxide-input"],
        efficiency3=costs.at["cement capture", "capture_rate"]
        * costs.at["methanolisation", "carbondioxide-input"],
        efficiency4=-electricity_cc,
        carrier=f"{tech} CC",
        lifetime=costs.at[tech, "lifetime"],
    )


def add_dac(n, costs, spatial):
    heat_carriers = ["urban central heat", "services urban decentral heat"]
    heat_buses = n.buses.index[n.buses.carrier.isin(heat_carriers)]
    locations = n.buses.location[heat_buses]

    electricity_input = (
        costs.at["direct air capture", "electricity-input"]
        + costs.at["direct air capture", "compression-electricity-input"]
    )  # MWh_el / tCO2
    heat_input = (
        costs.at["direct air capture", "heat-input"]
        - costs.at["direct air capture", "compression-heat-output"]
    )  # MWh_th / tCO2

    n.add(
        "Link",
        heat_buses.str.replace(" heat", " DAC"),
        bus0=locations.values,
        bus1=heat_buses,
        bus2="co2 atmosphere",
        bus3=spatial.co2.df.loc[locations, "nodes"].values,
        carrier="DAC",
        capital_cost=costs.at["direct air capture", "capital_cost"] / electricity_input,
        efficiency=-heat_input / electricity_input,
        efficiency2=-1 / electricity_input,
        efficiency3=1 / electricity_input,
        p_nom_extendable=True,
        lifetime=costs.at["direct air capture", "lifetime"],
    )


def cycling_shift(df, steps=1):
    """
    Cyclic shift on index of pd.Series|pd.DataFrame by number of steps.
    """
    new_index = np.roll(df.index, steps)
    return df.reindex(index=new_index).set_axis(df.index)


def add_generation(
    n: pypsa.Network,
    costs: pd.DataFrame,
    pop_layout: pd.DataFrame,
    conventionals: dict[str, str],
    spatial: SimpleNamespace,
    options: dict,
    cf_industry: dict,
) -> None:
    """
    Add conventional electricity generation to the network.

    Creates links between carrier buses and demand nodes for conventional generators,
    including their efficiency, costs, and CO2 emissions.

    Parameters
    ----------
    n : pypsa.Network
        The PyPSA network container object
    costs : pd.DataFrame
        DataFrame containing cost and technical parameters for different technologies
    pop_layout : pd.DataFrame
        DataFrame with population layout data, used for demand nodes
    conventionals : Dict[str, str]
        Dictionary mapping generator types to their energy carriers
        e.g., {'OCGT': 'gas', 'CCGT': 'gas', 'coal': 'coal'}
    spatial : SimpleNamespace
        Namespace containing spatial information for different carriers,
        including nodes and locations
    options : dict
        Configuration dictionary containing settings for the model
    cf_industry : dict
        Dictionary of industrial conversion factors, needed for carrier buses

    Returns
    -------
    None
        Modifies the network object in-place by adding generation components

    Notes
    -----
    - Costs (VOM and fixed) are given per MWel and automatically adjusted by efficiency
    - CO2 emissions are tracked through a link to the 'co2 atmosphere' bus
    - Generator lifetimes are considered in the capital cost calculation
    """
    logger.info("Adding electricity generation")

    nodes = pop_layout.index

    for generator, carrier in conventionals.items():
        carrier_nodes = vars(spatial)[carrier].nodes

        add_carrier_buses(
            n=n,
            carrier=carrier,
            costs=costs,
            spatial=spatial,
            options=options,
            cf_industry=cf_industry,
        )

        n.add(
            "Link",
            nodes + " " + generator,
            bus0=carrier_nodes,
            bus1=nodes,
            bus2="co2 atmosphere",
            marginal_cost=costs.at[generator, "efficiency"]
            * costs.at[generator, "VOM"],  # NB: VOM is per MWel
            capital_cost=costs.at[generator, "efficiency"]
            * costs.at[generator, "capital_cost"],  # NB: fixed cost is per MWel
            p_nom_extendable=True,
            carrier=generator,
            efficiency=costs.at[generator, "efficiency"],
            efficiency2=costs.at[carrier, "CO2 intensity"],
            lifetime=costs.at[generator, "lifetime"],
        )


def add_ammonia(
    n: pypsa.Network,
    costs: pd.DataFrame,
    pop_layout: pd.DataFrame,
    spatial: SimpleNamespace,
    cf_industry: dict,
    endo_ammonia=False,
    options: dict | None = None,
) -> None:
    """
    Add ammonia synthesis, cracking, and storage infrastructure to the network.

    Creates the necessary components for an ammonia economy including Haber-Bosch
    synthesis plants, ammonia crackers, and storage facilities. Links are created
    between electricity, hydrogen, and ammonia buses.

    Parameters
    ----------
    n : pypsa.Network
        The PyPSA network container object
    costs : pd.DataFrame
        Technology cost assumptions with MultiIndex columns containing
        'fixed', 'VOM', 'efficiency', 'lifetime', etc.
    pop_layout : pd.DataFrame
        Population layout data with index of location nodes
    spatial : Namespace
        Configuration object containing ammonia-specific spatial information
        with attributes:
        - nodes: list of ammonia bus nodes
        - locations: list of geographical locations
    cf_industry : dict
        Industry-specific conversion factors including
        'MWh_NH3_per_MWh_H2_cracker' for ammonia cracking efficiency

    Returns
    -------
    None
        Modifies the network object in-place by adding ammonia-related components

    Notes
    -----
    The function adds several components:
    - NH3 carrier
    - Ammonia buses at specified locations
    - Haber-Bosch synthesis plants linking electricity, hydrogen, and ammonia
    - Ammonia crackers for converting back to hydrogen
    - Ammonia storage facilities
    """
    logger.info("Adding ammonia carrier with synthesis, cracking and storage")

    nodes = pop_layout.index

    n.add("Carrier", "NH3")

    n.add(
        "Bus", spatial.ammonia.nodes, location=spatial.ammonia.locations, carrier="NH3"
    )

    min_part_load_hb = options["min_part_load_hb"]

    if options["endo_industry"]["policy_scenario"] == "deindustrial":
        min_part_load_hb = 0.1
    elif options["min_part_load_steel"] == 0:  # proxy for flex scenarios
        min_part_load_hb = 0.0

    n.add(
        "Link",
        nodes,
        suffix=" Haber-Bosch",
        bus0=nodes,
        bus1=spatial.ammonia.nodes,
        bus2=nodes + " H2",
        p_nom_extendable=True,
        p_min_pu=min_part_load_hb,
        carrier="Haber-Bosch",
        efficiency=1 / costs.at["Haber-Bosch", "electricity-input"],
        efficiency2=-costs.at["Haber-Bosch", "hydrogen-input"]
        / costs.at["Haber-Bosch", "electricity-input"],
        capital_cost=costs.at["Haber-Bosch", "capital_cost"]
        / costs.at["Haber-Bosch", "electricity-input"],
        marginal_cost=costs.at["Haber-Bosch", "VOM"]
        / costs.at["Haber-Bosch", "electricity-input"],
        lifetime=costs.at["Haber-Bosch", "lifetime"],
    )

    if not endo_ammonia:
        n.add(
            "Link",
            nodes,
            suffix=" ammonia cracker",
            bus0=spatial.ammonia.nodes,
            bus1=nodes + " H2",
            p_nom_extendable=True,
            carrier="ammonia cracker",
            efficiency=1 / cf_industry["MWh_NH3_per_MWh_H2_cracker"],
            capital_cost=costs.at["Ammonia cracker", "capital_cost"]
            / cf_industry["MWh_NH3_per_MWh_H2_cracker"],  # given per MW_H2
            lifetime=costs.at["Ammonia cracker", "lifetime"],
        )

        # Ammonia Storage
        n.add(
            "Store",
            spatial.ammonia.nodes,
            suffix=" ammonia store",
            bus=spatial.ammonia.nodes,
            e_nom_extendable=True,
            e_cyclic=True,
            carrier="ammonia store",
            capital_cost=costs.at[
                "NH3 (l) storage tank incl. liquefaction", "capital_cost"
            ],
            lifetime=costs.at["NH3 (l) storage tank incl. liquefaction", "lifetime"],
        )


def insert_electricity_distribution_grid(
    n: pypsa.Network,
    costs: pd.DataFrame,
    options: dict,
    pop_layout: pd.DataFrame,
    solar_rooftop_potentials_fn: str,
) -> None:
    """
    Insert electricity distribution grid components into the network.

    Adds low voltage buses, distribution grid links, rooftop solar potential,
    and home battery storage systems to the network. Also adjusts the connection
    points of various loads and distributed energy resources to the low voltage grid.

    Parameters
    ----------
    n : pypsa.Network
        The PyPSA network container object to be modified
    costs : pd.DataFrame
        Technology cost assumptions with technologies as index and cost parameters
        as columns, including 'fixed' costs, 'lifetime', and component-specific
        parameters like 'efficiency'
    options : dict
        Configuration options containing at least:
        - transmission_efficiency: dict with distribution grid parameters
        - marginal_cost_storage: float for storage operation costs
    pop_layout : pd.DataFrame
        Population data per node with at least:
        - 'total' column containing population in thousands
        Index should match network nodes

    Returns
    -------
    None
        Modifies the network object in-place by adding components

    Notes
    -----
    Components added to the network:
    - Low voltage buses for each node
    - Distribution grid links connecting high to low voltage
    - Rooftop solar potential based on population density
    - Home battery storage systems with separate charger/discharger links

    The function also adjusts the connection points of loads like:
    - Regular electricity demand
    - Electric vehicles (BEV chargers and V2G)
    - Heat pumps
    - Resistive heaters
    - Micro-CHP units
    """
    nodes = n.buses.query("carrier == 'AC'").index

    n.add(
        "Bus",
        nodes + " low voltage",
        location=nodes,
        carrier="low voltage",
        unit="MWh_el",
    )

    n.add(
        "Link",
        nodes + " electricity distribution grid",
        bus0=nodes,
        bus1=nodes + " low voltage",
        p_nom_extendable=True,
        p_min_pu=-1,
        carrier="electricity distribution grid",
        efficiency=1,
        lifetime=costs.at["electricity distribution grid", "lifetime"],
        capital_cost=costs.at["electricity distribution grid", "capital_cost"],
    )

    # deduct distribution losses from electricity demand as these are included in total load
    # https://nbviewer.org/github/Open-Power-System-Data/datapackage_timeseries/blob/2020-10-06/main.ipynb
    if (
        efficiency := options["transmission_efficiency"]
        .get("electricity distribution grid", {})
        .get("efficiency_static")
    ) and "electricity distribution grid" in options["transmission_efficiency"][
        "enable"
    ]:
        logger.info(
            f"Deducting distribution losses from electricity demand: {np.around(100 * (1 - efficiency), decimals=2)}%"
        )
        n.loads_t.p_set.loc[:, n.loads.carrier == "electricity"] *= efficiency

    # this catches regular electricity load and "industry electricity" and
    # "agriculture machinery electric" and "agriculture electricity"
    loads = n.loads.index[n.loads.carrier.str.contains("electric")]
    n.loads.loc[loads, "bus"] += " low voltage"

    bevs = n.links.index[n.links.carrier == "BEV charger"]
    n.links.loc[bevs, "bus0"] += " low voltage"

    v2gs = n.links.index[n.links.carrier == "V2G"]
    n.links.loc[v2gs, "bus1"] += " low voltage"

    # industrial heat pumps (bus1 = heat) stay on the transmission grid
    hps = n.links.index[
        n.links.carrier.str.contains("heat pump")
        & ~n.links.carrier.str.fullmatch(INDUSTRY_HEAT_CARRIERS)
    ]
    n.links.loc[hps, "bus1"] += " low voltage"

    rh = n.links.index[n.links.carrier.str.contains("resistive heater")]
    n.links.loc[rh, "bus0"] += " low voltage"

    mchp = n.links.index[n.links.carrier.str.contains("micro gas")]
    n.links.loc[mchp, "bus1"] += " low voltage"

    # set existing solar to cost of utility cost rather the 50-50 rooftop-utility
    solar = n.generators.index[n.generators.carrier == "solar"]
    n.generators.loc[solar, "capital_cost"] = costs.at["solar-utility", "capital_cost"]

    fn = solar_rooftop_potentials_fn
    if len(fn) > 0:
        potential = pd.read_csv(fn, index_col=["bus", "bin"]).squeeze(axis=1)
        potential.index = potential.index.map(flatten) + " solar"

        n.add(
            "Generator",
            solar,
            suffix=" rooftop",
            bus=n.generators.loc[solar, "bus"] + " low voltage",
            carrier="solar rooftop",
            p_nom_extendable=True,
            p_nom_max=potential.loc[solar],
            marginal_cost=n.generators.loc[solar, "marginal_cost"],
            capital_cost=costs.at["solar-rooftop", "capital_cost"],
            efficiency=n.generators.loc[solar, "efficiency"],
            p_max_pu=n.generators_t.p_max_pu[solar],
            lifetime=costs.at["solar-rooftop", "lifetime"],
        )

    n.add("Carrier", "home battery")

    n.add(
        "Bus",
        nodes + " home battery",
        location=nodes,
        carrier="home battery",
        unit="MWh_el",
    )

    n.add(
        "Store",
        nodes + " home battery",
        bus=nodes + " home battery",
        location=nodes,
        e_cyclic=True,
        e_nom_extendable=True,
        carrier="home battery",
        capital_cost=costs.at["home battery storage", "capital_cost"],
        lifetime=costs.at["battery storage", "lifetime"],
    )

    n.add(
        "Link",
        nodes + " home battery charger",
        bus0=nodes + " low voltage",
        bus1=nodes + " home battery",
        carrier="home battery charger",
        efficiency=costs.at["battery inverter", "efficiency"] ** 0.5,
        capital_cost=costs.at["home battery inverter", "capital_cost"],
        p_nom_extendable=True,
        lifetime=costs.at["battery inverter", "lifetime"],
    )

    n.add(
        "Link",
        nodes + " home battery discharger",
        bus0=nodes + " home battery",
        bus1=nodes + " low voltage",
        carrier="home battery discharger",
        efficiency=costs.at["battery inverter", "efficiency"] ** 0.5,
        marginal_cost=costs.at["home battery storage", "marginal_cost"],
        p_nom_extendable=True,
        lifetime=costs.at["battery inverter", "lifetime"],
    )


def insert_gas_distribution_costs(
    n: pypsa.Network,
    costs: pd.DataFrame,
    options: dict,
) -> None:
    """
    Insert gas distribution grid costs into gas-consuming components.

    Adds distribution grid costs to decentralized gas boilers and micro-CHP units
    by increasing their capital costs. The additional cost is calculated as a factor
    of electricity distribution grid costs.

    Parameters
    ----------
    n : pypsa.Network
        The PyPSA network container object to be modified
    costs : pd.DataFrame
        Technology cost assumptions with technologies as index and cost parameters
        as columns, must include 'electricity distribution grid' with 'fixed' costs
    options : dict
        Configuration options containing at least:
        - gas_distribution_grid_cost_factor: float
          Factor to multiply electricity distribution grid costs by

    Returns
    -------
    None
        Modifies the network object in-place by updating capital costs of gas
        components

    Notes
    -----
    The function adds distribution grid costs to:
    - Decentralized gas boilers (excluding urban central heating)
    - Micro-CHP units

    The additional cost is calculated by multiplying the electricity distribution
    grid fixed cost by the gas distribution grid cost factor.
    """
    f_costs = options["gas_distribution_grid_cost_factor"]

    logger.info(
        f"Inserting gas distribution grid with investment cost factor of {f_costs}"
    )

    capital_cost = costs.at["electricity distribution grid", "capital_cost"] * f_costs

    # Add costs to decentralized gas boilers
    gas_b = n.links.index[
        n.links.carrier.str.contains("gas boiler")
        & (~n.links.carrier.str.contains("urban central"))
    ]
    n.links.loc[gas_b, "capital_cost"] += capital_cost

    # Add costs to micro CHPs
    mchp = n.links.index[n.links.carrier.str.contains("micro gas")]
    n.links.loc[mchp, "capital_cost"] += capital_cost


def add_electricity_grid_connection(n, costs):
    carriers = ["onwind", "solar", "solar-hsat"]

    gens = n.generators.index[n.generators.carrier.isin(carriers)]

    name = next(
        c
        for c in ["distribution grid reinforcement", "electricity grid connection"]
        if c in costs.index
    )
    n.generators.loc[gens, "capital_cost"] += costs.at[name, "capital_cost"]


def add_h2_gas_infrastructure(
    n,
    costs,
    pop_layout,
    h2_cavern_file,
    cavern_types,
    clustered_gas_network_file,
    gas_input_nodes,
    spatial,
    options,
):
    """
    Add hydrogen and gas infrastructure to the network.

    Parameters
    ----------
    n : pypsa.Network
        The PyPSA network container object
    costs : pd.DataFrame
        Technology cost assumptions
    pop_layout : pd.DataFrame
        Population layout with index of locations/nodes
    h2_cavern_file : str
        Path to CSV file containing hydrogen cavern storage potentials
    cavern_types : list
        List of underground storage types to consider
    clustered_gas_network_file : str, optional
        Path to CSV file containing gas network data
    gas_input_nodes : pd.DataFrame
        DataFrame containing gas input node information (LNG, pipeline, etc.)
    spatial : object, optional
        Object containing spatial information about nodes and their locations
    options : dict, optional
        Dictionary of configuration options. Defaults to empty dict if not provided.
        Key options include:
        - hydrogen_fuel_cell : bool
        - hydrogen_turbine : bool
        - hydrogen_underground_storage : bool
        - gas_network : bool
        - H2_retrofit : bool
        - H2_network : bool
        - methanation : bool
        - coal_cc : bool
        - SMR_cc : bool
        - SMR : bool
        - min_part_load_methanation : float
        - cc_fraction : float

    Returns
    -------
    None
        The function modifies the network object in-place by adding various
        storage and grid components.

    Notes
    -----
    This function adds multiple types of storage and grid infrastructure:
    - Hydrogen infrastructure (electrolysis, fuel cells, storage)
    - Gas network infrastructure
    - Carbon capture and conversion facilities (if enabled in options)
    """
    # Set defaults
    options = options or {}

    logger.info("Add hydrogen storage")

    nodes = pop_layout.index

    n.add("Carrier", "H2")

    n.add("Bus", nodes + " H2", location=nodes, carrier="H2", unit="MWh_LHV")

    n.add(
        "Link",
        nodes + " H2 Electrolysis",
        bus1=nodes + " H2",
        bus0=nodes,
        p_nom_extendable=True,
        carrier="H2 Electrolysis",
        efficiency=costs.at["electrolysis", "efficiency"],
        capital_cost=costs.at["electrolysis", "capital_cost"],
        p_min_pu=options["min_part_load_electrolysis"],
        lifetime=costs.at["electrolysis", "lifetime"],
    )

    """
    if investment_year == 2030:

        # Adding target GW of electrolysis
        # https://observatory.clean-hydrogen.europa.eu/eu-policy/eu-hydrogen-strategy-under-eu-green-deal
        n.add(
            "Link",
            nodes + " H2 Electrolysis-EU-2030",
            bus1=nodes + " H2",
            bus0=nodes,
            p_nom=40000/len(nodes),
            build_year=2030,
            p_nom_extendable=False,
            carrier="H2 Electrolysis",
            efficiency=costs.at["electrolysis", "efficiency"],
            capital_cost=costs.at["electrolysis", "capital_cost"],
            lifetime=costs.at["electrolysis", "lifetime"],
        )

    if investment_year == 2040:
        n.add(
            "GlobalConstraint",
            "H2 Electrolysis limit",
            carrier_attribute="H2 Electrolysis",
            sense="<=",
            constant=1160 * 1e6 / 3, #https://www.negawatt.org/IMG/pdf/2040_scenario_comparison_-_ambition_and_feasibility.pdf
            # confirmed by 35 Mt * 33.3 TWh / Mt https://hydrogeneurope.eu/hydrogen-is-key-building-block-2040-targets/
            # Dividing by 3 is wrong but needed to understand if it works -> snapshot_weightings
            type="operational_limit",
        )
    """

    if options["hydrogen_fuel_cell"]:
        logger.info("Adding hydrogen fuel cell for re-electrification.")

        n.add(
            "Link",
            nodes + " H2 Fuel Cell",
            bus0=nodes + " H2",
            bus1=nodes,
            p_nom_extendable=True,
            carrier="H2 Fuel Cell",
            efficiency=costs.at["fuel cell", "efficiency"],
            capital_cost=costs.at["fuel cell", "capital_cost"]
            * costs.at["fuel cell", "efficiency"],  # NB: fixed cost is per MWel
            lifetime=costs.at["fuel cell", "lifetime"],
        )

    if options["hydrogen_turbine"]:
        logger.info(
            "Adding hydrogen turbine for re-electrification. Assuming OCGT technology costs."
        )
        # TODO: perhaps replace with hydrogen-specific technology assumptions.

        n.add(
            "Link",
            nodes + " H2 turbine",
            bus0=nodes + " H2",
            bus1=nodes,
            p_nom_extendable=True,
            carrier="H2 turbine",
            efficiency=costs.at["OCGT", "efficiency"],
            capital_cost=costs.at["OCGT", "capital_cost"]
            * costs.at["OCGT", "efficiency"],  # NB: fixed cost is per MWel
            marginal_cost=costs.at["OCGT", "VOM"]
            * costs.at["OCGT", "efficiency"],  # NB: VOM is per MWel
            lifetime=costs.at["OCGT", "lifetime"],
        )

    h2_caverns = pd.read_csv(h2_cavern_file, index_col=0)

    if (
        not h2_caverns.empty
        and options["hydrogen_underground_storage"]
        and set(cavern_types).intersection(h2_caverns.columns)
    ):
        h2_caverns = h2_caverns[cavern_types].sum(axis=1)

        # only use sites with at least 2 TWh potential
        h2_caverns = h2_caverns[h2_caverns > 2]

        # convert TWh to MWh
        h2_caverns = h2_caverns * 1e6

        # clip at 1000 TWh for one location
        h2_caverns.clip(upper=1e9, inplace=True)

        logger.info("Add hydrogen underground storage")

        h2_capital_cost = costs.at["hydrogen storage underground", "capital_cost"]

        n.add(
            "Store",
            h2_caverns.index + " H2 Store",
            bus=h2_caverns.index + " H2",
            e_nom_extendable=True,
            e_nom_max=h2_caverns.values,
            e_cyclic=True,
            carrier="H2 Store",
            capital_cost=h2_capital_cost,
            lifetime=costs.at["hydrogen storage underground", "lifetime"],
        )

    # hydrogen stored overground (where not already underground)
    tech = "hydrogen storage tank type 1 including compressor"
    nodes_overground = h2_caverns.index.symmetric_difference(nodes)

    n.add(
        "Store",
        nodes_overground + " H2 Store",
        bus=nodes_overground + " H2",
        e_nom_extendable=True,
        e_cyclic=True,
        carrier="H2 Store",
        capital_cost=costs.at[tech, "capital_cost"],
        lifetime=costs.at[tech, "lifetime"],
    )

    if options["H2_retrofit"]:
        gas_pipes = pd.read_csv(clustered_gas_network_file, index_col=0)

    if options["gas_network"]:
        logger.info(
            "Add natural gas infrastructure, incl. LNG terminals, production, storage and entry-points."
        )

        add_carrier_buses(
            n=n,
            carrier="gas",
            costs=costs,
            spatial=spatial,
            options=options,
            cf_industry=None,
        )

        gas_pipes = pd.read_csv(clustered_gas_network_file, index_col=0)

        if options["H2_retrofit"]:
            gas_pipes["p_nom_max"] = gas_pipes.p_nom
            gas_pipes["p_nom_min"] = 0.0
            # 0.1 EUR/MWkm/a to prefer decommissioning to address degeneracy
            gas_pipes["capital_cost"] = 0.1 * gas_pipes.length
            gas_pipes["p_nom_extendable"] = True
        else:
            gas_pipes["p_nom_max"] = np.inf
            gas_pipes["p_nom_min"] = gas_pipes.p_nom
            gas_pipes["capital_cost"] = (
                gas_pipes.length * costs.at["CH4 (g) pipeline", "capital_cost"]
            )
            gas_pipes["p_nom_extendable"] = False

        n.add(
            "Link",
            gas_pipes.index,
            bus0=gas_pipes.bus0 + " gas",
            bus1=gas_pipes.bus1 + " gas",
            p_min_pu=gas_pipes.p_min_pu,
            p_nom=gas_pipes.p_nom,
            p_nom_extendable=gas_pipes.p_nom_extendable,
            p_nom_max=gas_pipes.p_nom_max,
            p_nom_min=gas_pipes.p_nom_min,
            length=gas_pipes.length,
            capital_cost=gas_pipes.capital_cost,
            tags=gas_pipes.name,
            carrier="gas pipeline",
            lifetime=np.inf,
        )

        # remove fossil generators where there is neither
        # production, LNG terminal, nor entry-point beyond system scope

        unique = gas_input_nodes.index.unique()
        if (n.generators.carrier == "gas primary").any():
            raise NotImplementedError(
                "industry.gas_upstream_emissions with sector.gas_network: the "
                "entry-point capacities expect the gas generators at the gas buses"
            )
        gas_i = n.generators.carrier == "gas"
        internal_i = ~n.generators.bus.map(n.buses.location).isin(unique)

        remove_i = n.generators[gas_i & internal_i].index
        n.generators.drop(remove_i, inplace=True)

        input_types = ["lng", "pipeline", "production"]
        p_nom = gas_input_nodes[input_types].sum(axis=1).rename(lambda x: x + " gas")
        n.generators.loc[gas_i, "p_nom_extendable"] = False
        n.generators.loc[gas_i, "p_nom"] = p_nom

        # add existing gas storage capacity
        gas_i = n.stores.carrier == "gas"
        e_nom = (
            gas_input_nodes["storage"]
            .rename(lambda x: x + " gas Store")
            .reindex(n.stores.index)
            .fillna(0.0)
            * 1e3
        )  # MWh_LHV
        e_nom.clip(
            upper=e_nom.quantile(0.98), inplace=True
        )  # limit extremely large storage
        n.stores.loc[gas_i, "e_nom_min"] = e_nom

        # add candidates for new gas pipelines to achieve full connectivity

        G = nx.Graph()

        gas_buses = n.buses.loc[n.buses.carrier == "gas", "location"]
        G.add_nodes_from(np.unique(gas_buses.values))

        sel = gas_pipes.p_nom > 1500
        attrs = ["bus0", "bus1", "length"]
        G.add_weighted_edges_from(gas_pipes.loc[sel, attrs].values)

        # find all complement edges
        complement_edges = pd.DataFrame(complement(G).edges, columns=["bus0", "bus1"])

        # check if network is already fully connected and only add new pipelines if not
        if len(complement_edges) > 0:
            complement_edges["length"] = complement_edges.apply(
                haversine, axis=1, args=(n,)
            )

            # apply k_edge_augmentation weighted by length of complement edges
            k_edge = options["gas_network_connectivity_upgrade"]
            if augmentation := list(
                k_edge_augmentation(G, k_edge, avail=complement_edges.values)
            ):
                new_gas_pipes = pd.DataFrame(augmentation, columns=["bus0", "bus1"])
                new_gas_pipes["length"] = new_gas_pipes.apply(
                    haversine, axis=1, args=(n,)
                )

                new_gas_pipes.index = new_gas_pipes.apply(
                    lambda x: f"gas pipeline new {x.bus0} <-> {x.bus1}", axis=1
                )

                n.add(
                    "Link",
                    new_gas_pipes.index,
                    bus0=new_gas_pipes.bus0 + " gas",
                    bus1=new_gas_pipes.bus1 + " gas",
                    p_min_pu=-1,  # new gas pipes are bidirectional
                    p_nom_extendable=True,
                    length=new_gas_pipes.length,
                    capital_cost=new_gas_pipes.length
                    * costs.at["CH4 (g) pipeline", "capital_cost"],
                    carrier="gas pipeline new",
                    lifetime=costs.at["CH4 (g) pipeline", "lifetime"],
                )

    if options["H2_retrofit"]:
        logger.info("Add retrofitting options of existing CH4 pipes to H2 pipes.")

        fr = "gas pipeline"
        to = "H2 pipeline retrofitted"
        h2_pipes = gas_pipes.rename(index=lambda x: x.replace(fr, to))

        n.add(
            "Link",
            h2_pipes.index,
            bus0=h2_pipes.bus0 + " H2",
            bus1=h2_pipes.bus1 + " H2",
            p_min_pu=-1.0,  # allow that all H2 retrofit pipelines can be used in both directions
            p_nom_max=h2_pipes.p_nom * options["H2_retrofit_capacity_per_CH4"],
            p_nom_extendable=True,
            length=h2_pipes.length,
            capital_cost=costs.at["H2 (g) pipeline repurposed", "capital_cost"]
            * h2_pipes.length,
            tags=h2_pipes.name,
            carrier="H2 pipeline retrofitted",
            lifetime=costs.at["H2 (g) pipeline repurposed", "lifetime"],
        )

    if options["H2_network"]:
        logger.info("Add options for new hydrogen pipelines.")

        h2_pipes = create_network_topology(
            n, "H2 pipeline ", carriers=["DC", "gas pipeline"]
        )
        h2_buses_loc = n.buses.query("carrier == 'H2'").location  # noqa: F841
        h2_pipes = h2_pipes.query("bus0 in @h2_buses_loc and bus1 in @h2_buses_loc")

        # TODO Add efficiency losses
        n.add(
            "Link",
            h2_pipes.index,
            bus0=h2_pipes.bus0.values + " H2",
            bus1=h2_pipes.bus1.values + " H2",
            p_min_pu=-1,
            p_nom_extendable=True,
            length=h2_pipes.length.values,
            capital_cost=costs.at["H2 (g) pipeline", "capital_cost"]
            * h2_pipes.length.values,
            carrier="H2 pipeline",
            lifetime=costs.at["H2 (g) pipeline", "lifetime"],
        )

    if options["methanation"]:
        n.add(
            "Link",
            spatial.nodes,
            suffix=" Sabatier",
            bus0=nodes + " H2",
            bus1=spatial.gas.nodes,
            bus2=spatial.co2.nodes,
            p_nom_extendable=True,
            carrier="Sabatier",
            p_min_pu=options["min_part_load_methanation"],
            efficiency=costs.at["methanation", "efficiency"],
            efficiency2=-costs.at["methanation", "efficiency"]
            * costs.at["gas", "CO2 intensity"],
            capital_cost=costs.at["methanation", "capital_cost"]
            * costs.at["methanation", "efficiency"],  # costs given per kW_gas
            lifetime=costs.at["methanation", "lifetime"],
        )

    if options["coal_cc"]:
        efficiency_cc = (
            costs.at["coal", "efficiency"]
            - (
                costs.at["biomass CHP capture", "electricity-input"]
                + costs.at["biomass CHP capture", "compression-electricity-input"]
            )
            * costs.at["coal", "CO2 intensity"]
        )
        n.add(
            "Link",
            spatial.nodes,
            suffix=" coal CC",
            bus0=spatial.coal.nodes,
            bus1=spatial.nodes,
            bus2="co2 atmosphere",
            bus3=spatial.co2.nodes,
            marginal_cost=costs.at["coal", "efficiency"]
            * costs.at["coal", "VOM"],  # NB: VOM is per MWel
            capital_cost=costs.at["coal", "efficiency"]
            * costs.at["coal", "capital_cost"]
            + costs.at["biomass CHP capture", "capital_cost"]
            * costs.at["coal", "CO2 intensity"],  # NB: fixed cost is per MWel
            p_nom_extendable=True,
            carrier="coal",
            efficiency=efficiency_cc,
            efficiency2=costs.at["coal", "CO2 intensity"]
            * (1 - costs.at["biomass CHP capture", "capture_rate"]),
            efficiency3=costs.at["coal", "CO2 intensity"]
            * costs.at["biomass CHP capture", "capture_rate"],
            lifetime=costs.at["coal", "lifetime"],
        )

    min_part_load_smr = 0.7  # ADB
    if options["endo_industry"]["policy_scenario"] == "deindustrial":
        min_part_load_smr = 0.1
    elif options["min_part_load_steel"] == 0:  # proxy for flex scenarios
        min_part_load_smr = 0.0

    if options["SMR_cc"]:
        n.add(
            "Link",
            spatial.nodes,
            suffix=" SMR CC",
            bus0=spatial.gas.nodes,
            bus1=nodes + " H2",
            bus2="co2 atmosphere",
            bus3=spatial.co2.nodes,
            p_nom_extendable=True,
            p_min_pu=min_part_load_smr,
            carrier="SMR CC",
            efficiency=costs.at["SMR CC", "efficiency"],
            efficiency2=costs.at["gas", "CO2 intensity"] * (1 - options["cc_fraction"]),
            efficiency3=costs.at["gas", "CO2 intensity"] * options["cc_fraction"],
            capital_cost=costs.at["SMR CC", "capital_cost"],
            lifetime=costs.at["SMR CC", "lifetime"],
        )

    if options["SMR"]:
        n.add(
            "Link",
            nodes + " SMR",
            bus0=spatial.gas.nodes,
            bus1=nodes + " H2",
            bus2="co2 atmosphere",
            p_nom_extendable=True,
            p_min_pu=min_part_load_smr,
            carrier="SMR",
            efficiency=costs.at["SMR", "efficiency"],
            efficiency2=costs.at["gas", "CO2 intensity"],
            capital_cost=costs.at["SMR", "capital_cost"],
            lifetime=costs.at["SMR", "lifetime"],
        )


def check_land_transport_shares(shares):
    # Sums up the shares, ignoring None values
    total_share = sum(filter(None, shares))
    if total_share != 1:
        logger.warning(
            f"Total land transport shares sum up to {total_share:.2%},"
            "corresponding to increased or decreased demand assumptions."
        )


def get_temp_efficency(
    car_efficiency,
    temperature,
    deadband_lw,
    deadband_up,
    degree_factor_lw,
    degree_factor_up,
):
    """
    Correct temperature depending on heating and cooling for respective car
    type.
    """
    # temperature correction for EVs
    dd = transport_degree_factor(
        temperature,
        deadband_lw,
        deadband_up,
        degree_factor_lw,
        degree_factor_up,
    )

    temp_eff = 1 / (1 + dd)

    return car_efficiency * temp_eff


def add_EVs(
    n: pypsa.Network,
    avail_profile: pd.DataFrame,
    dsm_profile: pd.DataFrame,
    p_set: pd.Series,
    electric_share: pd.Series,
    number_cars: pd.Series,
    temperature: pd.DataFrame,
    spatial: SimpleNamespace,
    options: dict,
) -> None:
    """
    Add electric vehicle (EV) infrastructure to the network.

    Creates EV batteries, chargers, and optional vehicle-to-grid (V2G) components
    with temperature-dependent efficiency and demand-side management capabilities.

    Parameters
    ----------
    n : pypsa.Network
        The PyPSA network container object to be modified
    avail_profile : pd.DataFrame
        Availability profile for EV charging with snapshots as index and nodes as columns
    dsm_profile : pd.DataFrame
        Demand-side management profile defining minimum state of charge
        with snapshots as index and nodes as columns
    p_set : pd.Series
        Base power demand profile for EVs
    electric_share : pd.Series
        Share of electric vehicles per node
    number_cars : pd.Series
        Number of cars per node
    temperature : pd.DataFrame
        Ambient temperature per node and timestamp
    spatial : SimpleNamespace
        Spatial configuration containing at least:
        - nodes: list or Index of node names
    options : dict
        Configuration options containing at least:
        - transport_electric_efficiency: float
        - transport_heating_deadband_lower: float
        - transport_heating_deadband_upper: float
        - EV_lower_degree_factor: float
        - EV_upper_degree_factor: float
        - bev_charge_rate: float
        - bev_charge_efficiency: float
        - bev_dsm: bool
        - bev_energy: float
        - bev_dsm_availability: float
        - v2g: bool

    Returns
    -------
    None
        Modifies the network object in-place by adding EV components

    Notes
    -----
    Components added to the network:
    - EV battery buses for each node
    - EV loads with temperature-corrected efficiency
    - BEV chargers with availability profiles
    - Optional EV battery storage if DSM is enabled
    - Optional V2G links if V2G is enabled

    The function accounts for temperature effects on efficiency and implements
    a rolling average smoothing for the power profile.
    """
    # Add EV battery carrier and buses
    n.add("Carrier", "EV battery")

    n.add(
        "Bus",
        spatial.nodes,
        suffix=" EV battery",
        location=spatial.nodes,
        carrier="EV battery",
        unit="MWh_el",
    )

    # Calculate temperature-corrected efficiency
    car_efficiency = options["transport_electric_efficiency"]
    efficiency = get_temp_efficency(
        car_efficiency,
        temperature,
        options["transport_heating_deadband_lower"],
        options["transport_heating_deadband_upper"],
        options["EV_lower_degree_factor"],
        options["EV_upper_degree_factor"],
    )

    # Apply rolling average smoothing to power profile
    p_shifted = (p_set + cycling_shift(p_set, 1) + cycling_shift(p_set, 2)) / 3
    cyclic_eff = p_set.div(p_shifted)
    efficiency *= cyclic_eff

    # Calculate load profile
    profile = electric_share * p_set.div(efficiency)

    # Add EV load
    n.add(
        "Load",
        spatial.nodes,
        suffix=" land transport EV",
        bus=spatial.nodes + " EV battery",
        carrier="land transport EV",
        p_set=profile.loc[n.snapshots],
    )

    # Add BEV chargers
    p_nom = number_cars * options["bev_charge_rate"] * electric_share
    n.add(
        "Link",
        spatial.nodes,
        suffix=" BEV charger",
        bus0=spatial.nodes,
        bus1=spatial.nodes + " EV battery",
        p_nom=p_nom,
        carrier="BEV charger",
        p_max_pu=avail_profile.loc[n.snapshots, spatial.nodes],
        lifetime=1,
        efficiency=options["bev_charge_efficiency"],
    )

    # Add demand-side management components if enabled
    if options["bev_dsm"]:
        e_nom = (
            number_cars
            * options["bev_energy"]
            * options["bev_dsm_availability"]
            * electric_share
        )

        n.add(
            "Store",
            spatial.nodes,
            suffix=" EV battery",
            bus=spatial.nodes + " EV battery",
            carrier="EV battery",
            e_cyclic=True,
            e_nom=e_nom,
            e_max_pu=1,
            e_min_pu=dsm_profile.loc[n.snapshots, spatial.nodes],
        )

        # Add vehicle-to-grid if enabled
        if options["v2g"]:
            n.add(
                "Link",
                spatial.nodes,
                suffix=" V2G",
                bus1=spatial.nodes,
                bus0=spatial.nodes + " EV battery",
                p_nom=p_nom * options["bev_dsm_availability"],
                carrier="V2G",
                p_max_pu=avail_profile.loc[n.snapshots, spatial.nodes],
                lifetime=1,
                efficiency=options["bev_charge_efficiency"],
            )


def add_fuel_cell_cars(
    n: pypsa.Network,
    p_set: pd.Series,
    fuel_cell_share: float,
    temperature: pd.Series,
    options: dict,
    spatial: SimpleNamespace,
) -> None:
    """
    Add hydrogen fuel cell vehicles to the network as hydrogen loads.

    Creates temperature-dependent hydrogen demand profiles for fuel cell vehicles
    based on transport energy demand, fuel cell share, and temperature-dependent
    efficiency factors.

    Parameters
    ----------
    n : pypsa.Network
        The PyPSA network container object to be modified
    p_set : pd.Series
        Base transport energy demand profile
    fuel_cell_share : float
        Share of transport demand met by fuel cell vehicles (between 0 and 1)
    temperature : pd.Series
        Temperature time series used for efficiency correction
    options : dict
        Configuration options containing at least:
        - transport_fuel_cell_efficiency: float
          Base efficiency of fuel cell vehicles
        - transport_heating_deadband_lower: float
          Lower temperature threshold for efficiency correction
        - transport_heating_deadband_upper: float
          Upper temperature threshold for efficiency correction
        - ICE_lower_degree_factor: float
          Efficiency correction factor for low temperatures
        - ICE_upper_degree_factor: float
          Efficiency correction factor for high temperatures
    spatial : SimpleNamespace
        Spatial configuration containing at least:
        - nodes: list of network nodes
        - h2.nodes: list of hydrogen bus locations

    Returns
    -------
    None
        Modifies the network object in-place by adding fuel cell vehicle loads

    Notes
    -----
    The hydrogen demand is calculated by:
    1. Applying temperature-dependent efficiency corrections
    2. Converting transport energy demand to hydrogen demand
    3. Scaling by the fuel cell vehicle share
    """
    car_efficiency = options["transport_fuel_cell_efficiency"]

    # Calculate temperature-corrected efficiency
    efficiency = get_temp_efficency(
        car_efficiency,
        temperature,
        options["transport_heating_deadband_lower"],
        options["transport_heating_deadband_upper"],
        options["ICE_lower_degree_factor"],
        options["ICE_upper_degree_factor"],
    )

    # Calculate hydrogen demand profile
    profile = fuel_cell_share * p_set.div(efficiency)

    # Add hydrogen load for fuel cell vehicles
    n.add(
        "Load",
        spatial.nodes,
        suffix=" land transport fuel cell",
        bus=spatial.h2.nodes,
        carrier="land transport fuel cell",
        p_set=profile.loc[n.snapshots],
    )


def add_ice_cars(
    n: pypsa.Network,
    costs: pd.DataFrame,
    p_set: pd.DataFrame,
    ice_share: pd.DataFrame,
    temperature: pd.DataFrame,
    cf_industry: pd.DataFrame,
    spatial: SimpleNamespace,
    options: dict,
) -> None:
    """
    Add internal combustion engine (ICE) vehicles to the network.

    Creates the necessary infrastructure for representing ICE vehicles in the
    transport sector, including oil buses, temperature-dependent efficiency,
    and CO2 emissions. Can model demand either regionally or aggregated at EU level.

    Parameters
    ----------
    n : pypsa.Network
        The PyPSA network container object to be modified
    costs : pd.DataFrame
        Technology cost assumptions with technologies as index and cost parameters
        as columns, must include 'oil' with 'CO2 intensity'
    p_set : pd.DataFrame
        Transport demand time series
    ice_share : pd.DataFrame
        Share of internal combustion engines in transport demand
    temperature : pd.DataFrame
        Hourly temperature time series per node
    cf_industry : pd.DataFrame
        Industrial capacity factors for oil demand
    spatial : SimpleNamespace
        Spatial resolution configuration containing at least:
        - oil.land_transport: names for transport nodes
        - oil.demand_locations: locations of demand
        - oil.nodes: names of oil supply nodes
    options : dict
        Configuration options containing at least:
        - transport_ice_efficiency: float for baseline ICE efficiency
        - transport_heating_deadband_lower: float for lower temperature threshold
        - transport_heating_deadband_upper: float for upper temperature threshold
        - ICE_lower_degree_factor: float for low temperature efficiency impact
        - ICE_upper_degree_factor: float for high temperature efficiency impact
        - regional_oil_demand: bool for regional vs EU-wide demand modeling

    Returns
    -------
    None
        Modifies the network object in-place by adding ICE-related components

    Notes
    -----
    The function adds:
    - Oil carrier buses
    - Temperature-dependent transport oil demand
    - Links from oil supply to transport with CO2 emissions
    """
    add_carrier_buses(
        n=n,
        carrier="oil",
        costs=costs,
        spatial=spatial,
        options=options,
        cf_industry=cf_industry,
    )

    car_efficiency = options["transport_ice_efficiency"]

    # Calculate temperature-corrected efficiency
    efficiency = get_temp_efficency(
        car_efficiency,
        temperature,
        options["transport_heating_deadband_lower"],
        options["transport_heating_deadband_upper"],
        options["ICE_lower_degree_factor"],
        options["ICE_upper_degree_factor"],
    )

    # Calculate oil demand profile
    profile = ice_share * p_set.div(efficiency).rename(
        columns=lambda x: x + " land transport oil"
    )

    if not options["regional_oil_demand"]:
        profile = profile.sum(axis=1).to_frame(name="EU land transport oil")

    # Add transport oil buses
    n.add(
        "Bus",
        spatial.oil.land_transport,
        location=spatial.oil.demand_locations,
        carrier="land transport oil",
        unit="land transport",
    )

    # Add transport oil demand
    n.add(
        "Load",
        spatial.oil.land_transport,
        bus=spatial.oil.land_transport,
        carrier="land transport oil",
        p_set=profile.loc[n.snapshots],
    )

    # Add oil supply links with CO2 emissions
    n.add(
        "Link",
        spatial.oil.land_transport,
        bus0=spatial.oil.nodes,
        bus1=spatial.oil.land_transport,
        bus2="co2 atmosphere",
        carrier="land transport oil",
        efficiency2=costs.at["oil", "CO2 intensity"],
        p_nom_extendable=True,
    )


def add_land_transport(
    n,
    costs,
    transport_demand_file,
    transport_data_file,
    avail_profile_file,
    dsm_profile_file,
    temp_air_total_file,
    cf_industry,
    options,
    spatial,
    investment_year,
    nodes,
) -> None:
    """
    Add land transport demand and infrastructure to the network.

    Parameters
    ----------
    n : pypsa.Network
        The PyPSA network container object
    costs : pd.DataFrame
        Cost assumptions for different technologies
    transport_demand_file : str
        Path to CSV file containing transport demand in driven km [100 km]
    transport_data_file : str
        Path to CSV file containing number of cars per region
    avail_profile_file : str
        Path to CSV file containing availability profiles
    dsm_profile_file : str
        Path to CSV file containing demand-side management profiles
    temp_air_total_file : str
        Path to netCDF file containing air temperature data
    options : dict
        Dictionary containing configuration options, specifically:
        - land_transport_fuel_cell_share
        - land_transport_electric_share
        - land_transport_ice_share
    spatial : SimpleNamespace
        Configuration options containing at least spatial information on nodes, h2 and oil
    investment_year : int
        Year for which to get the transport shares
    nodes : list-like
        List of spatial nodes to consider

    Returns
    -------
    None
        Modifies the network object in-place by adding transport-related
        components and their properties.

    Notes
    -----
    The function adds different types of land transport (electric vehicles,
    fuel cell vehicles, and internal combustion engines) to the network
    based on specified shares and profiles.
    """
    if logger:
        logger.info("Add land transport")

    # read in transport demand in units driven km [100 km]
    transport = pd.read_csv(transport_demand_file, index_col=0, parse_dates=True)
    number_cars = pd.read_csv(transport_data_file, index_col=0)["number cars"]
    avail_profile = pd.read_csv(avail_profile_file, index_col=0, parse_dates=True)
    dsm_profile = pd.read_csv(dsm_profile_file, index_col=0, parse_dates=True)

    # exogenous share of passenger car type
    engine_types = ["fuel_cell", "electric", "ice"]
    shares = pd.Series()
    for engine in engine_types:
        share_key = f"land_transport_{engine}_share"
        shares[engine] = get(options[share_key], investment_year)
        if logger:
            logger.info(f"{engine} share: {shares[engine] * 100}%")

    check_land_transport_shares(shares)

    p_set = transport[nodes]

    # temperature for correction factor for heating/cooling
    temperature = xr.open_dataarray(temp_air_total_file).to_pandas()

    if shares["electric"] > 0:
        add_EVs(
            n,
            avail_profile,
            dsm_profile,
            p_set,
            shares["electric"],
            number_cars,
            temperature,
            spatial,
            options,
        )

    if shares["fuel_cell"] > 0:
        add_fuel_cell_cars(
            n=n,
            p_set=p_set,
            fuel_cell_share=shares["fuel_cell"],
            temperature=temperature,
            options=options,
            spatial=spatial,
        )
    if shares["ice"] > 0:
        add_ice_cars(
            n,
            costs,
            p_set,
            shares["ice"],
            temperature,
            cf_industry,
            spatial,
            options,
        )


def build_heat_demand(
    n, hourly_heat_demand_file, pop_weighted_energy_totals, heating_efficiencies
):
    """
    Build heat demand time series and adjust electricity load to account for electric heating.

    Parameters
    ----------
    n : pypsa.Network
        The PyPSA network container object
    hourly_heat_demand_file : str
        Path to netCDF file containing hourly heat demand data
    pop_weighted_energy_totals : pd.DataFrame
        Population-weighted energy totals containing columns for total and
        electricity consumption for different sectors and uses
    heating_efficiencies : dict
        Dictionary mapping sector and use combinations to their heating efficiencies

    Returns
    -------
    pd.DataFrame
        Heat demand time series with hierarchical columns for different sectors
        and uses (residential/services, water/space)

    Notes
    -----
    The function:
    - Constructs heat demand profiles for different sectors and uses
    - Adjusts the electricity load profiles by subtracting electric heating
    - Modifies the network object in-place by updating n.loads_t.p_set
    """
    heat_demand_shape = (
        xr.open_dataset(hourly_heat_demand_file).to_dataframe().unstack(level=1)
    )

    sectors = [sector.value for sector in HeatSector]
    uses = ["water", "space"]

    heat_demand = {}
    electric_heat_supply = {}
    for sector, use in product(sectors, uses):
        name = f"{sector} {use}"

        # efficiency for final energy to thermal energy service
        eff = pop_weighted_energy_totals.index.str[:2].map(
            heating_efficiencies[f"total {sector} {use} efficiency"]
        )

        heat_demand[name] = (
            heat_demand_shape[name] / heat_demand_shape[name].sum()
        ).multiply(pop_weighted_energy_totals[f"total {sector} {use}"] * eff) * 1e6
        electric_heat_supply[name] = (
            heat_demand_shape[name] / heat_demand_shape[name].sum()
        ).multiply(pop_weighted_energy_totals[f"electricity {sector} {use}"]) * 1e6

    heat_demand = pd.concat(heat_demand, axis=1)
    electric_heat_supply = pd.concat(electric_heat_supply, axis=1)

    # subtract from electricity load since heat demand already in heat_demand
    electric_nodes = n.loads.index[n.loads.carrier == "electricity"]
    n.loads_t.p_set[electric_nodes] = (
        n.loads_t.p_set[electric_nodes]
        - electric_heat_supply.T.groupby(level=1).sum().T[electric_nodes]
    )

    return heat_demand


def apply_monthly_fuel_prices(n, prices: pd.DataFrame, investment_year: int) -> None:
    """
    Monthly fuel prices of the investment year (columns carrier, year, month,
    eur_per_mwh): the supply generators of a carrier (at a bus of that carrier)
    get the price of the snapshot's month as marginal cost. Horizons without
    data keep the annual price.
    """
    prices = prices[prices.year == investment_year]
    month = pd.Series(n.snapshots.month, index=n.snapshots)
    for carrier, df in prices.groupby("carrier"):
        # also behind a refining/upstream step ("<carrier> primary")
        supply = [carrier, carrier + " primary"]
        gens = n.generators.index[
            n.generators.carrier.isin(supply)
            & n.generators.bus.map(n.buses.carrier).isin(supply)
        ]
        if gens.empty:
            continue
        price = month.map(df.set_index("month").eur_per_mwh)
        if price.isna().any():
            raise ValueError(f"Monthly {carrier} prices of {investment_year} incomplete")
        for gen in gens:
            n.generators_t.marginal_cost[gen] = price.values
        logger.info(
            f"Monthly {carrier} prices of {investment_year} for {list(gens)}: "
            f"{price.min():.1f}-{price.max():.1f} EUR/MWh, mean {price.mean():.1f}"
        )


def latest_statistics(statistics: pd.DataFrame) -> pd.DataFrame:
    """Rows of each country's latest year of the district heating statistics."""
    return statistics[statistics.year == statistics.groupby("country").year.transform("max")]


# tCO2 per MWh of the fossil fraction of waste (IPCC 2006, vol. 5, ch. 5:
# fossil carbon of municipal solid waste, about 91.7 kgCO2/GJ)
WASTE_FOSSIL_CO2 = 0.330
WASTE_BOILER_EFFICIENCY = 0.85


def add_existing_waste_incineration(n, statistics, costs):
    """
    Waste incineration of district heating, from the CHP and heat-only waste
    heat per country of the latest year of ``statistics`` (Eurostat), constant
    over the horizons (waste keeps being burnt).

    Per node with district heating: a free "waste for district heating"
    supply with the annual fuel as constant availability (fuel = heat / heat
    efficiency: cost data "waste CHP", heat-only 0.85), split over a
    country's nodes by district-heat demand, feeding an "urban central waste
    CHP" (power, heat) and an "urban central waste boiler". CO2 = fossil share
    of the waste heat x WASTE_FOSSIL_CO2; municipal waste incineration is
    outside ETS1, so these carriers are not ETS-covered.
    """
    data = latest_statistics(statistics)
    data = data[data.item.isin(["chp", "heat_only"])]
    waste = data[data.fuel == "waste"].pivot_table(index="country", columns="item", values="twh")
    fossil = data[data.fuel == "waste_fossil"].groupby("country").twh.sum()
    waste = waste.reindex(columns=["chp", "heat_only"]).fillna(0)
    fossil_share = (fossil / waste.sum(axis=1)).clip(upper=1).fillna(0)

    dh = n.buses[n.buses.carrier == "urban central heat"]
    loads = n.loads[n.loads.bus.isin(dh.index)]
    demand = (
        n.loads_t.p_set.reindex(columns=loads.index)
        .fillna(loads.p_set)
        .mul(n.snapshot_weightings.generators, axis=0)
        .sum()
        .groupby(loads.bus)
        .sum()
        .reindex(dh.index)
        .fillna(0)
    )
    nodes = dh.location
    country = nodes.str[:2]
    share = demand / demand.groupby(country).transform("sum")
    eff_el = costs.at["waste CHP", "efficiency"]
    eff_heat = costs.at["waste CHP", "efficiency-heat"]
    fuel_chp = (country.map(waste.chp) * share * 1e6 / eff_heat / 8760).fillna(0)  # MW
    fuel_boiler = (
        country.map(waste.heat_only) * share * 1e6 / WASTE_BOILER_EFFICIENCY / 8760
    ).fillna(0)
    keep = (fuel_chp + fuel_boiler) > 1
    if not keep.any():
        return
    nodes, fuel_chp, fuel_boiler = nodes[keep], fuel_chp[keep], fuel_boiler[keep]
    co2 = country[keep].map(fossil_share).fillna(0) * WASTE_FOSSIL_CO2
    supply = nodes + " waste for district heating"

    n.add("Carrier", ["waste for district heating", "urban central waste CHP", "urban central waste boiler"])
    n.add("Bus", supply.values, location=nodes.values, carrier="waste for district heating", unit="MWh_th")
    n.add(
        "Generator",
        supply.values,
        bus=supply.values,
        carrier="waste for district heating",
        p_nom=(fuel_chp + fuel_boiler).values,
    )
    n.add(
        "Link",
        (nodes + " urban central waste CHP").values,
        bus0=supply.values,
        bus1=nodes.values,
        bus2=(nodes + " urban central heat").values,
        bus3="co2 atmosphere",
        carrier="urban central waste CHP",
        p_nom=fuel_chp.values,
        efficiency=eff_el,
        efficiency2=eff_heat,
        efficiency3=co2.values,
        marginal_cost=costs.at["waste CHP", "VOM"] * eff_el,
    )
    n.add(
        "Link",
        (nodes + " urban central waste boiler").values,
        bus0=supply.values,
        bus1=(nodes + " urban central heat").values,
        bus2="co2 atmosphere",
        carrier="urban central waste boiler",
        p_nom=fuel_boiler.values,
        efficiency=WASTE_BOILER_EFFICIENCY,
        efficiency2=co2.values,
    )
    logger.info(
        f"Existing waste incineration: {(fuel_chp * eff_heat).sum() / 1e3:.1f} GW heat "
        f"in CHPs, {(fuel_boiler * WASTE_BOILER_EFFICIENCY).sum() / 1e3:.1f} GW in boilers"
    )


def calibrate_district_heat_share(
    n,
    heat_demand,
    dist_fraction,
    urban_fraction,
    statistics,
    dh_options,
    investment_year,
    space_reduction=0.0,
):
    """
    District heat share calibrated to the delivered district heat of the latest
    year of ``statistics`` (Eurostat: households and services).

    Today's share of a country = delivered district heat / annual building heat
    demand of its nodes (the same share at each node), with the space heat
    reduced by ``space_reduction`` (the exogenous reduction of the first
    planning horizon: the statistics already reflect today's buildings); from
    there the share grows towards the potential with the progress of the
    investment year, as in build_district_heat_share. Countries without data
    keep their share.
    """
    data = latest_statistics(statistics)
    data = data[(data.item == "consumption") & (data.fuel == "households_services")]
    target = data.set_index("country").twh * 1e6  # MWh
    today = heat_demand.copy()
    space = [c for c in today.columns if c[0].endswith(" space")]
    today[space] *= 1 - space_reduction
    annual = (
        today.T.groupby(level=1)
        .sum()
        .T.mul(n.snapshot_weightings.generators, axis=0)
        .sum()
        .reindex(dist_fraction.index)
    )
    country = pd.Series(dist_fraction.index.str[:2], index=dist_fraction.index)
    base = country.map(target) / annual.groupby(country).transform("sum")
    calibrated = base.notna()

    potential = dh_options["potential"]
    if isinstance(potential, dict):
        potential = country.map(potential).fillna(potential.get("default", 0.0))
    urban = pd.concat([urban_fraction, base], axis=1).max(axis=1)
    progress = get(dh_options["progress"], investment_year)
    share = base + (urban * potential - base).clip(lower=0) * progress

    dist_fraction = dist_fraction.where(~calibrated, share)
    urban_fraction = urban_fraction.where(~calibrated, urban)
    logger.info(
        f"District heat share calibrated to statistics for {calibrated.sum()} nodes; "
        f"progress {progress:.0%}, mean share {dist_fraction.mean():.2%}"
    )
    return dist_fraction, urban_fraction


def add_heat(
    n: pypsa.Network,
    costs: pd.DataFrame,
    cop_profiles_file: str,
    direct_heat_source_utilisation_profile_file: str,
    hourly_heat_demand_total_file: str,
    ptes_e_max_pu_file: str,
    ptes_direct_utilisation_profile: str,
    ates_e_nom_max: str,
    ates_capex_as_fraction_of_geothermal_heat_source: float,
    ates_recovery_factor: float,
    enable_ates: bool,
    ates_marginal_cost_charger: float,
    district_heat_share_file: str,
    solar_thermal_total_file: str,
    retro_cost_file: str,
    floor_area_file: str,
    heat_source_profile_files: dict[str, str],
    heat_dsm_profile_file: str,
    params: dict,
    pop_weighted_energy_totals: pd.DataFrame,
    heating_efficiencies: pd.DataFrame,
    pop_layout: pd.DataFrame,
    spatial: object,
    options: dict,
    investment_year: int,
):
    """
    Add heat sector to the network including heat demand, heat pumps, storage, and conversion technologies.

    Parameters
    ----------
    n : pypsa.Network
        The PyPSA network object
    costs : pd.DataFrame
        DataFrame containing cost information for different technologies
    cop_profiles_file : str
        Path to NetCDF file containing coefficient of performance (COP) values for heat pumps
    direct_heat_source_utilisation_profile_file : str
        Path to NetCDF file containing direct heat source utilisation profiles
    hourly_heat_demand_total_file : str
        Path to CSV file containing hourly heat demand data
    ptes_e_max_pu_file : str
        Path to CSV file containing pit thermal energy storage max energy per unit profiles.
    ptes_direct_utilisation_profile : str
        Path to file containing pit thermal energy storage direct utilisation profiles.
    ates_e_nom_max : str
        Path to file containing aquifer thermal energy storage nominal max energy.
    ates_capex_as_fraction_of_geothermal_heat_source : float
        ATES capital cost as fraction of geothermal heat source cost.
    ates_recovery_factor : float
        ATES recovery factor.
    enable_ates : bool
        Whether to enable aquifer thermal energy storage.
    ates_marginal_cost_charger : float
        Marginal cost for ATES charger.
    district_heat_share_file : str
        Path to CSV file containing district heating share information
    solar_thermal_total_file : str
        Path to NetCDF file containing solar thermal generation data
    retro_cost_file : str
        Path to CSV file containing retrofitting costs
    floor_area_file : str
        Path to CSV file containing floor area data
    heat_source_profile_files : dict[str, str]
        Dictionary mapping heat source names to their data file paths
    heat_dsm_profile_file : str
        Path to CSV file containing demand-side management profiles for heat
    params : dict
        Dictionary containing parameters including:
        - heat_pump_sources
        - heat_utilisation_potentials
        - direct_utilisation_heat_sources
    pop_weighted_energy_totals : pd.DataFrame
        Population-weighted energy totals by region
    heating_efficiencies : pd.DataFrame
        Heating system efficiencies
    pop_layout : pd.DataFrame
        Population layout data with columns for fraction and country
    spatial : object
        Object containing spatial data with attributes for different carriers (gas, co2, etc.)
    options : dict
        Dictionary containing configuration options for heat sector components
    investment_year : int
        Year for which to get the heat sector components and costs

    Returns
    -------
    None
        Modifies the network object in-place by adding heat sector components

    Notes
    -----
    The function adds various heat sector components to the network including:
    - Heat demand for different sectors (residential, services)
    - Heat pumps with different heat sources
    - Thermal energy storage if enabled
    - Gas boilers if enabled
    - Solar thermal if enabled
    - Combined heat and power (CHP) plants if enabled
    - Building retrofitting options if enabled
    """
    logger.info("Add heat sector")

    sectors = [sector.value for sector in HeatSector]

    heat_demand = build_heat_demand(
        n,
        hourly_heat_demand_total_file,
        pop_weighted_energy_totals,
        heating_efficiencies,
    )

    cop = xr.open_dataarray(cop_profiles_file)
    direct_heat_profile = xr.open_dataarray(direct_heat_source_utilisation_profile_file)
    district_heat_info = pd.read_csv(district_heat_share_file, index_col=0)
    dist_fraction = district_heat_info["district fraction of node"]
    urban_fraction = district_heat_info["urban fraction"]
    if options["district_heating"].get("statistics"):
        dist_fraction, urban_fraction = calibrate_district_heat_share(
            n,
            heat_demand,
            dist_fraction,
            urban_fraction,
            pd.read_csv(options["district_heating"]["statistics"], comment="#"),
            options["district_heating"],
            investment_year,
            space_reduction=get(
                options["reduce_space_heat_exogenously_factor"],
                min(options["reduce_space_heat_exogenously_factor"], key=lambda y: abs(int(y) - 2025)),
            )
            if options["reduce_space_heat_exogenously"]
            else 0.0,
        )

    # NB: must add costs of central heating afterwards (EUR 400 / kWpeak, 50a, 1% FOM from Fraunhofer ISE)

    # exogenously reduce space heat demand
    if options["reduce_space_heat_exogenously"]:
        dE = get(options["reduce_space_heat_exogenously_factor"], investment_year)
        logger.info(f"Assumed space heat reduction of {dE:.2%}")
        for sector in sectors:
            heat_demand[sector + " space"] = (1 - dE) * heat_demand[sector + " space"]

    if options["solar_thermal"]:
        solar_thermal = (
            xr.open_dataarray(solar_thermal_total_file)
            .to_pandas()
            .reindex(index=n.snapshots)
        )
        # 1e3 converts from W/m^2 to MW/(1000m^2) = kW/m^2
        solar_thermal = options["solar_cf_correction"] * solar_thermal / 1e3

    for heat_system in (
        HeatSystem
    ):  # this loops through all heat systems defined in _entities.HeatSystem
        overdim_factor = options["overdimension_heat_generators"][
            heat_system.central_or_decentral
        ]
        if heat_system == HeatSystem.URBAN_CENTRAL:
            nodes = dist_fraction.index[dist_fraction > 0]
        else:
            nodes = pop_layout.index

        n.add("Carrier", f"{heat_system} heat")

        n.add(
            "Bus",
            nodes + f" {heat_system.value} heat",
            location=nodes,
            carrier=f"{heat_system.value} heat",
            unit="MWh_th",
        )

        # if heat_system == HeatSystem.URBAN_CENTRAL and options["central_heat_vent"]:
        if options["heat_vent"][heat_system.system_type.value]:
            n.add(
                "Generator",
                nodes + f" {heat_system} heat vent",
                bus=nodes + f" {heat_system} heat",
                location=nodes,
                carrier=f"{heat_system} heat vent",
                p_nom_extendable=True,
                p_max_pu=0,
                p_min_pu=-1,
                unit="MWh_th",
                marginal_cost=-params["sector"]["marginal_cost_heat_vent"],
            )

        ## Add heat load
        factor = heat_system.heat_demand_weighting(
            urban_fraction=urban_fraction[nodes], dist_fraction=dist_fraction[nodes]
        )
        if heat_system != HeatSystem.URBAN_CENTRAL:
            heat_load = (
                heat_demand[
                    [
                        heat_system.sector.value + " water",
                        heat_system.sector.value + " space",
                    ]
                ]
                .T.groupby(level=1)
                .sum()
                .T[nodes]
                .multiply(factor)
            )

        else:
            heat_load = (
                heat_demand.T.groupby(level=1)
                .sum()
                .T[nodes]
                .multiply(
                    factor * (1 + options["district_heating"]["district_heating_loss"])
                )
            )

        n.add(
            "Load",
            nodes,
            suffix=f" {heat_system} heat",
            bus=nodes + f" {heat_system} heat",
            carrier=f"{heat_system} heat",
            p_set=heat_load.loc[n.snapshots],
        )

        if options["residential_heat"]["dsm"]["enable"] and heat_system in [
            HeatSystem.RESIDENTIAL_RURAL,
            HeatSystem.RESIDENTIAL_URBAN_DECENTRAL,
            HeatSystem.URBAN_CENTRAL,
        ]:
            factor = heat_system.heat_demand_weighting(
                urban_fraction=urban_fraction[nodes], dist_fraction=dist_fraction[nodes]
            )

            heat_dsm_profile = pd.read_csv(
                heat_dsm_profile_file,
                header=1,
                index_col=0,
                parse_dates=True,
            )[nodes].reindex(n.snapshots)

            e_nom = (
                heat_demand[["residential space"]]
                .T.groupby(level=1)
                .sum()
                .T[nodes]
                .multiply(factor)
            )

            heat_dsm_restriction_value = get(
                options["residential_heat"]["dsm"]["restriction_value"], investment_year
            )
            heat_dsm_profile = heat_dsm_profile * heat_dsm_restriction_value
            e_nom = e_nom.max()

            # Allow to overshoot or undercool the target temperatures / heat demand in dsm
            e_min_pu, e_max_pu = 0, 0
            if "overheat" in options["residential_heat"]["dsm"]["direction"]:
                e_max_pu = heat_dsm_profile
            if "undercool" in options["residential_heat"]["dsm"]["direction"]:
                e_min_pu = (-1) * heat_dsm_profile

            # Thermal (standing) losses of buildings assumed to be the same as decentralized water tanks
            n.add(
                "Store",
                nodes,
                suffix=f" {heat_system} heat dsm",
                bus=nodes + f" {heat_system} heat",
                carrier=f"{heat_system} heat dsm",
                standing_loss=costs.at[
                    "decentral water tank storage", "standing_losses"
                ]
                / 100,  # convert %/hour into unit/hour
                e_cyclic=True,
                e_nom=e_nom,
                e_max_pu=e_max_pu,
                e_min_pu=e_min_pu,
            )

            logger.info(f"Adding DSM in {heat_system} heating.")

        if options["tes"]:
            n.add("Carrier", f"{heat_system} water tanks")

            n.add(
                "Bus",
                nodes + f" {heat_system} water tanks",
                location=nodes,
                carrier=f"{heat_system} water tanks",
                unit="MWh_th",
            )

            energy_to_power_ratio_water_tanks = costs.at[
                heat_system.central_or_decentral + " water tank storage",
                "energy to power ratio",
            ]

            n.add(
                "Link",
                nodes,
                suffix=f" {heat_system} water tanks charger",
                bus0=nodes + f" {heat_system} heat",
                bus1=nodes + f" {heat_system} water tanks",
                efficiency=costs.at[
                    heat_system.central_or_decentral + " water tank charger",
                    "efficiency",
                ],
                carrier=f"{heat_system} water tanks charger",
                p_nom_extendable=True,
                marginal_cost=costs.at["water tank charger", "marginal_cost"],
                lifetime=costs.at[
                    heat_system.central_or_decentral + " water tank storage", "lifetime"
                ],
            )

            n.add(
                "Link",
                nodes,
                suffix=f" {heat_system} water tanks discharger",
                bus0=nodes + f" {heat_system} water tanks",
                bus1=nodes + f" {heat_system} heat",
                carrier=f"{heat_system} water tanks discharger",
                efficiency=costs.at[
                    heat_system.central_or_decentral + " water tank discharger",
                    "efficiency",
                ],
                p_nom_extendable=True,
                lifetime=costs.at[
                    heat_system.central_or_decentral + " water tank storage", "lifetime"
                ],
            )

            n.links.loc[
                nodes + f" {heat_system} water tanks charger", "energy to power ratio"
            ] = energy_to_power_ratio_water_tanks

            n.add(
                "Store",
                nodes,
                suffix=f" {heat_system} water tanks",
                bus=nodes + f" {heat_system} water tanks",
                e_cyclic=True,
                e_nom_extendable=True,
                carrier=f"{heat_system} water tanks",
                standing_loss=costs.at[
                    heat_system.central_or_decentral + " water tank storage",
                    "standing_losses",
                ]
                / 100,  # convert %/hour into unit/hour
                capital_cost=costs.at[
                    heat_system.central_or_decentral + " water tank storage",
                    "capital_cost",
                ],
                lifetime=costs.at[
                    heat_system.central_or_decentral + " water tank storage", "lifetime"
                ],
            )

            if heat_system == HeatSystem.URBAN_CENTRAL:
                n.add("Carrier", f"{heat_system} water pits")

                n.add(
                    "Bus",
                    nodes + f" {heat_system} water pits",
                    location=nodes,
                    carrier=f"{heat_system} water pits",
                    unit="MWh_th",
                )

                energy_to_power_ratio_water_pit = costs.at[
                    "central water pit storage", "energy to power ratio"
                ]

                n.add(
                    "Link",
                    nodes,
                    suffix=f" {heat_system} water pits charger",
                    bus0=nodes + f" {heat_system} heat",
                    bus1=nodes + f" {heat_system} water pits",
                    efficiency=costs.at[
                        "central water pit charger",
                        "efficiency",
                    ],
                    carrier=f"{heat_system} water pits charger",
                    p_nom_extendable=True,
                    lifetime=costs.at["central water pit storage", "lifetime"],
                    marginal_cost=costs.at[
                        "central water pit charger", "marginal_cost"
                    ],
                )

                if options["district_heating"]["ptes"]["supplemental_heating"][
                    "enable"
                ]:
                    ptes_supplemental_heating_required = (
                        xr.open_dataarray(ptes_direct_utilisation_profile)
                        .sel(name=nodes)
                        .to_pandas()
                        .reindex(index=n.snapshots)
                    )
                else:
                    ptes_supplemental_heating_required = 1

                n.add(
                    "Link",
                    nodes,
                    suffix=f" {heat_system} water pits discharger",
                    bus0=nodes + f" {heat_system} water pits",
                    bus1=nodes + f" {heat_system} heat",
                    carrier=f"{heat_system} water pits discharger",
                    efficiency=costs.at[
                        "central water pit discharger",
                        "efficiency",
                    ]
                    * ptes_supplemental_heating_required,
                    p_nom_extendable=True,
                    lifetime=costs.at["central water pit storage", "lifetime"],
                )
                n.links.loc[
                    nodes + f" {heat_system} water pits charger",
                    "energy to power ratio",
                ] = energy_to_power_ratio_water_pit

                if options["district_heating"]["ptes"]["dynamic_capacity"]:
                    # Load pre-calculated e_max_pu profiles
                    e_max_pu_data = xr.open_dataarray(ptes_e_max_pu_file)
                    e_max_pu = (
                        e_max_pu_data.sel(name=nodes)
                        .to_pandas()
                        .reindex(index=n.snapshots)
                    )
                else:
                    e_max_pu = 1

                n.add(
                    "Store",
                    nodes,
                    suffix=f" {heat_system} water pits",
                    bus=nodes + f" {heat_system} water pits",
                    e_cyclic=True,
                    e_nom_extendable=True,
                    e_max_pu=e_max_pu,
                    carrier=f"{heat_system} water pits",
                    standing_loss=costs.at[
                        "central water pit storage", "standing_losses"
                    ]
                    / 100,  # convert %/hour into unit/hour
                    capital_cost=costs.at["central water pit storage", "capital_cost"],
                    lifetime=costs.at["central water pit storage", "lifetime"],
                )

        if enable_ates and heat_system == HeatSystem.URBAN_CENTRAL:
            n.add("Carrier", f"{heat_system} aquifer thermal energy storage")

            n.add(
                "Bus",
                nodes + f" {heat_system} aquifer thermal energy storage",
                location=nodes,
                carrier=f"{heat_system} aquifer thermal energy storage",
                unit="MWh_th",
            )

            n.add(
                "Link",
                nodes + f" {heat_system} aquifer thermal energy storage charger",
                bus0=nodes + f" {heat_system} heat",
                bus1=nodes + f" {heat_system} aquifer thermal energy storage",
                efficiency=1.0,
                carrier=f"{heat_system} aquifer thermal energy storage charger",
                p_nom_extendable=True,
                lifetime=costs.at["central geothermal heat source", "lifetime"],
                marginal_cost=ates_marginal_cost_charger,
                capital_cost=costs.at["central geothermal heat source", "capital_cost"]
                * ates_capex_as_fraction_of_geothermal_heat_source
                / 2,
            )

            n.add(
                "Link",
                nodes + f" {heat_system} aquifer thermal energy storage discharger",
                bus1=nodes + f" {heat_system} heat",
                bus0=nodes + f" {heat_system} aquifer thermal energy storage",
                efficiency=1.0,
                carrier=f"{heat_system} aquifer thermal energy storage discharger",
                p_nom_extendable=True,
                lifetime=costs.at["central geothermal heat source", "lifetime"],
                capital_cost=costs.at["central geothermal heat source", "capital_cost"]
                * ates_capex_as_fraction_of_geothermal_heat_source
                / 2,
            )

            ates_e_nom_max = pd.read_csv(ates_e_nom_max, index_col=0)["ates_potential"]
            n.add(
                "Store",
                nodes,
                suffix=f" {heat_system} aquifer thermal energy storage",
                bus=nodes + f" {heat_system} aquifer thermal energy storage",
                e_cyclic=True,
                e_nom_extendable=True,
                e_nom_max=ates_e_nom_max[nodes],
                carrier=f"{heat_system} aquifer thermal energy storage",
                standing_loss=1 - ates_recovery_factor ** (1 / 8760),
                lifetime=costs.at["central geothermal heat source", "lifetime"],
            )

        ## Add heat pumps
        for heat_source in params.heat_pump_sources[heat_system.system_type.value]:
            costs_name_heat_pump = heat_system.heat_pump_costs_name(heat_source)

            cop_heat_pump = (
                cop.sel(
                    heat_system=heat_system.system_type.value,
                    heat_source=heat_source,
                    name=nodes,
                )
                .to_pandas()
                .reindex(index=n.snapshots)
                if options["time_dep_hp_cop"]
                else costs.loc[[costs_name_heat_pump], ["efficiency"]]
            )

            if heat_source in params.limited_heat_sources:
                # get potential
                p_max_source = pd.read_csv(
                    heat_source_profile_files[heat_source],
                    index_col=0,
                    parse_dates=True,
                ).squeeze()[nodes]

                # if only dimension is nodes, convert series to dataframe with columns as nodes and index as snapshots
                if p_max_source.ndim == 1:
                    p_max_source = pd.DataFrame(
                        [p_max_source] * len(n.snapshots),
                        index=n.snapshots,
                        columns=nodes,
                    )

                # add resource
                heat_carrier = f"{heat_system} {heat_source} heat"
                n.add("Carrier", heat_carrier)
                n.add(
                    "Bus",
                    nodes,
                    location=nodes,
                    suffix=f" {heat_carrier}",
                    carrier=heat_carrier,
                )

                # TODO: implement better handling of zero-cost heat sources
                try:
                    capital_cost = (
                        costs.at[
                            heat_system.heat_source_costs_name(heat_source),
                            "capital_cost",
                        ]
                        * overdim_factor
                    )
                    lifetime = costs.at[
                        heat_system.heat_source_costs_name(heat_source), "lifetime"
                    ]
                except KeyError:
                    logger.warning(
                        f"Heat source {heat_source} not found in cost data. Assuming zero cost and infinite lifetime."
                    )
                    capital_cost = 0.0
                    lifetime = np.inf

                n.add(
                    "Generator",
                    nodes,
                    suffix=f" {heat_carrier}",
                    bus=nodes + f" {heat_carrier}",
                    carrier=heat_carrier,
                    p_nom_extendable=True,
                    capital_cost=capital_cost,
                    lifetime=lifetime,
                    p_nom_max=p_max_source.max(),
                    p_max_pu=p_max_source / p_max_source.max(),
                )
                # add heat pump converting source heat + electricity to urban central heat
                n.add(
                    "Link",
                    nodes,
                    suffix=f" {heat_system} {heat_source} heat pump",
                    bus0=nodes + f" {heat_system} heat",
                    bus1=nodes,
                    bus2=nodes + f" {heat_carrier}",
                    carrier=f"{heat_system} {heat_source} heat pump",
                    efficiency=(1 / cop_heat_pump.clip(lower=0.001)).squeeze(),
                    efficiency2=(1 - (1 / cop_heat_pump.clip(lower=0.001))).squeeze(),
                    capital_cost=costs.at[costs_name_heat_pump, "capital_cost"]
                    * overdim_factor,
                    p_nom_extendable=True,
                    p_min_pu=(
                        -cop_heat_pump / cop_heat_pump.clip(lower=0.001)
                    ).squeeze(),
                    p_max_pu=0,
                    lifetime=costs.at[costs_name_heat_pump, "lifetime"],
                )

                if heat_source in params.direct_utilisation_heat_sources:
                    # 1 if source temperature exceeds forward temperature, 0 otherwise:
                    efficiency_direct_utilisation = (
                        direct_heat_profile.sel(
                            heat_source=heat_source,
                            name=nodes,
                        )
                        .to_pandas()
                        .reindex(index=n.snapshots)
                    )
                    # add link for direct usage of heat source when source temperature exceeds forward temperature
                    n.add(
                        "Link",
                        nodes,
                        suffix=f" {heat_system} {heat_source} heat direct utilisation",
                        bus0=nodes + f" {heat_carrier}",
                        bus1=nodes + f" {heat_system} heat",
                        efficiency=efficiency_direct_utilisation,
                        carrier=f"{heat_system} {heat_source} heat direct utilisation",
                        p_nom_extendable=True,
                    )

            if (
                not options["district_heating"]["ptes"]["supplemental_heating"][
                    "enable"
                ]
                and options["district_heating"]["ptes"]["supplemental_heating"][
                    "booster_heat_pump"
                ]
            ):
                raise ValueError(
                    "'booster_heat_pump' is true, but 'enable' is false in 'supplemental_heating'."
                )

            if (
                heat_source in params.temperature_limited_stores
                and options["district_heating"]["ptes"]["supplemental_heating"][
                    "enable"
                ]
                and options["district_heating"]["ptes"]["supplemental_heating"][
                    "booster_heat_pump"
                ]
            ):
                n.add(
                    "Link",
                    nodes,
                    suffix=f" {heat_system} {heat_source} heat pump",
                    bus0=nodes + f" {heat_system} heat",
                    bus1=nodes,
                    bus2=nodes + f" {heat_system} water pits",
                    carrier=f"{heat_system} {heat_source} heat pump",
                    efficiency=(1 / (cop_heat_pump - 1).clip(lower=0.001)).squeeze(),
                    efficiency2=(1 - 1 / cop_heat_pump.clip(lower=0.001)).squeeze(),
                    capital_cost=costs.at[costs_name_heat_pump, "capital_cost"]
                    * overdim_factor,
                    p_nom_extendable=True,
                    p_min_pu=(
                        -cop_heat_pump / cop_heat_pump.clip(lower=0.001)
                    ).squeeze(),
                    p_max_pu=0,
                    lifetime=costs.at[costs_name_heat_pump, "lifetime"],
                )

            else:
                n.add(
                    "Link",
                    nodes,
                    suffix=f" {heat_system} {heat_source} heat pump",
                    bus0=nodes + f" {heat_system} heat",
                    bus1=nodes,
                    carrier=f"{heat_system} {heat_source} heat pump",
                    efficiency=(1 / cop_heat_pump.clip(lower=0.001)).squeeze(),
                    capital_cost=costs.at[costs_name_heat_pump, "capital_cost"]
                    * overdim_factor,
                    p_min_pu=(
                        -cop_heat_pump / cop_heat_pump.clip(lower=0.001)
                    ).squeeze(),
                    p_max_pu=0,
                    p_nom_extendable=True,
                    lifetime=costs.at[costs_name_heat_pump, "lifetime"],
                )

        if options["resistive_heaters"]:
            key = f"{heat_system.central_or_decentral} resistive heater"

            n.add(
                "Link",
                nodes + f" {heat_system} resistive heater",
                bus0=nodes,
                bus1=nodes + f" {heat_system} heat",
                carrier=f"{heat_system} resistive heater",
                efficiency=costs.at[key, "efficiency"],
                capital_cost=costs.at[key, "efficiency"]
                * costs.at[key, "capital_cost"]
                * overdim_factor,
                p_nom_extendable=True,
                lifetime=costs.at[key, "lifetime"],
            )

        if options["boilers"]:
            key = f"{heat_system.central_or_decentral} gas boiler"

            n.add(
                "Link",
                nodes + f" {heat_system} gas boiler",
                p_nom_extendable=True,
                bus0=spatial.gas.df.loc[nodes, "nodes"].values,
                bus1=nodes + f" {heat_system} heat",
                bus2="co2 atmosphere",
                carrier=f"{heat_system} gas boiler",
                efficiency=costs.at[key, "efficiency"],
                efficiency2=costs.at["gas", "CO2 intensity"],
                capital_cost=costs.at[key, "efficiency"]
                * costs.at[key, "capital_cost"]
                * overdim_factor,
                lifetime=costs.at[key, "lifetime"],
            )

        if options["solar_thermal"]:
            n.add("Carrier", f"{heat_system} solar thermal")

            n.add(
                "Generator",
                nodes,
                suffix=f" {heat_system} solar thermal collector",
                bus=nodes + f" {heat_system} heat",
                carrier=f"{heat_system} solar thermal",
                p_nom_extendable=True,
                capital_cost=costs.at[
                    heat_system.central_or_decentral + " solar thermal", "capital_cost"
                ]
                * overdim_factor,
                p_max_pu=solar_thermal[nodes],
                lifetime=costs.at[
                    heat_system.central_or_decentral + " solar thermal", "lifetime"
                ],
            )

        if options["chp"]["enable"] and heat_system == HeatSystem.URBAN_CENTRAL:
            # add non-biomass CHP; biomass CHP is added in biomass section
            for fuel in options["chp"]["fuel"]:
                if fuel == "solid biomass":
                    # Solid biomass CHP is added in add_biomass
                    continue
                fuel_nodes = getattr(spatial, fuel).df
                n.add(
                    "Link",
                    nodes + f" urban central {fuel} CHP",
                    bus0=fuel_nodes.loc[nodes, "nodes"].values,
                    bus1=nodes,
                    bus2=nodes + " urban central heat",
                    bus3="co2 atmosphere",
                    carrier=f"urban central {fuel} CHP",
                    p_nom_extendable=True,
                    capital_cost=costs.at["central gas CHP", "capital_cost"]
                    * costs.at["central gas CHP", "efficiency"],
                    marginal_cost=costs.at["central gas CHP", "VOM"]
                    * costs.at["central gas CHP", "efficiency"],  # NB: VOM is per MWel
                    efficiency=costs.at["central gas CHP", "efficiency"],
                    efficiency2=costs.at["central gas CHP", "efficiency"]
                    / costs.at["central gas CHP", "c_b"],
                    efficiency3=costs.at[fuel, "CO2 intensity"],
                    lifetime=costs.at["central gas CHP", "lifetime"],
                )

                n.add(
                    "Link",
                    nodes + f" urban central {fuel} CHP CC",
                    bus0=fuel_nodes.loc[nodes, "nodes"].values,
                    bus1=nodes,
                    bus2=nodes + " urban central heat",
                    bus3="co2 atmosphere",
                    bus4=spatial.co2.df.loc[nodes, "nodes"].values,
                    carrier=f"urban central {fuel} CHP CC",
                    p_nom_extendable=True,
                    capital_cost=costs.at["central gas CHP", "capital_cost"]
                    * costs.at["central gas CHP", "efficiency"]
                    + costs.at["biomass CHP capture", "capital_cost"]
                    * costs.at[fuel, "CO2 intensity"],
                    marginal_cost=costs.at["central gas CHP", "VOM"]
                    * costs.at["central gas CHP", "efficiency"],  # NB: VOM is per MWel
                    efficiency=costs.at["central gas CHP", "efficiency"]
                    - costs.at[fuel, "CO2 intensity"]
                    * (
                        costs.at["biomass CHP capture", "electricity-input"]
                        + costs.at[
                            "biomass CHP capture", "compression-electricity-input"
                        ]
                    ),
                    efficiency2=costs.at["central gas CHP", "efficiency"]
                    / costs.at["central gas CHP", "c_b"]
                    + costs.at[fuel, "CO2 intensity"]
                    * (
                        costs.at["biomass CHP capture", "heat-output"]
                        + costs.at["biomass CHP capture", "compression-heat-output"]
                        - costs.at["biomass CHP capture", "heat-input"]
                    ),
                    efficiency3=costs.at[fuel, "CO2 intensity"]
                    * (1 - costs.at["biomass CHP capture", "capture_rate"]),
                    efficiency4=costs.at[fuel, "CO2 intensity"]
                    * costs.at["biomass CHP capture", "capture_rate"],
                    lifetime=costs.at["central gas CHP", "lifetime"],
                )

        if (
            options["chp"]["enable"]
            and options["chp"]["micro_chp"]
            and heat_system.value != "urban central"
        ):
            n.add(
                "Link",
                nodes + f" {heat_system} micro gas CHP",
                p_nom_extendable=True,
                bus0=spatial.gas.df.loc[nodes, "nodes"].values,
                bus1=nodes,
                bus2=nodes + f" {heat_system} heat",
                bus3="co2 atmosphere",
                carrier=heat_system.value + " micro gas CHP",
                efficiency=costs.at["micro CHP", "efficiency"],
                efficiency2=costs.at["micro CHP", "efficiency-heat"],
                efficiency3=costs.at["gas", "CO2 intensity"],
                capital_cost=costs.at["micro CHP", "capital_cost"],
                lifetime=costs.at["micro CHP", "lifetime"],
            )

    if options["retrofitting"]["retro_endogen"]:
        logger.info("Add retrofitting endogenously")

        # retrofitting data 'retro_data' with 'costs' [EUR/m^2] and heat
        # demand 'dE' [per unit of original heat demand] for each country and
        # different retrofitting strengths [additional insulation thickness in m]
        retro_data = pd.read_csv(
            retro_cost_file,
            index_col=[0, 1],
            skipinitialspace=True,
            header=[0, 1],
        )
        # heated floor area [10^6 * m^2] per country
        floor_area_file = pd.read_csv(floor_area_file, index_col=[0, 1])

        n.add("Carrier", "retrofitting")

        # share of space heat demand 'w_space' of total heat demand
        w_space = {}
        for sector in sectors:
            w_space[sector] = heat_demand[sector + " space"] / (
                heat_demand[sector + " space"] + heat_demand[sector + " water"]
            )
        w_space["tot"] = (
            heat_demand["services space"] + heat_demand["residential space"]
        ) / heat_demand.T.groupby(level=[1]).sum().T

        for name in n.loads[
            n.loads.carrier.isin([str(x) + " heat" for x in HeatSystem])
        ].index:
            node = n.buses.loc[name, "location"]
            ct = pop_layout.loc[node, "ct"]

            # weighting 'f' depending on the size of the population at the node
            if "urban central" in name:
                f = dist_fraction[node]
            elif "urban decentral" in name:
                f = urban_fraction[node] - dist_fraction[node]
            else:
                f = 1 - urban_fraction[node]
            if f == 0:
                continue
            # get sector name ("residential"/"services"/or both "tot" for urban central)
            if "services" in name:
                sec = "services"
            elif "residential" in name:
                sec = "residential"
            elif "urban central" in name:
                sec = "tot"
            else:
                raise ValueError(f"Unknown sector in {name}")

            # get floor aread at node and region (urban/rural) in m^2
            floor_area_node = (
                pop_layout.loc[node].fraction * floor_area_file.loc[ct, "value"] * 10**6
            ).loc[sec] * f
            # total heat demand at node [MWh]
            demand = n.loads_t.p_set[name]

            # space heat demand at node [MWh]
            space_heat_demand = demand * w_space[sec][node]
            # normed time profile of space heat demand 'space_pu' (values between 0-1),
            # p_max_pu/p_min_pu of retrofitting generators
            space_pu = (
                (space_heat_demand / space_heat_demand.max())
                .to_frame(name=node)
                .fillna(0)
            )

            # minimum heat demand 'dE' after retrofitting in units of original heat demand (values between 0-1)
            dE = retro_data.loc[(ct, sec), ("dE")]
            # get additional energy savings 'dE_diff' between the different retrofitting strengths/generators at one node
            dE_diff = abs(dE.diff()).fillna(1 - dE.iloc[0])
            # convert costs Euro/m^2 -> Euro/MWh
            capital_cost = (
                retro_data.loc[(ct, sec), ("cost")]
                * floor_area_node
                / ((1 - dE) * space_heat_demand.max())
            )
            if space_heat_demand.max() == 0:
                capital_cost = capital_cost.apply(lambda b: 0 if b == np.inf else b)

            # number of possible retrofitting measures 'strengths' (set in list at config.yaml 'l_strength')
            # given in additional insulation thickness [m]
            # for each measure, a retrofitting generator is added at the node
            strengths = retro_data.columns.levels[1]

            # check that ambitious retrofitting has higher costs per MWh than moderate retrofitting
            if (capital_cost.diff() < 0).sum():
                logger.warning(f"Costs are not linear for {ct} {sec}")
                s = capital_cost[(capital_cost.diff() < 0)].index
                strengths = strengths.drop(s)

            # reindex normed time profile of space heat demand back to hourly resolution
            space_pu = space_pu.reindex(index=heat_demand.index).ffill()

            # add for each retrofitting strength a generator with heat generation profile following the profile of the heat demand
            for strength in strengths:
                node_name = " ".join(name.split(" ")[2::])
                n.add(
                    "Generator",
                    [node],
                    suffix=" retrofitting " + strength + " " + node_name,
                    bus=name,
                    carrier="retrofitting",
                    p_nom_extendable=True,
                    p_nom_max=dE_diff[strength]
                    * space_heat_demand.max(),  # maximum energy savings for this renovation strength
                    p_max_pu=space_pu,
                    p_min_pu=space_pu,
                    country=ct,
                    capital_cost=capital_cost[strength]
                    * options["retrofitting"]["cost_factor"],
                )


def add_methanol(
    n: pypsa.Network,
    costs: pd.DataFrame,
    options: dict,
    spatial: SimpleNamespace,
    pop_layout: pd.DataFrame,
) -> None:
    """
    Add methanol-related components to the network.

    Adds methanol infrastructure including production, conversion, and power
    generation facilities based on specified options. Components can include
    biomass-to-methanol plants (with and without carbon capture), methanol
    power plants, and methanol reforming facilities.

    Parameters
    ----------
    n : pypsa.Network
        The PyPSA network container object to be modified
    costs : pd.DataFrame
        Technology cost assumptions with technologies as index and cost parameters
        as columns
    options : dict
        Configuration options containing at least:
        - methanol: dict with boolean flags for different methanol technologies
        - biomass: bool indicating if biomass technologies are enabled
    spatial : SimpleNamespace
        Spatial resolution and location-specific parameters for component placement
    pop_layout : pd.DataFrame
        Population data per node used for methanol power plant placement

    Returns
    -------
    None
        Modifies the network object in-place by adding methanol-related components

    Notes
    -----
    The function checks the following methanol options:
    - biomass_to_methanol: Enables biomass to methanol conversion
    - biomass_to_methanol_cc: Enables biomass to methanol with carbon capture
    - methanol_to_power: Enables methanol power plants
    - methanol_reforming: Enables methanol reforming
    - methanol_reforming_cc: Enables methanol reforming with carbon capture
    """
    methanol_options = options["methanol"]
    if not any(
        v if isinstance(v, bool) else any(v.values()) for v in methanol_options.values()
    ):
        return

    logger.info("Add methanol")
    add_carrier_buses(
        n=n,
        carrier="methanol",
        costs=costs,
        spatial=spatial,
        options=options,
    )

    if options["biomass"]:
        if methanol_options["biomass_to_methanol"]:
            add_biomass_to_methanol(n=n, costs=costs, spatial=spatial)

        if methanol_options["biomass_to_methanol_cc"]:
            add_biomass_to_methanol_cc(n=n, costs=costs, spatial=spatial)

    if methanol_options["methanol_to_power"]:
        add_methanol_to_power(
            n=n,
            costs=costs,
            pop_layout=pop_layout,
            spatial=spatial,
            options=options,
            types=methanol_options["methanol_to_power"],
        )

    if methanol_options["methanol_reforming"]:
        add_methanol_reforming(n=n, costs=costs, spatial=spatial)

    if methanol_options["methanol_reforming_cc"]:
        add_methanol_reforming_cc(n=n, costs=costs, spatial=spatial, options=options)


def add_biomass(
    n,
    costs,
    options,
    spatial,
    cf_industry,
    pop_layout,
    biomass_potentials_file,
    biomass_transport_costs_file=None,
    nyears=1,
):
    """
    Add biomass-related components to the PyPSA network.

    This function adds various biomass-related components including biogas,
    solid biomass, municipal solid waste, biomass transport, and different
    biomass conversion technologies (CHP, boilers, BtL, BioSNG, etc.).

    Parameters
    ----------
    n : pypsa.Network
        The PyPSA network container object
    costs : pd.DataFrame
        DataFrame containing technology cost assumptions
    options : dict
        Dictionary of configuration options including keys like:
        - gas_network : bool
        - biomass_transport : bool
        - biomass_spatial : bool
        - municipal_solid_waste : bool
        - biomass_to_liquid : bool
        - etc.
    spatial : object
        Object containing spatial information about different carriers (gas, biomass, etc.)
    cf_industry : dict
        Dictionary containing industrial sector configuration
    pop_layout : pd.DataFrame
        DataFrame containing population layout information
    biomass_potentials_file : str
        Path to CSV file containing biomass potentials data
    biomass_transport_costs_file : str, optional
        Path to CSV file containing biomass transport costs data.
        Required if biomass_transport or biomass_spatial options are True.
    nyears : float
        Number of years for which to scale the biomass potentials.

    Returns
    -------
    None
        The function modifies the network object in-place by adding
        biomass-related components.

    Notes
    -----
    The function adds various types of biomass-related components depending
    on the options provided, including:
    - Biogas and solid biomass generators
    - Municipal solid waste if enabled
    - Biomass transport infrastructure
    - Biomass conversion technologies (CHP, boilers, BtL, BioSNG)
    - Carbon capture options for different processes
    """
    logger.info("Add biomass")

    biomass_potentials = pd.read_csv(biomass_potentials_file, index_col=0) * nyears

    # need to aggregate potentials if gas not nodally resolved
    if options["gas_network"]:
        biogas_potentials_spatial = biomass_potentials["biogas"].rename(
            index=lambda x: x + " biogas"
        )
        unsustainable_biogas_potentials_spatial = biomass_potentials[
            "unsustainable biogas"
        ].rename(index=lambda x: x + " biogas")
    else:
        biogas_potentials_spatial = biomass_potentials["biogas"].sum()
        unsustainable_biogas_potentials_spatial = biomass_potentials[
            "unsustainable biogas"
        ].sum()

    if options.get("biomass_spatial", options["biomass_transport"]):
        solid_biomass_potentials_spatial = biomass_potentials["solid biomass"].rename(
            index=lambda x: x + " solid biomass"
        )
        msw_biomass_potentials_spatial = biomass_potentials[
            "municipal solid waste"
        ].rename(index=lambda x: x + " municipal solid waste")
        unsustainable_solid_biomass_potentials_spatial = biomass_potentials[
            "unsustainable solid biomass"
        ].rename(index=lambda x: x + " unsustainable solid biomass")
        unsustainable_liquid_biofuel_potentials_spatial = biomass_potentials[
            "unsustainable bioliquids"
        ].rename(index=lambda x: x + " unsustainable bioliquids")

    else:
        solid_biomass_potentials_spatial = biomass_potentials["solid biomass"].sum()
        msw_biomass_potentials_spatial = biomass_potentials[
            "municipal solid waste"
        ].sum()
        unsustainable_solid_biomass_potentials_spatial = biomass_potentials[
            "unsustainable solid biomass"
        ].sum()
        unsustainable_liquid_biofuel_potentials_spatial = biomass_potentials[
            "unsustainable bioliquids"
        ].sum()

    n.add("Carrier", "biogas")
    n.add("Carrier", "solid biomass")

    if (
        options["municipal_solid_waste"]
        and not options["industry"]
        and not (cf_industry["waste_to_energy"] or cf_industry["waste_to_energy_cc"])
    ):
        logger.warning(
            "Flag municipal_solid_waste can be only used with industry "
            "sector waste to energy."
            "Setting municipal_solid_waste=False."
        )
        options["municipal_solid_waste"] = False

    if options["municipal_solid_waste"]:
        n.add("Carrier", "municipal solid waste")

        n.add(
            "Bus",
            spatial.msw.nodes,
            location=spatial.msw.locations,
            carrier="municipal solid waste",
        )

        n.add(
            "Generator",
            spatial.msw.nodes,
            bus=spatial.msw.nodes,
            carrier="municipal solid waste",
            p_nom=msw_biomass_potentials_spatial,
            marginal_cost=0,  # costs.at["municipal solid waste", "fuel"],
            e_sum_min=msw_biomass_potentials_spatial,
            e_sum_max=msw_biomass_potentials_spatial,
        )

    n.add(
        "Bus",
        spatial.gas.biogas,
        location=spatial.gas.locations,
        carrier="biogas",
        unit="MWh_LHV",
    )

    n.add(
        "Bus",
        spatial.biomass.nodes,
        location=spatial.biomass.locations,
        carrier="solid biomass",
        unit="MWh_LHV",
    )

    n.add(
        "Generator",
        spatial.gas.biogas,
        bus=spatial.gas.biogas,
        carrier="biogas",
        p_nom=biogas_potentials_spatial,
        marginal_cost=costs.at["biogas", "fuel"],
        e_sum_min=0,
        e_sum_max=biogas_potentials_spatial,
    )

    n.add(
        "Generator",
        spatial.biomass.nodes,
        bus=spatial.biomass.nodes,
        carrier="solid biomass",
        p_nom=solid_biomass_potentials_spatial,
        marginal_cost=costs.at["solid biomass", "fuel"],
        e_sum_min=0,
        e_sum_max=solid_biomass_potentials_spatial,
    )

    if options["solid_biomass_import"].get("enable", False):
        biomass_import_price = options["solid_biomass_import"]["price"]
        # convert TWh in MWh
        biomass_import_max_amount = (
            options["solid_biomass_import"]["max_amount"] * 1e6 * nyears
        )
        biomass_import_upstream_emissions = options["solid_biomass_import"][
            "upstream_emissions_factor"
        ]

        logger.info(
            "Adding biomass import with cost %.2f EUR/MWh, a limit of %.2f TWh, and embedded emissions of %.2f%%",
            biomass_import_price,
            options["solid_biomass_import"]["max_amount"],
            biomass_import_upstream_emissions * 100,
        )

        n.add("Carrier", "solid biomass import")

        n.add(
            "Bus",
            ["EU solid biomass import"],
            location="EU",
            carrier="solid biomass import",
        )

        n.add(
            "Store",
            ["solid biomass import"],
            bus=["EU solid biomass import"],
            carrier="solid biomass import",
            e_nom=biomass_import_max_amount,
            marginal_cost=biomass_import_price,
            e_initial=biomass_import_max_amount,
        )

        n.add(
            "Link",
            spatial.biomass.nodes,
            suffix=" solid biomass import",
            bus0=["EU solid biomass import"],
            bus1=spatial.biomass.nodes,
            bus2="co2 atmosphere",
            carrier="solid biomass import",
            efficiency=1.0,
            efficiency2=biomass_import_upstream_emissions
            * costs.at["solid biomass", "CO2 intensity"],
            p_nom_extendable=True,
        )

    if biomass_potentials.filter(like="unsustainable").sum().sum() > 0:
        n.add(
            "Generator",
            spatial.gas.biogas,
            suffix=" unsustainable",
            bus=spatial.gas.biogas,
            carrier="unsustainable biogas",
            p_nom=unsustainable_biogas_potentials_spatial,
            p_nom_extendable=False,
            marginal_cost=costs.at["biogas", "fuel"],
            e_sum_min=unsustainable_biogas_potentials_spatial,
            e_sum_max=unsustainable_biogas_potentials_spatial,
        )

        n.add(
            "Generator",
            spatial.biomass.nodes_unsustainable,
            bus=spatial.biomass.nodes,
            carrier="unsustainable solid biomass",
            p_nom=unsustainable_solid_biomass_potentials_spatial,
            p_nom_extendable=False,
            marginal_cost=costs.at["fuelwood", "fuel"],
            e_sum_min=unsustainable_solid_biomass_potentials_spatial,
            e_sum_max=unsustainable_solid_biomass_potentials_spatial,
        )

        n.add(
            "Bus",
            spatial.biomass.bioliquids,
            location=spatial.biomass.locations,
            carrier="unsustainable bioliquids",
            unit="MWh_LHV",
        )

        n.add(
            "Generator",
            spatial.biomass.bioliquids,
            bus=spatial.biomass.bioliquids,
            carrier="unsustainable bioliquids",
            p_nom=unsustainable_liquid_biofuel_potentials_spatial,
            p_nom_extendable=False,
            marginal_cost=costs.at["biodiesel crops", "fuel"],
            e_sum_min=unsustainable_liquid_biofuel_potentials_spatial,
            e_sum_max=unsustainable_liquid_biofuel_potentials_spatial,
        )

        add_carrier_buses(
            n,
            carrier="oil",
            costs=costs,
            spatial=spatial,
            options=options,
            cf_industry=cf_industry,
        )

        n.add(
            "Link",
            spatial.biomass.bioliquids,
            bus0=spatial.biomass.bioliquids,
            bus1=spatial.oil.nodes,
            bus2="co2 atmosphere",
            carrier="unsustainable bioliquids",
            efficiency=1,
            efficiency2=-costs.at["oil", "CO2 intensity"],
            p_nom=unsustainable_liquid_biofuel_potentials_spatial,
            marginal_cost=costs.at["BtL", "VOM"],
        )

    if options["biogas_upgrading"]:
        n.add(
            "Link",
            spatial.gas.biogas_to_gas,
            bus0=spatial.gas.biogas,
            bus1=spatial.gas.nodes,
            bus2="co2 atmosphere",
            carrier="biogas to gas",
            capital_cost=costs.at["biogas", "capital_cost"]
            + costs.at["biogas upgrading", "capital_cost"],
            marginal_cost=costs.at["biogas", "efficiency"]
            * costs.at["biogas upgrading", "VOM"],  # NB: VOM is per MWh output
            efficiency=costs.at["biogas", "efficiency"],
            efficiency2=-costs.at["gas", "CO2 intensity"],
            p_nom_extendable=True,
            lifetime=costs.at["biogas", "lifetime"],
        )

    if options["biogas_upgrading_cc"]:
        # Assuming for costs that the CO2 from upgrading is pure, such as in amine scrubbing. I.e., with and without CC is
        # equivalent. Adding biomass CHP capture because biogas is often small-scale and decentral so further
        # from e.g. CO2 grid or buyers. This is a proxy for the added cost for e.g. a raw biogas pipeline to a central upgrading facility
        n.add(
            "Link",
            spatial.gas.biogas_to_gas_cc,
            bus0=spatial.gas.biogas,
            bus1=spatial.gas.nodes,
            bus2=spatial.co2.nodes,
            bus3="co2 atmosphere",
            carrier="biogas to gas CC",
            capital_cost=costs.at["biogas CC", "capital_cost"]
            + costs.at["biogas upgrading", "capital_cost"]
            + costs.at["biomass CHP capture", "capital_cost"]
            * costs.at["biogas CC", "CO2 stored"],
            marginal_cost=costs.at["biogas CC", "VOM"]
            * costs.at["biogas CC", "efficiency"]
            + costs.at["biogas upgrading", "VOM"]
            * costs.at["biogas", "efficiency"],  # NB: VOM is per MWh output
            efficiency=costs.at["biogas CC", "efficiency"],
            efficiency2=costs.at["biogas CC", "CO2 stored"]
            * costs.at["biogas CC", "capture rate"],
            efficiency3=-costs.at["gas", "CO2 intensity"]
            - costs.at["biogas CC", "CO2 stored"]
            * costs.at["biogas CC", "capture rate"],
            p_nom_extendable=True,
            lifetime=costs.at["biogas CC", "lifetime"],
        )

    if options["biomass_transport"]:
        # add biomass transport
        transport_costs = pd.read_csv(biomass_transport_costs_file, index_col=0)
        transport_costs = transport_costs.squeeze()
        biomass_transport = create_network_topology(
            n, "biomass transport ", bidirectional=False
        )

        # costs
        bus0_costs = biomass_transport.bus0.apply(lambda x: transport_costs[x[:2]])
        bus1_costs = biomass_transport.bus1.apply(lambda x: transport_costs[x[:2]])
        biomass_transport["costs"] = pd.concat([bus0_costs, bus1_costs], axis=1).mean(
            axis=1
        )

        n.add(
            "Link",
            biomass_transport.index,
            bus0=biomass_transport.bus0 + " solid biomass",
            bus1=biomass_transport.bus1 + " solid biomass",
            p_nom_extendable=False,
            p_nom=5e4,
            length=biomass_transport.length.values,
            marginal_cost=biomass_transport.costs * biomass_transport.length.values,
            carrier="solid biomass transport",
        )

        if options["municipal_solid_waste"]:
            n.add(
                "Link",
                biomass_transport.index + " municipal solid waste",
                bus0=biomass_transport.bus0.values + " municipal solid waste",
                bus1=biomass_transport.bus1.values + " municipal solid waste",
                p_nom_extendable=False,
                p_nom=5e4,
                length=biomass_transport.length.values,
                marginal_cost=(
                    biomass_transport.costs * biomass_transport.length
                ).values,
                carrier="municipal solid waste transport",
            )

    elif options["biomass_spatial"]:
        # add artificial biomass generators at nodes which include transport costs
        transport_costs = pd.read_csv(biomass_transport_costs_file, index_col=0)
        transport_costs = transport_costs.squeeze()
        bus_transport_costs = spatial.biomass.nodes.to_series().apply(
            lambda x: transport_costs[x[:2]]
        )
        average_distance = 200  # km #TODO: validate this assumption

        n.add(
            "Generator",
            spatial.biomass.nodes,
            suffix=" transported",
            bus=spatial.biomass.nodes,
            carrier="solid biomass",
            p_nom=10000,
            marginal_cost=costs.at["solid biomass", "fuel"]
            + bus_transport_costs * average_distance,
        )
        n.add(
            "GlobalConstraint",
            "biomass limit",
            carrier_attribute="solid biomass",
            sense="<=",
            constant=biomass_potentials["solid biomass"].sum(),
            type="operational_limit",
        )
        if biomass_potentials["unsustainable solid biomass"].sum() > 0:
            n.add(
                "Generator",
                spatial.biomass.nodes_unsustainable,
                suffix=" transported",
                bus=spatial.biomass.nodes,
                carrier="unsustainable solid biomass",
                p_nom=10000,
                marginal_cost=costs.at["fuelwood", "fuel"]
                + bus_transport_costs.rename(
                    dict(
                        zip(spatial.biomass.nodes, spatial.biomass.nodes_unsustainable)
                    )
                )
                * average_distance,
            )
            # Set e_sum_min to 0 to allow for the faux biomass transport
            n.generators.loc[
                n.generators.carrier == "unsustainable solid biomass", "e_sum_min"
            ] = 0

            n.add(
                "GlobalConstraint",
                "unsustainable biomass limit",
                carrier_attribute="unsustainable solid biomass",
                sense="==",
                constant=biomass_potentials["unsustainable solid biomass"].sum(),
                type="operational_limit",
            )

        if options["municipal_solid_waste"]:
            # Add municipal solid waste
            n.add(
                "Generator",
                spatial.msw.nodes,
                suffix=" transported",
                bus=spatial.msw.nodes,
                carrier="municipal solid waste",
                p_nom=10000,
                marginal_cost=0  # costs.at["municipal solid waste", "fuel"]
                + bus_transport_costs.rename(
                    dict(zip(spatial.biomass.nodes, spatial.msw.nodes))
                )
                * average_distance,
            )
            n.generators.loc[
                n.generators.carrier == "municipal solid waste", "e_sum_min"
            ] = 0
            n.add(
                "GlobalConstraint",
                "msw limit",
                carrier_attribute="municipal solid waste",
                sense="==",
                constant=biomass_potentials["municipal solid waste"].sum(),
                type="operational_limit",
            )

    # AC buses with district heating
    urban_central = n.buses.index[n.buses.carrier == "urban central heat"]
    if (
        not urban_central.empty
        and options["chp"]["enable"]
        and ("solid biomass" in options["chp"]["fuel"])
    ):
        urban_central = urban_central.str[: -len(" urban central heat")]

        key = "central solid biomass CHP"

        n.add(
            "Link",
            urban_central + " urban central solid biomass CHP",
            bus0=spatial.biomass.df.loc[urban_central, "nodes"].values,
            bus1=urban_central,
            bus2=urban_central + " urban central heat",
            carrier="urban central solid biomass CHP",
            p_nom_extendable=True,
            capital_cost=costs.at[key, "capital_cost"] * costs.at[key, "efficiency"],
            marginal_cost=costs.at[key, "VOM"]
            * costs.at[key, "efficiency"],  # NB: VOM is per MWel
            efficiency=costs.at[key, "efficiency"],
            efficiency2=costs.at[key, "efficiency-heat"],
            lifetime=costs.at[key, "lifetime"],
        )

        n.add(
            "Link",
            urban_central + " urban central solid biomass CHP CC",
            bus0=spatial.biomass.df.loc[urban_central, "nodes"].values,
            bus1=urban_central,
            bus2=urban_central + " urban central heat",
            bus3="co2 atmosphere",
            bus4=spatial.co2.df.loc[urban_central, "nodes"].values,
            carrier="urban central solid biomass CHP CC",
            p_nom_extendable=True,
            capital_cost=costs.at[key + " CC", "capital_cost"]
            * costs.at[key + " CC", "efficiency"]
            + costs.at["biomass CHP capture", "capital_cost"]
            * costs.at["solid biomass", "CO2 intensity"],
            marginal_cost=costs.at[key + " CC", "efficiency"]
            * costs.at[key + " CC", "VOM"],  # NB: VOM is per MWel
            efficiency=costs.at[key + " CC", "efficiency"]
            - costs.at["solid biomass", "CO2 intensity"]
            * (
                costs.at["biomass CHP capture", "electricity-input"]
                + costs.at["biomass CHP capture", "compression-electricity-input"]
            ),
            efficiency2=costs.at[key + " CC", "efficiency-heat"],
            efficiency3=-costs.at["solid biomass", "CO2 intensity"]
            * costs.at["biomass CHP capture", "capture_rate"],
            efficiency4=costs.at["solid biomass", "CO2 intensity"]
            * costs.at["biomass CHP capture", "capture_rate"],
            lifetime=costs.at[key + " CC", "lifetime"],
        )

    if options["biomass_boiler"]:
        # TODO: Add surcharge for pellets
        nodes = pop_layout.index
        for name in [
            "residential rural",
            "services rural",
            "residential urban decentral",
            "services urban decentral",
        ]:
            n.add(
                "Link",
                nodes + f" {name} biomass boiler",
                p_nom_extendable=True,
                bus0=spatial.biomass.df.loc[nodes, "nodes"].values,
                bus1=nodes + f" {name} heat",
                carrier=name + " biomass boiler",
                efficiency=costs.at["biomass boiler", "efficiency"],
                capital_cost=costs.at["biomass boiler", "efficiency"]
                * costs.at["biomass boiler", "capital_cost"]
                * options["overdimension_heat_generators"][
                    HeatSystem(name).central_or_decentral
                ],
                marginal_cost=costs.at["biomass boiler", "pelletizing cost"],
                lifetime=costs.at["biomass boiler", "lifetime"],
            )

    # Solid biomass to liquid fuel
    if options["biomass_to_liquid"]:
        add_carrier_buses(
            n,
            carrier="oil",
            costs=costs,
            spatial=spatial,
            options=options,
            cf_industry=cf_industry,
        )
        n.add(
            "Link",
            spatial.biomass.nodes,
            suffix=" biomass to liquid",
            bus0=spatial.biomass.nodes,
            bus1=spatial.oil.nodes,
            bus2="co2 atmosphere",
            carrier="biomass to liquid",
            lifetime=costs.at["BtL", "lifetime"],
            efficiency=costs.at["BtL", "efficiency"],
            efficiency2=-costs.at["solid biomass", "CO2 intensity"]
            + costs.at["BtL", "CO2 stored"],
            p_nom_extendable=True,
            capital_cost=costs.at["BtL", "capital_cost"]
            * costs.at["BtL", "efficiency"],
            marginal_cost=costs.at["BtL", "VOM"] * costs.at["BtL", "efficiency"],
        )

    # Solid biomass to liquid fuel with carbon capture
    if options["biomass_to_liquid_cc"]:
        # Assuming that acid gas removal (incl. CO2) from syngas i performed with Rectisol
        # process (Methanol) and that electricity demand for this is included in the base process
        n.add(
            "Link",
            spatial.biomass.nodes,
            suffix=" biomass to liquid CC",
            bus0=spatial.biomass.nodes,
            bus1=spatial.oil.nodes,
            bus2="co2 atmosphere",
            bus3=spatial.co2.nodes,
            carrier="biomass to liquid CC",
            lifetime=costs.at["BtL", "lifetime"],
            efficiency=costs.at["BtL", "efficiency"],
            efficiency2=-costs.at["solid biomass", "CO2 intensity"]
            + costs.at["BtL", "CO2 stored"] * (1 - costs.at["BtL", "capture rate"]),
            efficiency3=costs.at["BtL", "CO2 stored"] * costs.at["BtL", "capture rate"],
            p_nom_extendable=True,
            capital_cost=costs.at["BtL", "capital_cost"] * costs.at["BtL", "efficiency"]
            + costs.at["biomass CHP capture", "capital_cost"]
            * costs.at["BtL", "CO2 stored"],
            marginal_cost=costs.at["BtL", "VOM"] * costs.at["BtL", "efficiency"],
        )

    # Electrobiofuels (BtL with hydrogen addition to make more use of biogenic carbon).
    # Combination of efuels and biomass to liquid, both based on Fischer-Tropsch.
    # Experimental version - use with caution
    if options["electrobiofuels"]:
        add_carrier_buses(
            n,
            carrier="oil",
            costs=costs,
            spatial=spatial,
            options=options,
            cf_industry=cf_industry,
        )
        efuel_scale_factor = costs.at["BtL", "C stored"]
        name = (
            pd.Index(spatial.biomass.nodes)
            + " "
            + pd.Index(spatial.h2.nodes.str.replace(" H2", ""))
        )
        n.add(
            "Link",
            name,
            suffix=" electrobiofuels",
            bus0=spatial.biomass.nodes,
            bus1=spatial.oil.nodes,
            bus2=spatial.h2.nodes,
            bus3="co2 atmosphere",
            carrier="electrobiofuels",
            lifetime=costs.at["electrobiofuels", "lifetime"],
            efficiency=costs.at["electrobiofuels", "efficiency-biomass"],
            efficiency2=-costs.at["electrobiofuels", "efficiency-biomass"]
            / costs.at["electrobiofuels", "efficiency-hydrogen"],
            efficiency3=-costs.at["solid biomass", "CO2 intensity"]
            + costs.at["BtL", "CO2 stored"]
            * (1 - costs.at["Fischer-Tropsch", "capture rate"]),
            p_nom_extendable=True,
            capital_cost=costs.at["BtL", "capital_cost"] * costs.at["BtL", "efficiency"]
            + efuel_scale_factor
            * costs.at["Fischer-Tropsch", "capital_cost"]
            * costs.at["Fischer-Tropsch", "efficiency"],
            marginal_cost=costs.at["BtL", "VOM"] * costs.at["BtL", "efficiency"]
            + efuel_scale_factor
            * costs.at["Fischer-Tropsch", "VOM"]
            * costs.at["Fischer-Tropsch", "efficiency"],
        )

    # BioSNG from solid biomass
    if options["biosng"]:
        n.add(
            "Link",
            spatial.biomass.nodes,
            suffix=" solid biomass to gas",
            bus0=spatial.biomass.nodes,
            bus1=spatial.gas.nodes,
            bus3="co2 atmosphere",
            carrier="BioSNG",
            lifetime=costs.at["BioSNG", "lifetime"],
            efficiency=costs.at["BioSNG", "efficiency"],
            efficiency3=-costs.at["solid biomass", "CO2 intensity"]
            + costs.at["BioSNG", "CO2 stored"],
            p_nom_extendable=True,
            capital_cost=costs.at["BioSNG", "capital_cost"]
            * costs.at["BioSNG", "efficiency"],
            marginal_cost=costs.at["BioSNG", "VOM"] * costs.at["BioSNG", "efficiency"],
        )

    # BioSNG from solid biomass with carbon capture
    if options["biosng_cc"]:
        # Assuming that acid gas removal (incl. CO2) from syngas i performed with Rectisol
        # process (Methanol) and that electricity demand for this is included in the base process
        n.add(
            "Link",
            spatial.biomass.nodes,
            suffix=" solid biomass to gas CC",
            bus0=spatial.biomass.nodes,
            bus1=spatial.gas.nodes,
            bus2=spatial.co2.nodes,
            bus3="co2 atmosphere",
            carrier="BioSNG CC",
            lifetime=costs.at["BioSNG", "lifetime"],
            efficiency=costs.at["BioSNG", "efficiency"],
            efficiency2=costs.at["BioSNG", "CO2 stored"]
            * costs.at["BioSNG", "capture rate"],
            efficiency3=-costs.at["solid biomass", "CO2 intensity"]
            + costs.at["BioSNG", "CO2 stored"]
            * (1 - costs.at["BioSNG", "capture rate"]),
            p_nom_extendable=True,
            capital_cost=costs.at["BioSNG", "capital_cost"]
            * costs.at["BioSNG", "efficiency"]
            + costs.at["biomass CHP capture", "capital_cost"]
            * costs.at["BioSNG", "CO2 stored"],
            marginal_cost=costs.at["BioSNG", "VOM"] * costs.at["BioSNG", "efficiency"],
        )

    if options["bioH2"]:
        name = (
            pd.Index(spatial.biomass.nodes)
            + " "
            + pd.Index(spatial.h2.nodes.str.replace(" H2", ""))
        )
        n.add(
            "Link",
            name,
            suffix=" solid biomass to hydrogen CC",
            bus0=spatial.biomass.nodes,
            bus1=spatial.h2.nodes,
            bus2=spatial.co2.nodes,
            bus3="co2 atmosphere",
            carrier="solid biomass to hydrogen",
            efficiency=costs.at["solid biomass to hydrogen", "efficiency"],
            efficiency2=costs.at["solid biomass", "CO2 intensity"]
            * options["cc_fraction"],
            efficiency3=-costs.at["solid biomass", "CO2 intensity"]
            * options["cc_fraction"],
            p_nom_extendable=True,
            capital_cost=costs.at["solid biomass to hydrogen", "capital_cost"]
            * costs.at["solid biomass to hydrogen", "efficiency"]
            + costs.at["biomass CHP capture", "capital_cost"]
            * costs.at["solid biomass", "CO2 intensity"],
            marginal_cost=0.0,
            lifetime=25,  # TODO: add value to technology-data
        )


# categories of industry.additional_process_emissions -> subsector whose
# production scales them (industrial production per node vs. today's per country)
ADDITIONAL_PROCESS_EMISSIONS = {
    "lime": "Ceramics & other NMM",
    "chemicals": "Other chemicals",
    "ferroalloys": "Other non-ferrous metals",
}


def add_additional_process_emissions(n, costs, inputs, options, spatial, cf_industry):
    """
    Process CO2 that the industry sector ratios do not cover (lime, other
    chemical processes, ferroalloys), from the national inventories.

    Per category and node: a "<category> process emissions" bus fed by the
    inventory emissions of the country in industry.additional_process_emissions_year,
    scaled with the production of a related subsector (ADDITIONAL_PROCESS_EMISSIONS)
    and split over the country's nodes by it; vented to the atmosphere or
    captured as the other process emissions. Each category keeps its own
    carriers, so it can be followed in the results and the ETS.
    """
    if not options["co2_spatial"]:
        raise NotImplementedError("additional_process_emissions needs co2_spatial")
    data = pd.read_csv(cf_industry["additional_process_emissions"], comment="#")
    data = data[data.year == cf_industry["additional_process_emissions_year"]]
    production = pd.read_csv(inputs.industrial_production, index_col=0)
    today = pd.read_csv(inputs.industrial_production_per_country, index_col=0)
    nodes = production.index
    country = pd.Series(nodes.str[:2], index=nodes)
    nhours = n.snapshot_weightings.generators.sum()
    capture_rate = costs.at["cement capture", "capture_rate"]
    electricity = (
        costs.at["cement capture", "electricity-input"]
        + costs.at["cement capture", "compression-electricity-input"]
    )
    for category, sector in ADDITIONAL_PROCESS_EMISSIONS.items():
        mt = data[data.category == category].set_index("country").mt
        scale = production[sector] / country.map(today[sector]).replace(0, float("nan"))
        # countries without today's production: split evenly over their nodes
        even = 1 / country.map(country.value_counts())
        emissions = country.map(mt).fillna(0) * scale.fillna(even)
        carrier = f"{category} process emissions"
        buses = nodes + f" {carrier}"
        n.add("Carrier", [carrier, f"{carrier} CC"])
        n.add("Bus", buses, location=nodes, carrier=carrier, unit="t_co2")
        n.add(
            "Load",
            buses,
            bus=buses,
            carrier=carrier,
            p_set=-emissions.values * 1e6 / nhours,
        )
        n.add(
            "Link",
            buses,
            bus0=buses,
            bus1="co2 atmosphere",
            carrier=carrier,
            p_nom_extendable=True,
        )
        n.add(
            "Link",
            buses,
            suffix=" CC",
            bus0=buses,
            bus1="co2 atmosphere",
            bus2=nodes + " co2 stored",
            bus3=nodes,
            carrier=f"{carrier} CC",
            p_nom_extendable=True,
            capital_cost=costs.at["cement capture", "capital_cost"]
            * options["cc_capital_cost_factor"]["cement"],
            efficiency=1 - capture_rate,
            efficiency2=capture_rate,
            efficiency3=-electricity,
            lifetime=costs.at["cement capture", "lifetime"],
        )
        logger.info(f"Additional process emissions, {category}: {emissions.sum():.2f} Mt/yr")


def industry_heat_demand(industrial_demand_file: str) -> pd.DataFrame:
    """
    Useful industrial process heat (MW) per node, with temperature band and
    today's fuel as column levels (build_industry_sector_ratios_intermediate).
    """
    demand = pd.read_csv(industrial_demand_file, index_col=0) * 1e6 / 8760
    demand = demand.filter(regex=r"^heat\d")
    demand.columns = demand.columns.str.split(" ", expand=True)
    return demand


def industry_heat_technology(band: str, tech: str) -> str:
    """Cost data entry of a heat plant: boilers below 200 °C, direct firing above."""
    if tech == "heat pump":
        temperature = "medium" if band == "heat0-100" else "high"
        return f"industrial heat pump {temperature} temperature"
    if tech == "electric boiler":
        return "electric boiler steam"
    if band in BOILER_BANDS:
        return f"{tech} boiler steam"
    if tech == "electric furnace":
        return "direct electric firing"
    # hydrogen firing: no own cost data, as gas firing
    return "direct firing solid fuels" if tech == "solid biomass" else "direct firing gas"


def add_industry_heat(
    n: pypsa.Network,
    costs: pd.DataFrame,
    industrial_demand_file: str,
    cop_profiles_file: str,
    options: dict,
    spatial: SimpleNamespace,
) -> None:
    """
    Add industrial process heat and its supply options (sector.industry_heat;
    after add_industry_heat of PyPSA-Eur v2026.11.1).

    One bus per node and temperature band with a constant load. Carbon capture
    takes its heat from the plant and its electricity from the grid. Capital
    costs are per MW heat, so multiplied by the (mean) efficiency; electric
    plants also pay their grid connection per MW electricity. The minimum load
    of heat pumps with a COP profile is lowered by lowest / highest COP, so that
    a pump sized for the coldest hour can also run in the warmest.
    """
    cf = options["industry_heat"]
    demand = industry_heat_demand(industrial_demand_file)
    nodes = demand.index
    capture = "biomass CHP capture"
    fuel_bus = {
        "gas": spatial.gas.nodes,
        "solid biomass": spatial.biomass.nodes,
        "hydrogen": spatial.h2.nodes,
    }

    for band, techs in cf["technologies"].items():
        carrier = f"{band} industry"
        bus = nodes + f" {carrier}"
        p_set = demand[band].sum(axis=1)
        n.add("Bus", bus, location=nodes, carrier=carrier, unit="MWh_th")
        n.add("Load", bus, bus=bus, carrier=carrier, p_set=p_set.values)
        logger.info(f"Industrial process heat, {band}: {p_set.sum() * 8760 / 1e6:.0f} TWh/a")

        for tech in techs:
            key = industry_heat_technology(band, tech)
            efficiency = mean_efficiency = costs.at[key, "efficiency"]
            min_load = cf["min_part_load"]
            if tech == "heat pump" and band != "heat0-100":
                efficiency = mean_efficiency = cf["heat_pump_cop"]
            elif tech == "heat pump" and options["time_dep_hp_cop"]:
                cop = (
                    xr.open_dataarray(cop_profiles_file)
                    .sel(heat_system="urban central", heat_source="air", name=nodes)
                    .to_pandas()
                    .reindex(index=n.snapshots)
                )
                efficiency = cop.add_suffix(f" {carrier} {tech}")
                mean_efficiency = cop.mean().values
                min_load = min_load * (cop.min() / cop.max()).values
            link = dict(
                bus0=fuel_bus.get(tech, nodes),
                bus1=bus,
                efficiency=efficiency,
                capital_cost=costs.at[key, "capital_cost"] * mean_efficiency,
                marginal_cost=costs.at[key, "VOM"] * mean_efficiency,
                lifetime=costs.at[key, "lifetime"],
                p_nom_extendable=True,
                p_min_pu=min_load,
            )
            if tech not in fuel_bus:
                link["capital_cost"] += costs.at["industry grid connection", "capital_cost"]
            if key == "direct firing solid fuels":
                link["marginal_cost"] += costs.at["biomass boiler", "pelletizing cost"]
            if tech == "gas":
                link |= dict(
                    bus2="co2 atmosphere", efficiency2=costs.at["gas", "CO2 intensity"]
                )
            name = f"{carrier} {tech}"
            n.add("Link", nodes, suffix=f" {name}", carrier=name, **link)

            if tech not in ["gas", "solid biomass"]:
                continue
            co2 = costs.at[tech, "CO2 intensity"]
            captured = co2 * costs.at[capture, "capture_rate"]
            electricity = (
                costs.at[capture, "electricity-input"]
                + costs.at[capture, "compression-electricity-input"]
            )
            link |= dict(
                bus2="co2 atmosphere",
                bus3=spatial.co2.nodes,
                bus4=nodes,
                efficiency=efficiency - captured * costs.at[capture, "heat-input"],
                efficiency2=link.get("efficiency2", 0.0) - captured,
                efficiency3=captured,
                efficiency4=-captured * electricity,
                capital_cost=link["capital_cost"]
                + costs.at[capture, "capital_cost"]
                * co2
                * options["cc_capital_cost_factor"][tech.removeprefix("solid ")],
            )
            n.add("Link", nodes, suffix=f" {name} CC", carrier=f"{name} CC", **link)


def add_industry(
    n: pypsa.Network,
    costs: pd.DataFrame,
    industrial_demand_file: str,
    pop_layout: pd.DataFrame,
    pop_weighted_energy_totals: pd.DataFrame,
    options: dict,
    spatial: SimpleNamespace,
    cf_industry: dict,
    investment_year: int,
):
    """
    Add industry and their corresponding carrier buses to the network.

    Parameters
    ----------
    n : pypsa.Network
        The PyPSA network container object
    costs : pd.DataFrame
        Costs data including carbon capture, fuel costs, etc.
    industrial_demand_file : str
        Path to CSV file containing industrial demand data
    pop_layout : pd.DataFrame
        Population layout data with index of nodes
    pop_weighted_energy_totals : pd.DataFrame
        Population-weighted energy totals including aviation and navigation data
    options : dict
        Dictionary of configuration options including:
        - biomass_spatial
        - biomass_transport
        - gas_network
        - methanol configuration
        - regional_oil_demand
        - shipping shares (hydrogen, methanol, oil)
        - and others
    spatial : object
        Object containing spatial configuration for different carriers
        (biomass, gas, oil, methanol, etc.)
    cf_industry : dict
        Industry-specific configuration parameters
    investment_year : int
        Year for which investment costs should be considered

    Returns
    -------
    None
        The function modifies the network object in-place by adding
        industry-related components.

    Notes
    -----
    This function adds multiple components to the network including:
    - Industrial demand for various carriers
    - Shipping and aviation infrastructure
    - Carbon capture facilities
    - Heat systems
    - Process emission handling
    """
    logger.info("Add industrial demand")

    # Ensure the gas carrier bus exists before adding any gas-for-industry links.
    add_carrier_buses(
        n=n,
        carrier="gas",
        costs=costs,
        spatial=spatial,
        options=options,
        cf_industry=None,
    )

    # add oil buses for shipping, aviation and naptha for industry
    add_carrier_buses(
        n,
        carrier="oil",
        costs=costs,
        spatial=spatial,
        options=options,
        cf_industry=cf_industry,
    )
    add_carrier_buses(
        n,
        carrier="methanol",
        costs=costs,
        spatial=spatial,
        options=options,
        cf_industry=cf_industry,
    )

    nodes = pop_layout.index
    nhours = n.snapshot_weightings.generators.sum()
    nyears = nhours / 8760

    # 1e6 to convert TWh to MWh
    industrial_demand = pd.read_csv(industrial_demand_file, index_col=0) * 1e6 * nyears

    if not options["biomass"]:
        raise ValueError(
            "Industry demand includes solid biomass, but `sector.biomass` is disabled. "
            "Enable `sector: {biomass: true}` in config."
        )

    n.add(
        "Bus",
        spatial.biomass.industry,
        location=spatial.biomass.industry.locations,
        carrier="solid biomass for industry",
        unit="MWh_LHV",
    )

    p_set = (
        industrial_demand.loc[
            spatial.biomass.industry.locations, "solid biomass"
        ].rename(index=lambda x: x + " solid biomass for industry")
        / nhours
    )

    n.add(
        "Load",
        spatial.biomass.industry,
        bus=spatial.biomass.industry,
        carrier="solid biomass for industry",
        p_set=p_set,
    )

    n.add(
        "Link",
        spatial.biomass.industry,
        bus0=spatial.biomass.nodes,
        bus1=spatial.biomass.industry,
        carrier="solid biomass for industry",
        p_nom_extendable=True,
        efficiency=1.0,
    )

    ele_for_cc = costs.at["solid biomass", "CO2 intensity"] * (
        costs.at["cement capture", "electricity-input"]
        + costs.at["cement capture", "compression-electricity-input"]
    )

    n.add(
        "Link",
        spatial.biomass.industry_cc,
        bus0=spatial.biomass.nodes,
        bus1=spatial.biomass.industry,
        bus2="co2 atmosphere",
        bus3=spatial.co2.nodes,
        bus4=spatial.biomass.industry.locations,
        carrier="solid biomass for industry CC",
        p_nom_extendable=True,
        capital_cost=costs.at["cement capture", "capital_cost"]
        * costs.at["solid biomass", "CO2 intensity"]
        * options["cc_capital_cost_factor"]["biomass"],
        efficiency=0.9,  # TODO: make config option
        efficiency2=-costs.at["solid biomass", "CO2 intensity"]
        * costs.at["cement capture", "capture_rate"],
        efficiency3=costs.at["solid biomass", "CO2 intensity"]
        * costs.at["cement capture", "capture_rate"],
        efficiency4=-ele_for_cc,
        lifetime=costs.at["cement capture", "lifetime"],
    )

    n.add(
        "Bus",
        spatial.gas.industry,
        location=spatial.gas.industry.locations,
        carrier="gas for industry",
        unit="MWh_LHV",
    )

    gas_demand = industrial_demand.loc[nodes, "methane"] / nhours

    spatial_gas_demand = gas_demand.rename(index=lambda x: x + " gas for industry")

    n.add(
        "Load",
        spatial.gas.industry,
        bus=spatial.gas.industry,
        carrier="gas for industry",
        p_set=spatial_gas_demand,
    )

    n.add(
        "Link",
        spatial.gas.industry,
        bus0=spatial.gas.nodes,
        bus1=spatial.gas.industry,
        bus2="co2 atmosphere",
        carrier="gas for industry",
        p_nom_extendable=True,
        efficiency=1.0,
        efficiency2=costs.at["gas", "CO2 intensity"],
    )

    ele_for_cc = costs.at["gas", "CO2 intensity"] * (
        costs.at["cement capture", "electricity-input"]
        + costs.at["cement capture", "compression-electricity-input"]
    )
    n.add(
        "Link",
        spatial.gas.industry_cc,
        bus0=spatial.gas.nodes,
        bus1=spatial.gas.industry,
        bus2="co2 atmosphere",
        bus3=spatial.co2.nodes,
        bus4=spatial.gas.industry.locations,
        carrier="gas for industry CC",
        p_nom_extendable=True,
        capital_cost=costs.at["cement capture", "capital_cost"]
        * options["cc_capital_cost_factor"]["gas"]
        * costs.at["gas", "CO2 intensity"],
        efficiency=0.9,
        efficiency2=costs.at["gas", "CO2 intensity"]
        * (1 - costs.at["cement capture", "capture_rate"]),
        efficiency3=costs.at["gas", "CO2 intensity"]
        * costs.at["cement capture", "capture_rate"],
        efficiency4=-ele_for_cc,
        lifetime=costs.at["cement capture", "lifetime"],
    )

    n.add(
        "Load",
        nodes,
        suffix=" H2 for industry",
        bus=nodes + " H2",
        carrier="H2 for industry",
        p_set=industrial_demand.loc[nodes, "hydrogen"] / nhours,
    )

    # methanol for industry

    n.add(
        "Bus",
        spatial.methanol.industry,
        carrier="industry methanol",
        location=spatial.methanol.demand_locations,
        unit="MWh_LHV",
    )

    p_set_methanol = (
        industrial_demand["methanol"].rename(lambda x: x + " industry methanol")
        / nhours
    )

    if not options["methanol"]["regional_methanol_demand"]:
        p_set_methanol = p_set_methanol.sum()

    n.add(
        "Load",
        spatial.methanol.industry,
        bus=spatial.methanol.industry,
        carrier="industry methanol",
        p_set=p_set_methanol,
    )

    n.add(
        "Link",
        spatial.methanol.industry,
        bus0=spatial.methanol.nodes,
        bus1=spatial.methanol.industry,
        bus2="co2 atmosphere",
        carrier="industry methanol",
        p_nom_extendable=True,
        efficiency2=costs.at["methanolisation", "carbondioxide-input"],
    )

    n.add(
        "Link",
        spatial.h2.locations + " methanolisation",
        bus0=spatial.h2.nodes,
        bus1=spatial.methanol.nodes,
        bus2=nodes,
        bus3=spatial.co2.nodes,
        carrier="methanolisation",
        p_nom_extendable=True,
        p_min_pu=options["min_part_load_methanolisation"],
        capital_cost=costs.at["methanolisation", "capital_cost"]
        / costs.at["methanolisation", "hydrogen-input"],  # EUR/MW_H2/a
        marginal_cost=costs.at["methanolisation", "VOM"]
        / costs.at["methanolisation", "hydrogen-input"],
        lifetime=costs.at["methanolisation", "lifetime"],
        efficiency=1 / costs.at["methanolisation", "hydrogen-input"],
        efficiency2=-costs.at["methanolisation", "electricity-input"]
        / costs.at["methanolisation", "hydrogen-input"],
        efficiency3=-costs.at["methanolisation", "carbondioxide-input"]
        / costs.at["methanolisation", "hydrogen-input"],
    )

    if options["oil_boilers"]:
        nodes = pop_layout.index

        for heat_system in HeatSystem:
            if not heat_system == HeatSystem.URBAN_CENTRAL:
                n.add(
                    "Link",
                    nodes + f" {heat_system} oil boiler",
                    p_nom_extendable=True,
                    bus0=spatial.oil.nodes,
                    bus1=nodes + f" {heat_system} heat",
                    bus2="co2 atmosphere",
                    carrier=f"{heat_system} oil boiler",
                    efficiency=costs.at["decentral oil boiler", "efficiency"],
                    efficiency2=costs.at["oil", "CO2 intensity"],
                    capital_cost=costs.at["decentral oil boiler", "efficiency"]
                    * costs.at["decentral oil boiler", "capital_cost"]
                    * options["overdimension_heat_generators"][
                        heat_system.central_or_decentral
                    ],
                    lifetime=costs.at["decentral oil boiler", "lifetime"],
                )

    n.add(
        "Link",
        nodes + " Fischer-Tropsch",
        bus0=nodes + " H2",
        bus1=spatial.oil.nodes,
        bus2=spatial.co2.nodes,
        carrier="Fischer-Tropsch",
        efficiency=costs.at["Fischer-Tropsch", "efficiency"],
        capital_cost=costs.at["Fischer-Tropsch", "capital_cost"]
        * costs.at["Fischer-Tropsch", "efficiency"],  # EUR/MW_H2/a
        marginal_cost=costs.at["Fischer-Tropsch", "efficiency"]
        * costs.at["Fischer-Tropsch", "VOM"],
        efficiency2=-costs.at["oil", "CO2 intensity"]
        * costs.at["Fischer-Tropsch", "efficiency"],
        p_nom_extendable=True,
        p_min_pu=options["min_part_load_fischer_tropsch"],
        lifetime=costs.at["Fischer-Tropsch", "lifetime"],
    )

    # naphtha
    demand_factor = options["HVC_demand_factor"]
    if demand_factor != 1:
        logger.warning(f"Changing HVC demand by {demand_factor * 100 - 100:+.2f}%.")

    p_set_naphtha = (
        demand_factor
        * industrial_demand.loc[nodes, "naphtha"].rename(
            lambda x: x + " naphtha for industry"
        )
        / nhours
    )

    if not options["regional_oil_demand"]:
        p_set_naphtha = p_set_naphtha.sum()

    n.add(
        "Bus",
        spatial.oil.naphtha,
        location=spatial.oil.demand_locations,
        carrier="naphtha for industry",
        unit="MWh_LHV",
    )

    n.add(
        "Load",
        spatial.oil.naphtha,
        bus=spatial.oil.naphtha,
        carrier="naphtha for industry",
        p_set=p_set_naphtha,
    )
    # some CO2 from naphtha are process emissions from steam cracker
    # rest of CO2 released to atmosphere either in waste-to-energy or decay
    process_co2_per_naphtha = (
        industrial_demand.loc[nodes, "process emission from feedstock"].sum()
        / industrial_demand.loc[nodes, "naphtha"].sum()
    )
    # link to supply the naphtha for industry load
    n.add(
        "Link",
        spatial.oil.naphtha,
        bus0=spatial.oil.nodes,
        bus1=spatial.oil.naphtha,
        bus2=spatial.co2.process_emissions,
        carrier="naphtha for industry",
        p_nom_extendable=True,
        efficiency2=process_co2_per_naphtha,
    )

    non_sequestered = 1 - get(
        cf_industry["HVC_environment_sequestration_fraction"],
        investment_year,
    )
    # energetic efficiency from naphtha to HVC
    HVC_per_naphtha = (
        costs.at["oil", "CO2 intensity"] - process_co2_per_naphtha
    ) / costs.at["oil", "CO2 intensity"]

    # distribute HVC waste across population
    if len(spatial.oil.non_sequestered_hvc) == 1:
        HVC_potential = p_set_naphtha.sum() * nhours * non_sequestered * HVC_per_naphtha
    else:
        HVC_potential_sum = (
            p_set_naphtha.sum() * nhours * non_sequestered * HVC_per_naphtha
        )
        shares = pop_layout.total / pop_layout.total.sum()
        HVC_potential = shares.mul(HVC_potential_sum)
        HVC_potential.index = HVC_potential.index + " non-sequestered HVC"

    n.add("Carrier", "non-sequestered HVC")

    n.add(
        "Bus",
        spatial.oil.non_sequestered_hvc,
        location=spatial.oil.demand_locations,
        carrier="non-sequestered HVC",
        unit="MWh_LHV",
    )
    # add stores with population distributed potential - must be zero at the last step
    e_max_pu = pd.DataFrame(
        1, index=n.snapshots, columns=spatial.oil.non_sequestered_hvc
    )
    e_max_pu.iloc[-1, :] = 0

    n.add(
        "Store",
        spatial.oil.non_sequestered_hvc,
        bus=spatial.oil.non_sequestered_hvc,
        carrier="non-sequestered HVC",
        e_nom=HVC_potential,
        marginal_cost=0,
        e_initial=HVC_potential,
        e_max_pu=e_max_pu,
    )

    n.add(
        "Link",
        spatial.oil.demand_locations,
        suffix=" HVC to air",
        bus0=spatial.oil.non_sequestered_hvc,
        bus1="co2 atmosphere",
        carrier="HVC to air",
        p_nom_extendable=True,
        efficiency=costs.at["oil", "CO2 intensity"],
    )

    if cf_industry["waste_to_energy"] or cf_industry["waste_to_energy_cc"]:
        if options["biomass"] and options["municipal_solid_waste"]:
            n.add(
                "Link",
                spatial.msw.locations,
                bus0=spatial.msw.nodes,
                bus1=spatial.oil.non_sequestered_hvc,
                bus2="co2 atmosphere",
                carrier="municipal solid waste",
                p_nom_extendable=True,
                efficiency=1.0,
                efficiency2=-costs.at[
                    "oil", "CO2 intensity"
                ],  # because msw is co2 neutral and will be burned in waste CHP or decomposed as oil
            )

        if cf_industry["waste_to_energy"]:
            urban_central = spatial.nodes + " urban central heat"
            existing_urban_central = n.buses.index[
                n.buses.carrier == "urban central heat"
            ]
            urban_central_nodes = urban_central.map(
                lambda x: x if x in existing_urban_central else ""
            )
            n.add(
                "Link",
                spatial.nodes + " waste CHP",
                bus0=spatial.oil.non_sequestered_hvc,
                bus1=spatial.nodes,
                bus2=urban_central_nodes,
                bus3="co2 atmosphere",
                carrier="waste CHP",
                p_nom_extendable=True,
                capital_cost=costs.at["waste CHP", "capital_cost"]
                * costs.at["waste CHP", "efficiency"],
                marginal_cost=costs.at["waste CHP", "VOM"],
                efficiency=costs.at["waste CHP", "efficiency"],
                efficiency2=costs.at["waste CHP", "efficiency-heat"],
                efficiency3=costs.at["oil", "CO2 intensity"],
                lifetime=costs.at["waste CHP", "lifetime"],
            )

        if cf_industry["waste_to_energy_cc"]:
            n.add(
                "Link",
                spatial.nodes + " waste CHP CC",
                bus0=spatial.oil.non_sequestered_hvc,
                bus1=spatial.nodes,
                bus2=urban_central_nodes,
                bus3="co2 atmosphere",
                bus4=spatial.co2.nodes,
                carrier="waste CHP CC",
                p_nom_extendable=True,
                capital_cost=costs.at["waste CHP CC", "capital_cost"]
                * costs.at["waste CHP CC", "efficiency"]
                + costs.at["biomass CHP capture", "capital_cost"]
                * costs.at["oil", "CO2 intensity"],
                marginal_cost=costs.at["waste CHP CC", "VOM"],
                efficiency=costs.at["waste CHP CC", "efficiency"],
                efficiency2=costs.at["waste CHP CC", "efficiency-heat"],
                efficiency3=costs.at["oil", "CO2 intensity"]
                * (1 - options["cc_fraction"]),
                efficiency4=costs.at["oil", "CO2 intensity"] * options["cc_fraction"],
                lifetime=costs.at["waste CHP CC", "lifetime"],
            )

    # TODO simplify bus expression
    n.add(
        "Load",
        nodes,
        suffix=" low-temperature heat for industry",
        bus=[
            (
                node + " urban central heat"
                if node + " urban central heat" in n.buses.index
                else node + " services urban decentral heat"
            )
            for node in nodes
        ],
        carrier="low-temperature heat for industry",
        p_set=industrial_demand.loc[nodes, "low-temperature heat"] / nhours,
    )

    # remove today's industrial electricity demand by scaling down total electricity demand
    for ct in n.buses.country.dropna().unique():
        # TODO map onto n.bus.country

        loads_i = n.loads.index[
            (n.loads.index.str[:2] == ct) & (n.loads.carrier == "electricity")
        ]
        if n.loads_t.p_set[loads_i].empty:
            continue
        factor = (
            1
            - industrial_demand.loc[loads_i, "current electricity"].sum()
            / n.loads_t.p_set[loads_i].sum().sum()
        )

        n.loads_t.p_set[loads_i] *= factor

    n.add(
        "Load",
        nodes,
        suffix=" industry electricity",
        bus=nodes,
        carrier="industry electricity",
        p_set=industrial_demand.loc[nodes, "electricity"] / nhours,
    )

    n.add(
        "Bus",
        spatial.co2.process_emissions,
        location=spatial.co2.locations,
        carrier="process emissions",
        unit="t_co2",
    )

    if options["co2_spatial"] or options["co2_network"]:
        p_set = (
            -industrial_demand.loc[nodes, "process emission"].rename(
                index=lambda x: x + " process emissions"
            )
            / nhours
        )
    else:
        p_set = -industrial_demand.loc[nodes, "process emission"].sum() / nhours

    n.add(
        "Load",
        spatial.co2.process_emissions,
        bus=spatial.co2.process_emissions,
        carrier="process emissions",
        p_set=p_set,
    )

    n.add(
        "Link",
        spatial.co2.process_emissions,
        bus0=spatial.co2.process_emissions,
        bus1="co2 atmosphere",
        carrier="process emissions",
        p_nom_extendable=True,
        efficiency=1.0,
    )

    # assume enough local waste heat for CC
    if options["co2_spatial"]:
        bus3 = spatial.co2.locations
        efficiency3 = (
            costs.at["cement capture", "electricity-input"]
            + costs.at["cement capture", "compression-electricity-input"]
        )
    else:
        bus3 = ""
        efficiency3 = 1.0

    n.add(
        "Link",
        spatial.co2.locations,
        suffix=" process emissions CC",
        bus0=spatial.co2.process_emissions,
        bus1="co2 atmosphere",
        bus2=spatial.co2.nodes,
        bus3=bus3,
        carrier="process emissions CC",
        p_nom_extendable=True,
        capital_cost=costs.at["cement capture", "capital_cost"]
        * options["cc_capital_cost_factor"]["cement"],
        efficiency=1 - costs.at["cement capture", "capture_rate"],
        efficiency2=costs.at["cement capture", "capture_rate"],
        efficiency3=-efficiency3,
        lifetime=costs.at["cement capture", "lifetime"],
    )

    if options["ammonia"]:
        if options["ammonia"] == "regional":
            p_set = (
                industrial_demand.loc[spatial.ammonia.locations, "ammonia"].rename(
                    index=lambda x: x + " NH3"
                )
                / nhours
            )
        else:
            p_set = industrial_demand["ammonia"].sum() / nhours

        n.add(
            "Load",
            spatial.ammonia.nodes,
            bus=spatial.ammonia.nodes,
            carrier="NH3",
            p_set=p_set,
        )

    if industrial_demand[["coke", "coal"]].sum().sum() > 0:
        add_carrier_buses(
            n,
            carrier="coal",
            costs=costs,
            spatial=spatial,
            options=options,
            cf_industry=cf_industry,
        )

        mwh_coal_per_mwh_coke = 1.366  # from eurostat energy balance
        p_set = (
            industrial_demand["coal"]
            + mwh_coal_per_mwh_coke * industrial_demand["coke"]
        ) / nhours

        p_set.rename(lambda x: x + " coal for industry", inplace=True)

        if not options["regional_coal_demand"]:
            p_set = p_set.sum()

        n.add(
            "Bus",
            spatial.coal.industry,
            location=spatial.coal.demand_locations,
            carrier="coal for industry",
            unit="MWh_LHV",
        )

        n.add(
            "Load",
            spatial.coal.industry,
            bus=spatial.coal.industry,
            carrier="coal for industry",
            p_set=p_set,
        )

        n.add(
            "Link",
            spatial.coal.industry,
            bus0=spatial.coal.nodes,
            bus1=spatial.coal.industry,
            bus2="co2 atmosphere",
            carrier="coal for industry",
            p_nom_extendable=True,
            efficiency2=costs.at["coal", "CO2 intensity"],
        )


# EU27 HICP (Eurostat prc_hicp_aind, all items, 2015 = 100), to express the
# hard-coded industry costs in 2025 euros like technology-data v0.15.0
HICP_EU27 = {
    2017: 101.74,
    2018: 103.57,
    2020: 105.76,
    2022: 118.82,
    2024: 129.67,
    2025: 132.86,
}


def eur2025(value: float, price_year: int) -> float:
    """Convert a cost in euros of ``price_year`` to 2025 euros."""
    return value * HICP_EU27[2025] / HICP_EU27[price_year]


def calculate_steel_parameters(options, nyears=1):
    # BF-BOF
    # Reference: Raillard-Cazanove et al. https://doi.org/10.1016/j.apenergy.2024.125206
    iron_to_steel_bof = 1.8  # t iron/t steel
    coal_to_steel_bof = 6342 / 1e3  # MWh coal/t steel
    elec_to_steel_bof = 194 / 1e3  # MWh el/t steel
    em_factor_bof = 1760 / 1e3  # tCO2/t steel

    lifetime_bof = 40
    discount_rate = 0.04

    # MPP steel model (CAPEX OPEX Per Technology.xlsx, BAT BF-BOF, greenfield
    # capex and other opex in EUR per t/yr of steel capacity; price year not
    # stated, taken as the model base year 2020). The fixed opex share is taken
    # per t/yr of capacity (before: per t/h, which made it ~0)
    capex_bof_annual = eur2025(1066.851, 2020)  # €/(t steel/yr)
    opex_bof_mpp = eur2025(129.75, 2020) / capex_bof_annual * 100  # % of CAPEX
    capex_bof_mpp = capex_bof_annual * 8760  # €/(t steel/h)

    capital_cost_bof = (
        (calculate_annuity(lifetime_bof, discount_rate) + opex_bof_mpp / 100.0)
        * capex_bof_mpp
        * nyears
    )

    bof = pd.Series(
        {
            "iron input": iron_to_steel_bof,
            "coal input": coal_to_steel_bof,
            "elec input": elec_to_steel_bof,
            "emission factor": em_factor_bof,
            "capital cost": capital_cost_bof,
            "lifetime": lifetime_bof,
        }
    )

    # DRI-EAF with NG
    # Reference: Graupner et al. https://doi.org/10.1016/j.procir.2023.02.117
    iron_to_steel_eaf_ng = 1.36  # t DR pellets / t sponge iron (Table 1, natural gas DR)
    gas_to_steel_eaf_ng = 2803 / 1e3  # MWh gas/t steel
    elec_to_steel_eaf_ng = 554 / 1e3  # MWh el/t steel
    em_factor_eaf_ng = 565 / 1e3  # tCO2/t steel

    lifetime_eaf_ng = 40
    discount_rate = 0.04

    # MPP steel model, DRI-EAF (as BF-BOF above, EUR2020; the fixed opex is
    # MPP's own, before the share of Raillard-Cazanove et al., 54/414 €/t)
    capex_eaf_annual = eur2025(698.34, 2020)  # €/(t steel/yr)
    opex_eaf_mpp = eur2025(118.27, 2020) / capex_eaf_annual * 100  # % of CAPEX
    capex_eaf_mpp = capex_eaf_annual * 8760  # €/(t steel/h)

    capital_cost_eaf_ng = (
        (calculate_annuity(lifetime_eaf_ng, discount_rate) + opex_eaf_mpp / 100.0)
        * capex_eaf_mpp
        * nyears
    )

    eaf_ng = pd.Series(
        {
            "iron input": iron_to_steel_eaf_ng,
            "gas input": gas_to_steel_eaf_ng,
            "elec input": elec_to_steel_eaf_ng,
            "emission factor": em_factor_eaf_ng,
            "capital cost": capital_cost_eaf_ng,
            "lifetime": lifetime_eaf_ng,
        }
    )

    # DRI-EAF with hydrogen
    # Reference: Graupner et al. https://doi.org/10.1016/j.procir.2023.02.117
    iron_to_steel_eaf_h2 = 1.39  # t DR pellets / t sponge iron (Graupner Table 1, H2 DR)
    h2_to_steel_eaf_h2 = 2211 / 1e3  # MWh H2/t steel
    elec_to_steel_eaf_h2 = 611 / 1e3  # MWh el/t steel
    em_factor_eaf_h2 = 76 / 1e3  # tCO2/t steel

    # Assumption: costs are the same as NG DRI-EAF (besides the fuel costs)

    eaf_h2 = pd.Series(
        {
            "iron input": iron_to_steel_eaf_h2,
            "h2 input": h2_to_steel_eaf_h2,
            "elec input": elec_to_steel_eaf_h2,
            "emission factor": em_factor_eaf_h2,
            "capital cost": capital_cost_eaf_ng,
            "lifetime": lifetime_eaf_ng,
        }
    )

    # Top Gas Recycling in BF-BOF
    # Reference: Jin et al. https://doi.org/10.1016/j.resconrec.2015.07.008
    elec_tgr = 0.2705  # MWh el/tCO2 in

    # Reference: Raillard-Cazanove et al. https://doi.org/10.1016/j.apenergy.2024.125206
    # price year not stated in the code, taken as 2020
    # €/t CO2 in  (90 €/t steel / tCO2/t steel)
    capex_tgr_2030 = eur2025(90, 2020) / em_factor_bof
    capex_tgr_2050 = eur2025(67, 2020) / em_factor_bof  # €/t CO2 in
    capex_tgr_mpp = (1230.094 - 1066.851) / em_factor_bof  # €/t CO2 in
    # We choose Raillard-Cazanove et al. values because they decrease in time
    opex_tgr = 5  # % CAPEX
    lifetime_tgr = 20  # years
    discount_rate = 0.04

    capital_cost_tgr_2030 = (
        (calculate_annuity(lifetime_tgr, discount_rate) + opex_tgr / 100.0)
        * capex_tgr_2030
        * nyears
    )
    capital_cost_tgr_2050 = (
        (calculate_annuity(lifetime_tgr, discount_rate) + opex_tgr / 100.0)
        * capex_tgr_2050
        * nyears
    )

    tgr = pd.Series(
        {
            "elec input": elec_tgr,
            "capital cost 2030": capital_cost_tgr_2030,
            "capital cost 2050": capital_cost_tgr_2050,
            "lifetime": lifetime_tgr,
        }
    )

    min_part_load_steel = options["min_part_load_steel"]

    return bof, eaf_ng, eaf_h2, tgr, min_part_load_steel


def clean_industry_df(df, sector, investment_year=None):
    df = df[df["sector"] == sector].drop(columns=["sector"]).set_index("year")
    # years beyond the scenario data hold the last available year's values
    if investment_year is not None and investment_year not in df.index:
        df = df.reindex(df.index.union([investment_year])).sort_index().ffill()

    return df


EU27 = coco.CountryConverter().EU27as("ISO2").ISO2.tolist()


def eu27_production_share(capacities: pd.Series) -> pd.Series:
    """
    Share of the EU27 production total (endo_industry scenarios) per node.

    The EU27 nodes split the total by their production capacity; nodes outside
    the EU27 (e.g. GB, NO, CH) produce at the same rate per unit of capacity on
    top of the EU27 total instead of taking a part of it.
    """
    eu27 = capacities.index.str[:2].isin(EU27)
    eu27_capacity = capacities[eu27].sum()
    if eu27_capacity == 0:
        logger.warning(
            "No EU27 production capacity among the modelled nodes; the EU27 "
            "production total is spread over all nodes."
        )
        return capacities / capacities.sum()
    return capacities / eu27_capacity


def production_share(
    capacities: pd.Series,
    product: str,
    scenario_data: pd.DataFrame,
    scenario: str,
    inputs,
) -> pd.Series:
    """
    Production per node as a multiple of the EU27 scenario total of the
    planning horizon (production = share x scenario total).

    Without ``inputs.production_calibration``: eu27_production_share. With it
    (industry.production_calibration; scripts/build_industry_production_
    calibration.py): the real production P of the calibration year per country
    grows with the scenario, P x S(year) / S(calibration year), i.e. share =
    P / S(calibration year). Countries without a value: in the EU27 they share
    the rest of the EU27 total by capacity, otherwise (or without an EU27
    total) they produce at the average utilisation of the listed countries.
    Within a country, the nodes split it by capacity (equally if none).
    """
    path = inputs.get("production_calibration")
    data = pd.read_csv(path, comment="#") if path else pd.DataFrame()
    data = data[data["product"] == product] if not data.empty else data
    if data.empty:
        return eu27_production_share(capacities)

    year = int(data.year.iloc[0])
    country = capacities.index.str[:2]
    cap = capacities.groupby(country).sum()
    values = data.set_index("country").mt
    production = values.drop("EU27", errors="ignore").reindex(cap.index)
    eu = cap.index.isin(EU27)
    if "EU27" in values.index:
        missing = eu & production.isna()
        rest = max(values["EU27"] - production[eu].sum(), 0.0)
        if cap[missing].sum() > 0:
            production[missing] = rest * cap[missing] / cap[missing].sum()
    listed = production.notna() & (cap > 0)
    utilisation = production[listed].sum() / cap[listed].sum()
    production = production.fillna(cap * utilisation)

    node_share = capacities / capacities.groupby(country).transform("sum")
    equal = 1 / capacities.groupby(country).transform("size")
    node_share = node_share.where(np.isfinite(node_share), equal)
    share = production.reindex(country).values * node_share / scenario_data.loc[year, scenario]
    logger.info(
        f"{product} production calibrated to {year}: EU27 "
        f"{production[eu].sum():.1f}, total {production.sum():.1f} (scenario EU27 "
        f"{scenario_data.loc[year, scenario]:.1f}); per country "
        + ", ".join(f"{c} {v:.1f}" for c, v in production.sort_values().tail(6).items())
    )
    return share


def add_steel_industry(
    n, investment_year, steel_data, options, *, costs, spatial, pop_layout, inputs
):
    # Steel production demanded in Europe in Mton of steel products per year
    nhours = n.snapshot_weightings.generators.sum()
    nyears = nhours / 8760
    capacities = pd.read_csv(inputs.endoindustry_capacities, index_col=0)
    # steel-making capacity only; DRI capacity ("DRI + EAF") is sponge iron
    capacities = capacities[["EAF", "Integrated steelworks"]]
    keys = pd.read_csv(inputs.industrial_distribution_key, index_col=0)

    scenario = options["endo_industry"]["policy_scenario"]

    hourly_steel_production = (
        steel_data.loc[investment_year, scenario] * 1e6 / nhours
    )  # get the steel that needs to be produced hourly t steel/h
    capacities = capacities.sum(axis=1)

    # Share of steel production capacities -> assumption: keep producing the same share in the country, changing technology
    cap_share = production_share(capacities, "steel", steel_data, scenario, inputs)
    p_set = cap_share * hourly_steel_production

    if options["endo_industry"]["regional_steel_demand"]:
        p_set.index += " steel"
    else:
        p_set = p_set.sum()

    # Adding carriers and components
    nodes = pop_layout.index

    n.add("Carrier", "iron")

    n.add(
        "Bus",
        spatial.iron.nodes,
        location=spatial.iron.locations,
        carrier="iron",
        unit="t/yr",
    )

    costs.at["iron", "discount rate"] = 0.04

    n.add(
        "Generator",
        spatial.iron.nodes,
        bus=spatial.iron.nodes,
        p_nom_extendable=True,
        carrier="iron",
        marginal_cost=costs.at["iron ore DRI-ready", "commodity"],  # €/t of iron
    )

    n.add("Carrier", "steel")
    location_value = getattr(spatial, "steel").nodes
    unit = "t/yr"

    n.add(
        "Bus",
        location_value,
        location=location_value,
        carrier="steel",
        unit=unit,
    )

    # STEEL
    n.add(
        "Load",
        spatial.steel.nodes,
        bus=spatial.steel.nodes,
        carrier="steel",
        p_set=p_set,
    )

    # add CO2 process from steel industry
    n.add("Carrier", "steel process emissions")
    n.add("Carrier", "steel process emissions CC")
    n.add("Carrier", "syn gas for DRI")

    n.add(
        "Bus",
        spatial.co2.dri,
        location=spatial.co2.dri_locations,
        carrier="steel process emissions",
        unit="t_co2",
    )

    n.add(
        "Bus",
        spatial.co2.bof,
        location=spatial.co2.bof_locations,
        carrier="steel process emissions",
        unit="t_co2",
    )

    n.add(
        "Bus",
        spatial.syngas_dri.nodes,
        location=spatial.syngas_dri.locations,
        carrier="syn gas for DRI",
        unit="unit",
    )

    # PARAMETERS
    bof, eaf_ng, eaf_h2, tgr, min_part_load_steel = calculate_steel_parameters(
        options, nyears
    )

    bof_capex = (
        costs.at["blast furnace-basic oxygen furnace", "capital_cost"]
        / costs.at["blast furnace-basic oxygen furnace", "ore-input"]
    )

    n.add(
        "Link",
        nodes,
        suffix=" BF-BOF",
        bus0=spatial.iron.nodes,
        bus1=spatial.steel.nodes,
        bus2=spatial.coal.nodes,
        bus3=nodes,
        bus4=spatial.co2.bof,
        carrier="BF-BOF",
        p_nom_extendable=True,
        p_min_pu=min_part_load_steel,
        # capital_cost=bof["capital cost"],  # Raillard-Cazanove custom values
        # capital_cost=costs.at["blast furnace-basic oxygen furnace", "capital_cost"] / bof["iron input"],
        capital_cost=bof_capex,
        # efficiency=1 / bof["iron input"],
        efficiency=1 / costs.at["blast furnace-basic oxygen furnace", "ore-input"],
        # efficiency2=-bof["coal input"] / bof["iron input"],
        efficiency2=-costs.at["blast furnace-basic oxygen furnace", "coal-input"]
        / costs.at[
            "blast furnace-basic oxygen furnace", "ore-input"
        ],  # MWhth coal per t ore
        efficiency3=-bof["elec input"]
        / costs.at[
            "blast furnace-basic oxygen furnace", "ore-input"
        ],  # MWh electricity per t ore
        efficiency4=bof["emission factor"]
        / costs.at["blast furnace-basic oxygen furnace", "ore-input"],  # tCO2 per t ore
        lifetime=costs.at["blast furnace-basic oxygen furnace", "lifetime"],
    )

    n.add(
        "Link",
        nodes,
        suffix=" CH4 to syn gas DRI",
        bus0=spatial.gas.nodes,
        bus1=spatial.syngas_dri.nodes,
        bus2=spatial.co2.dri,
        carrier="DRI",
        p_nom_extendable=True,
        # efficiency=1 / eaf_ng["gas input"],
        efficiency=1
        / costs.at[
            "natural gas direct iron reduction furnace", "gas-input"
        ],  # MWh gas per unit of dri gas
        efficiency2=costs.at[
            "gas", "CO2 intensity"
        ],  # tCO2/MWh_gas (direct gas combustion intensity)
    )

    n.add(
        "Link",
        nodes,
        suffix=" H2 to syn gas DRI",
        bus0=nodes + " H2",
        bus1=spatial.syngas_dri.nodes,
        carrier="DRI",
        p_nom_extendable=True,
        # efficiency=1 / eaf_h2["h2 input"],
        efficiency=1
        / costs.at[
            "hydrogen direct iron reduction furnace", "hydrogen-input"
        ],  # MWh H2 per unit of dri gas
    )

    n.add(
        "Bus",
        "EU HBI",
        location="EU",
        carrier="HBI",
        unit="t/yr",
    )

    n.add(
        "Store",
        ["EU HBI"],
        bus=["EU HBI"],
        carrier="HBI",
        e_nom_extendable=True,
        e_cyclic=True,
    )

    if options["endo_industry"]["dri_import"]:
        # €/t HBI, Lopez et al. (2023), Energy 273, 127236
        # https://www.sciencedirect.com/science/article/pii/S0360544223006308
        # (price year taken as 2020)
        # Before 2040 imports are not available: set p_nom=0 so the variable is
        # excluded from the LP (previously used mc=1e7 as a penalty, which still
        # added a large-bound variable to every timestep).
        n.add(
            "Generator",
            "EU HBI import",
            bus="EU HBI",
            carrier="import HBI",
            p_nom=0 if investment_year < 2040 else 1e7,
            p_nom_extendable=False,
            # €/t HBI, only relevant when p_nom > 0 (>=2040)
            marginal_cost=eur2025(395, 2020),
        )

    electricity_input = costs.at[
        # "natural gas direct iron reduction furnace", "electricity-input"
        "hydrogen direct iron reduction furnace", "electricity-input"
    ]  # MWh/t

    ore_input = costs.at["hydrogen direct iron reduction furnace", "ore-input"]  # t ore/t HBI
    n.add(
        "Link",
        nodes,
        suffix=" DRI",
        carrier="DRI",
        capital_cost=costs.at["hydrogen direct iron reduction furnace", "capital_cost"]
        / ore_input,
        p_nom_extendable=True,
        bus0=spatial.iron.nodes,
        bus1="EU HBI",
        bus2=spatial.syngas_dri.nodes,
        bus3=nodes,
        efficiency=1 / ore_input,
        # one unit of dri gas (gas or H2 for one t HBI) per t HBI
        efficiency2=-1 / ore_input,
        efficiency3=-electricity_input / ore_input,
        lifetime=costs.at["hydrogen direct iron reduction furnace", "lifetime"],
    )

    # Tentative scrap modelling

    # Retrieve value for steel scrap constraint
    max_scrap_file = "data/max_scrap.csv"
    max_scrap_df = pd.read_csv(max_scrap_file, index_col=0)

    # Value in Mt (convert to t)
    # years beyond the scrap data hold the last available year's value
    scrap_years = [int(c) for c in max_scrap_df.columns]
    scrap_year = max(y for y in scrap_years if y <= investment_year)
    max_scrap_mt = max_scrap_df.loc[scenario, str(scrap_year)]  # [Mt]
    max_scrap_t = max_scrap_mt * 1e6  # [t]
    max_scrap_pertimestep = (max_scrap_t / 8760) * n.snapshot_weightings.iloc[0, 0]

    n.add(
        "Bus",
        "EU steel scrap",
        location="EU",
        carrier="steel scrap",
        unit="t/yr",
    )

    n.add(
        "Store",
        "EU steel scrap",
        bus="EU steel scrap",
        carrier="steel scrap",
        e_nom_extendable=True,
        e_cyclic=True,
    )

    # 300 EUR/t in 2024 euros (market prices below)
    scrap_price = eur2025(300, 2024)
    n.add(
        "Generator",
        "EU steel scrap",
        bus="EU steel scrap",
        carrier="steel scrap",
        # p_nom caps supply at max available scrap per timestep (upper bound only).
        # No p_min_pu forcing: the optimizer decides how much scrap to use.
        # When the CO2 price is high enough, scrap-EAF saves carbon vs DRI route,
        # making scrap competitive at the margin — its cost then flows into the steel price.
        p_nom=1e7,
        # https://www.scrapmonster.com/metal/steel-price/europe/300
        # Grade 1 Old Steel to be conservative: 160 $/t -> *0.86 = 137 €/t
        # https://gmk.center/en/posts/the-global-scrap-market-showed-overwhelming-stability-in-july/
        # 302.5 €/t in Germany for E3, which has limited contamination, low quality than prime grades but a staple feedstock for EAF
        # https://www.mgg-recycling.com/wp-content/uploads/2013/06/EFR_EU27_steel_scrap_specification.pdf
        marginal_cost=scrap_price,  # €/t
        e_sum_max=max_scrap_t,  # total available scrap over the year, to avoid overusing scrap in high CO2 price scenarios (could be relaxed if we assume more imports of scrap from outside Europe
    )

    n.add(
        "Link",
        "EU steel scrap to HBI",
        bus0="EU steel scrap",
        bus1="EU HBI",
        carrier="steel scrap to HBI",
        p_nom_extendable=True,
        # p_nom=max_scrap_pertimestep,
        # p_max_pu=1,
        capital_cost=0,
        efficiency=1,
    )

    electricity_input = costs.at[
        "electric arc furnace", "electricity-input"
    ]  # MWh/t steel

    n.add(
        "Link",
        nodes,
        suffix=" EAF",
        carrier="EAF",
        capital_cost=costs.at["electric arc furnace", "capital_cost"]
        / electricity_input,
        p_nom_extendable=True,
        p_min_pu=0.95,
        bus0=nodes,
        bus1=spatial.steel.nodes,
        bus2="EU HBI",
        efficiency=1 / electricity_input,
        efficiency2=-costs.at["electric arc furnace", "hbi-input"] / electricity_input,
        lifetime=costs.at["electric arc furnace", "lifetime"],
    )

    n.add(
        "Link",
        nodes,
        suffix=" steel DRI process emis to atmosphere",
        bus0=spatial.co2.dri,
        bus1="co2 atmosphere",
        carrier="steel process emissions",
        p_nom_extendable=True,
        capital_cost=0,
        efficiency=1,
    )

    n.add(
        "Link",
        nodes,
        suffix=" steel BOF process emis to atmosphere",
        bus0=spatial.co2.bof,
        bus1="co2 atmosphere",
        carrier="steel process emissions",
        p_nom_extendable=True,
        capital_cost=0,
        efficiency=1,
    )

    # Top Gas Recycling in BF-BOF
    # Costs for 2030 and 2050
    if investment_year <= 2030:
        # No cost data point before 2030 (the earliest available); 2025 (real
        # baseyear) holds flat at the 2030 value rather than extrapolating
        # backward past the only two known data points.
        capital_cost_tgr = tgr["capital cost 2030"]
    elif investment_year == 2040:
        capital_cost_tgr = (
            tgr["capital cost 2030"]
            + (tgr["capital cost 2050"] - tgr["capital cost 2030"]) / 10
        )
    elif investment_year >= 2050:
        capital_cost_tgr = tgr["capital cost 2050"]
    else:
        capital_cost_tgr = tgr["capital cost 2030"] + (
            tgr["capital cost 2050"] - tgr["capital cost 2030"]
        ) * (investment_year - 2030) / (2050 - 2030)

    electricity_input = (
        costs.at["cement capture", "electricity-input"]
        + costs.at["cement capture", "compression-electricity-input"]
    )  # MWh_el / tCO2
    heat_input = costs.at["cement capture", "heat-input"]  # MWh_th / tCO2 captured
    capture_rate = costs.at["cement capture", "capture_rate"]

    # regeneration heat from a gas boiler whose CO2 is vented with the
    # uncaptured share (as for the cracker capture)
    n.add(
        "Link",
        nodes,
        suffix=" steel BOF CC",
        bus0=spatial.co2.bof,
        bus1="co2 atmosphere",
        bus2=spatial.co2.nodes,
        bus3=nodes,
        bus4=spatial.gas.df.loc[nodes, "nodes"].values,
        carrier="steel process emissions CC",
        p_nom_extendable=True,
        # annualised cost per tCO2/h of process CO2
        capital_cost=costs.at["cement capture", "capital_cost"],
        efficiency=1
        - capture_rate
        + heat_input * capture_rate * costs.at["gas", "CO2 intensity"],
        efficiency2=capture_rate,
        efficiency3=-electricity_input * capture_rate,  # MWh el/tCO2 in
        efficiency4=-heat_input * capture_rate,  # MWh gas/tCO2 in
        lifetime=costs.at["cement capture", "lifetime"],
    )

    if options["industrial_flexibility"]:
        n.add(
            "Store",
            spatial.steel.nodes,
            bus=spatial.steel.nodes,
            carrier="steel",
            e_nom_extendable=True,
            e_cyclic=True,
        )

    # Dirty fix for policy_reg_maintain
    # if scenario == 'maintain':
    # min_part_load_electrolysis = 0


def cement_plant_flows(costs: pd.DataFrame) -> tuple[float, float]:
    """
    Gas input and CO2 output of a cement plant per t limestone.

    The plant's output is cement (the demand is in t cement), of which clinker
    is about 74 % (EU average clinker-to-cement ratio, GCCA "Getting the
    Numbers Right"); fuel and calcination CO2 arise for the clinker only.
    Per t clinker: kiln fuel 3420.1 MJ (https://www.sciencedirect.com/science/article/pii/S2214157X22005974),
    calcination 500 kg CO2; 1.28 t limestone per t output.
    CO2 to the cement process-emissions bus: calcination plus the CO2 of the
    burned gas, so that both are vented or captured there and count in the ETS.
    About 0.51 tCO2/t cement.
    """
    clinker_ratio = 0.74  # t clinker / t cement
    gas = 3420.1 / 3.6 / 1e3 * (1 / 1.28) * clinker_ratio  # MWh gas / t limestone
    calcination = 500 / 1e3 * (1 / 1.28) * clinker_ratio  # tCO2 / t limestone
    return gas, calcination + gas * costs.at["gas", "CO2 intensity"]


def add_cement_industry(
    n, investment_year, cement_data, options, *, costs, spatial, pop_layout, inputs
):
    # Cement production demanded in each country in Europe in kton of cement products per year
    nhours = n.snapshot_weightings.generators.sum()
    nyears = nhours / 8760
    capacities = pd.read_csv(inputs.endoindustry_capacities, index_col=0)
    capacities = capacities["Cement"]
    keys = pd.read_csv(inputs.industrial_distribution_key, index_col=0)

    scenario = options["endo_industry"]["policy_scenario"]
    hourly_cement_production = (
        cement_data.loc[investment_year, scenario] * 1e6 / nhours
    )  # get the cement that needs to be produced hourly t cement/h
    # hourly_cement_production.index = hourly_cement_production.index + ' cement'

    # Share of cement production capacities -> assumption: keep producing the same share in the country, changing technology
    cap_share = production_share(capacities, "cement", cement_data, scenario, inputs)
    p_set = cap_share * hourly_cement_production

    if options["endo_industry"]["regional_cement_demand"]:
        p_set.index += " cement"
    else:
        p_set = p_set.sum()

    # Adding carriers and components
    nodes = pop_layout.index

    n.add("Carrier", "limestone")

    n.add(
        "Bus",
        spatial.limestone.nodes,
        location=spatial.limestone.locations,
        carrier="limestone",
        unit="t/yr",
    )

    costs.at["limestone", "discount rate"] = 0.04

    n.add(
        "Generator",
        spatial.limestone.nodes,
        bus=spatial.limestone.nodes,
        p_nom_extendable=True,
        carrier="limestone",
        # 40 $/t of limestone https://thundersaidenergy.com/downloads/cement-costs-and-energy-economics/
        # (data file of 2023, cement price as in the US in 2021-22: taken as 2022)
        marginal_cost=eur2025(40 * 0.877, 2022),  # €/t of limestone
    )

    n.add("Carrier", "cement")

    n.add(
        "Bus",
        spatial.cement.nodes,
        location=spatial.cement.locations,
        carrier="cement",
        unit="t/yr",
    )

    # CEMENT
    n.add(
        "Load",
        spatial.cement.nodes,
        bus=spatial.cement.nodes,
        carrier="cement",
        p_set=p_set,
    )

    # add CO2 process from cement industry
    n.add("Carrier", "cement process emissions")
    n.add("Carrier", "cement process emissions CC")

    n.add(
        "Bus",
        spatial.co2.cement,
        location=spatial.co2.cement_locations,
        carrier="cement process emissions",
        unit="t_co2",
    )

    ########### Add carriers for new capacity for cement production ############

    # Traditional dry process

    # Lifetimes
    lifetime_cement = 30  # Raillard Cazanove

    # Capital costs
    discount_rate = 0.04
    # new cement factory: 231 M EUR(2018) for 1 Mt clinker = 1.35 Mt cement a year
    # (CemZero 2018, Table 9, https://www.cementa.se/sites/default/files/assets/document/65/de/final_cemzero_2018_public_version_2.0.pdf.pdf;
    # default of https://www.agora-industry.org/data-tools/cement-transformation-cost-calculator),
    # annualised, then per unit of link capacity (t limestone/h): x 8760 h/yr x
    # t cement per t limestone (the link's efficiency)
    capex_cement = (
        eur2025(231 / 1.35, 2018)
        * calculate_annuity(lifetime_cement, discount_rate)
        * 8760
        / 1.28
    )
    min_part_load_cement = options["min_part_load_cement"]
    gas_per_limestone, co2_per_limestone = cement_plant_flows(costs)

    n.add(
        "Link",
        nodes,
        suffix=" Cement Plant",
        bus0=spatial.limestone.nodes,
        bus1=spatial.cement.nodes,
        bus2=spatial.gas.nodes,
        bus3=spatial.co2.cement,
        carrier="cement plant",
        p_nom_extendable=True,
        p_min_pu=min_part_load_cement,
        capital_cost=capex_cement,
        efficiency=1
        / 1.28,  # t cement per t limestone (1.28 t limestone per t output, see cement_plant_flows) https://www.sciencedirect.com/science/article/pii/S2214157X22005974
        efficiency2=-gas_per_limestone,
        efficiency3=co2_per_limestone,
        lifetime=lifetime_cement,
    )

    n.add(
        "Link",
        nodes,
        suffix=" cement process emis to atmosphere",
        bus0=spatial.co2.cement,
        bus1="co2 atmosphere",
        carrier="cement process emissions",
        p_nom_extendable=True,
        capital_cost=0,
        efficiency=1,
    )

    capture_rate = costs.at["cement carbon capture retrofit", "capture_rate"]
    electricity_input = (
        costs.at["cement carbon capture retrofit", "electricity-input"]
        + costs.at["cement carbon capture retrofit", "compression-electricity-input"]
    )  # MWh_el/tCO2 captured
    gas_input = costs.at["cement carbon capture retrofit", "gas-input"]  # MWh/tCO2
    if pd.isna(electricity_input) or pd.isna(gas_input):
        raise ValueError(
            "Cost data for 'cement carbon capture retrofit' lacks an electricity or "
            "gas input - a NaN efficiency would silently default to +1."
        )

    n.add("Carrier", "cement process emissions CC")

    # The capture unit's regeneration heat comes from burning gas; that gas's
    # CO2 is vented (not captured) and counted with the plant's emissions.
    n.add(
        "Link",
        nodes,
        suffix=" cement TGR",
        bus0=spatial.co2.cement,
        bus1="co2 atmosphere",
        bus2=spatial.co2.nodes,
        bus3=nodes,
        bus4=spatial.gas.df.loc[nodes, "nodes"].values,
        carrier="cement process emissions CC",
        p_nom_extendable=True,
        capital_cost=costs.at["cement carbon capture retrofit", "capital_cost"],
        efficiency=1
        - capture_rate
        + gas_input * capture_rate * costs.at["gas", "CO2 intensity"],
        efficiency2=capture_rate,
        efficiency3=-electricity_input * capture_rate,
        efficiency4=-gas_input * capture_rate,
        lifetime=costs.at["cement carbon capture retrofit", "lifetime"],
    )

    if options["industrial_flexibility"]:
        n.add(
            "Store",
            spatial.cement.nodes,
            bus=spatial.cement.nodes,
            carrier="cement",
            e_nom_extendable=True,
            e_cyclic=True,
        )


def add_ammonia_load(
    n,
    investment_year,
    ammonia_data,
    options,
    *,
    costs,
    spatial,
    pop_layout,
    inputs,
    cf_industry,
):
    """
    Adds ammonia load to the network based on industrial production data.

    Parameters
    ----------
    n (pypsa.Network): The PyPSA network object.
    options (dict): Dictionary containing options for ammonia load configuration.
    """
    nhours = n.snapshot_weightings.generators.sum()
    nyears = nhours / 8760

    # Ammonia production demanded in each country in Europe in kton of NH3 products per year
    capacities = pd.read_csv(inputs.endoindustry_capacities, index_col=0)
    capacities = capacities["Ammonia"]

    # Read industrial production data for ammonia in Europe (in MtNH3/yr)
    scenario = options["endo_industry"]["policy_scenario"]
    hourly_ammonia_production = (
        ammonia_data.loc[investment_year, scenario] * 1e6 / nhours
    )  # MtNH3/yr to tNH3/h
    # industrial_production = pd.read_csv(inputs.industrial_production, index_col=0)  # Ammonia production is in ktNH3/yr

    # Share of ammonia production capacities -> assumption: keep producing the same share in the country, changing technology
    cap_share = production_share(capacities, "ammonia", ammonia_data, scenario, inputs)
    p_set = cap_share * hourly_ammonia_production * cf_industry["MWh_NH3_per_tNH3"]
    p_set.index = p_set.index + " NH3"

    if not options["ammonia"] == "regional":
        p_set = p_set.sum()

    # Remove the previous ammonia load, which is based on a different quantification of energy demand
    n.loads.drop(n.loads.index[n.loads.carrier == "NH3"], inplace=True)

    n.add(
        "Bus",
        spatial.ammonia.nodes,
        location=spatial.ammonia.locations,
        carrier="NH3",
        unit="MWh_th",
        overwrite=True,
    )

    # Add the new ammonia load to the network
    n.add(
        "Load",
        spatial.ammonia.nodes,
        bus=spatial.ammonia.nodes,
        carrier="NH3",
        p_set=p_set,
    )

    if options["industrial_flexibility"]:
        n.add(
            "Store",
            spatial.ammonia.nodes,
            bus=spatial.ammonia.nodes,
            carrier="NH3",
            e_nom_extendable=True,
            e_cyclic=True,
        )


def add_methanol_load(
    n,
    investment_year,
    methanol_data,
    options,
    *,
    costs,
    spatial,
    pop_layout,
    inputs,
    cf_industry,
):
    """
    Adds methanol load to the network based on industrial production data.

    Parameters
    ----------
    n (pypsa.Network): The PyPSA network object.
    options (dict): Dictionary containing options for ammonia load configuration.
    """
    nhours = n.snapshot_weightings.generators.sum()
    nyears = nhours / 8760

    # Methanol production demanded in each country in Europe in kton of MeOH products per year
    capacities = pd.read_csv(inputs.endoindustry_capacities, index_col=0)
    capacities = capacities["Methanol"]

    # Read industrial production data for ammonia in Europe (in ktNH3/yr)
    scenario = options["endo_industry"]["policy_scenario"]
    hourly_methanol_production = (
        methanol_data.loc[investment_year, scenario] * 1e6 / nhours
    )  # MtMeOH/h to ktMeOH/h
    # industrial_production = pd.read_csv(inputs.industrial_production, index_col=0)  # Methnol production is in ktMeOH/yr

    # Share of methanol production capacities -> assumption: keep producing the same share in the country, changing technology
    cap_share = production_share(
        capacities, "methanol", methanol_data, scenario, inputs
    )
    p_set = cap_share * hourly_methanol_production * cf_industry["MWh_MeOH_per_tMeOH"]
    # To check with regional methanol
    p_set.index = p_set.index + " industry methanol"

    if not options["methanol"]["regional_methanol_demand"]:
        p_set = p_set.sum()

    # Remove the previous industry methanol load, which is based on a different quantification of energy demand
    # Methanol load for shipping is added on top of this, and it was 0 in historical years
    # Do not remove the link connecting it to emissions otherwise you remove the endogeneity
    n.loads.drop(n.loads.index[n.loads.carrier == "industry methanol"], inplace=True)

    # Add the new methanol load to the network
    n.add(
        "Load",
        spatial.methanol.industry,
        bus=spatial.methanol.industry,
        carrier="industry methanol",
        p_set=p_set,
    )

    if options["industrial_flexibility"]:
        n.add(
            "Store",
            spatial.methanol.nodes,
            bus=spatial.methanol.nodes,
            carrier="methanol",
            e_nom_extendable=True,
            e_cyclic=True,
        )


def add_hvc(
    n, investment_year, hvc_data, options, *, costs, spatial, pop_layout, inputs
):
    """
    Adds HVC load to the network based on industrial production data.

    Parameters
    ----------
    n (pypsa.Network): The PyPSA network object.
    options (dict): Dictionary containing options for HVC load configuration.
    """
    nhours = n.snapshot_weightings.generators.sum()
    nyears = nhours / 8760

    nodes = pop_layout.index

    # Naphtha production demanded in each country in Europe in kton of HVC products per year
    capacities = pd.read_csv(inputs.endoindustry_capacities, index_col=0)
    capacities = capacities["Ethylene"]

    # Read industrial production data for HVC in Europe (in ktHVC/yr)
    scenario = options["endo_industry"]["policy_scenario"]
    hourly_hvc_production = (
        hvc_data.loc[investment_year, scenario] * 1e6 / nhours
    )  # t HVC/h

    # Share of HVC production capacities -> assumption: keep producing the same share in the country, changing technology
    cap_share = production_share(capacities, "hvc", hvc_data, scenario, inputs)
    p_set = cap_share * hourly_hvc_production

    if options["endo_industry"]["regional_hvc"]:
        p_set.index += " HVC"
    else:
        p_set = p_set.sum()

    # The "naphtha for industry" load of add_industry is kept: with endo_industry
    # it holds the liquid fuels of the non-HVC subsectors (PyPSA-Eur maps
    # "liquid" to naphtha), burned at the plants, so its CO2 is emitted at use
    # like gas for industry instead of through the non-sequestered HVC stock.
    naphtha = n.links.index[n.links.carrier == "naphtha for industry"]
    n.links.loc[naphtha, "bus2"] = "co2 atmosphere"
    n.links.loc[naphtha, "efficiency2"] = costs.at["oil", "CO2 intensity"]
    hvc_stock = n.stores.index[n.stores.carrier == "non-sequestered HVC"]
    n.stores.loc[hvc_stock, ["e_nom", "e_initial"]] = 0.0

    # Add the new HVC load to the network
    n.add("Carrier", "HVC")

    n.add(
        "Bus",
        spatial.hvc.nodes,
        location=spatial.hvc.locations,
        carrier="HVC",
        unit="t_HVC",
    )

    n.add(
        "Load",
        spatial.hvc.nodes,
        bus=spatial.hvc.nodes,
        carrier="HVC",
        p_set=p_set,
    )

    naphtha_to_hvc = 2.31 * 12.47  # t oil / t HVC * MWh/t oil = MWh oil / t HVC
    # we need to account for CO2 emissions from HVC decay
    decay_emis = costs.at["oil", "CO2 intensity"]  # tCO2/MWh_th oil
    # furnace (process) share of that CO2, 0.819 tCO2/t HVC: routed via a
    # process-emissions bus, where it is vented or captured (retrofit capture
    # on the furnace flue gas, also for existing crackers)
    process_emis = 0.819 / naphtha_to_hvc  # tCO2 / MWh oil
    min_part_load_hvc = options["min_part_load_hvc"]

    n.add("Carrier", "HVC process emissions")
    n.add("Carrier", "HVC process emissions CC")
    n.add(
        "Bus",
        nodes + " HVC process emissions",
        location=nodes,
        carrier="HVC process emissions",
        unit="t_co2",
    )
    n.add(
        "Link",
        nodes,
        suffix=" HVC process emis to atmosphere",
        bus0=nodes + " HVC process emissions",
        bus1="co2 atmosphere",
        carrier="HVC process emissions",
        p_nom_extendable=True,
        capital_cost=0,
        efficiency=1,
    )
    # post-combustion capture with the generic industrial capture data (as for
    # the other industry CC links); regeneration heat from a gas boiler whose
    # CO2 is vented with the uncaptured share
    capture_rate = costs.at["cement capture", "capture_rate"]
    electricity_input = (
        costs.at["cement capture", "electricity-input"]
        + costs.at["cement capture", "compression-electricity-input"]
    )  # MWh_el / tCO2 captured
    heat_input = costs.at["cement capture", "heat-input"]  # MWh_th / tCO2 captured
    n.add(
        "Link",
        nodes,
        suffix=" HVC process emissions CC",
        bus0=nodes + " HVC process emissions",
        bus1="co2 atmosphere",
        bus2=spatial.co2.nodes,
        bus3=nodes,
        bus4=spatial.gas.df.loc[nodes, "nodes"].values,
        carrier="HVC process emissions CC",
        p_nom_extendable=True,
        capital_cost=costs.at["cement capture", "capital_cost"],
        efficiency=1
        - capture_rate
        + heat_input * capture_rate * costs.at["gas", "CO2 intensity"],
        efficiency2=capture_rate,
        efficiency3=-electricity_input * capture_rate,
        efficiency4=-heat_input * capture_rate,
        lifetime=costs.at["cement capture", "lifetime"],
    )

    cracker = dict(
        bus0=spatial.oil.nodes,
        bus1=spatial.hvc.nodes,
        bus2=nodes + " H2",
        bus3="co2 atmosphere",
        bus4=nodes,
        p_nom_extendable=True,
        p_min_pu=min_part_load_hvc,
        efficiency=1 / naphtha_to_hvc,  # t HVC / MWh oil
        efficiency2=0.021 * 33.3 / 1e3 / naphtha_to_hvc,  # MWh H2 / MWh oil
        # all naphtha carbon (incl. the carbon embedded in the plastics) leaves
        # as CO2: the furnace share via bus5, the rest directly
        efficiency3=decay_emis - process_emis,  # tCO2 / MWh oil
    )
    # investment of a naphtha steam cracker, 2050 USD(2017) per t/yr of HVC
    # capacity (x 0.8865 EUR/USD), IEA, The Future of Petrochemicals (2018):
    # https://www.iea.org/data-and-statistics/charts/simplified-levelised-cost-of-petrochemicals-for-selected-feedstocks-and-regions-2017
    # annualised over 30 years at 4 % (as the cement plant), then per MW of
    # naphtha input: x 8760 h/yr / MWh naphtha per t HVC. Also used for the
    # electric cracker: the furnace changes the plant cost by less than 1 %
    # (Tiggeloven et al. 2023, https://doi.org/10.1021/acs.iecr.3c02226)
    cracker_lifetime = 30
    cracker_capital_cost = (
        eur2025(2050 * 0.8865, 2017)
        * calculate_annuity(cracker_lifetime, 0.04)
        * 8760
        / naphtha_to_hvc
    )
    n.add(
        "Link",
        nodes,
        suffix=" naphtha steam cracker",
        **cracker,
        bus5=nodes + " HVC process emissions",
        carrier="naphtha steam cracker",
        capital_cost=cracker_capital_cost,
        efficiency4=-135 / 1e3 / naphtha_to_hvc,  # MWh electricity / MWh oil
        efficiency5=process_emis,  # tCO2 / MWh oil
        lifetime=cracker_lifetime,
    )

    if options["endo_industry"]["electric_steam_cracker"]:
        # the furnace runs on electricity; the fuel gas it would burn (its CO2 =
        # the furnace CO2) goes to the gas bus
        key = "electric steam cracker"
        n.add(
            "Link",
            nodes,
            suffix=f" {key}",
            **cracker,
            bus5=spatial.gas.df.loc[nodes, "nodes"].values,
            carrier=key,
            capital_cost=cracker_capital_cost,
            efficiency4=-costs.at[key, "electricity-input"] / naphtha_to_hvc,
            efficiency5=process_emis / costs.at["gas", "CO2 intensity"],
            lifetime=cracker_lifetime,
        )

    add_biogenic_naphtha(n, nodes, spatial, process_emis)

    if options["industrial_flexibility"]:
        n.add(
            "Store",
            spatial.hvc.nodes,
            bus=spatial.hvc.nodes,
            carrier="HVC",
            e_nom_extendable=True,
            e_cyclic=True,
        )


def add_biogenic_naphtha(n, nodes, spatial, process_emis):
    """
    Zero-rate the cracker furnace CO2 of biomass-based naphtha, as the EU ETS
    does for sustainable biomass (mass balance).

    Biomass-to-liquid (with and without CC) delivers to an "EU biogenic oil"
    bus, from where it reaches the oil bus either directly or through a
    "bio naphtha for cracker" link per node. That link also moves the furnace
    CO2 of the same amount of oil from the node's ETS-covered "HVC process
    emissions" bus directly to the atmosphere (outside the ETS); the bus
    balance limits it to the naphtha the node's crackers use. Synthetic
    (Fischer-Tropsch) naphtha is not zero-rated: its CO2 was already deducted
    from the ETS where it was captured.
    """
    btl = n.links.index[n.links.carrier.isin(["biomass to liquid", "biomass to liquid CC"])]
    if btl.empty:
        return
    if len(spatial.oil.nodes) != 1:
        raise NotImplementedError("add_biogenic_naphtha assumes a single EU oil bus")
    bus = "EU biogenic oil"
    n.add("Carrier", ["biogenic oil", "bio naphtha for cracker"])
    n.add("Bus", bus, location="EU", carrier="biogenic oil", unit="MWh_LHV")
    n.links.loc[btl, "bus1"] = bus
    n.add(
        "Link",
        bus + " to oil",
        bus0=bus,
        bus1=spatial.oil.nodes[0],
        carrier="biogenic oil",
        p_nom_extendable=True,
    )
    n.add(
        "Link",
        nodes,
        suffix=" bio naphtha for cracker",
        bus0=bus,
        bus1=spatial.oil.nodes[0],
        bus2=nodes + " HVC process emissions",
        bus3="co2 atmosphere",
        carrier="bio naphtha for cracker",
        efficiency2=-process_emis,
        efficiency3=process_emis,
        p_nom_extendable=True,
    )


# fuel link carrier -> (emissions bus/vent carrier, zero-rating link carrier)
TRANSPORT_EMISSIONS = {
    "kerosene for aviation": ("aviation emissions", "bio kerosene for aviation"),
    "shipping oil": ("shipping emissions", "bio shipping oil"),
    # endogenous shipping fuel choice (sector.shipping_endogenous): own
    # emissions buses, so the e-fuel zero-rating can tell the fuels apart;
    # no biogenic methanol or LNG route is zero-rated
    "shipping methanol": ("shipping methanol emissions", None),
    "shipping LNG": ("shipping LNG emissions", None),
}


def add_transport_emission_buses(n: pypsa.Network, costs: pd.DataFrame) -> None:
    """
    Route the CO2 of aviation and shipping oil through a bus per demand location,
    so the EU ETS can count it (ETS_CO2_PORTS, with the coverage share of
    ETS_TRANSPORT_COVERAGE) and zero-rate its biogenic share.

    The fuel links ("kerosene for aviation", "shipping oil") send their CO2 to
    "<location> aviation emissions" / "<location> shipping emissions"; a vent
    link of the same carrier passes it on to the atmosphere. Where the "EU
    biogenic oil" bus exists (biomass-to-liquid, add_biogenic_naphtha), a
    "bio kerosene for aviation" / "bio shipping oil" link per location moves
    biogenic oil to the oil bus and the CO2 of the same amount of oil from the
    emissions bus directly to the atmosphere (outside the ETS): the ETS
    zero-rating of sustainable biofuels (mass balance), at most the location's
    own use (bus balance). Synthetic (Fischer-Tropsch) fuel is not zero-rated:
    its CO2 was deducted where it was captured (as for bio-naphtha).
    """
    co2 = costs.at["oil", "CO2 intensity"]
    biogenic = "EU biogenic oil" in n.buses.index
    for fuel, (emissions, bio) in TRANSPORT_EMISSIONS.items():
        links = n.links[(n.links.carrier == fuel) & (n.links.bus2 == "co2 atmosphere")]
        if links.empty:
            continue
        location = links.bus1.map(n.buses.location).fillna("EU")
        buses = (location + f" {emissions}").values
        n.add("Carrier", [emissions, bio] if biogenic and bio else [emissions])
        n.add("Bus", buses, location=location.values, carrier=emissions, unit="t_co2")
        n.links.loc[links.index, "bus2"] = buses
        n.add(
            "Link",
            buses,
            bus0=buses,
            bus1="co2 atmosphere",
            carrier=emissions,
            p_nom_extendable=True,
            efficiency=1.0,
        )
        if biogenic and bio:
            n.add(
                "Link",
                (location + f" {bio}").values,
                bus0="EU biogenic oil",
                bus1=links.bus0.values,
                bus2=buses,
                bus3="co2 atmosphere",
                carrier=bio,
                p_nom_extendable=True,
                efficiency2=-co2,
                efficiency3=co2,
            )
        logger.info(
            f"{fuel}: CO2 via {len(buses)} '{emissions}' buses"
            + (" with zero-rating of biogenic oil" if biogenic and bio else "")
        )


def add_aviation(
    n: pypsa.Network,
    costs: pd.DataFrame,
    pop_layout: pd.DataFrame,
    pop_weighted_energy_totals: pd.DataFrame,
    options: dict,
    spatial: SimpleNamespace,
) -> None:
    logger.info("Add aviation")

    nodes = pop_layout.index
    nhours = n.snapshot_weightings.generators.sum()

    demand_factor = options["aviation_demand_factor"]
    if demand_factor != 1:
        logger.warning(
            f"Changing aviation demand by {demand_factor * 100 - 100:+.2f}%."
        )

    all_aviation = ["total international aviation", "total domestic aviation"]

    p_set = (
        demand_factor
        * pop_weighted_energy_totals.loc[nodes, all_aviation].sum(axis=1)
        * 1e6
        / nhours
    ).rename(lambda x: x + " kerosene for aviation")

    if not options["regional_oil_demand"]:
        p_set = p_set.sum()

    n.add(
        "Bus",
        spatial.oil.kerosene,
        location=spatial.oil.demand_locations,
        carrier="kerosene for aviation",
        unit="MWh_LHV",
    )

    n.add(
        "Load",
        spatial.oil.kerosene,
        bus=spatial.oil.kerosene,
        carrier="kerosene for aviation",
        p_set=p_set,
    )

    n.add(
        "Link",
        spatial.oil.kerosene,
        bus0=spatial.oil.nodes,
        bus1=spatial.oil.kerosene,
        bus2="co2 atmosphere",
        carrier="kerosene for aviation",
        p_nom_extendable=True,
        efficiency2=costs.at["oil", "CO2 intensity"],
    )

    if options["methanol"]["methanol_to_kerosene"]:
        tech = "methanol-to-kerosene"

        logger.info(f"Adding {tech}.")

        capital_cost = costs.at[tech, "capital_cost"] / costs.at[tech, "methanol-input"]

        n.add(
            "Link",
            spatial.h2.locations,
            suffix=f" {tech}",
            carrier=tech,
            capital_cost=capital_cost,
            marginal_cost=costs.at[tech, "VOM"] / costs.at[tech, "methanol-input"],
            bus0=spatial.methanol.nodes,
            bus1=spatial.oil.kerosene,
            bus2=spatial.h2.nodes,
            bus3="co2 atmosphere",
            efficiency=1 / costs.at[tech, "methanol-input"],
            efficiency2=-costs.at[tech, "hydrogen-input"]
            / costs.at[tech, "methanol-input"],
            efficiency3=costs.at["oil", "CO2 intensity"]
            / costs.at[tech, "methanol-input"],
            p_nom_extendable=True,
            lifetime=costs.at[tech, "lifetime"],
        )


def add_shipping(
    n: pypsa.Network,
    costs: pd.DataFrame,
    shipping_demand_file: str,
    pop_layout: pd.DataFrame,
    pop_weighted_energy_totals: pd.DataFrame,
    options: dict,
    spatial: SimpleNamespace,
    investment_year: int,
    co2_limit: float | None = None,
) -> None:
    logger.info("Add shipping")

    nodes = pop_layout.index
    nhours = n.snapshot_weightings.generators.sum()
    nyears = nhours / 8760

    shipping_hydrogen_share = get(options["shipping_hydrogen_share"], investment_year)
    shipping_methanol_share = get(options["shipping_methanol_share"], investment_year)
    shipping_oil_share = get(options["shipping_oil_share"], investment_year)

    # ADB: without an economy-wide CO2 limit (none, or >= 100 % of 1990)
    # shipping runs on oil (plus the H2 share)
    if co2_limit is None or co2_limit >= 1:
        shipping_methanol_share = 0
        shipping_oil_share = 1 - shipping_methanol_share
    else:
        shipping_methanol_share /= 2
        shipping_oil_share = 1 - shipping_methanol_share

    total_share = shipping_hydrogen_share + shipping_methanol_share + shipping_oil_share
    if total_share != 1:
        logger.warning(
            f"Total shipping shares sum up to {total_share:.2%}, corresponding to increased or decreased demand assumptions."
        )

    domestic_navigation = pop_weighted_energy_totals.loc[
        nodes, ["total domestic navigation"]
    ].squeeze()
    international_navigation = (
        pd.read_csv(shipping_demand_file, index_col=0).squeeze(axis=1) * nyears
    )
    all_navigation = domestic_navigation + international_navigation
    p_set = all_navigation * 1e6 / nhours

    if options.get("shipping_endogenous", {}).get("enable"):
        add_shipping_endogenous(n, costs, p_set, options, spatial)
        return

    if shipping_hydrogen_share:
        oil_efficiency = options.get(
            "shipping_oil_efficiency", options.get("shipping_average_efficiency", 0.4)
        )
        efficiency = oil_efficiency / costs.at["fuel cell", "efficiency"]
        shipping_hydrogen_share = get(
            options["shipping_hydrogen_share"], investment_year
        )

        if options["shipping_hydrogen_liquefaction"]:
            n.add(
                "Bus",
                nodes,
                suffix=" H2 liquid",
                carrier="H2 liquid",
                location=nodes,
                unit="MWh_LHV",
            )

            n.add(
                "Link",
                nodes + " H2 liquefaction",
                bus0=nodes + " H2",
                bus1=nodes + " H2 liquid",
                carrier="H2 liquefaction",
                efficiency=costs.at["H2 liquefaction", "efficiency"],
                capital_cost=costs.at["H2 liquefaction", "capital_cost"],
                p_nom_extendable=True,
                lifetime=costs.at["H2 liquefaction", "lifetime"],
            )

            shipping_bus = nodes + " H2 liquid"
        else:
            shipping_bus = nodes + " H2"

        efficiency = (
            options["shipping_oil_efficiency"] / costs.at["fuel cell", "efficiency"]
        )
        p_set_hydrogen = shipping_hydrogen_share * p_set * efficiency

        n.add(
            "Load",
            nodes,
            suffix=" H2 for shipping",
            bus=shipping_bus,
            carrier="H2 for shipping",
            p_set=p_set_hydrogen,
        )

    if shipping_methanol_share:
        efficiency = (
            options["shipping_oil_efficiency"] / options["shipping_methanol_efficiency"]
        )

        p_set_methanol_shipping = (
            shipping_methanol_share
            * p_set.rename(lambda x: x + " shipping methanol")
            * efficiency
        )

        if not options["methanol"]["regional_methanol_demand"]:
            p_set_methanol_shipping = p_set_methanol_shipping.sum()

        n.add(
            "Bus",
            spatial.methanol.shipping,
            location=spatial.methanol.demand_locations,
            carrier="shipping methanol",
            unit="MWh_LHV",
        )

        n.add(
            "Load",
            spatial.methanol.shipping,
            bus=spatial.methanol.shipping,
            carrier="shipping methanol",
            p_set=p_set_methanol_shipping,
        )

        n.add(
            "Link",
            spatial.methanol.shipping,
            bus0=spatial.methanol.nodes,
            bus1=spatial.methanol.shipping,
            bus2="co2 atmosphere",
            carrier="shipping methanol",
            p_nom_extendable=True,
            efficiency2=costs.at["methanolisation", "carbondioxide-input"],
        )

    if shipping_oil_share:
        p_set_oil = shipping_oil_share * p_set.rename(lambda x: x + " shipping oil")

        if not options["regional_oil_demand"]:
            p_set_oil = p_set_oil.sum()

        n.add(
            "Bus",
            spatial.oil.shipping,
            location=spatial.oil.demand_locations,
            carrier="shipping oil",
            unit="MWh_LHV",
        )

        n.add(
            "Load",
            spatial.oil.shipping,
            bus=spatial.oil.shipping,
            carrier="shipping oil",
            p_set=p_set_oil,
        )

        n.add(
            "Link",
            spatial.oil.shipping,
            bus0=spatial.oil.nodes,
            bus1=spatial.oil.shipping,
            bus2="co2 atmosphere",
            carrier="shipping oil",
            p_nom_extendable=True,
            efficiency2=costs.at["oil", "CO2 intensity"],
        )


# endogenous shipping fuel choice: fuel -> (DEA ship type, fuel spatial namespace)
SHIPPING_FUELS = {
    "methanol": ("Container, methanol", "methanol"),
    "LNG": (None, "gas"),
    "ammonia": ("Container, ammonia", "ammonia"),
}
SHIPPING_REFERENCE_SHIP = "Container, diesel"
# t CH4 per MWh of LNG (LHV 50 MJ/kg)
T_CH4_PER_MWH = 3.6 / 50.0


def lng_slip_co2eq(cfg: dict, fleet: str) -> float:
    """
    Methane slip of LNG ships in tCO2eq per MWh of LNG: FuelEU Maritime
    default slip per engine type, weighted by the engine mix of the "new" or
    "existing" fleet, times the methane GWP100.
    """
    mix = cfg[f"LNG_engine_mix_{fleet}"]
    if abs(sum(mix.values()) - 1) > 1e-6:
        raise ValueError(f"LNG_engine_mix_{fleet} must sum to 1, got {mix}")
    slip = sum(share * cfg["LNG_engine_slip"][engine] for engine, share in mix.items())
    return slip * T_CH4_PER_MWH * float(cfg["methane_gwp100"])


def add_shipping_endogenous(
    n: pypsa.Network,
    costs: pd.DataFrame,
    p_set: pd.Series,
    options: dict,
    spatial: SimpleNamespace,
) -> None:
    """
    Shipping with an endogenous fuel choice (sector.shipping_endogenous).

    One demand bus per node ("<node> shipping", MWh of fuel oil the reference
    diesel ship would burn). Any ship can run on oil (fossil, biogenic or
    Fischer-Tropsch), so the "shipping oil" link has no capacity cost.
    Methanol, LNG and ammonia need ships built for them: the extra investment
    over the diesel ship from the Danish Energy Agency maritime data sheets
    (container ship, technology-data; LNG has no data sheet: a premium share
    of the diesel ship from the config), per MW of average fuel use (annual
    distance from the config), and their fuel use relative to the diesel
    ship. They feed a "<node> shipping alternative" bus whose fleet link
    limits the new alternative-fuel ships per horizon to the fleet renewal
    (newbuild share per year x period_years x demand).
    LNG ships emit their methane slip as CO2-equivalent (GWP100), as the EU
    ETS covers ship CH4 from 2026.
    """
    cfg = options["shipping_endogenous"]
    if not options["regional_oil_demand"]:
        raise ValueError("sector.shipping_endogenous needs regional_oil_demand")
    nodes = p_set.index
    demand = nodes + " shipping"
    alternative = nodes + " shipping alternative"
    lifetime = float(cfg["lifetime"])

    n.add("Carrier", ["shipping", "shipping alternative", "shipping alternative fleet"])
    n.add("Bus", demand, location=nodes, carrier="shipping", unit="MWh_LHV")
    n.add("Load", demand, bus=demand, carrier="shipping", p_set=p_set.values)

    # every ship can burn oil: no capacity cost, no vintage
    n.add(
        "Link",
        nodes + " shipping oil",
        bus0=spatial.oil.nodes[0],
        bus1=demand,
        bus2="co2 atmosphere",
        carrier="shipping oil",
        p_nom_extendable=True,
        efficiency2=costs.at["oil", "CO2 intensity"],
    )

    # fleet renewal: new alternative-fuel ships of this horizon (horizons
    # period_years apart; the base year has none, add_existing_shipping_fleet)
    years = float(cfg["period_years"])
    newbuild_max = float(cfg["newbuild_share_per_year"]) * years * p_set
    n.add(
        "Bus", alternative, location=nodes, carrier="shipping alternative", unit="MWh_LHV"
    )
    n.add(
        "Link",
        alternative + " fleet",
        bus0=alternative,
        bus1=demand,
        carrier="shipping alternative fleet",
        p_nom_extendable=True,
        p_nom_max=newbuild_max.values,
        lifetime=lifetime,
    )

    reference = costs.loc[SHIPPING_REFERENCE_SHIP]
    # average fuel use of one reference ship, MW
    reference_mw = reference["efficiency"] * float(cfg["annual_distance_km"]) / 8760
    fuel_buses = {
        "methanol": pd.Series(spatial.methanol.nodes[0], index=nodes),
        "gas": pd.Series(spatial.gas.nodes[0], index=nodes)
        if len(spatial.gas.nodes) == 1
        else pd.Series(spatial.gas.df.loc[nodes, "nodes"].values, index=nodes),
    }
    if options["ammonia"]:
        fuel_buses["ammonia"] = (
            pd.Series(spatial.ammonia.nodes[0], index=nodes)
            if len(spatial.ammonia.nodes) == 1
            else pd.Series(spatial.ammonia.df.loc[nodes, "nodes"].values, index=nodes)
        )
    for fuel in cfg["fuels"]:
        ship, bus_attr = SHIPPING_FUELS[fuel]
        if bus_attr not in fuel_buses:
            raise ValueError(f"shipping {fuel} needs sector.{bus_attr}")
        if ship is None:  # LNG
            premium = float(cfg["LNG_capex_premium"]) * reference["capital_cost"]
            fuel_ratio = 1.0
        else:
            premium = costs.at[ship, "capital_cost"] - reference["capital_cost"]
            fuel_ratio = costs.at[ship, "efficiency"] / reference["efficiency"]
        efficiency = 1 / fuel_ratio  # MWh oil-equivalent per MWh of fuel
        # EUR/yr per MW of fuel input (the link's p_nom is on bus0)
        capital_cost = premium / reference_mw * efficiency
        attrs = dict(
            bus0=fuel_buses[bus_attr].values,
            bus1=alternative,
            carrier=f"shipping {fuel}",
            efficiency=efficiency,
            capital_cost=capital_cost,
            p_nom_extendable=True,
            # new ships of one fuel at most the fleet renewal of this horizon
            # (fuel input); without it a ship type with no extra cost over the
            # diesel ship (methanol from 2040) has an arbitrary capacity
            p_nom_max=(newbuild_max / efficiency).values,
            lifetime=lifetime,
        )
        if fuel == "methanol":
            attrs.update(
                bus2="co2 atmosphere",
                efficiency2=costs.at["methanolisation", "carbondioxide-input"],
            )
        elif fuel == "LNG":
            slip = lng_slip_co2eq(cfg, "new")
            attrs.update(
                bus2="co2 atmosphere",
                efficiency2=costs.at["gas", "CO2 intensity"] + slip,
            )
        n.add("Link", nodes + f" shipping {fuel}", **attrs)
        logger.info(
            f"shipping {fuel}: fuel use x{fuel_ratio:.3f} of the diesel ship, extra "
            f"capital cost {capital_cost / 8760:.2f} EUR/MWh of fuel at full use"
        )
    logger.info(
        "Shipping fuel choice endogenous (oil, "
        + ", ".join(cfg["fuels"])
        + f"); new alternative-fuel ships at most "
        f"{float(cfg['newbuild_share_per_year']) * years:.0%} of the demand this horizon"
    )


def add_existing_shipping_fleet(n: pypsa.Network, options: dict, baseyear: int) -> None:
    """
    Base year (sector.shipping_endogenous): the alternative-fuel ships in
    service (existing_shares: share of the shipping demand per fuel, built in
    existing_build_year), and no new alternative-fuel ships in the base year
    itself, which is history.
    """
    cfg = options.get("shipping_endogenous", {})
    if not cfg.get("enable"):
        return
    demand = n.loads.loc[n.loads.carrier == "shipping", "p_set"]
    demand.index = demand.index.str.removesuffix(" shipping")
    fleet = n.links.index[n.links.carrier == "shipping alternative fleet"]
    n.links.loc[fleet, "p_nom_max"] = 0.0
    new_ships = n.links.index[
        n.links.carrier.isin([f"shipping {fuel}" for fuel in cfg["fuels"]])
        & n.links.p_nom_extendable
    ]
    n.links.loc[new_ships, "p_nom_max"] = 0.0
    build_year = int(cfg["existing_build_year"])
    total = pd.Series(0.0, index=demand.index)
    for fuel, share in cfg.get("existing_shares", {}).items():
        new = n.links.index[
            (n.links.carrier == f"shipping {fuel}") & n.links.p_nom_extendable
        ]
        if new.empty or not share:
            continue
        template = n.links.loc[new]
        node = template.bus1.str.removesuffix(" shipping alternative")
        out = demand.reindex(node).values * float(share)
        names = template.index.str.replace(rf"-{baseyear}$", "", regex=True)
        efficiency2 = template.efficiency2.values
        if fuel == "LNG":  # engine mix of the ships in service
            efficiency2 = (
                efficiency2 - lng_slip_co2eq(cfg, "new") + lng_slip_co2eq(cfg, "existing")
            )
        n.add(
            "Link",
            names + f"-{build_year}",
            bus0=template.bus0.values,
            bus1=template.bus1.values,
            bus2=template.bus2.values,
            carrier=f"shipping {fuel}",
            efficiency=template.efficiency.values,
            efficiency2=efficiency2,
            p_nom=out / template.efficiency.values,
            p_nom_extendable=False,
            lifetime=template.lifetime.values,
            build_year=build_year,
        )
        total += pd.Series(out, index=node.values).reindex(total.index).fillna(0.0)
        logger.info(
            f"Existing {fuel} ships: {float(share):.1%} of the shipping demand "
            f"({out.sum() * 8.76 / 1e3:.1f} TWh/yr of oil equivalent)"
        )
    if total.sum() > 0:
        template = n.links.loc[fleet]
        node = template.bus0.str.removesuffix(" shipping alternative")
        n.add(
            "Link",
            template.index.str.replace(rf"-{baseyear}$", "", regex=True)
            + f"-{build_year}",
            bus0=template.bus0.values,
            bus1=template.bus1.values,
            carrier="shipping alternative fleet",
            p_nom=total.reindex(node).values,
            p_nom_extendable=False,
            lifetime=template.lifetime.values,
            build_year=build_year,
        )


def add_waste_heat(
    n: pypsa.Network,
    costs: pd.DataFrame,
    options: dict,
    cf_industry: dict,
) -> None:
    """
    Add industrial waste heat utilization capabilities to district heating systems.

    Modifies the network by adding waste heat outputs from various industrial processes
    to urban central heating systems. The amount of waste heat that can be utilized
    is controlled by efficiency parameters and option flags.

    Parameters
    ----------
    n : pypsa.Network
        The PyPSA network container object
    costs : pd.DataFrame
        DataFrame containing technology cost and efficiency parameters,
        particularly for methanolisation process
    options : dict
        Configuration dictionary containing boolean flags for different waste heat sources:
        - use_fischer_tropsch_waste_heat
        - use_methanation_waste_heat
        - use_haber_bosch_waste_heat
        - use_methanolisation_waste_heat
        - use_electrolysis_waste_heat
        - use_fuel_cell_waste_heat
    cf_industry : dict
        Dictionary containing conversion factors for industrial processes, including:
        - MWh_H2_per_tNH3_electrolysis
        - MWh_elec_per_tNH3_electrolysis
        - MWh_NH3_per_tNH3

    Returns
    -------
    None
        Modifies the network object in-place by adding waste heat connections

    Notes
    -----
    - Waste heat is only added to buses with carrier "urban central heat"
    - Default efficiency values (like 0.95 for Fischer-Tropsch) might need
      to be moved to configuration
    - The modification adds additional output buses (bus2, bus3, or bus4) to
      existing links representing industrial processes
    """
    logger.info("Add possibility to use industrial waste heat in district heating")

    # AC buses with district heating
    urban_central = n.buses.index[n.buses.carrier == "urban central heat"]
    if not urban_central.empty:
        urban_central = urban_central.str[: -len(" urban central heat")]

        link_carriers = n.links.carrier.unique()

        # Fischer-Tropsch waste heat
        if (
            options["use_fischer_tropsch_waste_heat"]
            and "Fischer-Tropsch" in link_carriers
        ):
            n.links.loc[urban_central + " Fischer-Tropsch", "bus3"] = (
                urban_central + " urban central heat"
            )
            n.links.loc[urban_central + " Fischer-Tropsch", "efficiency3"] = (
                0.95 - n.links.loc[urban_central + " Fischer-Tropsch", "efficiency"]
            ) * options["use_fischer_tropsch_waste_heat"]

        # Sabatier process waste heat
        if options["use_methanation_waste_heat"] and "Sabatier" in link_carriers:
            n.links.loc[urban_central + " Sabatier", "bus3"] = (
                urban_central + " urban central heat"
            )
            n.links.loc[urban_central + " Sabatier", "efficiency3"] = (
                0.95 - n.links.loc[urban_central + " Sabatier", "efficiency"]
            ) * options["use_methanation_waste_heat"]

        # Haber-Bosch process waste heat
        if options["use_haber_bosch_waste_heat"] and "Haber-Bosch" in link_carriers:
            n.links.loc[urban_central + " Haber-Bosch", "bus3"] = (
                urban_central + " urban central heat"
            )
            total_energy_input = (
                cf_industry["MWh_H2_per_tNH3_electrolysis"]
                + cf_industry["MWh_elec_per_tNH3_electrolysis"]
            ) / cf_industry["MWh_NH3_per_tNH3"]
            electricity_input = (
                cf_industry["MWh_elec_per_tNH3_electrolysis"]
                / cf_industry["MWh_NH3_per_tNH3"]
            )
            n.links.loc[urban_central + " Haber-Bosch", "efficiency3"] = (
                0.15 * total_energy_input / electricity_input
            ) * options["use_haber_bosch_waste_heat"]

        # Methanolisation waste heat
        if (
            options["use_methanolisation_waste_heat"]
            and "methanolisation" in link_carriers
        ):
            n.links.loc[urban_central + " methanolisation", "bus4"] = (
                urban_central + " urban central heat"
            )
            n.links.loc[urban_central + " methanolisation", "efficiency4"] = (
                costs.at["methanolisation", "heat-output"]
                / costs.at["methanolisation", "hydrogen-input"]
            ) * options["use_methanolisation_waste_heat"]

        # Electrolysis waste heat
        if (
            options["use_electrolysis_waste_heat"]
            and "H2 Electrolysis" in link_carriers
        ):
            n.links.loc[urban_central + " H2 Electrolysis", "bus2"] = (
                urban_central + " urban central heat"
            )
            n.links.loc[urban_central + " H2 Electrolysis", "efficiency2"] = (
                0.84 - n.links.loc[urban_central + " H2 Electrolysis", "efficiency"]
            ) * options["use_electrolysis_waste_heat"]

        # Fuel cell waste heat
        if options["use_fuel_cell_waste_heat"] and "H2 Fuel Cell" in link_carriers:
            n.links.loc[urban_central + " H2 Fuel Cell", "bus2"] = (
                urban_central + " urban central heat"
            )
            n.links.loc[urban_central + " H2 Fuel Cell", "efficiency2"] = (
                0.95 - n.links.loc[urban_central + " H2 Fuel Cell", "efficiency"]
            ) * options["use_fuel_cell_waste_heat"]


def add_agriculture(
    n: pypsa.Network,
    costs: pd.DataFrame,
    pop_layout: pd.DataFrame,
    pop_weighted_energy_totals: pd.DataFrame,
    investment_year: int,
    options: dict,
    spatial: SimpleNamespace,
) -> None:
    """
    Add agriculture, forestry and fishing sector loads to the network.

    Creates electrical loads, heat loads, and machinery-related components (both electric
    and oil-based) for the agricultural sector, distributed according to population weights.

    Parameters
    ----------
    n : pypsa.Network
        The PyPSA network container object
    costs : pd.DataFrame
        DataFrame containing cost parameters, must include 'oil' index with 'CO2 intensity'
    pop_layout : pd.DataFrame
        Population distribution by node
    pop_weighted_energy_totals : pd.DataFrame
        Energy totals weighted by population, must include columns:
        ['total agriculture electricity', 'total agriculture heat',
         'total agriculture machinery']
    investment_year : int
        Year for which to get time-dependent parameters
    options : dict
        Configuration dictionary containing:
        - agriculture_machinery_electric_share: float or dict
        - agriculture_machinery_oil_share: float or dict
        - agriculture_machinery_fuel_efficiency: float
        - agriculture_machinery_electric_efficiency: float
        - regional_oil_demand: bool
    spatial : SimpleNamespace
        Namespace containing spatial definitions, must include:
        - oil.agriculture_machinery
        - oil.demand_locations
        - oil.nodes

    Returns
    -------
    None
        Modifies the network object in-place by adding loads and components

    Notes
    -----
    The function adds three types of loads:
    1. Agricultural electricity consumption
    2. Agricultural heat demand
    3. Agricultural machinery energy demand (split between electricity and oil)
    """
    logger.info("Add agriculture, forestry and fishing sector.")

    nodes = pop_layout.index
    nhours = n.snapshot_weightings.generators.sum()

    # electricity
    n.add(
        "Load",
        nodes,
        suffix=" agriculture electricity",
        bus=nodes,
        carrier="agriculture electricity",
        p_set=pop_weighted_energy_totals.loc[nodes, "total agriculture electricity"]
        * 1e6
        / nhours,
    )

    # heat
    n.add(
        "Load",
        nodes,
        suffix=" agriculture heat",
        bus=nodes + " services rural heat",
        carrier="agriculture heat",
        p_set=pop_weighted_energy_totals.loc[nodes, "total agriculture heat"]
        * 1e6
        / nhours,
    )

    # machinery

    electric_share = get(
        options["agriculture_machinery_electric_share"], investment_year
    )
    oil_share = get(options["agriculture_machinery_oil_share"], investment_year)

    total_share = electric_share + oil_share
    if total_share != 1:
        logger.warning(
            f"Total agriculture machinery shares sum up to {total_share:.2%}, corresponding to increased or decreased demand assumptions."
        )

    machinery_nodal_energy = (
        pop_weighted_energy_totals.loc[nodes, "total agriculture machinery"] * 1e6
    )

    if electric_share > 0:
        efficiency_gain = (
            options["agriculture_machinery_fuel_efficiency"]
            / options["agriculture_machinery_electric_efficiency"]
        )

        n.add(
            "Load",
            nodes,
            suffix=" agriculture machinery electric",
            bus=nodes,
            carrier="agriculture machinery electric",
            p_set=electric_share / efficiency_gain * machinery_nodal_energy / nhours,
        )

    if oil_share > 0:
        p_set = (
            oil_share
            * machinery_nodal_energy.rename(lambda x: x + " agriculture machinery oil")
            / nhours
        )

        if not options["regional_oil_demand"]:
            p_set = p_set.sum()

        n.add(
            "Bus",
            spatial.oil.agriculture_machinery,
            location=spatial.oil.demand_locations,
            carrier="agriculture machinery oil",
            unit="MWh_LHV",
        )

        n.add(
            "Load",
            spatial.oil.agriculture_machinery,
            bus=spatial.oil.agriculture_machinery,
            carrier="agriculture machinery oil",
            p_set=p_set,
        )

        n.add(
            "Link",
            spatial.oil.agriculture_machinery,
            bus0=spatial.oil.nodes,
            bus1=spatial.oil.agriculture_machinery,
            bus2="co2 atmosphere",
            carrier="agriculture machinery oil",
            p_nom_extendable=True,
            efficiency2=costs.at["oil", "CO2 intensity"],
        )


def decentral(n):
    """
    Removes the electricity transmission system.
    """
    n.lines.drop(n.lines.index, inplace=True)
    n.links.drop(n.links.index[n.links.carrier.isin(["DC", "B2B"])], inplace=True)


def remove_h2_network(n):
    n.links.drop(
        n.links.index[n.links.carrier.str.contains("H2 pipeline")], inplace=True
    )

    if "EU H2 Store" in n.stores.index:
        n.stores.drop("EU H2 Store", inplace=True)


def limit_individual_line_extension(n, maxext):
    logger.info(f"Limiting new HVAC and HVDC extensions to {maxext} MW")
    n.lines["s_nom_max"] = n.lines["s_nom"] + maxext
    hvdc = n.links.index[n.links.carrier == "DC"]
    n.links.loc[hvdc, "p_nom_max"] = n.links.loc[hvdc, "p_nom"] + maxext


def _sum_keep_na(s):
    """
    Sum keeping all-NaN groups as NaN instead of collapsing them to 0.

    """
    return s.sum(min_count=1)


aggregate_dict = {
    "p_nom": pd.Series.sum,
    "s_nom": pd.Series.sum,
    "v_nom": "max",
    "v_mag_pu_max": "min",
    "v_mag_pu_min": "max",
    "p_nom_max": pd.Series.sum,
    "s_nom_max": pd.Series.sum,
    "p_nom_min": pd.Series.sum,
    "s_nom_min": pd.Series.sum,
    "v_ang_min": "max",
    "v_ang_max": "min",
    "terrain_factor": "mean",
    "num_parallel": "sum",
    "p_set": _sum_keep_na,
    "e_initial": "sum",
    "e_nom": pd.Series.sum,
    "e_nom_max": pd.Series.sum,
    "e_nom_min": pd.Series.sum,
    "state_of_charge_initial": "sum",
    "state_of_charge_set": _sum_keep_na,
    "inflow": "sum",
    "p_max_pu": "first",
    "x": "mean",
    "y": "mean",
}


def cluster_heat_buses(n):
    """
    Cluster residential and service heat buses to one representative bus.

    This can be done to save memory and speed up optimisation
    """

    def define_clustering(attributes, aggregate_dict):
        """
        Define how attributes should be clustered.
        Input:
            attributes    : pd.Index()
            aggregate_dict: dictionary (key: name of attribute, value
                                        clustering method)

        Returns:
            agg           : clustering dictionary
        """
        keys = attributes.intersection(aggregate_dict.keys())
        agg = dict(
            zip(
                attributes.difference(keys),
                ["first"] * len(df.columns.difference(keys)),
            )
        )
        for key in keys:
            agg[key] = aggregate_dict[key]
        return agg

    logger.info("Cluster residential and service heat buses.")
    components = ["Bus", "Carrier", "Generator", "Link", "Load", "Store"]

    for c in n.components[components]:
        if c.static.empty:
            continue
        df = c.static
        cols = df.columns[
            df.columns.str.contains("bus")
            | (df.columns == "carrier")
            | (df.columns == "nice_name")
        ]

        # rename columns and index
        df[cols] = df[cols].apply(
            lambda x: x.str.replace("residential ", "").str.replace("services ", ""),
            axis=1,
        )
        df = df.rename(
            index=lambda x: x.replace("residential ", "").replace("services ", "")
        )

        # cluster heat nodes
        # static dataframe
        agg = define_clustering(df.columns, aggregate_dict)
        df = df.groupby(level=0).agg(agg)
        # time-varying data
        pnl = c.dynamic
        agg = define_clustering(pd.Index(pnl.keys()), aggregate_dict)
        for k in pnl.keys():

            def renamer(s):
                return s.replace("residential ", "").replace("services ", "")

            pnl[k] = pnl[k].T.groupby(renamer).agg(agg[k]).T

        # remove unclustered assets of service/residential
        to_drop = c.static.index.difference(df.index)
        n.remove(c.name, to_drop)
        # add clustered assets
        to_add = df.index.difference(c.static.index)
        n.add(c.name, df.loc[to_add].index, **df.loc[to_add])


def set_temporal_aggregation(n, temporal, snapshot_weightings):
    """
    Aggregate time-varying data according to `clustering.temporal` config.
    """
    resolution = get_temporal_resolution(temporal)
    if resolution is None:
        logger.info("No temporal aggregation. Using native resolution.")
        return n
    method, value = resolution
    if method == "representative":
        logger.info("Use every %s snapshot as representative", value)
        n.set_snapshots(n.snapshots[::value])
        n.snapshot_weightings *= value
        return n
    else:
        # Averaging and segmentation use the precomputed snapshot weightings
        snapshot_weightings = pd.read_csv(
            snapshot_weightings, index_col=0, parse_dates=True
        )

        # Define a series used for aggregation, mapping each hour in
        # n.snapshots to the closest previous timestep in
        # snapshot_weightings.index
        aggregation_map = (
            pd.Series(
                snapshot_weightings.index.get_indexer(n.snapshots), index=n.snapshots
            )
            .replace(-1, np.nan)
            .ffill()
            .astype(int)
            .map(lambda i: snapshot_weightings.index[i])
        )

        m = n.copy(snapshots=[])
        m.set_snapshots(snapshot_weightings.index)
        m.snapshot_weightings = snapshot_weightings

        # Aggregation all time-varying data.
        for c in n.components:
            pnl = getattr(m, c.list_name + "_t")
            for k, df in c.dynamic.items():
                if not df.empty:
                    if c.list_name == "stores" and k == "e_max_pu":
                        pnl[k] = df.groupby(aggregation_map).min()
                    elif c.list_name == "stores" and k == "e_min_pu":
                        pnl[k] = df.groupby(aggregation_map).max()
                    else:
                        pnl[k] = df.groupby(aggregation_map).mean()

        return m


def lossy_bidirectional_links(n, carrier, efficiencies={}):
    """Split bidirectional links into two unidirectional links to include transmission losses."""

    carrier_i = n.links.query("carrier == @carrier").index

    if all((v == 1.0) for v in efficiencies.values()) or carrier_i.empty:
        return

    efficiency_static = efficiencies.get("efficiency_static", 1)
    efficiency_per_1000km = efficiencies.get("efficiency_per_1000km", 1)
    compression_per_1000km = efficiencies.get("compression_per_1000km", 0)

    logger.info(
        f"Specified losses for {carrier} transmission "
        f"(static: {efficiency_static}, per 1000km: {efficiency_per_1000km}, compression per 1000km: {compression_per_1000km}). "
        "Splitting bidirectional links."
    )

    n.links.loc[carrier_i, "p_min_pu"] = 0
    n.links.loc[carrier_i, "efficiency"] = (
        efficiency_static
        * efficiency_per_1000km ** (n.links.loc[carrier_i, "length"] / 1e3)
    )
    rev_links = (
        n.links.loc[carrier_i].copy().rename({"bus0": "bus1", "bus1": "bus0"}, axis=1)
    )
    rev_links["length_original"] = rev_links["length"]
    rev_links["capital_cost"] = 0
    rev_links["length"] = 0
    rev_links["reversed"] = True
    rev_links.index = rev_links.index.map(lambda x: x + "-reversed")

    n.links["reversed"] = n.links.get("reversed", False)
    n.links = pd.concat([n.links, rev_links], sort=False)
    n.links["length_original"] = n.links["length_original"].fillna(n.links.length)

    # do compression losses after concatenation to take electricity consumption at bus0 in either direction
    carrier_i = n.links.query("carrier == @carrier").index
    if compression_per_1000km > 0:
        n.links.loc[carrier_i, "bus2"] = n.links.loc[carrier_i, "bus0"].map(
            n.buses.location
        )  # electricity
        n.links.loc[carrier_i, "efficiency2"] = (
            -compression_per_1000km * n.links.loc[carrier_i, "length_original"] / 1e3
        )


def add_enhanced_geothermal(
    n,
    costs,
    costs_config,
    egs_potentials,
    egs_overlap,
    egs_config,
    spatial,
    egs_capacity_factors=None,
):
    """
    Add Enhanced Geothermal System (EGS) potential to the network model.

    Parameters
    ----------
    n : pypsa.Network
        The PyPSA network container object.
    egs_potentials : str
        Path to CSV file containing EGS potential data.
    egs_overlap : str
        Path to CSV file defining overlap between gridded geothermal potential
        estimation and bus regions.
    costs : pd.DataFrame
        Technology cost assumptions including fields for lifetime, FOM, investment,
        and efficiency parameters.
    egs_config : dict
        Configuration for enhanced geothermal systems with keys:
        - var_cf : bool
            Whether to use time-varying capacity factors
        - flexible : bool
            Whether to add flexible operation using geothermal reservoir
        - max_hours : float
            Maximum hours of storage if flexible
        - max_boost : float
            Maximum power boost factor if flexible
    costs_config : dict
        General cost configuration containing:
        - fill_values : dict
            With key 'discount rate' for financial calculations
    spatial : SimpleNamespace
        Configuration options containing at least:
            - geothermal_heat.df: DataFrame with geothermal_heat network nodes
    egs_capacity_factors : str, optional
        Path to CSV file with time-varying capacity factors.
        Required if egs_config['var_cf'] is True.

    Returns
    -------
    None
        Modifies the network object in-place by adding EGS components.

    Notes
    -----
    Implements EGS with 2020 CAPEX from Aghahosseini et al 2021.
    The function adds various components to the network:
    - Geothermal heat generators and buses
    - Organic Rankine Cycle links for electricity generation
    - District heating links if urban central heat exists
    - Optional storage units for flexible operation
    """
    if len(spatial.geothermal_heat.nodes) > 1:
        logger.warning(
            "'add_enhanced_geothermal' not implemented for multiple geothermal nodes."
        )
    logger.info(
        "[EGS] implemented with 2020 CAPEX from Aghahosseini et al 2021: 'From hot rock to...'."
    )
    logger.info(
        "[EGS] Recommended usage scales CAPEX to future cost expectations using config 'adjustments'."
    )
    logger.info("[EGS] During this the relevant carriers are:")
    logger.info("[EGS] drilling part -> 'geothermal heat'")
    logger.info(
        "[EGS] electricity generation part -> 'geothermal organic rankine cycle'"
    )
    logger.info("[EGS] district heat distribution part -> 'geothermal district heat'")

    # matrix defining the overlap between gridded geothermal potential estimation, and bus regions
    overlap = pd.read_csv(egs_overlap, index_col=0)
    overlap.columns = overlap.columns.astype(int)
    egs_potentials = pd.read_csv(egs_potentials, index_col=0)

    Nyears = n.snapshot_weightings.generators.sum() / 8760
    dr = costs_config["fill_values"]["discount rate"]
    lt = costs.at["geothermal", "lifetime"]
    FOM = costs.at["geothermal", "FOM"]

    egs_annuity = calculate_annuity(lt, dr)

    # under egs optimism, the expected cost reductions also cover costs for ORC
    # hence, the ORC costs are no longer taken from technology-data
    orc_capex = costs.at["organic rankine cycle", "investment"]

    # cost for ORC is subtracted, as it is already included in the geothermal cost.
    # The orc cost are attributed to a separate link representing the ORC.
    # also capital_cost conversion Euro/kW -> Euro/MW

    egs_potentials["capital_cost"] = (
        (egs_annuity + FOM / (1.0 + FOM))
        * (egs_potentials["CAPEX"] * 1e3 - orc_capex)
        * Nyears
    )

    assert (egs_potentials["capital_cost"] > 0).all(), (
        "Error in EGS cost, negative values found."
    )

    orc_annuity = calculate_annuity(costs.at["organic rankine cycle", "lifetime"], dr)
    orc_capital_cost = (orc_annuity + FOM / (1 + FOM)) * orc_capex * Nyears

    efficiency_orc = costs.at["organic rankine cycle", "efficiency"]
    efficiency_dh = costs.at["geothermal", "district heat-input"]

    # p_nom_max conversion GW -> MW
    egs_potentials["p_nom_max"] = egs_potentials["p_nom_max"] * 1000.0

    # not using add_carrier_buses, as we are not interested in a Store
    n.add("Carrier", "geothermal heat")

    n.add(
        "Bus",
        spatial.geothermal_heat.nodes,
        carrier="geothermal heat",
        unit="MWh_th",
    )

    n.add(
        "Generator",
        spatial.geothermal_heat.nodes,
        bus=spatial.geothermal_heat.nodes,
        carrier="geothermal heat",
        p_nom_extendable=True,
    )

    if egs_config["var_cf"]:
        efficiency = pd.read_csv(egs_capacity_factors, parse_dates=True, index_col=0)
        logger.info("Adding Enhanced Geothermal with time-varying capacity factors.")
    else:
        efficiency = 1.0

    # if urban central heat exists, adds geothermal as CHP
    as_chp = "urban central heat" in n.loads.carrier.unique()

    if as_chp:
        logger.info("Adding EGS as Combined Heat and Power.")

    else:
        logger.info("Adding EGS for Electricity Only.")

    for bus, bus_overlap in overlap.iterrows():
        if not bus_overlap.sum():
            continue

        overlap = bus_overlap.loc[bus_overlap > 0.0]
        bus_egs = egs_potentials.loc[overlap.index]

        if not len(bus_egs):
            continue

        bus_egs["p_nom_max"] = bus_egs["p_nom_max"].multiply(bus_overlap)
        bus_egs = bus_egs.loc[bus_egs.p_nom_max > 0.0]

        appendix = " " + pd.Index(np.arange(len(bus_egs)).astype(str))

        # add surface bus
        n.add(
            "Bus",
            pd.Index([f"{bus} geothermal heat surface"]),
            location=bus,
            unit="MWh_th",
            carrier="geothermal heat",
        )

        bus_egs.index = np.arange(len(bus_egs)).astype(str)
        well_name = f"{bus} enhanced geothermal" + appendix

        if egs_config["var_cf"]:
            bus_eta = pd.concat(
                (efficiency[bus].rename(idx) for idx in well_name),
                axis=1,
            )
        else:
            bus_eta = efficiency

        p_nom_max = bus_egs["p_nom_max"]
        capital_cost = bus_egs["capital_cost"]
        bus1 = pd.Series(f"{bus} geothermal heat surface", well_name)

        # adding geothermal wells as multiple generators to represent supply curve
        n.add(
            "Link",
            well_name,
            bus0=spatial.geothermal_heat.nodes,
            bus1=bus1,
            carrier="geothermal heat",
            p_nom_extendable=True,
            p_nom_max=p_nom_max.set_axis(well_name) / efficiency_orc,
            capital_cost=capital_cost.set_axis(well_name) * efficiency_orc,
            efficiency=bus_eta.loc[n.snapshots],
            lifetime=costs.at["geothermal", "lifetime"],
        )

        # adding Organic Rankine Cycle as a single link
        n.add(
            "Link",
            bus + " geothermal organic rankine cycle",
            bus0=f"{bus} geothermal heat surface",
            bus1=bus,
            p_nom_extendable=True,
            carrier="geothermal organic rankine cycle",
            capital_cost=orc_capital_cost * efficiency_orc,
            efficiency=efficiency_orc,
            lifetime=costs.at["organic rankine cycle", "lifetime"],
        )

        if as_chp and bus + " urban central heat" in n.buses.index:
            n.add(
                "Link",
                bus + " geothermal heat district heat",
                bus0=f"{bus} geothermal heat surface",
                bus1=bus + " urban central heat",
                carrier="geothermal district heat",
                capital_cost=orc_capital_cost
                * efficiency_orc
                * costs.at["geothermal", "district heat surcharge"]
                / 100.0,
                efficiency=efficiency_dh,
                p_nom_extendable=True,
                lifetime=costs.at["geothermal", "lifetime"],
            )

        if egs_config["flexible"]:
            # this StorageUnit represents flexible operation using the geothermal reservoir.
            # Hence, it is counter-intuitive to install it at the surface bus,
            # this is however the more lean and computationally efficient solution.

            max_hours = egs_config["max_hours"]
            boost = egs_config["max_boost"]

            n.add(
                "StorageUnit",
                bus + " geothermal reservoir",
                bus=f"{bus} geothermal heat surface",
                carrier="geothermal heat",
                p_nom_extendable=True,
                p_min_pu=-boost,
                max_hours=max_hours,
                cyclic_state_of_charge=True,
            )


def adjust_renewable_profiles(
    n, countries, renewable_carriers, zenodo_timeseries, year
):
    """
    "
    Adjusts the `p_max_pu` (maximum power availability per unit) of all renewable generators
    to match synthetic weather-based capacity factors for a given planning horizon.

    Parameters
    ----------
    - n: The PyPSA network object containing generator and storage unit data.
    - countries: List of country codes for which profiles should be adjusted.
    - renewable_carriers: List of renewable energy carriers.
    - zenodo_timeseries: Path to the directory where timeseries data is stored.

    Notes
    -----
    - The function ensures that all profiles match full-year (8760-hour) time series.
    - Leap years are handled by removing February 29th from the dataset.
    - If no data is found for "offwind", "hydro", "PHS", or "ror", a warning is logged instead of raising an error.
    """

    # Get the target year from the Snakemake wildcards

    # To ensure robust profiles, take the average of 5 years centered around the target year
    start_year = int(year) - 2
    end_year = int(year) + 2

    # Include additional renewable carriers relevant for hydropower
    renewable_carriers = renewable_carriers + ["ror", "PHS"]

    for carrier in renewable_carriers:
        for country in countries:
            # Define the correct folder and dataset variable names for each carrier type
            if "solar" in carrier:
                folder = "solar_capacity_factor"
                carrier_name = "solar__capacity_factor"
                variable_name = "Solar capacity factor"

            elif "onwind" in carrier:
                folder = "wind_capacity_factor"
                carrier_name = "wind__capacity_factor_time_series__onshore"
                variable_name = "Onshore wind capacity factor"

            elif "offwind" in carrier:
                folder = "wind_capacity_factor"
                carrier_name = "wind__capacity_factor_time_series__offshore"
                variable_name = "Offshore wind capacity factor"

            elif "ror" in carrier:
                folder = "run_of_river_hydropower_inflow"
                carrier_name = "hydropower__inflow_time_series__run_of_river"
                variable_name = "Hydropower inflow"

            elif "hydro" in carrier or "PHS" in carrier:
                folder = "conventional_and_pumped_storage_hydropower_inflow"
                carrier_name = (
                    "hydropower__inflow_time_series__conventional_and_pumped_storage"
                )
                variable_name = "Hydropower inflow"

            else:
                raise ValueError(f"No weather-year time series for carrier {carrier}")

            # Construct the path to the directory containing time series data
            dir_path = os.path.join(zenodo_timeseries, folder)

            # Find files that match the expected pattern (e.g., "DE_solar__capacity_factor.nc")
            files = [
                file
                for file in os.listdir(dir_path)
                if os.path.isfile(os.path.join(dir_path, file))
                and f"{country}_" in file
                and carrier_name in file
            ]

            # Handle missing or multiple file cases
            if len(files) == 0:
                # If no file is found, allow skipping for these specific carriers
                if (
                    "offwind" in carrier
                    or "hydro" in carrier
                    or "PHS" in carrier
                    or "ror" in carrier
                ):
                    # logger.warning(f"No climate data timeseries found for {country} with carrier {carrier}. Skipping.")
                    continue
                else:
                    raise FileNotFoundError(
                        f"No file found matching pattern: {country}_*_{carrier_name}.nc"
                    )

            elif len(files) > 1:
                raise ValueError(
                    f"Multiple files found matching pattern: {country}_*_{carrier_name}.nc -> {files}"
                )

            # Open the dataset
            ds = xr.open_dataset(os.path.join(dir_path, files[0]))

            # Create a proper data range, removing February 29th if it is a leap year
            if pd.to_datetime(f"{year}-01-01").is_leap_year:
                date_range = pd.date_range(
                    start=f"{year}-01-01 00:00", periods=8784, freq="h"
                )
                date_range = date_range[
                    ~((date_range.month == 2) & (date_range.day == 29))
                ]
            else:
                date_range = pd.date_range(
                    start=f"{year}-01-01 00:00", periods=8760, freq="h"
                )

            # Initialize a dataframe with the correct rtime index
            data_list = pd.DataFrame(index=date_range)

            for year_offset in range(start_year, end_year + 1):
                # Select data for the specific year
                profile0 = (
                    ds[variable_name]
                    .sel(
                        time=slice(
                            f"{year_offset}-01-01 00:00", f"{year_offset}-12-31 23:00"
                        )
                    )
                    .to_series()
                )
                # Remove February 29th to align with a 365-day year
                profile0 = profile0.loc[profile0.index.strftime("%m-%d") != "02-29"]
                # Ensure the profile has the correct index
                profile0.index = date_range
                # Store the yearly profile in the DataFrame
                data_list[f"{year_offset}"] = profile0

            # Compute the mean profile over the 5-year range
            profile = data_list.mean(axis=1)

            # Normalize run-of-river hydropower inflow to its maximum value
            if carrier == "ror":
                profile = profile / profile.max()

            # --- Assign profile to the correct PyPSA table ---
            if carrier in ["hydro", "PHS"]:
                # Ensure that the storage unit profiles match a full year (8760 hours)
                if n.storage_units_t.inflow.shape[0] != 8760:
                    logger.error(
                        "Adjusting renewable profiles currently only works for full years!"
                    )
                assert len(profile) == n.storage_units_t.inflow.shape[0]

                # Select the relevant storage units for the given country and carrier
                index = n.storage_units[
                    (n.storage_units.index.str[:2] == country)
                    & (n.storage_units.carrier == carrier)
                ].index

                # Assign the profile to the selected storage units
                if len(index) == 1:
                    n.storage_units_t.p_max_pu.loc[:, index] = profile.values
                else:
                    for i in index:
                        n.storage_units_t.p_max_pu.loc[:, i] = profile.values

            else:
                # Ensure generator profiles match a full year (8760 hours)
                if n.generators_t.p_max_pu.shape[0] != 8760:
                    logger.error(
                        "Adjusting renewable profiles currently only works for full years!"
                    )
                assert len(profile) == n.generators_t.p_max_pu.shape[0]

                # Select the relevant generators for the given country and carrier
                index = n.generators[
                    (n.generators.index.str[:2] == country)
                    & (n.generators.carrier == carrier)
                ].index

                # Assign the profile to the selected generators
                if len(index) == 1:
                    n.generators_t.p_max_pu.loc[:, index] = profile.values
                else:
                    for i in index:
                        n.generators_t.p_max_pu.loc[:, i] = profile.values


def _value_in_year(value, year: int) -> float:
    """A number, or {year: value} interpolated linearly (constant outside)."""
    if not isinstance(value, dict):
        return value
    years, values = zip(*sorted((int(y), v) for y, v in value.items()))
    return float(np.interp(year, years, values))


def add_h2_import_routes(
    n: pypsa.Network, fn: str, investment_year: int, available: float
) -> None:
    """
    Hydrogen import routes of a CSV (sector.imports.h2_routes), one generator
    per country and route at the country's hydrogen bus: capacity and cost
    interpolated between the years of the file (constant after the last year,
    no capacity before the first), p_nom the
    largest capacity of all years, so that it is the same in every period.
    """
    routes = pd.read_csv(fn, comment="#")
    h2 = n.buses[n.buses.carrier == "H2"]
    bus_of = pd.Series(h2.index, index=h2.location.map(n.buses.country))
    for (country, route), df in routes.groupby(["country", "route"]):
        df = df.sort_values("year")
        p_nom = df.capacity.max() * 1e3 / 24  # GWh/day -> MW
        if country not in bus_of or p_nom == 0:
            logger.warning(f"Hydrogen import {country} {route} left out (no bus or capacity)")
            continue
        capacity = np.interp(investment_year, df.year, df.capacity) * 1e3 / 24
        if investment_year < df.year.min():
            capacity = 0.0
        n.add(
            "Generator",
            f"{bus_of[country]} import {route}",
            bus=bus_of[country],
            carrier="import H2",
            p_nom=p_nom,
            p_max_pu=available * capacity / p_nom,
            marginal_cost=np.interp(investment_year, df.year, df.cost),
        )


def add_import_options(
    n: pypsa.Network,
    costs: pd.DataFrame,
    options: dict,
    spatial: SimpleNamespace,
    gas_input_nodes: pd.DataFrame,
    investment_year: int,
):
    """
    Add green energy import options.

    Parameters
    ----------
    n : pypsa.Network
    costs : pd.DataFrame
    options : dict
        Options from snakemake.params["sector"].
    spatial : SimpleNamespace
        Configuration options containing spatial information on methanol, oil, gas and ammonia nodes
    gas_input_nodes : pd.DataFrame
        Locations of gas input nodes split by LNG and pipeline.

    Before `from_year` the options exist with zero availability, so that they
    start in the right period of a network with several investment periods.
    A price is a number or {year: price} (linear in between, constant outside);
    a carrier with price null is left out. With `h2_routes` (CSV of country,
    route, year, capacity in GWh/day, cost), hydrogen enters at these
    countries instead of the gas entry points.
    """

    import_config = options["imports"]
    import_options = {
        carrier: _value_in_year(price, investment_year)
        for carrier, price in import_config["price"].items()
        if price is not None
    }
    p_max_pu = float(investment_year >= import_config["from_year"])
    logger.info(f"Adding import options:\n{pd.Series(import_options)}")

    if "methanol" in import_options:
        co2_intensity = costs.at["methanolisation", "carbondioxide-input"]

        n.add(
            "Link",
            spatial.methanol.nodes,
            suffix=" import",
            carrier="import methanol",
            bus0="co2 atmosphere",
            bus1=spatial.methanol.nodes,
            efficiency=1 / co2_intensity,
            marginal_cost=import_options["methanol"] / co2_intensity,
            p_nom=1e7,
            p_max_pu=p_max_pu,
        )

    if "oil" in import_options:
        co2_intensity = costs.at["oil", "CO2 intensity"]

        n.add(
            "Link",
            spatial.oil.nodes,
            suffix=" import",
            carrier="import oil",
            bus0="co2 atmosphere",
            bus1=spatial.oil.nodes,
            efficiency=1 / co2_intensity,
            marginal_cost=import_options["oil"] / co2_intensity,
            p_nom=1e7,
            p_max_pu=p_max_pu,
        )

    if "gas" in import_options:
        co2_intensity = costs.at["gas", "CO2 intensity"]

        p_nom = gas_input_nodes["lng"].dropna()
        p_nom.rename(lambda x: x + " gas", inplace=True)  #
        if len(spatial.gas.nodes) == 1:
            p_nom = p_nom.sum()
            nodes = spatial.gas.nodes
        else:
            nodes = p_nom.index

        n.add(
            "Link",
            nodes,
            suffix=" import",
            carrier="import gas",
            bus0="co2 atmosphere",
            bus1=nodes,
            efficiency=1 / co2_intensity,
            marginal_cost=import_options["gas"] / co2_intensity,
            p_nom=p_nom / co2_intensity,
            p_max_pu=p_max_pu,
        )

    if "NH3" in import_options:
        if options["ammonia"]:
            n.add(
                "Generator",
                spatial.ammonia.nodes,
                suffix=" import",
                bus=spatial.ammonia.nodes,
                carrier="import NH3",
                p_nom=1e7,
                p_max_pu=p_max_pu,
                marginal_cost=import_options["NH3"],
            )

        else:
            logger.warning(
                "Skipping specified ammonia imports because ammonia carrier is not present."
            )

    if "H2" in import_options and import_config["h2_routes"]:
        add_h2_import_routes(n, import_config["h2_routes"], investment_year, p_max_pu)
    elif "H2" in import_options:
        entries = ["pipeline", "lng"] if import_config["h2_at_lng_terminals"] else ["pipeline"]
        p_nom = gas_input_nodes[entries].sum(axis=1, min_count=1).dropna()
        p_nom.rename(lambda x: x + " H2", inplace=True)

        n.add(
            "Generator",
            p_nom.index,
            suffix=" import",
            bus=p_nom.index,
            carrier="import H2",
            p_nom=p_nom,
            p_max_pu=p_max_pu,
            marginal_cost=import_options["H2"],
        )

    if "methanol_adb" in import_options:
        co2_intensity = costs.at["methanolisation", "carbondioxide-input"]
        # Before 2040 imports are not available: set p_nom=0 to exclude from the LP.
        # Previously mc=1e7 was used as a penalty but still added large-bound variables.
        p_nom_methanol = 0 if investment_year < 2040 else 1e7
        mc_methanol = (
            import_options["methanol_adb"] / co2_intensity
        )  # only active when p_nom > 0

        n.add(
            "Link",
            spatial.methanol.industry,
            suffix=" import",
            carrier="import methanol",
            bus0="co2 atmosphere",
            bus1=spatial.methanol.industry,
            efficiency=1 / co2_intensity,
            marginal_cost=mc_methanol,
            p_nom=p_nom_methanol,
            p_nom_extendable=False,
        )

        n.add(
            "Link",
            spatial.methanol.shipping,
            suffix=" import",
            carrier="import methanol",
            bus0="co2 atmosphere",
            bus1=spatial.methanol.shipping,
            efficiency=1 / co2_intensity,
            marginal_cost=mc_methanol,
            p_nom=p_nom_methanol,
            p_nom_extendable=False,
        )

    if "ammonia_adb" in import_options:
        # Before 2040 imports are not available: set p_nom=0 to exclude from the LP.
        # Previously mc=1e7 was used as a penalty but still added large-bound variables.
        p_nom_ammonia = 0 if investment_year < 2040 else 1e7
        mc_ammonia = import_options["ammonia_adb"]  # only active when p_nom > 0

        n.add(
            "Generator",
            spatial.ammonia.nodes,
            suffix=" import",
            bus=spatial.ammonia.nodes,
            carrier="import NH3",
            p_nom=p_nom_ammonia,
            p_nom_extendable=False,
            marginal_cost=mc_ammonia,
        )


def correct_co2_carriers(n):
    """
    Ensure that CO2 carriers have unique carrier attributes
    and that all other carriers have zero CO2 attributes.

    This avoids broadcasting issues in GlobalConstraints and dual assignment.
    """

    co2_labels = ["co2_emissions"]

    # 1. Ensure the CO2 attribute columns exist
    for attr in co2_labels:
        if attr not in n.carriers.columns:
            n.carriers[attr] = 0.0

    # 2. Reset ALL carriers to zero for all CO2 attributes
    n.carriers.loc[:, co2_labels] = 0.0

    # 3. Assign -1 only to the "co2" carrier (the carrier name is "co2", not "co2_emissions")
    if "co2" in n.carriers.index:
        n.carriers.loc["co2", "co2_emissions"] = -1.0


def economy_wide_co2_limit(params, investment_year: int) -> float | None:
    """
    Relative economy-wide CO2 limit (fraction of 1990) of a horizon from
    co2_budget.upper; None without a limit.
    """
    budget = params.get("co2_budget")
    upper = budget.get("upper") if isinstance(budget, dict) else budget
    if upper is None:
        return None
    if isinstance(upper, dict):
        return upper.get(investment_year)
    return upper


def main(
    n: pypsa.Network,
    inputs,
    params,
    costs: pd.DataFrame,
    nyears: float,
    current_horizon: int,
) -> None:
    logger.info("Adding sector components")
    foresight = params.foresight

    options = params.sector
    cf_industry = params.industry

    investment_year = current_horizon

    pop_layout = pd.read_csv(inputs.clustered_pop_layout, index_col=0)

    pop_weighted_energy_totals = (
        pd.read_csv(inputs["pop_weighted_energy_totals"], index_col=0) * nyears
    )

    pop_weighted_heat_totals = (
        pd.read_csv(inputs["pop_weighted_heat_totals"], index_col=0) * nyears
    )
    pop_weighted_energy_totals.update(pop_weighted_heat_totals)

    fn = inputs.gas_input_nodes_simplified
    gas_input_nodes = pd.read_csv(fn, index_col=0)

    carriers_to_keep = params.pypsa_eur
    patch_electricity_network(n, carriers_to_keep)

    fn = inputs.heating_efficiencies
    year = int(params["energy_totals_year"])
    heating_efficiencies = pd.read_csv(fn, index_col=[1, 0]).loc[year]

    spatial = define_spatial(pop_layout.index, options)

    if foresight in ["myopic", "perfect"]:
        fuel_carriers = params.fuel_carriers
        for carrier in fuel_carriers:
            add_carrier_buses(
                n=n,
                carrier=carrier,
                costs=costs,
                spatial=spatial,
                options=options,
                cf_industry=cf_industry,
            )

    add_eu_bus(n)

    emission_prices = params["emission_prices"]
    co2_price = (
        get(emission_prices["co2"], investment_year)
        if emission_prices["enable"]
        else 0.0
    )
    add_co2_tracking(
        n,
        costs,
        options,
        spatial,
        sequestration_potential_file=inputs["sequestration_potential"],
        co2_price=co2_price,
        co2_liquefaction=options["co2_network_liquefaction"],
    )

    add_generation(
        n=n,
        costs=costs,
        pop_layout=pop_layout,
        conventionals=options["conventional_generation"],
        spatial=spatial,
        options=options,
        cf_industry=cf_industry,
    )

    add_h2_gas_infrastructure(
        n=n,
        costs=costs,
        pop_layout=pop_layout,
        h2_cavern_file=inputs.h2_cavern,
        cavern_types=options["hydrogen_underground_storage_locations"],
        clustered_gas_network_file=inputs.clustered_gas_network,
        gas_input_nodes=gas_input_nodes,
        spatial=spatial,
        options=options,
    )

    # Hydrogen already implemented in add_h2_gas_infrastructure
    extendable_carriers = params.electricity["extendable_carriers"]
    extendable_storageunits = set(extendable_carriers["StorageUnit"]) - {"H2"}
    extendable_stores = set(extendable_carriers["Store"]) - {"H2"}

    attach_storageunits(
        n=n,
        costs=costs,
        buses_i=pop_layout.index,
        extendable_carriers=sorted(extendable_storageunits),
        max_hours=params.electricity["max_hours"],
    )

    attach_stores(
        n=n,
        costs=costs,
        buses_i=pop_layout.index,
        extendable_carriers=sorted(extendable_stores),
    )

    if options["transport"]:
        add_land_transport(
            n=n,
            costs=costs,
            transport_demand_file=inputs.transport_demand,
            transport_data_file=inputs.transport_data,
            avail_profile_file=inputs.avail_profile,
            dsm_profile_file=inputs.dsm_profile,
            temp_air_total_file=inputs.temp_air_total,
            cf_industry=cf_industry,
            options=options,
            spatial=spatial,
            investment_year=current_horizon,
            nodes=spatial.nodes,
        )

    if options["heating"]:
        add_heat(
            n=n,
            costs=costs,
            cop_profiles_file=inputs.cop_profiles,
            direct_heat_source_utilisation_profile_file=inputs.direct_heat_source_utilisation_profiles,
            hourly_heat_demand_total_file=inputs.hourly_heat_demand_total,
            ptes_e_max_pu_file=inputs.ptes_e_max_pu_profiles,
            ates_e_nom_max=inputs.ates_potentials,
            ates_capex_as_fraction_of_geothermal_heat_source=options[
                "district_heating"
            ]["ates"]["capex_as_fraction_of_geothermal_heat_source"],
            ates_marginal_cost_charger=options["district_heating"]["ates"][
                "marginal_cost_charger"
            ],
            ates_recovery_factor=options["district_heating"]["ates"]["recovery_factor"],
            enable_ates=options["district_heating"]["ates"]["enable"],
            ptes_direct_utilisation_profile=inputs.ptes_direct_utilisation_profiles,
            district_heat_share_file=inputs.district_heat_share,
            solar_thermal_total_file=inputs.solar_thermal_total,
            retro_cost_file=inputs.retro_cost,
            floor_area_file=inputs.floor_area,
            heat_source_profile_files={
                source: inputs[source]
                for source in params.limited_heat_sources
                if source in inputs.keys()
            },
            heat_dsm_profile_file=inputs.heat_dsm_profile,
            params=params,
            pop_weighted_energy_totals=pop_weighted_energy_totals,
            heating_efficiencies=heating_efficiencies,
            pop_layout=pop_layout,
            spatial=spatial,
            options=options,
            investment_year=current_horizon,
        )
        dh_statistics = options["district_heating"].get("statistics")
        if dh_statistics and options["district_heating"].get("existing_waste"):
            add_existing_waste_incineration(
                n, pd.read_csv(dh_statistics, comment="#"), costs
            )

    if options["biomass"]:
        add_biomass(
            n=n,
            costs=costs,
            options=options,
            spatial=spatial,
            cf_industry=cf_industry,
            pop_layout=pop_layout,
            biomass_potentials_file=inputs.biomass_potentials,
            biomass_transport_costs_file=inputs.biomass_transport_costs,
            nyears=nyears,
        )

    if options["methanol"]:
        add_methanol(n, costs, options=options, spatial=spatial, pop_layout=pop_layout)

    if options["industry"]:
        add_industry(
            n=n,
            costs=costs,
            industrial_demand_file=inputs.industrial_demand,
            pop_layout=pop_layout,
            pop_weighted_energy_totals=pop_weighted_energy_totals,
            options=options,
            spatial=spatial,
            cf_industry=cf_industry,
            investment_year=current_horizon,
        )
        if options["industry_heat"]["enable"]:
            add_industry_heat(
                n, costs, inputs.industrial_demand, inputs.cop_profiles, options, spatial
            )
        if cf_industry.get("additional_process_emissions"):
            add_additional_process_emissions(
                n, costs, inputs, options, spatial, cf_industry
            )

    if options["shipping"]:
        add_shipping(
            n=n,
            costs=costs,
            shipping_demand_file=inputs.shipping_demand,
            pop_layout=pop_layout,
            pop_weighted_energy_totals=pop_weighted_energy_totals,
            options=options,
            spatial=spatial,
            investment_year=current_horizon,
            co2_limit=economy_wide_co2_limit(params, investment_year),
        )

    if options["aviation"]:
        add_aviation(
            n=n,
            costs=costs,
            pop_layout=pop_layout,
            pop_weighted_energy_totals=pop_weighted_energy_totals,
            options=options,
            spatial=spatial,
        )

    if options["ammonia"]:
        add_ammonia(
            n,
            costs,
            pop_layout,
            spatial,
            cf_industry,
            options["endo_industry"]["endo_ammonia"],
            options=options,
        )

    if options["endo_industry"]["enable"]:
        industry_production_scenarios = pd.read_csv(
            inputs.industry_production_scenarios, index_col=0
        )
        steel_data = clean_industry_df(
            industry_production_scenarios, "steel", investment_year
        )
        cement_data = clean_industry_df(
            industry_production_scenarios, "cement", investment_year
        )
        # chlorine_data = clean_industry_df(industry_production_scenarios, 'chlorine')

        add_steel_industry(
            n,
            investment_year,
            steel_data,
            options,
            costs=costs,
            spatial=spatial,
            pop_layout=pop_layout,
            inputs=inputs,
        )
        add_cement_industry(
            n,
            investment_year,
            cement_data,
            options,
            costs=costs,
            spatial=spatial,
            pop_layout=pop_layout,
            inputs=inputs,
        )

        if options["endo_industry"]["endo_ammonia"]:
            ammonia_data = clean_industry_df(
                industry_production_scenarios, "ammonia", investment_year
            )
            add_ammonia_load(
                n,
                investment_year,
                ammonia_data,
                options,
                costs=costs,
                spatial=spatial,
                pop_layout=pop_layout,
                inputs=inputs,
                cf_industry=cf_industry,
            )

        if options["endo_industry"]["endo_methanol"]:
            methanol_data = clean_industry_df(
                industry_production_scenarios, "methanol", investment_year
            )
            add_methanol_load(
                n,
                investment_year,
                methanol_data,
                options,
                costs=costs,
                spatial=spatial,
                pop_layout=pop_layout,
                inputs=inputs,
                cf_industry=cf_industry,
            )

        if options["endo_industry"]["endo_hvc"]:
            hvc_data = clean_industry_df(
                industry_production_scenarios, "hvc", investment_year
            )
            add_hvc(
                n,
                investment_year,
                hvc_data,
                options,
                costs=costs,
                spatial=spatial,
                pop_layout=pop_layout,
                inputs=inputs,
            )
            # add_methanol_to_hvc(n, costs, spatial)

    if options["heating"]:
        add_waste_heat(n, costs, options, cf_industry)

    if options["agriculture"]:
        add_agriculture(
            n,
            costs,
            pop_layout,
            pop_weighted_energy_totals,
            current_horizon,
            options,
            spatial,
        )

    if options["dac"]:
        add_dac(n, costs, spatial)

    if options.get("transport_emission_buses"):
        add_transport_emission_buses(n, costs)

    if not options["electricity_transmission_grid"]:
        decentral(n)

    if not options["H2_network"]:
        remove_h2_network(n)

    if options["co2_network"]:
        add_co2_network(
            n,
            costs,
            co2_network_cost_factor=options["co2_network_cost_factor"],
            co2_liquefaction=options["co2_network_liquefaction"],
        )

    if options["allam_cycle_gas"]:
        add_allam_gas(n, costs, pop_layout=pop_layout, spatial=spatial)

    if params.get("weather_years"):
        adjust_renewable_profiles(
            n,
            params.countries,
            params.renewable_carriers,
            inputs.zenodo_timeseries,
            investment_year,
        )

    if options["electricity_distribution_grid"]:
        insert_electricity_distribution_grid(
            n, costs, options, pop_layout, inputs.solar_rooftop_potentials
        )

    if options["enhanced_geothermal"].get("enable", False):
        logger.info("Adding Enhanced Geothermal Systems (EGS).")
        add_enhanced_geothermal(
            n,
            costs=costs,
            costs_config=params.costs,
            egs_potentials=inputs.egs_potentials,
            egs_overlap=inputs.egs_overlap,
            egs_config=options["enhanced_geothermal"],
            spatial=spatial,
            egs_capacity_factors="path/to/capacity_factors.csv",
        )

    if options["imports"]["enable"]:
        add_import_options(n, costs, options, spatial, gas_input_nodes, investment_year)

    if options["gas_distribution_grid"]:
        insert_gas_distribution_costs(n, costs, options=options)

    if options["electricity_grid_connection"]:
        add_electricity_grid_connection(n, costs)

    for k, v in options["transmission_efficiency"].items():
        if k in options["transmission_efficiency"]["enable"]:
            lossy_bidirectional_links(n, k, v)

    # Workaround: Remove lines with conflicting (and unrealistic) properties
    # cf. https://github.com/PyPSA/pypsa-eur/issues/444
    if params.transmission_losses:
        idx = n.lines.query("num_parallel == 0").index
        logger.info(
            f"Removing {len(idx)} line(s) with properties conflicting with transmission losses functionality."
        )
        n.remove("Line", idx)

    first_year_myopic = (
        foresight in ["myopic", "perfect"] and params.horizons[0] == current_horizon
    )
    if options["cluster_heat_buses"] and not first_year_myopic:
        cluster_heat_buses(n)

    if options["endo_industry"]["enable"]:
        correct_co2_carriers(n)

    if options.get("monthly_fuel_prices"):
        apply_monthly_fuel_prices(
            n,
            pd.read_csv(options["monthly_fuel_prices"], comment="#"),
            current_horizon,
        )

    logger.info("Completed sector components")
