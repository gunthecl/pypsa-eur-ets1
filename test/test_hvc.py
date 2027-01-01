# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""Tests for the endogenous HVC production (add_hvc)."""

from types import SimpleNamespace

import pandas as pd
import pypsa
import pytest

from scripts.prepare_sector_network import add_hvc


@pytest.mark.parametrize("regional", [True, False])
def test_cracker_hydrogen_can_be_flared(tmp_path, regional):
    """The flares take all by-product hydrogen of the crackers, and no more."""
    nodes = pd.Index(["DE", "SI"])
    production = tmp_path / "production.csv"
    pd.DataFrame({"HVC": [8760.0, 87.6]}, index=nodes).to_csv(production)
    n = pypsa.Network()
    n.add("Bus", [*nodes, *(nodes + " H2"), "EU oil", "EU gas", "co2 atmosphere"])
    n.add("Bus", nodes + " co2 stored")
    capture = ["capture_rate", "electricity-input", "compression-electricity-input"]
    columns = ["CO2 intensity", "capital_cost", "lifetime", "heat-input", *capture]
    technologies = ["oil", "gas", "cement capture", "naphtha steam cracker"]
    costs = pd.DataFrame(0.5, index=technologies, columns=columns)
    hvc = nodes + " HVC" if regional else pd.Index(["EU HVC"])
    spatial = SimpleNamespace(
        nodes=nodes,
        hvc=SimpleNamespace(
            nodes=hvc,
            locations=nodes if regional else ["EU"],
            df=pd.DataFrame({"nodes": hvc if regional else "EU HVC"}, index=nodes),
        ),
        co2=SimpleNamespace(df=pd.DataFrame({"nodes": nodes + " co2 stored"}, nodes)),
        gas=SimpleNamespace(df=pd.DataFrame({"nodes": "EU gas"}, index=nodes)),
        oil=SimpleNamespace(nodes=["EU oil"]),
    )
    options = {
        "HVC_demand_factor": 1.0,
        "endo_industry": {"regional_hvc": regional, "electric_steam_cracker": False},
        "endogenous_sectors": ["cement"],
        "cc_capital_cost_factor": {"cement": 1.0},
        "min_part_load_hvc": 0.3,
    }
    cf_industry = {"waste_to_energy": False, "waste_to_energy_cc": False}
    add_hvc(n, costs, production, options, cf_industry, spatial, 2025)

    flares = n.generators[n.generators.carrier == "cracker H2 flaring"]
    assert flares.bus.tolist() == list(nodes + " H2")
    assert set(flares.p_max_pu) == {0.0} and set(flares.p_min_pu) == {-1.0}
    cracker = n.links[n.links.carrier == "naphtha steam cracker"]
    hydrogen = (cracker.efficiency2 / cracker.efficiency).iloc[0]
    demand = n.loads.p_set if regional else [n.loads.p_set.sum()] * 2
    assert flares.p_nom.tolist() == pytest.approx([hydrogen * d for d in demand])
