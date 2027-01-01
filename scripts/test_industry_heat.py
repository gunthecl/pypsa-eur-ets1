# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""Tests of today's process heat plants (existing_capacities.industry_heat)."""

from types import SimpleNamespace

import pandas as pd
import pypsa
import pytest

from scripts.add_existing_baseyear import (
    EXISTING_HEAT_VINTAGES,
    add_existing_industry_heat,
)
from scripts.build_industry_sector_ratios_endogenous import existing_heat_fuel_mix
from scripts.prepare_sector_network import add_industry_heat

FUEL_ROWS = ["solid", "liquid", "gas", "heat", "biomass", "waste", "other"]


def today_demand() -> pd.DataFrame:
    """Today's fuels (TWh/a) of three subsectors in DE."""
    columns = pd.MultiIndex.from_tuples(
        [("DE", "Glass production"), ("DE", "Cement"), ("DE", "HVC")]
    )
    data = {
        ("DE", "Glass production"): [0, 0, 6, 2, 2, 0, 0],
        ("DE", "Cement"): [10, 0, 0, 0, 0, 0, 0],
        ("DE", "HVC"): [0, 50, 4, 0, 0, 0, 0],
    }
    return pd.DataFrame(data, index=FUEL_ROWS, columns=columns)


def shares() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "heat<100": [0.0, 0.0, 0.5],
            "heat100-200": [0.0, 0.0, 0.5],
            "heat200-500": [0.0, 0.0, 0.0],
            "heat500+": [1.0, 1.0, 0.0],
        },
        index=["Glass production", "Cement", "HVC"],
    )


def test_fuel_mix_excludes_endogenous_sectors_and_hvc_feedstock():
    mix = existing_heat_fuel_mix(today_demand(), shares(), ["Cement"])
    # glass only above 500 °C: gas 6, biomass 2; bought-in heat spread in proportion
    assert mix.at["DE", ("heat500+", "gas")] == pytest.approx(0.75)
    assert mix.at["DE", ("heat500+", "solid biomass")] == pytest.approx(0.25)
    assert mix.at["DE", ("heat500+", "coal")] == pytest.approx(0.0)
    # HVC liquids are feedstock, not heat: its band is all gas
    assert mix.at["DE", ("heat100-200", "gas")] == pytest.approx(1.0)
    assert mix.at["DE", ("heat100-200", "oil")] == pytest.approx(0.0)
    for band in ["heat100-200", "heat500+"]:
        assert mix.loc["DE", band].sum() == pytest.approx(1.0)


def costs() -> pd.DataFrame:
    rows = {
        "gas boiler steam": dict(efficiency=0.9, VOM=1.0),
        "solid biomass boiler steam": dict(efficiency=0.8, VOM=2.0),
        "direct firing gas": dict(efficiency=1.0, VOM=0.5),
        "direct firing solid fuels": dict(efficiency=1.0, VOM=1.5),
        "biomass boiler": {"pelletizing cost": 3.0},
        "gas": {"CO2 intensity": 0.2},
        "coal": {"CO2 intensity": 0.34},
        "oil": {"CO2 intensity": 0.27},
    }
    return pd.DataFrame(rows).T


def test_existing_plants_follow_the_fuel_mix(tmp_path):
    n = pypsa.Network()
    for bus in [
        "DE0",
        "EU gas",
        "EU solid biomass",
        "EU coal",
        "EU oil",
        "co2 atmosphere",
    ]:
        n.add("Bus", bus)
    for band in ["heat100-200", "heat500+"]:
        n.add("Bus", f"DE0 {band} industry")
    n.add(
        "Link",
        "DE0 heat100-200 industry heat pump-2025",
        bus0="DE0",
        bus1="DE0 heat100-200 industry",
        carrier="heat100-200 industry heat pump",
        p_nom_extendable=True,
    )
    demand = pd.DataFrame(
        {"heat100-200": [8.76], "heat500+": [17.52]}, index=["DE0"]
    )  # TWh/a: 1 and 2 GW
    demand.to_csv(tmp_path / "demand.csv")
    mix = pd.DataFrame(
        [[1.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.25, 0.25]],
        index=["DE"],
        columns=pd.MultiIndex.from_product(
            [["heat100-200", "heat500+"], ["gas", "solid biomass", "coal", "oil"]]
        ),
    )
    mix.to_csv(tmp_path / "mix.csv")
    spatial = SimpleNamespace(
        gas=SimpleNamespace(nodes=["EU gas"]),
        biomass=SimpleNamespace(nodes=["EU solid biomass"]),
        coal=SimpleNamespace(nodes=["EU coal"]),
        oil=SimpleNamespace(nodes=["EU oil"]),
    )
    add_existing_industry_heat(
        n, tmp_path / "demand.csv", tmp_path / "mix.csv", costs(), spatial, 2025, 5.0
    )
    links = n.links
    heat = (links.p_nom * links.efficiency).groupby(links.carrier).sum()
    assert heat["heat100-200 industry gas"] == pytest.approx(1010)
    assert heat["heat500+ industry gas"] == pytest.approx(1010)
    assert heat["heat500+ industry coal"] == pytest.approx(505)
    assert heat["heat500+ industry oil"] == pytest.approx(505)
    assert "heat100-200 industry solid biomass" not in heat
    # the network charge is paid on gas only
    running_cost = links.groupby("carrier").marginal_cost.first()
    charge = (
        running_cost["heat500+ industry gas"] - running_cost["heat500+ industry oil"]
    )
    assert charge == pytest.approx(5.0)
    assert links.carrier.value_counts()["heat500+ industry coal"] == (
        EXISTING_HEAT_VINTAGES
    )
    coal = links[links.carrier == "heat500+ industry coal"].iloc[0]
    assert coal.bus0 == "EU coal" and coal.efficiency2 == pytest.approx(0.34)
    assert sorted(links.build_year.unique()) == [2003, 2007, 2013, 2017, 2023]
    # no new heat plants in the base year
    assert not links.p_nom_extendable.any()


def test_network_charges_on_new_plants():
    """Per MWh of the input: gas or electricity, with capture also its electricity."""

    def marginal_cost(electricity, gas):
        nodes = pd.Index(["DE"])
        n = pypsa.Network()
        table = costs().reindex(columns=[*costs().columns, "capital_cost", "lifetime"])
        for tech in ["industrial heat pump high temperature", "electric boiler steam"]:
            table.loc[tech, ["efficiency", "VOM"]] = [2.0, 1.0]
        capture = {
            "capture_rate": 0.9,
            "electricity-input": 0.1,
            "compression-electricity-input": 0.1,
            "heat-input": 0.5,
            "capital_cost": 1.0,
        }
        table = table.reindex(columns=table.columns.union(capture)).astype(float)
        table.loc["biomass CHP capture", list(capture)] = list(capture.values())
        technologies = ["gas", "hydrogen", "heat pump", "electric boiler"]
        options = {
            "industry_heat": {
                "network_charges": {"electricity": electricity, "gas": gas},
                "technologies": {"heat100-200": technologies},
                "hydrogen_capital_cost_factor": 1.0,
                "hydrogen_vom_factor": 1.0,
                "min_part_load": 0.0,
            },
            "cc_capital_cost_factor": {"gas": 1.0},
        }
        spatial = SimpleNamespace(
            biomass=SimpleNamespace(nodes=["EU solid biomass"]),
            gas=SimpleNamespace(nodes=["EU gas"]),
            co2=SimpleNamespace(nodes=["DE co2 stored"]),
        )
        demand = pd.DataFrame({"heat100-200": [1.0]}, index=nodes)
        cc = {"solid_biomass_for_industry_cc": False, "gas_for_industry_cc": True}
        add_industry_heat(n, nodes, demand, table, options, cc, spatial)
        cost = n.links.set_index("carrier").marginal_cost
        return cost.rename(lambda c: c.removeprefix("heat100-200 industry "))

    charge = marginal_cost(20.0, 5.0) - marginal_cost(0.0, 0.0)
    assert charge.to_dict() == pytest.approx(
        {
            "gas": 5.0,
            "gas CC": 5.0 + 0.2 * 0.2 * 20.0,
            "hydrogen": 0.0,
            "heat pump": 20.0,
            "electric boiler": 20.0,
        }
    )
