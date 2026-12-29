"""Ships for the competing shipping fuels (sector.shipping_fleet)."""

import pandas as pd
import pypsa
import pytest

from scripts.prepare_sector_network import (
    add_existing_shipping_fleet,
    add_shipping_fleet,
    years_since_previous_horizon,
)

CF = {
    "reference_ship": "Container, diesel",
    "ships": {"methanol": "Container, methanol", "lng": 0.25},
    "annual_distance_km": 8760.0,  # reference ship: 2 MW of fuel
    "lifetime": 25.0,
    "newbuild_share_per_year": 0.04,
    "existing_shares": {"lng": 0.1},
    "existing_build_year": 2020,
}


def _network():
    n = pypsa.Network()
    n.add("Bus", ["A", "A gas", "A methanol", "co2 atmosphere"])
    n.add("Bus", "A shipping", carrier="shipping")
    n.add("Load", "A shipping", bus="A shipping", carrier="shipping", p_set=100.0)
    costs = pd.DataFrame(
        {"capital_cost": [10.0, 11.0], "efficiency": [2.0, 2.0]},
        index=["Container, diesel", "Container, methanol"],
    )
    supply = {
        "methanol": dict(bus0="A methanol", carrier="shipping methanol"),
        "lng": dict(
            bus0="A gas",
            bus2="co2 atmosphere",
            carrier="shipping LNG",
            efficiency2=0.2,
            capital_cost=3.0,
        ),
    }
    fuel_demand = {"methanol": 1.0, "lng": 0.8}
    demand = pd.Series(100.0, index=pd.Index(["A"]))
    add_shipping_fleet(
        n, costs, supply, fuel_demand, demand, ["methanol", "lng"], CF, 5.0
    )
    return n


def test_new_ships_pay_the_premium_and_share_the_fleet_renewal():
    n = _network()
    links = n.links
    # 20 % of the demand per 5-year horizon, all fuels together
    assert links.at["A shipping alternative fleet", "p_nom_max"] == pytest.approx(20)
    # premium per MW of fuel: methanol 1 EUR per ship of 2 MW
    assert links.at["A shipping methanol", "capital_cost"] == pytest.approx(0.5)
    # LNG: 25 % of the diesel ship, per MW of fuel at 1.25 MWh output, plus
    # its own liquefaction cost
    lng = links.loc["A shipping LNG"]
    assert lng.capital_cost == pytest.approx(3.0 + 2.5 / 2 * 1.25)
    assert lng.p_nom_max == pytest.approx(20 / 1.25)
    # only the fleet link is must-run, so the bus balance cannot conflict
    assert links.at["A shipping alternative fleet", "p_min_pu"] == 1
    assert links.at["A shipping LNG", "p_min_pu"] == 0


def test_base_year_has_todays_ships_and_no_new_ones():
    n = _network()
    add_existing_shipping_fleet(n, CF)
    new = n.links.index[n.links.p_nom_extendable]
    assert (n.links.loc[new, "p_nom_max"] == 0).all()
    old = n.links.loc["A shipping LNG-2020"]
    assert old.bus1 == "A shipping" and not old.p_nom_extendable
    assert old.p_min_pu == 1
    # 10 % of the demand in fuel input (0.8 MWh gas per MWh oil equivalent)
    assert old.p_nom == pytest.approx(10 * 0.8)
    assert old.build_year == 2020 and old.lifetime == 25
    assert old.bus2 == "co2 atmosphere" and old.efficiency2 == pytest.approx(0.2)


def test_period_length():
    assert years_since_previous_horizon([2025, 2030, 2035], 2035) == 5
    assert years_since_previous_horizon([2030, 2040], 2030) == 10


def test_lifetime_and_renewal_from_the_reference_ship():
    n = pypsa.Network()
    n.add("Bus", ["A", "A gas", "co2 atmosphere"])
    n.add("Bus", "A shipping", carrier="shipping")
    costs = pd.DataFrame(
        {"capital_cost": [10.0], "efficiency": [2.0], "lifetime": [32.0]},
        index=["Container, diesel"],
    )
    supply = {"lng": dict(bus0="A gas", carrier="shipping LNG")}
    cf = CF | {"lifetime": None, "newbuild_share_per_year": None}
    demand = pd.Series(100.0, index=pd.Index(["A"]))
    add_shipping_fleet(n, costs, supply, {"lng": 1.0}, demand, ["lng"], cf, 5.0)
    fleet = n.links.loc["A shipping alternative fleet"]
    assert fleet.lifetime == 32
    assert fleet.p_nom_max == pytest.approx(100 * 5 / 32)
