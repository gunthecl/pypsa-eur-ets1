# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""
Tests of the options that bring the first model year close to observations
(data/custom_extra_functionality.py): ETS_FIXED_PRICE, a period outside the
allowance bank pays the given price per tonne of its ETS emissions, and
OBSERVED_FOSSIL_POWER, the fossil power output of a period stays in a range.
"""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pypsa
import pytest

SPEC = importlib.util.spec_from_file_location(
    "custom_extra_functionality",
    Path(__file__).resolve().parents[1] / "data" / "custom_extra_functionality.py",
)
cef = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cef)


def toy_network() -> pypsa.Network:
    """100 MW load in DE: gas power (30 EUR/MWh, 0.4 t/MWh) or a clean source
    at 50 EUR/MWh, so gas runs below 50 EUR/t; 2025 and 2030."""
    n = pypsa.Network()
    n.set_snapshots(range(2))
    n.set_investment_periods([2025, 2030])
    n.investment_period_weightings["objective"] = [3.0, 2.0]
    for col in n.snapshot_weightings.columns:
        n.snapshot_weightings[col] = 4380.0
    for bus, carrier in [("DE0 0", "AC"), ("DE0 0 gas", "gas")]:
        n.add("Bus", bus, carrier=carrier, location="DE0 0", country="DE")
    n.add("Bus", "co2 atmosphere", carrier="co2", location="", country="")
    n.add("Load", "load", bus="DE0 0", p_set=100.0)
    n.add("Generator", "gas", bus="DE0 0 gas", p_nom=1e3, marginal_cost=15.0)
    n.add("Generator", "clean", bus="DE0 0", p_nom=1e3, marginal_cost=50.0)
    n.add("Store", "co2", bus="co2 atmosphere", e_nom=1e9, e_min_pu=-1)
    n.add(
        "Link",
        "DE0 0 CCGT",
        carrier="CCGT",
        bus0="DE0 0 gas",
        bus1="DE0 0",
        bus2="co2 atmosphere",
        efficiency=0.5,
        efficiency2=0.2,
        bus3="",
        efficiency3=0.0,
        p_nom=1e3,
    )
    return n


@pytest.mark.parametrize("price, gas_2025", [(49.0, 200.0), (51.0, 0.0)])
def test_fixed_price_decides_the_dispatch_of_its_period_only(
    monkeypatch, price, gas_2025
):
    monkeypatch.setenv("ETS_FIXED_PRICE", json.dumps({"2025": price}))
    monkeypatch.setattr(cef, "_ets_deductions", lambda *args, **kwargs: 0)
    n = toy_network()
    n.optimize.create_model(multi_investment_periods=True)
    cef.custom_extra_functionality(n, n.snapshots, SimpleNamespace(wildcards={}))
    n.model.solve(solver_name="highs")
    p = n.model.solution["Link-p"].sel(name="DE0 0 CCGT").values
    assert p == pytest.approx([gas_2025] * 2 + [200.0] * 2)


# output of the gas plant without a limit: 100 MW, 0.876 TWh/yr
@pytest.mark.parametrize(
    "observed, power",
    [
        (3.0, 100.0),  # more than the load: the slack takes the rest
        (0.1, 0.6 / 8.76e-3),  # at least +-0.5 TWh
        (0.0, 0.5 / 8.76e-3),
    ],
)
def test_fossil_power_range_binds_in_its_period_only(
    monkeypatch, tmp_path, observed, power
):
    csv = tmp_path / "power.csv"
    csv.write_text(f"# comment\ncountry,coal,lignite,gas\nDE,0,0,{observed}\n")
    option = {"file": str(csv), "period": 2025, "range": 0.1}
    monkeypatch.setenv("OBSERVED_FOSSIL_POWER", json.dumps(option))
    n = toy_network()
    n.optimize.create_model(multi_investment_periods=True)
    cef.custom_extra_functionality(n, n.snapshots, SimpleNamespace(wildcards={}))
    n.model.solve(solver_name="highs")
    p = n.model.solution["Link-p"].sel(name="DE0 0 CCGT").values * 0.5
    assert p[:2].mean() == pytest.approx(power)
    assert p[2:] == pytest.approx([100.0] * 2)


def test_fossil_power_minimum_brings_an_expensive_plant_in(monkeypatch, tmp_path):
    csv = tmp_path / "power.csv"
    csv.write_text("country,coal,lignite,gas\nDE,0,0,0.8\n")
    option = {"file": str(csv), "period": 2025, "range": 0.1}
    monkeypatch.setenv("OBSERVED_FOSSIL_POWER", json.dumps(option))
    n = toy_network()
    n.generators.loc["gas", "marginal_cost"] = 50.0  # 100 EUR/MWh of electricity
    n.optimize.create_model(multi_investment_periods=True)
    cef.custom_extra_functionality(n, n.snapshots, SimpleNamespace(wildcards={}))
    n.model.solve(solver_name="highs")
    p = n.model.solution["Link-p"].sel(name="DE0 0 CCGT").values * 0.5
    assert p[:2].mean() * 8.76e-3 == pytest.approx(0.3)
    assert p[2:] == pytest.approx([0.0] * 2)


def test_fossil_power_ranges_of_several_countries(monkeypatch, tmp_path):
    csv = tmp_path / "power.csv"
    csv.write_text("country,coal,lignite,gas\nDE,0,0,0.1\nFR,0,0,0.0\n")
    option = {"file": str(csv), "period": 2025, "range": 0.1}
    monkeypatch.setenv("OBSERVED_FOSSIL_POWER", json.dumps(option))
    n = toy_network()
    for bus in ["DE0 0", "DE0 0 gas"]:
        fr = n.buses.loc[bus].to_dict() | {"country": "FR", "location": "FR0 0"}
        n.add("Bus", bus.replace("DE", "FR"), **fr)
    n.add("Load", "load FR", bus="FR0 0", p_set=100.0)
    n.add("Generator", "gas FR", bus="FR0 0 gas", p_nom=1e3, marginal_cost=15.0)
    n.add("Generator", "clean FR", bus="FR0 0", p_nom=1e3, marginal_cost=50.0)
    link = n.links.loc["DE0 0 CCGT"].to_dict()
    link |= {"bus0": "FR0 0 gas", "bus1": "FR0 0"}
    n.add("Link", "FR0 0 CCGT", **link)
    n.optimize.create_model(multi_investment_periods=True)
    cef.custom_extra_functionality(n, n.snapshots, SimpleNamespace(wildcards={}))
    n.model.solve(solver_name="highs")
    p = n.model.solution["Link-p"].sel(snapshot=2025).mean("timestep") * 0.5 * 8.76e-3
    assert float(p.sel(name="DE0 0 CCGT")) == pytest.approx(0.6)
    assert float(p.sel(name="FR0 0 CCGT")) == pytest.approx(0.5)
    # solve_network reads the allowance price from the joint dataset of all duals
    assert "FossilPowerMax-FR-gas" in n.model.dual
