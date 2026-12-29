# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""Fossil CO2 charged at its ETS source and burnt as e-fuel: the Effort Sharing
side takes the charge off only where the fuel is burnt in its scope."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pypsa
import pytest

SPEC = importlib.util.spec_from_file_location(
    "custom_extra_functionality",
    Path(__file__).resolve().parents[1] / "data" / "custom_extra_functionality.py",
)
cef = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cef)


def network(sink: str) -> pypsa.Network:
    """SMR CC captures 1.8 t/h of fossil CO2, Fischer-Tropsch turns it into
    oil, `sink` burns that oil: 5.4 t over three hours."""
    n = pypsa.Network()
    n.set_snapshots(range(3))
    n.set_investment_periods([2040])
    for bus, carrier in [
        ("DE0", "AC"),
        ("DE0 gas", "gas"),
        ("DE0 H2", "H2"),
        ("DE0 oil", "oil"),
        ("DE0 out", "kerosene"),
        ("co2 atmosphere", "co2"),
        ("DE0 co2 stored", "co2 stored"),
    ]:
        n.add("Bus", bus, carrier=carrier, location="DE0", country="DE")
    n.buses.loc["co2 atmosphere", ["location", "country"]] = ["", ""]
    n.add("Store", "co2 atmosphere", bus="co2 atmosphere", e_nom=1e9, e_min_pu=-1)
    n.add(
        "Link",
        "DE0 SMR CC",
        carrier="SMR CC",
        bus0="DE0 gas",
        bus1="DE0 H2",
        bus2="co2 atmosphere",
        bus3="DE0 co2 stored",
        efficiency=0.7,
        efficiency2=0.02,
        efficiency3=0.18,
        p_nom=100,
    )
    n.add(
        "Link",
        "DE0 Fischer-Tropsch",
        carrier="Fischer-Tropsch",
        bus0="DE0 H2",
        bus1="DE0 oil",
        bus2="DE0 co2 stored",
        efficiency=0.8,
        efficiency2=-0.2,
        p_nom=100,
    )
    n.add(
        "Link",
        f"DE0 {sink}",
        carrier=sink,
        bus0="DE0 oil",
        bus1="DE0 out",
        bus2="co2 atmosphere",
        efficiency=1.0,
        efficiency2=0.25,
        p_nom=100,
    )
    for link, p in [
        ("DE0 SMR CC", 10.0),
        ("DE0 Fischer-Tropsch", 9.0),
        (f"DE0 {sink}", 7.2),
    ]:
        n.links_t.p_min_pu[link] = pd.Series(p / 100, index=n.snapshots)
        n.links_t.p_max_pu[link] = pd.Series(p / 100, index=n.snapshots)
    for bus in ["DE0 gas", "DE0 H2", "DE0 out"]:
        n.add(
            "Generator",
            f"{bus} slack",
            bus=bus,
            p_nom=1e3,
            p_min_pu=-1,
            marginal_cost=1,
        )
    return n


# aviation: outside the Effort Sharing scope; land transport: inside it;
# oil power plant: an ETS carrier; with the zero-rating, the charge backing
# zero-rated fuel leaves the Effort Sharing side too
@pytest.mark.parametrize("zero_rating", [False, True])
@pytest.mark.parametrize("sink", ["kerosene for aviation", "land transport oil", "oil"])
def test_charge_leaves_the_esr_side_only_where_burnt_there(
    monkeypatch, sink, zero_rating
):
    for var in ["ETS_CREDIT_REMOVALS", "ETS_SPARSE_EMISSIONS", "ETS_EFUEL_ZERO_RATING"]:
        monkeypatch.delenv(var, raising=False)
    if zero_rating:
        monkeypatch.setenv("ETS_EFUEL_ZERO_RATING", "1")
    monkeypatch.setenv("ETS_CAP_MT_BY_YEAR", json.dumps({"2040": 1e3}))
    monkeypatch.setenv("ESR_CAP_MT", json.dumps({"2040": 1e3}))
    n = network(sink)
    n.optimize.create_model(multi_investment_periods=True)
    cef.custom_extra_functionality(n, n.snapshots, SimpleNamespace(wildcards={}))
    # lowest charge, largest zero-rating and claim on the Effort Sharing side
    objective = n.model.objective + 1e-3 * n.model["EtsFossilCcuCharge-2040"]
    for name in [
        "EsrChargedFuel-2040",
        "EsrChargedFuel-2040-zero-rated",
        "EtsEfuelZeroRating-2040",
    ]:
        if name in n.model.variables:
            objective = objective - 1e-2 * n.model[name]
    n.model.objective = objective
    n.model.solve(solver_name="highs")
    assert float(n.model["EtsFossilCcuCharge-2040"].solution) == pytest.approx(5.4)
    esr = n.model.constraints["EsrCap-2040"].lhs.solution.item()
    assert esr == pytest.approx(0.0, abs=1e-6)
