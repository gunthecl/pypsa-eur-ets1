# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""
Imports of green fuels (sector.imports): start year and entry points, and the
emission accounting of imported synthetic fuels in the ETS and Effort Sharing.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pypsa
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.prepare_sector_network import (  # noqa: E402
    _value_in_year,
    add_h2_import_routes,
    add_import_options,
)
from scripts.test_ets_removal_credit import cef, pin  # noqa: E402

PERIODS = [2030, 2035]
CO2 = 0.25


@pytest.mark.parametrize("year, available", [(2030, 0), (2035, 1)])
@pytest.mark.parametrize("lng, capacity", [(False, {"AA": 5}), (True, {"AA": 7, "BB": 3})])
def test_import_options(year, available, lng, capacity):
    n = pypsa.Network()
    n.add("Bus", ["AA H2", "BB H2", "EU oil", "co2 atmosphere"])
    nodes = pd.DataFrame({"pipeline": [5, None, None], "lng": [2, 3, None]}, index=["AA", "BB", "CC"])
    options = {
        "imports": {
            "price": {"H2": 74, "oil": 125}, "from_year": 2035, "h2_at_lng_terminals": lng,
            "h2_routes": None,
        }
    }  # fmt: skip
    costs = pd.DataFrame({"CO2 intensity": [CO2]}, index=["oil"])
    spatial = SimpleNamespace(oil=SimpleNamespace(nodes=["EU oil"]))
    add_import_options(n, costs, options, spatial, nodes, year)
    assert n.generators.p_nom.to_dict() == {f"{k} H2 import": v for k, v in capacity.items()}
    assert n.generators.p_max_pu.eq(available).all()
    assert n.links.p_max_pu.eq(available).all()
    assert (n.links.marginal_cost / n.links.efficiency).item() == pytest.approx(125)


@pytest.mark.parametrize(
    "ets, esr, uncovered, zero_rated, unclaimed",
    [
        (4, 8, 0, 4, 0),  # 10 t imported: 4 t to the ETS, the rest to Effort Sharing
        (4, 2, 4, 4, 4),  # 4 t burnt outside every cap lower neither
        (0, 2, 8, 0, 8),
    ],
)
def test_imported_carbon_counts_once(monkeypatch, ets, esr, uncovered, zero_rated, unclaimed):
    """tCO2 per hour of a fuel import of 10 t and the oil burnt."""
    monkeypatch.setenv("ETS_EFUEL_ZERO_RATING", "1")
    monkeypatch.delenv("ETS_SPARSE_EMISSIONS", raising=False)
    n = pypsa.Network()
    n.set_snapshots(range(2))
    n.set_investment_periods(PERIODS)
    for bus, carrier in {
        "DE0 elec": "AC", "EU oil": "oil", "co2 atmosphere": "co2", "DE0 use": "use",
    }.items():  # fmt: skip
        node = "DE0" in bus
        n.add(
            "Bus", bus, carrier=carrier, location="DE0" * node, country="DE" * node
        )  # fmt: skip
        n.add("Generator", f"{bus} source", bus=bus, p_nom=1e3, p_min_pu=-1, marginal_cost=1)
    n.add(
        "Link", "EU oil import", carrier="import oil", bus0="co2 atmosphere", bus1="EU oil",
        efficiency=1 / CO2, p_nom=100,
    )  # fmt: skip
    pin(n, "EU oil import", pd.Series(10.0, index=n.snapshots))
    burnt = {"oil": ets, "land transport oil": esr, "kerosene for aviation": uncovered}
    for carrier, co2 in burnt.items():
        n.add(
            "Link", f"DE0 {carrier}", carrier=carrier, bus0="EU oil", bus1="DE0 use",
            bus2="co2 atmosphere", bus3="", efficiency=1.0, efficiency2=CO2, efficiency3=0.0,
            p_nom=100,
        )  # fmt: skip
        pin(n, f"DE0 {carrier}", pd.Series(co2 / CO2, index=n.snapshots))
    n.optimize.create_model(multi_investment_periods=True)
    period = n.snapshots[n.snapshots.get_level_values("period") == 2035]
    z = cef._efuel_zero_rating(n, period, "EtsEfuelZeroRating-2035")
    u = cef._esr_unclaimed_imports(n, 2035, period)
    n.model.objective = n.model.objective - 2e3 * z + 1e3 * u
    n.model.solve(solver_name="highs")
    assert z.solution.item() == pytest.approx(2 * zero_rated)
    assert n.model["EsrUnclaimedImport-oil-2035"].solution.item() == pytest.approx(2 * unclaimed)


def test_value_in_year():
    prices = {2030: 289, 2040: 232, 2050: 212}
    assert _value_in_year(prices, 2025) == 289
    assert _value_in_year(prices, 2045) == pytest.approx(222)
    assert _value_in_year(prices, 2060) == 212
    assert _value_in_year(74, 2045) == 74


@pytest.mark.parametrize("year, capacity, cost", [(2025, 0, 100), (2035, 2.5, 90), (2060, 4, 80)])
def test_h2_import_routes(tmp_path, year, capacity, cost):
    """Capacity (GWh/day) and cost interpolated per year, p_nom the largest capacity."""
    fn = tmp_path / "routes.csv"
    fn.write_text("# test\ncountry,route,year,capacity,cost\nAA,ship,2030,24,100\nAA,ship,2040,96,80\n")
    n = pypsa.Network()
    n.add("Bus", "AA0", country="AA")
    n.add("Bus", "AA0 H2", carrier="H2", location="AA0")
    add_h2_import_routes(n, str(fn), year, 1.0)
    g = n.generators.loc["AA0 H2 import ship"]
    assert g.p_nom == 4000
    assert g.p_nom * g.p_max_pu == pytest.approx(capacity * 1000)
    assert g.marginal_cost == pytest.approx(cost)
