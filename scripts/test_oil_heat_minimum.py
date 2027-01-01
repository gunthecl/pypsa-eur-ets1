# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""Oil heating minimum of the base year (data/custom_extra_functionality.py)."""

import importlib.util
from pathlib import Path

import pypsa
import pytest

SPEC = importlib.util.spec_from_file_location(
    "custom_extra_functionality",
    Path(__file__).resolve().parents[1] / "data" / "custom_extra_functionality.py",
)
cef = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cef)


def _network(periods=None):
    n = pypsa.Network()
    n.set_snapshots(range(2))
    if periods:
        n.set_investment_periods(periods)
    for col in n.snapshot_weightings.columns:
        n.snapshot_weightings[col] = 4380.0
    n.add("Bus", "AA0", carrier="AC", location="AA0", country="AA")
    n.add("Bus", "AA0 rural heat", carrier="rural heat", location="AA0")
    n.add("Bus", ["EU gas", "EU oil"], carrier=["gas", "oil"], location="EU")
    n.add(
        "Generator",
        ["gas", "oil"],
        bus=["EU gas", "EU oil"],
        p_nom=1e6,
        marginal_cost=[40, 60],
    )
    n.add("Load", "heat", bus="AA0 rural heat", p_set=100.0)
    for fuel in ["gas", "oil"]:
        n.add(
            "Link",
            f"AA0 rural {fuel} boiler",
            bus0=f"EU {fuel}",
            bus1="AA0 rural heat",
            carrier=f"rural {fuel} boiler",
            efficiency=0.9,
            p_nom=1000,
            build_year=2020,
            lifetime=50,
        )
    return n


@pytest.fixture
def oil_csv(tmp_path, monkeypatch):
    csv = tmp_path / "oil.csv"
    csv.write_text("# test\ncountry,households_twh,services_twh\nAA,0.2,0.1\n")
    monkeypatch.setenv("FIRST_HORIZON_OIL_HEAT", str(csv))
    monkeypatch.setenv("FIRST_HORIZON_OIL_HEAT_YEAR", "2025")


def _oil_by_period(n):
    oil = n.links_t.p0["AA0 rural oil boiler"] * n.snapshot_weightings.generators
    return oil.groupby(level=0).sum() if n.investment_periods.size else oil.sum()


def test_single_year_base_year_only(oil_csv):
    n = _network()
    n.optimize.create_model()
    cef._add_first_horizon_oil_heat(n, 2030)
    assert "OilHeatMin-AA" not in n.model.constraints
    cef._add_first_horizon_oil_heat(n, 2025)
    status, _ = n.optimize.solve_model(solver_name="highs")
    assert status == "ok"
    assert _oil_by_period(n) == pytest.approx(0.3e6)


def test_multi_period_binds_in_the_base_year_period(oil_csv):
    n = _network([2025, 2030])
    n.optimize.create_model(multi_investment_periods=True)
    cef._add_first_horizon_oil_heat(n, None)
    status, _ = n.optimize.solve_model(solver_name="highs")
    assert status == "ok"
    oil = _oil_by_period(n)
    assert oil[2025] == pytest.approx(0.3e6)
    assert oil[2030] == pytest.approx(0.0)


def test_biomass_plants(oil_csv, tmp_path, monkeypatch):
    """The biomass minimum acts on the plants, capped at 80 % of full load."""
    csv = tmp_path / "biomass.csv"
    csv.write_text("country,twh\nAA,0.4\n")
    monkeypatch.setenv("FIRST_HORIZON_BIOMASS_PLANTS", str(csv))
    capped = 0.8 * 50 * 8760
    # the last plant: 50 MW existed, the seed added 50 MW
    for p_nom, p_nom_min, build_year, expected in [
        (1000.0, 0.0, 2020, 0.4e6),
        (50.0, 0.0, 2020, capped),
        (100.0, 50.0, 2025, capped),
    ]:
        n = _network()
        attrs = ["p_nom", "p_nom_min", "build_year"]
        n.links.loc["AA0 rural oil boiler", attrs] = [p_nom, p_nom_min, build_year]
        n.links.loc["AA0 rural oil boiler", "carrier"] = "solid biomass power"
        n.optimize.create_model()
        cef._add_first_horizon_biomass_plants(n, 2025)
        status, _ = n.optimize.solve_model(solver_name="highs")
        assert status == "ok"
        assert _oil_by_period(n) == pytest.approx(expected)


def test_window_without_the_base_year(oil_csv):
    n = _network([2030, 2035])
    n.optimize.create_model(multi_investment_periods=True)
    cef._add_first_horizon_oil_heat(n, None)
    assert "OilHeatMin-AA" not in n.model.constraints
