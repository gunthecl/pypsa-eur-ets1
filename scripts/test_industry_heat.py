# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""
Tests of the endogenous industrial process heat (sector.industry_heat): the
split of the sector ratios, the plants in the network and the ETS accounting.

    pixi run python -m pytest scripts/test_industry_heat.py -q
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pypsa
import pytest
import xarray as xr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts._ets_industry_config import IndustryHeatConfig  # noqa: E402
from scripts.add_brownfield import add_brownfield  # noqa: E402
from scripts.add_existing_baseyear import (  # noqa: E402
    add_existing_industry_heat,
    limit_fixed_industry_to_min_load,
)
from scripts.build_industrial_energy_demand_per_country_today import (  # noqa: E402
    separate_other_basic_chemicals,
)
from scripts.build_industry_sector_ratios_intermediate import (  # noqa: E402
    split_industry_heat,
)
from scripts.ets_workflow import _ets_definitions, committed_network  # noqa: E402
from scripts.prepare_sector_network import (  # noqa: E402
    add_industry_heat,
    insert_electricity_distribution_grid,
)
from scripts.solve_network import (  # noqa: E402
    INDUSTRIAL_BANK_FOM,
    _industrial_bank_profile,
    add_industrial_bank_premium,
    add_industry_heat_pump_limit,
    allow_industry_retirement,
    industrial_bank_avoided_mt,
    industrial_bank_coefficients,
    industry_transition_terms,
    lower_industrial_bank_wacc,
)

cef = _ets_definitions()

DEFAULT = IndustryHeatConfig(enable=True).model_dump()
HEAT = IndustryHeatConfig(enable=True).model_dump()
HEAT["technologies"]["heat500+"] = ["gas", "solid biomass", "hydrogen", "electric furnace"]
OPTIONS = {
    "industry_heat": HEAT,
    "cc_capital_cost_factor": {"gas": 2.0, "biomass": 1.1},
    "time_dep_hp_cop": True,
}
NODES = pd.Index(["AA0", "BB0"])
CARRIERS = ["elec", "coke", "methane", "naphtha", "biomass", "heat"]


def ratios(**sectors):
    return pd.DataFrame(sectors, index=CARRIERS, dtype=float)


def test_split_keeps_the_heat():
    """Heat per tonne = today's fuels x share x efficiency; the future ratios
    lose the biomass, then the electricity, that supply it."""
    today = ratios(Food=[1, 0, 2, 0, 0.5, 0.3], Glass=[1, 0, 4, 0, 0, 0])
    future = ratios(Food=[1, 0, 0, 0, 3, 0.1], Glass=[6, 0, 0, 0, 0, 0])
    shares = pd.DataFrame(
        {"heat0-100": [0.2, 0.0], "heat100-200": [0.4, 0.0], "heat200-500": [0.1, 0.25]},
        index=["Food", "Glass"],
    )
    t, f, heat = split_industry_heat(today, future, shares, DEFAULT)
    assert heat.at["heat0-100 methane", "Food"] == pytest.approx(2 * 0.2 * 0.93)
    assert heat.at["heat100-200 methane", "Food"] == pytest.approx(2 * 0.4 * 0.93)
    assert heat.at["heat200-500 methane", "Glass"] == pytest.approx(1.0)
    assert t.at["methane", "Food"] == pytest.approx(2 * 0.3)
    assert t.at["heat", "Food"] == 0.3 and t.at["elec", "Food"] == 1
    useful = heat.sum()
    assert (3 - f.at["biomass", "Food"]) * 0.89 == pytest.approx(useful["Food"])
    assert 6 - f.at["elec", "Glass"] == pytest.approx(useful["Glass"])
    assert f.at["elec", "Food"] == 1


def test_split_removes_future_methane():
    """Where the future ratios keep methane for the heat (alumina), the
    methane goes, not more than the heat."""
    today = ratios(Alumina=[1, 0, 3, 0, 0, 0])
    future = ratios(Alumina=[1.5, 0, 4, 0, 0, 0])
    shares = pd.DataFrame({"heat500+": [1.0]}, index=["Alumina"])
    options = {**HEAT, "technologies": {"heat500+": HEAT["technologies"]["heat500+"]}}
    _, f, heat = split_industry_heat(today, future, shares, options)
    assert heat.at["heat500+ methane", "Alumina"] == pytest.approx(3)
    assert f.at["elec", "Alumina"] == pytest.approx(1)
    assert f.at["methane", "Alumina"] == pytest.approx(4 - 2.5)


def test_split_exclusions():
    """Excluded sectors stay; diesel of construction machinery is no heat."""
    today = ratios(
        **{
            "Pulp production": [1, 1, 1, 1, 1, 1],
            "Other industrial sectors": [1, 0, 1, 5, 0, 0],
        }
    )
    shares = pd.DataFrame(
        {"heat0-100": 0.0, "heat100-200": 0.5, "heat200-500": 0.0}, index=today.columns
    )
    t, _, heat = split_industry_heat(today, today, shares, DEFAULT)
    assert t["Pulp production"].equals(today["Pulp production"])
    assert heat["Pulp production"].sum() == 0
    assert t.at["naphtha", "Other industrial sectors"] == 5


def test_other_basic_chemicals_keep_the_total():
    fuels = ["gas", "heat", "solid", "biomass", "waste", "electricity", "liquid"]
    index = pd.MultiIndex.from_product([NODES, fuels])
    hvc = [30, 5, 2, 1, 1, 8, 60] + [5, 0, 0, 0, 0, 1, 10]
    demand = pd.DataFrame({"HVC": hvc}, index=index, dtype=float)
    production = pd.DataFrame({"Ammonia": [1, 1], "HVC": [10, 10]}, index=NODES)
    d = separate_other_basic_chemicals(demand.copy(), production, 10.0)
    other = d["Other basic chemicals"]
    assert (d.sum(axis=1) - demand["HVC"]).abs().max() < 1e-9
    # 35 of gas - 20 for ammonia, though BB0 has less gas than its ammonia needs
    assert other.xs("gas", level=1).sum() == pytest.approx(15)
    assert other.at["AA0", "electricity"] == pytest.approx(8 - 1.35)
    assert other.at["BB0", "electricity"] == 0
    assert other.xs("liquid", level=1).sum() == 0


def costs():
    c = pd.DataFrame(
        {"efficiency": 1.0, "capital_cost": 100.0, "VOM": 1.0, "lifetime": 20.0},
        index=[
            "gas boiler steam",
            "solid biomass boiler steam",
            "electric boiler steam",
            "industrial heat pump high temperature",
            "industrial heat pump medium temperature",
            "direct firing gas",
            "direct firing solid fuels",
            "direct electric firing",
            "industry grid connection",
            "biomass boiler",
            "cement capture",
        ],
    )
    c.loc["gas boiler steam", "efficiency"] = 0.93
    c.loc["direct electric firing", "capital_cost"] = 70.0
    c.loc["industry grid connection", "capital_cost"] = 20.0
    c.loc["biomass boiler", "pelletizing cost"] = 9.0
    for k, v in {
        "capture_rate": 0.9,
        "heat-input": 0.7,
        "electricity-input": 0.02,
        "compression-electricity-input": 0.08,
    }.items():
        c.loc["cement capture", k] = v
    for fuel, v in {"gas": 0.2, "solid biomass": 0.37, "coal": 0.34, "oil": 0.26}.items():
        c.loc[fuel, "CO2 intensity"] = v
    return c


@pytest.fixture
def network(tmp_path):
    """
    One base-year network with 8.76 TWh/yr (1000 MW) of heat per band and node;
    district-heating air heat pumps with a COP of 3 and 4 in the two hours.
    """
    fuels = {"methane": 5.256, "biomass": 1.752, "coke": 0.876, "naphtha": 0.876}
    demand = pd.DataFrame(
        {f"{b} {f}": v for b in cef.INDUSTRY_HEAT_BANDS for f, v in fuels.items()},
        index=NODES,
    )
    demand.to_csv(tmp_path / "demand.csv")
    n = pypsa.Network()
    n.set_snapshots(pd.date_range("2013", periods=2, freq="h"))
    cop = xr.DataArray(
        [[[[3.0]]] * 2, [[[4.0]]] * 2],
        coords={
            "time": n.snapshots.values,
            "name": NODES,
            "heat_system": ["urban central"],
            "heat_source": ["air"],
        },
        dims=["time", "name", "heat_system", "heat_source"],
    )
    cop.to_netcdf(tmp_path / "cop.nc")
    n.add("Bus", NODES, carrier="AC", location=NODES, country=["AA", "BB"])
    n.add("Bus", NODES + " co2 stored", carrier="co2 stored", location=NODES)
    n.add("Bus", NODES + " H2", carrier="H2", location=NODES)
    for bus, carrier in {
        "EU gas": "gas",
        "EU coal": "coal",
        "EU oil": "oil",
        "EU solid biomass": "solid biomass",
        "co2 atmosphere": "co2",
    }.items():
        n.add("Bus", bus, carrier=carrier, location="EU")
    spatial = SimpleNamespace(
        gas=SimpleNamespace(nodes=["EU gas"]),
        biomass=SimpleNamespace(nodes=["EU solid biomass"]),
        coal=SimpleNamespace(nodes=["EU coal"]),
        oil=SimpleNamespace(nodes=["EU oil"]),
        co2=SimpleNamespace(nodes=NODES + " co2 stored"),
        h2=SimpleNamespace(nodes=NODES + " H2"),
    )
    add_industry_heat(
        n, costs(), tmp_path / "demand.csv", tmp_path / "cop.nc", OPTIONS, spatial
    )
    return n, spatial, tmp_path / "demand.csv"


def test_plants(network):
    n, *_ = network
    assert n.loads.p_set.eq(1000).all() and len(n.loads) == 8
    links = n.links
    assert "heat200-500 industry heat pump" not in links.carrier.values
    # above 500 °C: hydrogen firing (no capture) and electric furnaces
    assert links.bus0["AA0 heat500+ industry hydrogen"] == "AA0 H2"
    assert "heat500+ industry hydrogen CC" not in links.carrier.values
    furnace = links.loc["AA0 heat500+ industry electric furnace"]
    assert furnace.bus0 == "AA0" and furnace.capital_cost == 70 + 20
    assert links.capital_cost["AA0 heat500+ industry hydrogen"] == 100
    # electric plants pay the grid connection per MW electricity, others do not
    assert links.capital_cost["AA0 heat200-500 industry electric boiler"] == 120
    assert links.capital_cost["AA0 heat100-200 industry heat pump"] == 220
    assert links.capital_cost["AA0 heat100-200 industry gas"] == pytest.approx(93)
    assert "heat500+ industry gas CC" in links.carrier.values
    assert links.efficiency["AA0 heat100-200 industry heat pump"] == 2.0
    # below 100 °C: COP profile, capital cost per MW electricity at the mean COP
    assert n.links_t.efficiency["AA0 heat0-100 industry heat pump"].tolist() == [3, 4]
    assert links.capital_cost["AA0 heat0-100 industry heat pump"] == pytest.approx(370)
    # minimum load: 0.8, below 100 °C times lowest / highest COP
    assert links.p_min_pu["AA0 heat0-100 industry heat pump"] == pytest.approx(0.8 * 3 / 4)
    assert links.p_min_pu["AA0 heat0-100 industry gas"] == 0.8
    assert links.p_min_pu["AA0 heat100-200 industry heat pump"] == 0.8
    cc = links.loc["AA0 heat100-200 industry gas CC"]
    assert cc.efficiency2 + cc.efficiency3 == pytest.approx(0.2)
    assert cc.efficiency == pytest.approx(0.93 - 0.2 * 0.7)
    assert cc.efficiency4 == pytest.approx(-0.2 * (0.02 + 0.08))
    beccs = links.loc["AA0 heat100-200 industry solid biomass CC"]
    assert beccs.efficiency2 == -beccs.efficiency3 < 0


def test_existing_plants_cover_the_base_year(network):
    n, spatial, file = network
    add_existing_industry_heat(n, costs(), file, OPTIONS, spatial, 2025)
    old = n.links[~n.links.p_nom_extendable]
    end = old.build_year + old.lifetime
    for year, share in {2025: 1, 2030: 0.8, 2035: 0.6, 2040: 0.4, 2045: 0.2, 2050: 0}.items():
        active = old[(old.build_year <= year) & (end > year)]
        heat = (active.p_nom * active.efficiency).groupby(active.bus1).sum()
        assert heat.reindex(n.loads.bus, fill_value=0).values == pytest.approx(1010 * share)
    assert not n.links.p_nom_extendable.any()  # nothing new in the base year


def test_ets_accounting(network):
    n, spatial, file = network
    add_existing_industry_heat(n, costs(), file, OPTIONS, spatial, 2025)
    vented = n.links[n.links.bus2 == "co2 atmosphere"]
    fossil = vented[vented.efficiency2 > 0]
    assert set(fossil.carrier) <= set(cef.ETS_CO2_PORTS)
    users = set(cef.EFUEL_POOLS["gas"][1]) | set(cef.EFUEL_POOLS["oil"][1])
    assert {c for c in fossil.carrier if not c.endswith("coal")} <= users


def test_capture_is_removal_or_fossil(network):
    n, *_ = network
    cc = n.links[n.links.carrier.str.endswith("CC")]
    bio = cc.carrier.str.contains("biomass")
    assert cef._is_removal(cc).equals(bio)
    assert cef._is_ets1_fossil_capture(cc).equals(~bio)


def multi_period(n):
    n.links["build_year"] = 2030
    n.snapshots = pd.date_range("2013", periods=2, freq="h")
    n.set_investment_periods([2030, 2035])
    return n


def test_transition_limit_and_minimum_load(network, monkeypatch):
    monkeypatch.delenv("INDUSTRY_EARLY_RETIREMENT", raising=False)
    n = multi_period(network[0])
    terms = {(s, p): (a, limit) for s, p, a, limit in industry_transition_terms(n, (0.25, 0.1))}
    a, limit = terms["heat100-200 industry", 2030]
    assert limit == pytest.approx(0.1 * 2000)
    assert not a.index.str.endswith(" gas").any()
    assert a["AA0 heat100-200 industry heat pump"] == 2.0
    assert terms["heat0-100 industry", 2030][0]["AA0 heat0-100 industry heat pump"] == 3.5
    assert terms["heat500+ industry", 2030][0]["AA0 heat500+ industry hydrogen"] == 1.0
    allow_industry_retirement(n)
    for plant, limit in {"heat100-200 industry gas": 0.8, "heat0-100 industry heat pump": 0.6}.items():
        p_min = n.links_t.p_min_pu[f"AA0 {plant}"]
        assert p_min.loc[2030].values == pytest.approx(limit)
        assert p_min.loc[2035].eq(0).all()


def test_mean_cop_of_later_vintages(network):
    """Joined model years fill the COP before the build year with 1."""
    n = multi_period(network[0])
    pump = "AA0 heat0-100 industry heat pump"
    n.links.loc[pump, "build_year"] = 2035
    n.links_t.efficiency.loc[2030, pump] = 1.0
    terms = {(s, p): a for s, p, a, _ in industry_transition_terms(n, (0.25, 0.1))}
    assert terms["heat0-100 industry", 2035][pump] == pytest.approx(3.5)
    a = industrial_bank_coefficients(n)
    profile = _industrial_bank_profile(n, a.index)
    assert (a * profile).loc[2035, pump].values == pytest.approx([3 * 0.2 / 0.93, 4 * 0.2 / 0.93])


def test_heat_pump_limit(network):
    n = multi_period(network[0])
    n.config = {"sector": OPTIONS}
    n.add("Generator", n.buses.index[:2], bus=NODES, p_nom=1e5, marginal_cost=1)
    n.add("Generator", "gas", bus="EU gas", p_nom=1e5, marginal_cost=200)
    n.add("Store", "co2", bus="co2 atmosphere", e_nom=1e9, e_min_pu=-1)
    n.remove("Link", n.links.index[n.links.carrier.str.contains("biomass|CC|boiler")])
    n.optimize.create_model()
    add_industry_heat_pump_limit(n)
    n.optimize.solve_model(solver_name="highs")
    pumps = n.links[n.links.carrier == "heat100-200 industry heat pump"]
    assert (pumps.p_nom_opt * pumps.efficiency).values == pytest.approx(500)


def test_heat_pump_limit_below_100(network):
    """The limit holds in every snapshot at the COP of that hour (3 and 4)."""
    n = multi_period(network[0])
    heat = HEAT | {"heat_pump_max_share_below_100": 0.75}
    n.config = {"sector": OPTIONS | {"industry_heat": heat}}
    n.add("Generator", n.buses.index[:2], bus=NODES, p_nom=1e5, marginal_cost=1)
    n.add("Generator", "gas", bus="EU gas", p_nom=1e5, marginal_cost=200)
    n.add("Store", "co2", bus="co2 atmosphere", e_nom=1e9, e_min_pu=-1)
    n.remove("Link", n.links.index[n.links.carrier.str.contains("biomass|CC|boiler")])
    n.optimize.create_model()
    add_industry_heat_pump_limit(n)
    status, _ = n.optimize.solve_model(solver_name="highs")
    assert status == "ok"
    pumps = n.links[n.links.carrier == "heat0-100 industry heat pump"]
    output = -n.links_t.p1[pumps.index].T.groupby(pumps.bus1).sum().T
    demand = n.get_switchable_as_dense("Load", "p_set")[output.columns]
    assert (output / demand).values == pytest.approx(0.75)


def test_minimum_load_ends_with_the_window(tmp_path, monkeypatch):
    """Rolling windows: a plant built in an earlier window has no minimum load."""
    monkeypatch.delenv("INDUSTRY_EARLY_RETIREMENT", raising=False)
    carrier = "heat100-200 industry gas"

    def grid():
        n = pypsa.Network()
        n.set_snapshots(pd.date_range("2013", periods=2, freq="h"))
        n.add("Bus", ["fuel", "heat"])
        n.add("Line", "line", bus0="fuel", bus1="heat", s_nom=1.0)
        return n

    def add_plant(n, year):
        n.add(
            "Link", f"{carrier}-{year}", bus0="fuel", bus1="heat", carrier=carrier,
            p_nom_extendable=True, p_min_pu=0.8, build_year=year, lifetime=20,
        )  # fmt: skip

    window = grid()
    window.set_investment_periods([2030, 2035])
    add_plant(window, 2030)
    allow_industry_retirement(window)
    window.links["p_nom_opt"] = 1000.0
    window.lines["s_nom_opt"] = 1.0
    window.export_to_netcdf(tmp_path / "window.nc")
    committed_network(tmp_path / "window.nc", 2030, tmp_path / "committed.nc")

    n = grid()
    add_plant(n, 2035)
    add_brownfield(n, pypsa.Network(tmp_path / "committed.nc"), 2035)
    n.set_investment_periods([2035, 2040])
    allow_industry_retirement(n)
    p_min = n.get_switchable_as_dense("Link", "p_min_pu")
    assert p_min[f"{carrier}-2030"].eq(0).all()
    assert p_min[f"{carrier}-2035"].tolist() == [0.8, 0.8, 0, 0]


def test_electric_cracker_in_the_carrier_lists():
    """Fixed costs for the bank's WACC cut, minimum load check of the HVC demand."""
    assert INDUSTRIAL_BANK_FOM["electric steam cracker"] == 0.0
    n = pypsa.Network()
    n.add("Bus", ["naphtha", "HVC"])
    n.add("Load", "HVC", bus="HVC", carrier="HVC", p_set=100.0)
    crackers = pd.Index(["naphtha steam cracker", "electric steam cracker"])
    n.add("Link", crackers, bus0="naphtha", bus1="HVC", carrier=crackers, p_nom=200.0, p_min_pu=0.3)
    limit_fixed_industry_to_min_load(n, crackers, n.loads.p_set, 2030)
    assert (n.links.p_nom * 0.3).sum() == pytest.approx(0.95 * 100)


def test_industrial_bank_pays_heat_plants(network, monkeypatch):
    """Benchmark: the gas plant of the band (0.2 t/MWh gas)."""
    monkeypatch.setenv(
        "INDUSTRIAL_BANK",
        '{"contract_years": 10, "premium_eur_per_t": {"2030": 100.0}, "wacc_cut": 0.02}',
    )
    n = multi_period(network[0])
    old = pd.Index(["old coal", "old solid biomass"])
    n.add(
        "Link", old, bus0=["EU coal", "EU solid biomass"], bus1="AA0 heat100-200 industry",
        bus2="co2 atmosphere", carrier="heat100-200 industry " + old.str[4:],
        efficiency=0.89, efficiency2=[0.34, 0.0], build_year=2020, lifetime=25, p_nom=10.0,
        capital_cost=100.0,
    )  # fmt: skip
    a = industrial_bank_coefficients(n)
    boiler, firing = 0.2 / 0.93, 0.2
    assert a["AA0 heat0-100 industry heat pump"] == pytest.approx(3.5 * boiler)
    assert a["AA0 heat100-200 industry heat pump"] == pytest.approx(2 * boiler)
    assert a["AA0 heat500+ industry electric furnace"] == pytest.approx(firing)
    assert a["AA0 heat500+ industry hydrogen"] == pytest.approx(firing)
    assert a["AA0 heat200-500 industry solid biomass"] == pytest.approx(firing)
    gas_cc = n.links.loc["AA0 heat200-500 industry gas CC"]
    assert a[gas_cc.name] == pytest.approx(firing * gas_cc.efficiency - gas_cc.efficiency2)
    fossil = n.links.carrier[a.index].str.contains("industry (?:gas|coal|oil)$")
    assert (a > 0).all() and not fossil.any()

    # premium and payment per heat delivered in every hour (COP 3 and 4)
    pump = "AA0 heat0-100 industry heat pump"
    before = n.links.marginal_cost[pump]
    add_industrial_bank_premium(n)
    premium = before - n.links_t.marginal_cost[pump].loc[2030]
    assert premium.values == pytest.approx([100 * 3 * boiler, 100 * 4 * boiler])
    n.links_t.p0 = pd.DataFrame({pump: [4e6, 3e6] * 2}, index=n.snapshots)
    avoided = industrial_bank_avoided_mt(n)["2030"]["heat0-100 industry heat pump"]
    assert avoided["2030"] == pytest.approx(24 * boiler)

    cost = n.links.capital_cost.copy()
    lower_industrial_bank_wacc(n, {"costs": {"fill_values": {"discount rate": 0.07}}})
    cheaper = n.links.capital_cost < cost
    assert set(cheaper.index[cheaper]) == set(a.index.difference(old))


def test_distribution_grid_leaves_industrial_heat_pumps(network):
    n, *_ = network
    n.add("Bus", "AA0 heat", carrier="heat", location="AA0")
    n.add("Link", "AA0 air heat pump", bus0="AA0 heat", bus1="AA0", carrier="rural air heat pump")
    c = pd.DataFrame(
        {"efficiency": 1.0, "capital_cost": 1.0, "marginal_cost": 0.0, "lifetime": 40.0},
        index=["electricity distribution grid", "solar-utility"],
    )
    batteries = ["battery storage", "battery inverter", "home battery storage", "home battery inverter"]
    for key in batteries:
        c.loc[key] = [0.95, 1.0, 0.0, 15.0]
    options = {
        "electricity_distribution_grid_cost_factor": 1.0,
        "transmission_efficiency": {"enable": []},
        "marginal_cost_storage": 0.0,
    }
    insert_electricity_distribution_grid(n, c, options, pd.DataFrame(), [])
    assert n.links.bus1["AA0 air heat pump"] == "AA0 low voltage"
    pump = n.links.loc["AA0 heat100-200 industry heat pump"]
    assert pump.bus0 == "AA0" and pump.bus1 == "AA0 heat100-200 industry"


def test_seed_oil_heat_minimum(tmp_path, monkeypatch):
    """The seed's oil boilers burn the Eurostat oil although gas is cheaper."""
    n = pypsa.Network()
    n.set_snapshots(pd.date_range("2025-01-01", periods=2, freq="h"))
    n.snapshot_weightings.loc[:, :] = 4380.0
    n.add("Bus", "AA0", carrier="AC", location="AA0", country="AA")
    n.add("Bus", "AA0 rural heat", carrier="rural heat", location="AA0")
    n.add("Bus", ["EU gas", "EU oil"], carrier=["gas", "oil"], location="EU")
    n.add("Generator", ["gas", "oil"], bus=["EU gas", "EU oil"], p_nom=1e6, marginal_cost=[40, 60])
    n.add("Load", "heat", bus="AA0 rural heat", p_set=100.0)
    for fuel in ["gas", "oil"]:
        n.add("Link", f"AA0 rural {fuel} boiler", bus0=f"EU {fuel}", bus1="AA0 rural heat",
              carrier=f"rural {fuel} boiler", efficiency=0.9, p_nom=1000)
    csv = tmp_path / "oil.csv"
    csv.write_text("# test\ncountry,households_twh,services_twh\nAA,0.2,0.1\nBB,5,5\n")
    monkeypatch.setenv("FIRST_HORIZON_OIL_HEAT", str(csv))
    n.optimize.create_model()
    cef._add_first_horizon_oil_heat(n, 2025)
    status, _ = n.optimize.solve_model(solver_name="highs")
    assert status == "ok"
    oil = n.links_t.p0["AA0 rural oil boiler"] @ n.snapshot_weightings.generators
    assert oil == pytest.approx(0.3e6)
    # a small oil boiler stock caps the minimum at half its full-load fuel use
    n.links.loc["AA0 rural oil boiler", "p_nom"] = 20.0
    n.optimize.create_model()
    cef._add_first_horizon_oil_heat(n, 2025)
    status, _ = n.optimize.solve_model(solver_name="highs")
    assert status == "ok"
    oil = n.links_t.p0["AA0 rural oil boiler"] @ n.snapshot_weightings.generators
    assert oil == pytest.approx(0.5 * 20 * 8760)
