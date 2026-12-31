# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""
Tests of the ETS removal credit in data/custom_extra_functionality.py: with
ETS_SPARSE_EMISSIONS the credit's per-period rows go through per-snapshot
auxiliary variables (short rows for the barrier ordering) and give the same
credit as the dense rows.
"""

import importlib.util
from pathlib import Path

import pandas as pd
import pypsa
import pytest

SPEC = importlib.util.spec_from_file_location(
    "custom_extra_functionality",
    Path(__file__).resolve().parents[1] / "data" / "custom_extra_functionality.py",
)
cef = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cef)

PERIODS = [2040, 2045]
HOURS = 3
N_DAC = 3
LAST_MODEL = {}  # network of the last credit_by_period call, for inspection


def toy_network() -> pypsa.Network:
    """
    One node in DE with fixed flows: DAC removes 10 t/h from the atmosphere
    into storage, SMR CC captures 4 t/h of fossil CO2, 9 t/h are sequestered
    (2045: 20, 4, 15), so the credit is min(DAC, sequestered); the fossil
    CO2 not stored is charged at its source (_fossil_ccu_constraints).
    """
    n = pypsa.Network()
    n.set_snapshots(range(HOURS))
    n.set_investment_periods(PERIODS)
    snapshots = n.snapshots
    for col in n.snapshot_weightings.columns:
        n.snapshot_weightings[col] = 2.0
    for bus, carrier in [
        ("DE0 elec", "AC"),
        ("DE0 gas", "gas"),
        ("DE0 H2", "H2"),
        ("co2 atmosphere", "co2"),
        ("DE0 co2 stored", "co2 stored"),
        ("DE0 co2 sequestered", "co2 sequestered"),
    ]:
        n.add("Bus", bus, carrier=carrier, location="DE0", country="DE")
    n.buses.loc["co2 atmosphere", ["location", "country"]] = ["", ""]
    flows = {
        "DAC": {2040: 10.0, 2045: 20.0},
        "SMR CC": {2040: 4.0, 2045: 4.0},
        "co2 sequestered": {2040: 9.0, 2045: 15.0},
    }

    def fixed(name):
        return pd.Series([flows[name][p] for p, _ in snapshots], index=snapshots)

    for i in range(N_DAC):  # several links: dense rows grow with the link count
        n.add(
            "Link",
            f"DE0 DAC {i}",
            carrier="DAC",
            bus0="DE0 elec",
            bus1="DE0 co2 stored",
            bus2="co2 atmosphere",
            efficiency=1.0,
            efficiency2=-1.0,
            p_nom=100,
        )
        pin(n, f"DE0 DAC {i}", fixed("DAC") / N_DAC)
    n.add(
        "Link",
        "DE0 SMR CC",
        carrier="SMR CC",
        bus0="DE0 gas",
        bus1="DE0 H2",
        bus2="DE0 co2 stored",
        efficiency=0.7,
        efficiency2=1.0,
        p_nom=100,
    )
    n.add(
        "Link",
        "DE0 co2 sequestered",
        carrier="co2 sequestered",
        bus0="DE0 co2 stored",
        bus1="DE0 co2 sequestered",
        efficiency=1.0,
        p_nom=100,
    )
    for name in ["SMR CC", "co2 sequestered"]:
        pin(n, f"DE0 {name}", fixed(name))
    for bus in n.buses.index:
        n.add(
            "Generator",
            f"{bus} source",
            bus=bus,
            p_nom=1e3,
            p_min_pu=-1,
            marginal_cost=1,
        )
    return n


def pin(n: pypsa.Network, link: str, flow: pd.Series) -> None:
    """Fix a link's flow (p_nom 100) through p_min_pu = p_max_pu."""
    n.links_t.p_min_pu[link] = flow / 100
    n.links_t.p_max_pu[link] = flow / 100


def credit_by_period(
    monkeypatch, sparse: bool, periods: list[int] = PERIODS
) -> tuple[dict, dict]:
    monkeypatch.setenv("ETS_CREDIT_REMOVALS", "1")
    monkeypatch.setenv("ETS_CREDIT_REMOVALS_FROM_YEAR", str(periods[0]))
    if sparse:
        monkeypatch.setenv("ETS_SPARSE_EMISSIONS", "1")
    else:
        monkeypatch.delenv("ETS_SPARSE_EMISSIONS", raising=False)
    n = toy_network()
    n.optimize.create_model(multi_investment_periods=True)
    credits = {
        p: cef._removal_credit(
            n, n.snapshots[n.snapshots.get_level_values("period") == p], f"Credit-{p}"
        )
        for p in periods
    }
    # maximise the credits: each reaches its bound
    n.model.objective = n.model.objective - 1e3 * sum(credits.values())
    n.model.solve(solver_name="highs")
    LAST_MODEL["n"] = n
    longest = {
        name: int((con.vars != -1).sum("_term").max())
        for name, con in n.model.constraints.items()
        if name.startswith("Credit-")
    }
    return {p: float(c.solution) for p, c in credits.items()}, longest


def test_sparse_credit_equals_dense(monkeypatch):
    dense, dense_rows = credit_by_period(monkeypatch, sparse=False)
    sparse, sparse_rows = credit_by_period(monkeypatch, sparse=True)
    # 3 snapshots x weight 2: 2040 min(60, 54) = 54, 2045 min(120, 90) = 90
    assert dense == pytest.approx({2040: 54.0, 2045: 90.0})
    assert sparse == pytest.approx(dense)
    # dense rows: one entry per link and snapshot (+ credit); sparse rows: one per
    # snapshot of the auxiliary rate (+ credit), whatever the number of links
    assert dense_rows["Credit-2040-removals"] == 1 + N_DAC * HOURS
    assert sparse_rows["Credit-2040-removals"] == 1 + HOURS


def test_sparse_rates_only_in_credit_periods(monkeypatch):
    # credit from 2045 only: the removal rate exists for the 2045 snapshots,
    # none for 2040 (it would only add rows and columns there); the storage
    # and fossil capture rates cover every period (the fossil CCU charge and
    # the Effort Sharing removals use them there)
    credits, _ = credit_by_period(monkeypatch, sparse=True, periods=[2045])
    assert credits == pytest.approx({2045: 90.0})
    n = LAST_MODEL["n"]
    for name, periods in [
        ("EtsRemovalRate", [2045]),
        ("Co2SequesteredRate", PERIODS),
        ("FossilCaptureRate", PERIODS),
    ]:
        index = n.model[name].indexes["snapshot"].get_level_values("period")
        assert set(index) == set(periods)
        assert len(index) == HOURS * len(periods)


@pytest.mark.parametrize("sense", [1, -1])
@pytest.mark.parametrize(
    "country, charged, credited",
    [("DE", 24.0, {2040: 54.0, 2045: 90.0}), ("GB", 0.0, {2040: 30.0, 2045: 66.0})],
)
def test_fossil_ccu_charge(monkeypatch, country, charged, credited, sense):
    """SMR CC captures 4 t/h x 6 h of fossil CO2 per period. At an ETS1
    installation (DE) the storage backs the credit first (credit =
    sequestered), so the whole capture is charged. Outside the ETS (GB) there
    is no charge, so the storage backs that capture first and the credit is
    smaller. The charge is pushed down (sense 1) and up (sense -1), so both
    bounds bind."""
    monkeypatch.setenv("ETS_CREDIT_REMOVALS", "1")
    monkeypatch.setenv("ETS_CREDIT_REMOVALS_FROM_YEAR", str(PERIODS[0]))
    monkeypatch.delenv("ETS_SPARSE_EMISSIONS", raising=False)
    n = toy_network()
    n.add("Bus", "DE0", carrier="AC", location="DE0", country="DE")
    if country == "GB":
        n.add("Bus", "GB0", carrier="AC", location="GB0", country="GB")
        n.add("Bus", "GB0 gas", carrier="gas", location="GB0", country="GB")
        n.add("Generator", "GB0 gas source", bus="GB0 gas", p_nom=1e3, p_min_pu=-1)
        n.links.loc["DE0 SMR CC", "bus0"] = "GB0 gas"
    n.optimize.create_model(multi_investment_periods=True)
    for p in PERIODS:
        cef._ets_deductions(
            n, n.snapshots[n.snapshots.get_level_values("period") == p], p
        )
    cef._fossil_ccu_constraints(n)
    credit = sum(n.model[f"EtsRemovalCredit-{p}"] for p in PERIODS)
    charge = sum(n.model[f"EtsFossilCcuCharge-{p}"] for p in PERIODS)
    n.model.objective = n.model.objective - 1e3 * credit + sense * 1e2 * charge
    n.model.solve(solver_name="highs")
    got = {p: float(n.model[f"EtsFossilCcuCharge-{p}"].solution) for p in PERIODS}
    assert got == pytest.approx(dict.fromkeys(PERIODS, charged))
    credits = {p: float(n.model[f"EtsRemovalCredit-{p}"].solution) for p in PERIODS}
    assert credits == pytest.approx(credited)


def test_ets_counts_the_uncaptured_emissions_of_every_capture_route():
    """A process emissions carrier in the ETS comes with its capture unit, so
    the uncaptured share and the CO2 of its heat count as well."""
    vents = [
        c for c in cef.ETS_CO2_PORTS if c.endswith(("process emissions", " emission"))
    ]
    assert {"steel emission", "cement emission", "HVC process emissions"} <= set(vents)
    for carrier in vents:
        assert f"{carrier} CC" in cef.ETS_CO2_PORTS, carrier


def test_cement_biogenic_co2_is_a_removal_outside_the_ets():
    """Kiln biomass CO2 on its own bus: venting it is carbon-neutral, storing
    it takes CO2 out of the atmosphere and counts as a removal, and neither
    is in the ETS; the calcination CO2 stays on the cement emission bus."""
    from scripts.prepare_sector_network import separate_cement_biogenic_co2

    n = pypsa.Network()
    for bus, carrier in [
        ("DE0", "AC"),
        ("EU solid biomass", "solid biomass"),
        ("DE0 cement heat", "cement heat"),
        ("DE0 cement emission", "cement emission"),
        ("co2 atmosphere", "co2"),
        ("co2 stored", "co2 stored"),
    ]:
        n.add("Bus", bus, carrier=carrier, location="DE0")
    n.add(
        "Link",
        "DE0 cement heat biomass",
        bus0="EU solid biomass",
        bus1="DE0 cement heat",
        bus2="DE0 cement emission",
        bus3="co2 atmosphere",
        carrier="cement heat biomass",
        efficiency2=0.37,
        efficiency3=-0.37,
    )
    n.add(
        "Link",
        "DE0 cement CC",
        bus0="DE0 cement emission",
        bus1="co2 stored",
        bus2="DE0",
        bus3="co2 atmosphere",
        carrier="cement emission CC",
        efficiency=0.9,
        efficiency2=-0.1,
        efficiency3=0.1,
        capital_cost=100.0,
        lifetime=25.0,
    )
    separate_cement_biogenic_co2(n, {"process_emissions_cc": True})

    links = n.links
    heat = links.loc["DE0 cement heat biomass"]
    assert heat.bus2 == "DE0 cement biogenic emission" and heat.efficiency3 == 0
    vent = links.loc["DE0 cement biogenic emission"]
    assert vent.bus1 == "co2 atmosphere" and vent.efficiency == 0
    cc = links.loc["DE0 cement biogenic CC"]
    assert cc.bus0 == "DE0 cement biogenic emission" and cc.bus1 == "co2 stored"
    assert cc.efficiency3 == pytest.approx(-0.9) and cc.capital_cost == 100.0
    # per MWh of biomass burnt and captured: 0.333 t stored, as much removed
    assert 0.37 * cc.efficiency == pytest.approx(-0.37 * cc.efficiency3)
    assert bool(cef._is_removal(links.loc[["DE0 cement biogenic CC"]]).iloc[0])
    biogenic = [
        "cement heat biomass",
        "cement biogenic emission",
        "cement biogenic emission CC",
    ]
    assert not set(biogenic) & set(cef.ETS_CO2_PORTS)
    assert links.at["DE0 cement CC", "bus0"] == "DE0 cement emission"


def test_cement_biogenic_capture_needs_fossil_capture():
    """One capture plant per kiln: biogenic capture capacity at most the
    fossil capture capacity times the biogenic to process CO2 ratio."""
    from scripts.solve_network import add_cement_biogenic_capture_limit

    n = pypsa.Network()
    for bus, carrier in [
        ("DE0", "AC"),
        ("EU solid biomass", "solid biomass"),
        ("DE0 cement", "cement"),
        ("DE0 cement heat", "cement heat"),
        ("DE0 cement emission", "cement emission"),
        ("DE0 cement biogenic emission", "cement biogenic emission"),
        ("co2 stored", "co2 stored"),
    ]:
        n.add("Bus", bus, carrier=carrier, location="DE0")
    n.add(
        "Link",
        "DE0 cement heat biomass",
        bus0="EU solid biomass",
        bus1="DE0 cement heat",
        bus2="DE0 cement biogenic emission",
        carrier="cement heat biomass",
        efficiency=0.9,
        efficiency2=0.333,
    )
    n.add(
        "Link",
        "DE0 cement kiln",
        bus0="DE0 cement heat",
        bus1="DE0 cement",
        bus3="DE0 cement emission",
        carrier="cement kiln",
        efficiency3=0.5,
    )
    n.add(
        "Link",
        "DE0 cement CC",
        bus0="DE0 cement emission",
        bus1="co2 stored",
        carrier="cement emission CC",
        p_nom=10.0,
    )
    n.add(
        "Link",
        "DE0 cement biogenic CC",
        bus0="DE0 cement biogenic emission",
        bus1="co2 stored",
        carrier="cement biogenic emission CC",
        p_nom_extendable=True,
        capital_cost=1.0,
    )
    n.optimize.create_model()
    add_cement_biogenic_capture_limit(n)

    con = n.model.constraints["CementBiogenicCapture-DE0"]
    assert float(con.rhs) == pytest.approx(10.0 * (0.333 / 0.9) / 0.5)


def test_no_kiln_vintage_is_forced_to_capture():
    """The kiln with the lowest process CO2 sets the biogenic CO2 vented."""
    from scripts.solve_network import _kiln_biogenic_ratio

    n = pypsa.Network()
    n.add("Bus", "heat", carrier="cement heat", location="DE0")
    n.add("Bus", "biomass", carrier="solid biomass", location="DE0")
    n.add(
        "Link",
        "heat",
        bus0="biomass",
        bus1="heat",
        carrier="cement heat biomass",
        efficiency=0.75,
        efficiency2=0.3,
    )
    for year, process in [(2025, 0.6), (2030, 0.4)]:
        n.add(
            "Link",
            f"kiln-{year}",
            bus0="heat",
            carrier="cement kiln",
            efficiency3=process,
        )
    assert _kiln_biogenic_ratio(n)["DE0"] == pytest.approx(0.4 / 0.4)


@pytest.mark.parametrize("multi_period", [False, True])
def test_captured_kilns_capture_their_biogenic_co2(multi_period):
    """Same flue gas: with a price on fossil CO2 only, a kiln with biomass
    heat stores the biogenic CO2 in the same share as the fossil CO2; the
    biogenic CO2 of a kiln without capture can be vented."""
    from scripts.solve_network import add_cement_capture_share

    n = pypsa.Network()
    if multi_period:
        n.set_snapshots(pd.MultiIndex.from_product([[2040, 2045], range(2)]))
        n.investment_periods = [2040, 2045]
    for bus, carrier in [
        ("biomass", "solid biomass"),
        ("DE0 cement", "cement"),
        ("DE0 cement heat", "cement heat"),
        ("DE0 cement emission", "cement emission"),
        ("DE0 cement biogenic emission", "cement biogenic emission"),
        ("co2 atmosphere", "co2"),
        ("co2 stored", "co2 stored"),
    ]:
        n.add("Bus", bus, carrier=carrier, location="DE0")
    n.add("Generator", "biomass", bus="biomass", p_nom=1e3)
    n.add("Load", "cement", bus="DE0 cement", p_set=10.0)
    n.add("Store", "co2 atmosphere", bus="co2 atmosphere", e_nom=1e3, e_min_pu=-1)
    n.add("Store", "co2 stored", bus="co2 stored", e_nom=1e3)
    link = dict(p_nom=1e3)
    n.add(
        "Link",
        "DE0 cement heat biomass",
        bus0="biomass",
        bus1="DE0 cement heat",
        bus2="DE0 cement biogenic emission",
        carrier="cement heat biomass",
        efficiency2=0.3,
        **link,
    )
    n.add(
        "Link",
        "DE0 cement kiln",
        bus0="DE0 cement heat",
        bus1="DE0 cement",
        bus3="DE0 cement emission",
        carrier="cement kiln",
        efficiency3=0.5,
        **link,
    )
    for bus, price in [("cement emission", 100.0), ("cement biogenic emission", 0.0)]:
        n.add(
            "Link",
            f"DE0 {bus}",
            bus0=f"DE0 {bus}",
            bus1="co2 atmosphere",
            carrier=bus,
            marginal_cost=price,
            **link,
        )
        n.add(
            "Link",
            f"DE0 {bus} CC",
            bus0=f"DE0 {bus}",
            bus1="co2 stored",
            carrier=f"{bus} CC",
            marginal_cost=10.0,
            # room for 60 % of the fossil CO2
            p_nom=3.0 if price else 1e3,
        )
    n.optimize(
        solver_name="highs",
        multi_investment_periods=multi_period,
        extra_functionality=lambda n, sns: add_cement_capture_share(n),
    )
    p = n.links_t.p0
    assert p["DE0 cement emission CC"].to_numpy() == pytest.approx(3.0)
    assert p["DE0 cement emission"].to_numpy() == pytest.approx(2.0)
    assert p["DE0 cement biogenic emission CC"].to_numpy() == pytest.approx(1.8)
    assert p["DE0 cement biogenic emission"].to_numpy() == pytest.approx(1.2)
