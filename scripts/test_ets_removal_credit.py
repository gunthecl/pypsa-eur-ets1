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
    (2045: 20, 4, 15), so the credit is min(DAC, sequestered - fossil).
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
    # 3 snapshots x weight 2: 2040 min(60, 54 - 24) = 30, 2045 min(120, 90 - 24) = 66
    assert dense == pytest.approx({2040: 30.0, 2045: 66.0})
    assert sparse == pytest.approx(dense)
    # dense rows: one entry per link and snapshot (+ credit); sparse rows: one per
    # snapshot of the auxiliary rate (+ credit), whatever the number of links
    assert dense_rows["Credit-2040-removals"] == 1 + N_DAC * HOURS
    assert sparse_rows["Credit-2040-removals"] == 1 + HOURS


def test_sparse_rates_only_in_credit_periods(monkeypatch):
    # credit from 2045 only: the auxiliary rates exist for the 2045 snapshots,
    # none for 2040 (they would only add rows and columns there)
    credits, _ = credit_by_period(monkeypatch, sparse=True, periods=[2045])
    assert credits == pytest.approx({2045: 66.0})
    n = LAST_MODEL["n"]
    for name in ["EtsRemovalRate", "Co2SequesteredRate", "FossilCaptureRate"]:
        periods = n.model[name].indexes["snapshot"].get_level_values("period")
        assert set(periods) == {2045}
        assert len(periods) == HOURS


def test_ets_counts_the_uncaptured_emissions_of_every_capture_route():
    """A process emissions carrier in the ETS comes with its capture unit, so
    the uncaptured share and the CO2 of its heat count as well."""
    vents = [c for c in cef.ETS_CO2_PORTS if c.endswith("process emissions")]
    assert "steel process emissions" in vents
    for carrier in vents:
        assert cef.ETS_CO2_PORTS.get(f"{carrier} CC") == ("bus1", "efficiency"), carrier
