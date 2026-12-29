"""Process emissions capture in the industry transition limit (INDUSTRY_TRANSITION_PROCESS_CC)."""

import pandas as pd
import pypsa
import pytest

from scripts.solve_network import (
    INDUSTRY_TRANSITION_ROUTES,
    industry_transition_routes,
    industry_transition_terms,
)


def network(p_set: float = -10.0) -> pypsa.Network:
    n = pypsa.Network()
    n.set_snapshots(pd.MultiIndex.from_product([[2030, 2035], [0, 1]]))
    n.set_investment_periods([2030, 2035])
    n.add(
        "Bus", ["DE0 0 ferroalloys process emissions", "co2 atmosphere", "co2 stored"]
    )
    n.add(
        "Load",
        "DE0 0 ferroalloys process emissions",
        bus="DE0 0 ferroalloys process emissions",
        carrier="ferroalloys process emissions",
        p_set=p_set,
    )
    n.add(
        "Link",
        [
            "DE0 0 ferroalloys process emissions CC-2030",
            "DE0 0 ferroalloys process emissions CC-2035",
        ],
        bus0="DE0 0 ferroalloys process emissions",
        bus1="co2 atmosphere",
        bus2="co2 stored",
        carrier="ferroalloys process emissions CC",
        efficiency=0.1,
        efficiency2=0.9,
        p_nom_extendable=True,
        build_year=[2030, 2035],
        lifetime=25,
    )
    return n


def test_process_capture_limited_by_its_emissions(monkeypatch):
    monkeypatch.setenv("INDUSTRY_TRANSITION_PROCESS_CC", "1")
    terms = {
        (s, p): (a, limit)
        for s, p, a, limit in industry_transition_terms(network(), (0.25, 0.10))
    }
    a, limit = terms[("ferroalloys process emissions", 2030)]
    assert list(a.index) == ["DE0 0 ferroalloys process emissions CC-2030"]
    assert a.iloc[0] == 1.0
    assert limit == pytest.approx(1.0)  # 10 % of 10 t/h in 2030
    assert terms[("ferroalloys process emissions", 2035)][1] == pytest.approx(2.5)


def test_process_capture_size_is_the_weighted_mean_emissions(monkeypatch):
    monkeypatch.setenv("INDUSTRY_TRANSITION_PROCESS_CC", "1")
    n = network()
    n.loads_t.p_set["DE0 0 ferroalloys process emissions"] = [
        -10.0,
        -20.0,
        -10.0,
        -10.0,
    ]
    n.snapshot_weightings.loc[(2030, 1), "generators"] = 3.0
    terms = {
        (s, p): limit for s, p, _, limit in industry_transition_terms(n, (0.25, 0.10))
    }
    # (10 * 1 + 20 * 3) / 4 = 17.5 t/h, 10 % in 2030
    assert terms[("ferroalloys process emissions", 2030)] == pytest.approx(1.75)


def test_process_capture_without_emissions_not_limited(monkeypatch):
    monkeypatch.setenv("INDUSTRY_TRANSITION_PROCESS_CC", "1")
    assert industry_transition_terms(network(p_set=0.0), (0.25, 0.10)) == []


def test_process_capture_not_limited_without_the_option(monkeypatch):
    monkeypatch.delenv("INDUSTRY_TRANSITION_PROCESS_CC", raising=False)
    assert industry_transition_terms(network(), (0.25, 0.10)) == []


def test_existing_routes_unchanged_by_the_option(monkeypatch):
    monkeypatch.delenv("INDUSTRY_TRANSITION_PROCESS_CC", raising=False)
    assert industry_transition_routes() is INDUSTRY_TRANSITION_ROUTES
    monkeypatch.setenv("INDUSTRY_TRANSITION_PROCESS_CC", "1")
    routes = industry_transition_routes()
    assert list(routes)[: len(INDUSTRY_TRANSITION_ROUTES)] == list(
        INDUSTRY_TRANSITION_ROUTES
    )
    assert all(routes[k] == v for k, v in INDUSTRY_TRANSITION_ROUTES.items())
