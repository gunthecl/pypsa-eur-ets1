# SPDX-FileCopyrightText: : 2023- The PyPSA-Eur Authors
#
# SPDX-License-Identifier: MIT
"""
Tests of the Industrial Decarbonisation Bank: volumes per vintage, the
premium search and the payment test (scripts/industrial_bank.py), and the
avoided emissions of the industry links (scripts/solve_network.py).

    pixi run python -m pytest scripts/test_industrial_bank.py -q
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pypsa
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import industrial_bank as ib  # noqa: E402
import msr_simulation as msr  # noqa: E402
import run_rolling_msr as r  # noqa: E402

HORIZONS = [2025, 2030, 2035, 2040, 2045, 2050]


def test_volumes_by_vintage():
    assert ib.volumes_by_vintage(False, False, HORIZONS, r.period_years) == {}
    # booster 2028-2030 all in the 2030 period (2028-2032)
    assert ib.volumes_by_vintage(
        True, False, HORIZONS, r.period_years
    ) == pytest.approx({2030: 400.0})
    # contracts for difference 2031-2040: 2031-32 -> 2030, 2033-37 -> 2035, 2038-40 -> 2040
    both = ib.volumes_by_vintage(True, True, HORIZONS, r.period_years)
    assert both == pytest.approx({2030: 480.0, 2035: 200.0, 2040: 120.0})


def test_contract_periods():
    assert ib.contract_periods(2030, HORIZONS) == [2030, 2035]
    assert ib.contract_periods(2045, HORIZONS) == [2045, 2050]


def search_premium(payment, budget, start=ib.INITIAL_PREMIUM):
    """Premium accepted within the solves the drivers allow; payment(premium),
    budget(solve)."""
    search = ib.PremiumSearch(start)
    for k in range(r.MAX_ITERATIONS):
        if search.observe(payment(search.premium), budget(k), price=80.0):
            return search.premium
    raise AssertionError("not accepted")


@pytest.mark.parametrize("budget", [1.0, 30.0, 400.0])
def test_premium_search_meets_budget(budget):
    def payment(p):  # premium x avoided, avoided rising with the premium
        return p * 0.5 * p**0.5

    premium = search_premium(payment, lambda k: budget)
    assert payment(premium) / budget == pytest.approx(1.0, abs=ib.BUDGET_TOL)


def test_premium_search_stops_when_budget_cannot_be_spent():
    assert search_premium(lambda p: 0.0, lambda k: 1.0) == ib.MAX_PREMIUM


@pytest.mark.parametrize(
    "below, above", [(0.5, 2.0), (0.9, 3.0), (0.7, 5.0), (0.94, 10.0)]
)
def test_premium_search_accepts_a_step_in_the_payment(below, above):
    # the tonnes paid jump at 100 EUR/t, the payment jumps over the budget there
    premium = search_premium(
        lambda p: p / 100.0 * (below if p < 100.0 else above), lambda k: 1.0
    )
    assert premium == pytest.approx(100.0, rel=0.02)


@pytest.mark.parametrize("factor", [0.5, 0.7, 0.85, 1.2, 1.5, 2.0])
@pytest.mark.parametrize("change", [1, 2, 3, 4, 5])
def test_premium_search_follows_a_moving_budget(factor, change):
    # the budget moves with the ETS price between the solves; a smooth
    # payment must not be accepted away from the current budget
    def payment(p):
        return p**1.5

    def budget(k):
        return 1000.0 * (factor if k >= change else 1.0)

    search, accepted = ib.PremiumSearch(ib.INITIAL_PREMIUM), False
    for k in range(r.MAX_ITERATIONS):
        ratio = payment(search.premium) / budget(k)
        accepted = search.observe(payment(search.premium), budget(k), price=budget(k))
        if accepted:
            assert ratio == pytest.approx(1.0, abs=ib.BUDGET_TOL)
    assert accepted


@pytest.mark.parametrize("prices", [[30, 34, 50, 57, 59, 69, 67], [80, 70, 60, 55, 50]])
def test_premium_search_when_the_projects_follow_the_price(prices):
    # 80 Mt; more projects pay off at a higher ETS price, so a premium too low at
    # one price can be too high at the next
    def tonnes(premium, price):
        return 10.0 * 50.0 / (1.0 + np.exp((110.0 - price - premium) / 4.0))

    search, accepted = ib.PremiumSearch(ib.INITIAL_PREMIUM), False
    for k in range(r.MAX_ITERATIONS):
        price = prices[min(k, len(prices) - 1)]
        payment, budget = search.premium * tonnes(search.premium, price), 80.0 * price
        accepted = search.observe(payment, budget, price)
        if accepted:
            break
    assert accepted
    assert payment / budget == pytest.approx(1.0, abs=0.1)


def test_premium_search_ends_at_a_step_that_moves_the_price():
    # the projects that jump in at 100 EUR/t lower the ETS price
    search = ib.PremiumSearch(ib.INITIAL_PREMIUM)
    for _ in range(r.MAX_ITERATIONS):
        above = search.premium >= 100.0
        price = 72.0 if above else 80.0
        if search.observe(
            search.premium * 64.0 * (2.0 if above else 0.5), 64.0 * price, price
        ):
            break
    else:
        raise AssertionError("not accepted")
    assert search.premium == pytest.approx(100.0, rel=0.02)


def test_bank_payment_with_look_ahead():
    bank = ib.Bank({2030: 100.0, 2035: 50.0}, HORIZONS)
    bank.start(update=[2030, 2035], required=[2030])
    # 2030 vintage: 1 Mt/yr in 2030 and 2035 -> 10 Mt over the contract;
    # 2035 vintage (look-ahead, only 2035 solved): 2 Mt/yr continued -> 20 Mt
    res = {
        "price_eur_per_t": {2030: 25.0, 2035: 40.0},
        "industrial_bank_avoided_mt": {
            "2030": {"EAF": {"2030": 1.0, "2035": 1.0}},
            "2035": {"EAF": {"2035": 1.5}, "SMR CC": {"2035": 0.5}},
        },
    }
    assert bank.observe(res, log=lambda m: None) is False  # 50 x 10 = 500 < 2500
    assert bank.last[2030]["payment_meur"] == pytest.approx(500.0)
    assert bank.last[2030]["budget_meur"] == pytest.approx(2500.0)
    assert bank.last[2035]["payment_meur"] == pytest.approx(1000.0)
    assert bank.premiums[2030] == pytest.approx(200.0)  # step of 4 at most
    # only the contracts covering the solved periods go to the solve
    assert set(
        json.loads(bank.env((2025, 2030))["INDUSTRIAL_BANK"])["premium_eur_per_t"]
    ) == {"2030"}


@pytest.mark.parametrize("prices", [{}, {2030: None}, {"2030": 80.0}])
def test_missing_price_is_an_error(prices):
    # a price of 0 instead would give a budget of 0 and accept any premium
    bank = ib.Bank({2030: 100.0}, HORIZONS)
    bank.start(update=[2030], required=[2030])
    with pytest.raises(ValueError, match="no ETS price for vintage 2030"):
        bank.observe({"price_eur_per_t": prices}, log=lambda m: None)


def test_baseline_without_a_vintage_is_an_error():
    with pytest.raises(ValueError, match="without the vintages"):
        ib.Bank({2030: 100.0, 2035: 50.0}, HORIZONS, baseline={"2030": {}})


def allowance_bank(avoided_per_yr, price):
    """Allowance rule, one vintage of 100 Mt; avoided(premium) in Mt/yr."""
    bank = ib.Bank({2030: 100.0}, HORIZONS, rule="allowance")
    bank.start(update=[2030], required=[2030])
    for _ in range(40):
        p = bank.searches[2030].premium
        a = avoided_per_yr(p)
        res = {
            "price_eur_per_t": {2030: price},
            "industrial_bank_avoided_mt": {"2030": {"EAF": {"2030": a, "2035": a}}},
        }
        if bank.observe(res, log=lambda m: None):
            return bank.last[2030]
    raise AssertionError("not accepted")


def test_allowance_rule_premium_is_price_when_allowances_suffice():
    # 2 Mt/yr x 10 years = 20 Mt < 100 Mt even at the price
    last = allowance_bank(lambda p: 2.0 * p / 80.0, price=80.0)
    assert last["premium_eur_per_t"] == pytest.approx(80.0, rel=ib.BUDGET_TOL)
    assert last["avoided_contract_mt"] < 100.0


def test_allowance_rule_caps_tonnes_at_allowances():
    # avoided rises with the premium: 10 Mt/yr (100 Mt) at 40 EUR/t < price 80
    last = allowance_bank(lambda p: 10.0 * (p / 40.0) ** 0.5, price=80.0)
    assert last["avoided_contract_mt"] == pytest.approx(100.0, rel=ib.BUDGET_TOL)
    assert last["premium_eur_per_t"] < 80.0


def test_allowance_rule_minimum_premium():
    # 50 Mt/yr avoided without any support: allowances exceeded at any premium
    last = allowance_bank(lambda p: 50.0, price=80.0)
    assert last["premium_eur_per_t"] == pytest.approx(ib.MIN_PREMIUM)


def test_baseline_pays_additional_tonnes_only():
    # EAF 10 Mt/yr, 6 of them built without the bank; shared charge -1 not baselined
    baseline = {"2030": {"EAF": {"2030": 6.0, "2035": 6.0}, "SMR CC": {"2030": 3.0}}}
    bank = ib.Bank({2030: 100.0}, HORIZONS, baseline=baseline)
    routes = {
        "EAF": {2030: 10.0, 2035: 10.0},
        "SMR CC": {2030: 2.0},
        "shared": {2030: -1.0},
    }
    # EAF (10-6) x 2 periods x 5 years = 40; SMR CC below baseline 0 (2035
    # continues 2 vs 3); shared -1 x 5 years x 2 periods (continued) = -10
    assert bank.contract_tonnes(2030, routes) == pytest.approx(40.0 - 10.0)
    assert ib.Bank({2030: 100.0}, HORIZONS).contract_tonnes(
        2030, routes
    ) == pytest.approx(100.0 + 20.0 - 10.0)


def network():
    """One node: BOF and EAF steel, gas DRI reduction agent, SMR and SMR CC,
    steel emissions with capture; build year 2030."""
    n = pypsa.Network()
    n.set_snapshots(
        pd.MultiIndex.from_product([[2030], [0]], names=["period", "timestep"])
    )
    n.investment_periods = [2030]
    for bus in [
        "iron",
        "steel",
        "hbi",
        "gas",
        "AC",
        "co2",
        "co2 stored",
        "H2",
        "methanol",
        "coal",
    ]:
        n.add("Bus", bus, carrier=bus)
    n.add("Bus", "DRI reduction", carrier="DRI reduction agent")
    n.add("Bus", "BOF emission", carrier="steel emission")
    kw = dict(build_year=2030, lifetime=30.0, p_nom=1.0)
    n.add(
        "Link",
        "BOF-2030",
        carrier="BOF",
        bus0="iron",
        bus1="steel",
        efficiency=0.65,
        bus2="coal",
        efficiency2=-3.47,
        bus3="BOF emission",
        efficiency3=1.14,
        **kw,
    )
    n.add(
        "Link",
        "EAF-2030",
        carrier="EAF",
        bus0="AC",
        bus1="steel",
        efficiency=1.56,
        bus2="hbi",
        efficiency2=-1.56,
        **kw,
    )
    n.add(
        "Link",
        "DRI-2030",
        carrier="DRI",
        bus0="iron",
        bus1="hbi",
        efficiency=0.629,
        bus2="DRI reduction",
        efficiency2=-1.0,
        **kw,
    )
    n.add(
        "Link",
        "gas DRI reduction",
        carrier="gas DRI",
        bus0="gas",
        bus1="DRI reduction",
        efficiency=0.36,
        bus2="BOF emission",
        efficiency2=0.198,
        build_year=0,
        lifetime=np.inf,
        p_nom=1.0,
    )
    n.add(
        "Link",
        "SMR-2030",
        carrier="SMR",
        bus0="gas",
        bus1="H2",
        efficiency=0.76,
        bus2="co2",
        efficiency2=0.198,
        **kw,
    )
    n.add(
        "Link",
        "SMR CC-2030",
        carrier="SMR CC",
        bus0="gas",
        bus1="H2",
        efficiency=0.69,
        bus2="co2",
        efficiency2=0.0198,
        bus3="co2 stored",
        efficiency3=0.178,
        **kw,
    )
    n.add(
        "Link",
        "steel emission CC-2030",
        carrier="steel emission CC",
        bus0="BOF emission",
        bus1="co2",
        efficiency=0.05,
        bus2="co2 stored",
        efficiency2=0.95,
        **kw,
    )
    n.add(
        "Link",
        "H2 Electrolysis-2030",
        carrier="H2 Electrolysis",
        bus0="AC",
        bus1="H2",
        efficiency=0.676,
        **kw,
    )
    return n


def test_avoided_emissions_coefficients():
    from scripts.solve_network import industrial_bank_coefficients

    a = industrial_bank_coefficients(network())
    steel = 1.14 / 0.65
    assert "BOF-2030" not in a.index and "SMR-2030" not in a.index  # conventional: 0
    assert "DRI-2030" not in a.index
    assert a["H2 Electrolysis-2030"] == pytest.approx(0.676 * 0.198 / 0.76)
    assert a["EAF-2030"] == pytest.approx(steel * 1.56)
    assert a["gas DRI reduction"] == pytest.approx(-0.198)  # shared step: charge
    assert a["SMR CC-2030"] == pytest.approx(0.198 / 0.76 * 0.69 - 0.0198)
    assert a["steel emission CC-2030"] == pytest.approx(0.95)


def test_premium_in_marginal_cost_and_avoided(monkeypatch):
    from scripts.solve_network import (
        add_industrial_bank_premium,
        industrial_bank_avoided_mt,
    )

    monkeypatch.setenv(
        "INDUSTRIAL_BANK",
        json.dumps({"contract_years": 10, "premium_eur_per_t": {"2030": 100.0}}),
    )
    n = network()
    add_industrial_bank_premium(n)
    mc = n.links_t.marginal_cost.iloc[0]
    assert mc["EAF-2030"] == pytest.approx(-100.0 * 1.14 / 0.65 * 1.56)
    assert mc["gas DRI reduction"] == pytest.approx(100.0 * 0.198)  # charged
    assert "BOF-2030" not in mc.index
    # one representative hour weighted as a year: EAF 1 MW, reduction agent from gas 2 MW
    n.snapshot_weightings.loc[:, :] = 8760.0
    n.links_t.p0 = pd.DataFrame(
        {"EAF-2030": [1.0], "gas DRI reduction": [2.0]}, index=n.snapshots
    )
    avoided = industrial_bank_avoided_mt(n)["2030"]
    assert avoided["EAF"]["2030"] == pytest.approx(8760 * 1.14 / 0.65 * 1.56 / 1e6)
    assert avoided["shared"]["2030"] == pytest.approx(-8760 * 2 * 0.198 / 1e6)


@pytest.mark.parametrize(
    "carrier, avoided", [("steel emission CC", 0.95), ("EAF", 1.14 / 0.65 * 1.56)]
)
def test_replacing_a_standing_plant_earns_nothing(monkeypatch, carrier, avoided):
    from scripts.solve_network import (
        add_industrial_bank_premium,
        industrial_bank_avoided_mt,
    )

    def premiums(p2035, extendable=False):
        setting = {
            "contract_years": 10,
            "premium_eur_per_t": {"2035": p2035, "2040": 40.0},
        }
        monkeypatch.setenv("INDUSTRIAL_BANK", json.dumps(setting))
        n = network()
        n.set_snapshots(
            pd.MultiIndex.from_product([[2040], [0]], names=["period", "timestep"])
        )
        n.investment_periods = [2040]
        for year in (2035, 2040):
            link = n.links.loc[f"{carrier}-2030"].dropna().to_dict() | {
                "build_year": year
            }
            n.add("Link", f"{carrier}-{year}", **link)
        n.links["p_nom_extendable"] = extendable
        add_industrial_bank_premium(n)
        links = [f"{carrier}-{y}" for y in (2030, 2035, 2040)]
        n.links_t.p0 = pd.DataFrame(1e6, index=n.snapshots, columns=links)
        paid = industrial_bank_avoided_mt(n)
        assert {v: routes[carrier]["2040"] for v, routes in paid.items()} == (
            pytest.approx({"2035": avoided, "2040": avoided})  # 2030 not paid
        )
        mc = n.links_t.marginal_cost.iloc[0]
        return [-mc.get(link, 0.0) / avoided for link in links]

    assert premiums(20.0) == pytest.approx([40.0, 40.0, 40.0])
    assert premiums(60.0) == pytest.approx(
        [60.0, 60.0, 40.0]
    )  # own premium kept if higher
    assert premiums(20.0, extendable=True) == pytest.approx([0.0, 20.0, 40.0])


def test_wacc_cut_lowers_the_annuity_of_supported_plants(monkeypatch):
    from pypsa.costs import annuity
    from scripts.solve_network import lower_industrial_bank_wacc

    def costs(cut, vintage="2030"):
        monkeypatch.setenv(
            "INDUSTRIAL_BANK", ib.bank_env({vintage: 50.0}, cut)["INDUSTRIAL_BANK"]
        )
        n = network()
        n.links.capital_cost = 100.0
        lower_industrial_bank_wacc(
            n, {"costs": {"fill_values": {"discount rate": 0.07}}}
        )
        return n.links.capital_cost

    assert (costs(0.0) == 100.0).all()
    assert (costs(0.02, vintage="2035") == 100.0).all()  # no plants of that vintage
    cost = costs(0.02)
    for link, fom in {
        "EAF-2030": 0.30,
        "SMR CC-2030": 0.05,
        "steel emission CC-2030": 0.03,
    }.items():
        expected = (annuity(0.05, 30.0) + fom) / (annuity(0.07, 30.0) + fom)
        assert cost[link] == pytest.approx(100.0 * expected)
    for link in ["BOF-2030", "SMR-2030", "DRI-2030", "gas DRI reduction"]:
        assert cost[link] == 100.0


def test_volumes_outside_the_model_years_are_reported():
    with pytest.raises(ValueError, match="outside the model years"):
        ib.volumes_by_vintage(True, False, [2025], r.period_years)


def test_only_plants_in_the_eu_and_norway_are_paid():
    from scripts.solve_network import industrial_bank_coefficients

    n = network()
    n.buses["location"] = ""
    n.buses["country"] = ""
    for node, country in [("GB0 0", "GB"), ("NO0 0", "NO")]:
        n.add("Bus", node, carrier="AC", location=node, country=country)
    n.links.loc["EAF-2030", "bus0"] = "GB0 0"
    n.links.loc["H2 Electrolysis-2030", "bus0"] = "NO0 0"
    a = industrial_bank_coefficients(n)
    assert "EAF-2030" not in a.index
    assert "H2 Electrolysis-2030" in a.index
    assert "SMR CC-2030" in a.index  # no country: kept


def handout_result(prices, levels):
    return {
        "price_eur_per_t": prices,
        "industrial_bank_avoided_mt": {"2030": {"EAF": levels}},
    }


def test_handout_rule(monkeypatch):
    monkeypatch.setattr(msr, "BOOSTER_HANDOUT_MT", None)
    monkeypatch.setattr(msr, "INVESTMENT_BOOSTER", True)
    bank = ib.Bank({2030: 400.0}, HORIZONS, rule="handout", period_years=r.period_years)
    # first guess: 400 Mt spread over 2028-2037
    assert msr.BOOSTER_HANDOUT_MT == pytest.approx(
        dict.fromkeys(ib.HANDOUT_YEARS, 40.0)
    )
    assert msr.extra_supply_mt(2030) == pytest.approx(40.0)
    bank.start(update=[2030], required=[2030])
    # window 2025-2030: 40 Mt/yr avoided in 2030, continued in 2035 at the 2030 price
    res = handout_result({2025: 50.0, 2030: 100.0}, {"2030": 40.0})
    bank.issue(res, log=lambda m: None)  # premium 50: 20 allowances per year
    assert msr.extra_supply_mt(2033) == pytest.approx(20.0)
    assert bank.observe(res, log=lambda m: None) is False  # 200 of 400 Mt
    assert bank.last[2030]["handout_mt"] == pytest.approx(200.0)
    assert bank.premiums[2030] == pytest.approx(100.0)
    bank.issue(res, log=lambda m: None)
    assert bank.observe(res, log=lambda m: None) is True
    assert sum(msr.BOOSTER_HANDOUT_MT.values()) == pytest.approx(400.0)
    bank.commit(2030)
    # window 2035-2040: the 2035 price halved -> twice the allowances per tonne;
    # 2028-2032 kept, the rest capped at the 400 Mt, the latest years cut first
    bank.start(update=[2035, 2040], required=[2035])
    bank.issue(
        handout_result({2035: 50.0, 2040: 60.0}, {"2035": 40.0}), log=lambda m: None
    )
    by_year = msr.BOOSTER_HANDOUT_MT
    assert [by_year[y] for y in range(2028, 2033)] == pytest.approx([40.0] * 5)
    assert [by_year[y] for y in range(2033, 2038)] == pytest.approx(
        [80.0, 80.0, 40.0, 0.0, 0.0]
    )
    assert bank.saved_handouts()["2030"]["2033"] == pytest.approx(80.0)
