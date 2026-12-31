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
    with pytest.raises(ValueError, match="baseline with the vintages"):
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
    # EAF 10 Mt/yr, 6 of them built without the bank; shared charge -1 new
    baseline = {"2030": {"EAF": {"2030": 6.0, "2035": 6.0}, "SMR CC": {"2030": 3.0}}}
    bank = ib.Bank({2030: 100.0}, HORIZONS, baseline=baseline)
    routes = {
        "EAF": {2030: 10.0, 2035: 10.0},
        "SMR CC": {2030: 2.0},
        "shared": {2030: -1.0},
    }
    # steel (10-6-1) x 2 periods x 5 years = 30; SMR CC below baseline 0 (2035
    # continues 2 vs 3)
    assert bank.contract_tonnes(2030, routes) == pytest.approx(30.0)
    assert ib.Bank({2030: 100.0}, HORIZONS).contract_tonnes(
        2030, routes
    ) == pytest.approx(100.0 + 20.0 - 10.0)


def test_baseline_nets_routes_of_a_product():
    baseline = {
        "2030": {
            "EAF": {"2030": 2.0},
            "steel emission CC": {"2030": 5.0},
            "shared": {"2030": -1.0},
            "heat100-200 industry heat pump": {"2030": 3.0},
        }
    }
    bank = ib.Bank({2030: 100.0}, HORIZONS, baseline=baseline)
    routes = {
        "EAF": {2030: 7.0},  # 5 more, 4 of them instead of capture
        "steel emission CC": {2030: 1.0},
        "shared": {2030: -1.0},  # as without the bank
        "heat100-200 industry heat pump": {2030: 1.0},
        "heat200-500 industry electric boiler": {2030: 2.0},  # other band
    }
    assert bank.paid_levels(2030, routes) == pytest.approx({2030: 3.0, 2035: 3.0})


def test_baseline_of_the_window_that_looks_ahead():
    baseline = {
        "2030": {"EAF": {"2030": 6.0, "2035": 5.0}},
        "lookahead": {"2030": {"EAF": {"2030": 2.0}}},
    }
    bank = ib.Bank({2030: 100.0}, HORIZONS, baseline=baseline)
    # window 2025-2030, then window 2030-2035
    assert bank.paid_levels(2030, {"EAF": {2030: 7.0}}) == {2030: 5.0, 2035: 5.0}
    assert bank.paid_levels(2030, {"EAF": {2030: 7.0, 2035: 7.0}}) == {
        2030: 1.0,
        2035: 2.0,
    }


def test_settle_low_does_not_overspend_at_a_step():
    search = ib.PremiumSearch(ib.INITIAL_PREMIUM, settle_low=True)
    for _ in range(r.MAX_ITERATIONS):
        payment = search.premium / 100.0 * (0.5 if search.premium < 100.0 else 2.0)
        if search.observe(payment, 1.0, price=80.0):
            break
    else:
        raise AssertionError("not accepted")
    assert payment < 1.0
    assert search.premium == pytest.approx(100.0, rel=0.02)


def test_baseline_lowers_the_maximum_premium():
    bank = ib.Bank({2030: 100.0}, HORIZONS, baseline={"2030": {}})
    bank.start(update=[2030], required=[2030])
    res = {"price_eur_per_t": {2030: 80.0}}  # nothing additional at any premium
    for _ in range(r.MAX_ITERATIONS):
        if bank.observe(res, log=lambda m: None):
            break
    assert bank.last[2030]["accepted"]
    assert bank.premiums[2030] == ib.MAX_PREMIUM_ADDITIONAL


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


def test_hydrogen_use_is_charged_and_clean_hydrogen_earns_it_back():
    from scripts.solve_network import industrial_bank_coefficients

    n = network()
    n.add("Bus", "NH3", carrier="NH3")
    n.add("Bus", "heat500+ industry", carrier="heat500+ industry")
    n.add(
        "Link",
        "H2 DRI reduction",
        carrier="H2 DRI",
        bus0="H2",
        bus1="DRI reduction",
        efficiency=0.476,
        lifetime=np.inf,
    )
    n.add(
        "Link",
        ["Haber-Bosch-2030", "heat hydrogen-2030"],
        carrier=["Haber-Bosch", "heat500+ industry hydrogen"],
        bus0=["AC", "H2"],
        bus1=["NH3", "heat500+ industry"],
        bus2=["H2", ""],
        efficiency=1.0,
        efficiency2=[-4.6, 0.0],
        build_year=2030,
        lifetime=30.0,
    )
    a = industrial_bank_coefficients(n)
    smr = 0.198 / 0.76  # t/MWh of hydrogen
    assert a["H2 DRI reduction"] == pytest.approx(-smr)  # shared step: charge
    # hydrogen from electrolysis: credit and charge cancel, from gas: charge only
    assert a["H2 Electrolysis-2030"] / 0.676 + a["H2 DRI reduction"] == pytest.approx(0)
    assert "Haber-Bosch-2030" not in a.index  # conventional hydrogen use
    assert "heat hydrogen-2030" not in a.index  # not better than gas: no premium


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


def test_wacc_cut_only_for_the_paid_groups(monkeypatch):
    from scripts.solve_network import lower_industrial_bank_wacc

    setting = {
        "contract_years": 10,
        "premium_eur_per_t": {"2030": {"hydrogen": 50.0}},
        "wacc_cut": 0.02,
    }
    monkeypatch.setenv("INDUSTRIAL_BANK", json.dumps(setting))
    n = network()
    n.links.capital_cost = 100.0
    lower_industrial_bank_wacc(n, {"costs": {"fill_values": {"discount rate": 0.07}}})
    assert n.links.capital_cost["SMR CC-2030"] < 100.0
    assert n.links.capital_cost["EAF-2030"] == 100.0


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


def group_bank(monkeypatch, **kwargs):
    monkeypatch.setattr(msr, "BOOSTER_HANDOUT_MT", None)
    return ib.Bank(
        {2030: 400.0},
        HORIZONS,
        rule="handout",
        period_years=r.period_years,
        by_group=True,
        **{
            "baseline": {"2030": {"EAF": {"2030": 5.0, "2035": 5.0}}},
            **kwargs,
        },
    )


def test_premium_by_group_pays_each_group_its_gap(monkeypatch):
    # additional Mt/yr from a gap on: crackers 2 from 40 EUR/t, heat 4 from 90,
    # steel 5 without the bank and 60 more from 140, cement always as in the baseline
    steps = {
        "electric steam cracker": (40.0, 2.0),
        "heat200-500 industry electric boiler": (90.0, 4.0),
        "EAF": (140.0, 60.0),
    }
    bank = group_bank(monkeypatch)
    bank.start(update=[2030, 2035], required=[2030])
    quiet = {"log": lambda m: None}
    solved = []
    for solves in range(1, bank.extra_solves + r.MAX_ITERATIONS + 1):
        setting = json.loads(bank.env((2030, 2035))["INDUSTRIAL_BANK"])
        premium = setting["premium_eur_per_t"]["2030"]
        limits = setting.get("limit_mt", {}).get("2030", {})
        avoided = {"EAF": {"2030": 5.0, "2035": 5.0}}
        for route, (gap, size) in steps.items():
            g = ib.product_group(route)
            paid = premium.get(g, 0.0) if isinstance(premium, dict) else premium
            base = 5.0 if route == "EAF" else 0.0
            if paid >= gap:
                avoided[route] = {
                    t: min(base + size, limits.get(g, {}).get(t, np.inf))
                    for t in ("2030", "2035")
                }
        res = {
            "price_eur_per_t": {2030: 70.0, 2035: 90.0},
            "industrial_bank_avoided_mt": {"2030": avoided},
        }
        bank.issue(res, **quiet)
        solved.append((premium, limits))
        if bank.observe(res, **quiet):
            break
    else:
        raise AssertionError("not accepted")
    last = bank.last[2030]
    # no more than a quarter of a scan step (25 EUR/t) above the gap
    for route, (gap, _) in steps.items():
        assert gap <= last["premium_by_group"][ib.product_group(route)] <= gap + 6.25
    assert last["additional_mt"]["HVC"] == pytest.approx(20.0)
    assert last["additional_mt"]["heat200-500"] == pytest.approx(40.0)
    # steel gets what is left of the 400 Mt, less than its 600 Mt of tonnes
    assert last["handout_mt"] == pytest.approx(400.0, rel=0.01)
    assert 0 < last["additional_mt"]["steel"] < 300
    assert solves <= bank.extra_solves + 3
    # committed: the premiums and limits last solved with, also after a restart
    bank.commit(2030)
    assert (
        bank.premiums[2030],
        json.loads(bank.env((2030, 2035))["INDUSTRIAL_BANK"])["limit_mt"]["2030"],
    ) == solved[-1]
    again = group_bank(
        monkeypatch,
        premiums=json.loads(json.dumps(bank.saved())),
        limits=json.loads(json.dumps(bank.saved_limits())),
    )
    assert again.env((2035, 2040)) == bank.env((2035, 2040))


@pytest.mark.parametrize("gap", [8.0, 20.0, 40.0])  # above the first scan premium
def test_holding_premium_keeps_the_baseline(monkeypatch, gap):
    """Cement is built without the bank (10 Mt/yr), but with it only from a
    premium `gap` on; steel fills the place it leaves."""
    baseline = {"2030": {"cement emission CC": {"2030": 10.0, "2035": 10.0}}}
    bank = group_bank(monkeypatch, baseline=baseline, hold_baseline=True)
    bank.start(update=[2030], required=[2030])
    for solves in range(1, bank.extra_solves + r.MAX_ITERATIONS + 1):
        setting = json.loads(bank.env((2030, 2035))["INDUSTRIAL_BANK"])
        premium = setting["premium_eur_per_t"]["2030"]
        limits = setting.get("limit_mt", {}).get("2030", {})
        paid = (
            (lambda g, p=premium: p.get(g, 0.0))
            if isinstance(premium, dict)
            else (lambda g, p=premium: p)
        )
        held = paid("cement emission CC") >= gap
        steel = 0.0
        if paid("steel") >= 60.0:
            steel = 20.0 if held else 30.0
        avoided = {
            "cement emission CC": dict.fromkeys(("2030", "2035"), 10.0 * held),
            "steel emission CC": {
                t: min(steel, limits.get("steel", {}).get(t, np.inf))
                for t in ("2030", "2035")
            },
        }
        res = {
            "price_eur_per_t": {2030: 60.0, 2035: 90.0},
            "industrial_bank_avoided_mt": {"2030": avoided},
        }
        bank.issue(res, log=lambda m: None)
        if bank.observe(res, log=lambda m: None):
            break
    else:
        raise AssertionError("not accepted")
    last = bank.last[2030]
    hold = last["hold_by_group"]["cement emission CC"]
    assert gap <= hold <= gap + ib.HOLD_STEP
    assert last["held_mt"]["cement emission CC"] == pytest.approx(100.0)
    assert last["additional_mt"]["cement emission CC"] == 0.0
    assert last["additional_mt"]["steel"] == pytest.approx(200.0)
    # both are paid and count against the allowances
    steel = last["premium_by_group"]["steel"]
    assert last["payment_meur"] == pytest.approx(100 * hold + 200 * steel)
    assert last["avoided_contract_mt"] == pytest.approx(300.0)
    assert last["handout_mt"] <= 400.0 * (1 + ib.BUDGET_TOL)
    # committed, and the same payment after a restart
    bank.commit(2030)
    again = group_bank(
        monkeypatch,
        baseline=baseline,
        hold_baseline=True,
        premiums=json.loads(json.dumps(bank.saved())),
        limits=json.loads(json.dumps(bank.saved_limits())),
        holds=json.loads(json.dumps(bank.saved_holds())),
    )
    routes = ib._int_keys({2030: avoided})[2030]
    premium = again.premiums[2030]
    assert again._payments(2030, premium, routes) == pytest.approx(
        {2030: last["payment_meur"] / 10, 2035: last["payment_meur"] / 10}
    )


def test_holding_premium_counts_the_whole_loss():
    """A trial that keeps all but 2 of 25 Mt/yr does not make the group look dear."""
    search = ib.GroupSearch(hold=True)
    search.scan, search.premium = [], {}

    def levels(x):
        return {2030: x, 2035: x}

    base = {"cement": levels(25.0)}
    search.kept_at = {"cement": 50.0}  # from the scan
    assert search._watch({"cement": levels(25.0)}, base)
    search.premium = {"cement": 31.25}
    assert search._watch({"cement": levels(2.0)}, base)
    assert search.lost["cement"][0] == 31.25
    assert search.lost["cement"][2] == levels(25.0)
    search.points = {"steel": {87.5: levels(40.0)}}

    def allowances(p, by):  # at an ETS price of 60 EUR/t
        return ib.PERIOD_LENGTH * p * sum(by.values()) / 60.0

    search.allocate(allowances, total=400.0)
    assert set(search.holds) == {"cement"}
    assert 0 < search.limits["steel"][2030] < 40.0  # what is left


def test_holding_premium_only_if_the_allowances_suffice():
    search = ib.GroupSearch(hold=True)
    levels = {2030: 10.0, 2035: 10.0}
    search.scan, search.premium = [], {}
    search.lost = {"cement": [18.75, 25.0, levels, levels]}  # 25 Mt at 100 EUR/t

    def allowances(p, by):
        return ib.PERIOD_LENGTH * p * sum(by.values()) / 100.0

    search.allocate(allowances, total=30.0)
    assert search.holds == search.premium == {"cement": 25.0}
    search.allocate(allowances, total=20.0)
    assert search.holds == search.premium == {}


def test_uniform_premium_after_a_run_with_premiums_per_group():
    bank = ib.Bank({2030: 400.0}, [2030, 2035], premiums={"2030": {"steel": 50.0}})
    bank.start(update=[2030], required=[2030])
    assert bank.premiums[2030] == bank.searches[2030].premium == ib.INITIAL_PREMIUM


def test_group_with_a_holding_and_a_higher_premium():
    """No additional tonnes below the holding premium; one below the plan's
    premium needs no further solves."""
    search = ib.GroupSearch(hold=True)
    levels = {2030: 10.0, 2035: 10.0}
    search.scan, search.premium = [], {}
    search.lost = {"cement": [25.0, 50.0, levels, levels]}
    search.points = {"cement": {25.0: {2030: 5.0, 2035: 5.0}}}

    def allowances(p, by):
        return ib.PERIOD_LENGTH * p * sum(by.values()) / 100.0

    search.allocate(allowances, total=1000.0)
    assert search.plan == {}  # 25 EUR/t loses the baseline
    assert search.holds == {"cement": 37.5}
    assert not search._settled()
    search.points["cement"][50.0] = levels
    search.allocate(allowances, total=1000.0)
    assert search.premium == {"cement": 50.0}
    assert search._settled()


def test_groups_with_the_fewest_allowances_per_tonne_first():
    search = ib.GroupSearch()

    def levels(x):
        return {2030: x, 2035: x}

    search.points = {
        "HVC": {50.0: levels(1.0)},
        "steel": {100.0: levels(10.0), 200.0: levels(12.0)},  # 700 per tonne more
        "heat200-500": {25.0: levels(0.01), 75.0: levels(4.0)},
    }

    def allowances(p, by):  # at an ETS price of 100 EUR/t
        return ib.PERIOD_LENGTH * p * sum(by.values()) / 100.0

    search.allocate(allowances, total=135.0)
    assert search.premium == {"HVC": 50.0, "steel": 100.0, "heat200-500": 75.0}
    assert search.limits == {}
    search.allocate(allowances, total=85.0)
    assert search.limits == {"steel": pytest.approx(levels(5.0))}


def test_a_small_group_at_the_margin_does_not_keep_the_search_open():
    search = ib.GroupSearch()
    before = {"cement": (25.0, {2030: 43.0}), "lime": (87.5, {2030: 1.2})}
    search.plan = {"cement": (25.0, {2030: 43.4}), "lime": (87.5, {2030: 0.8})}
    assert search._same(before)  # -33 % of lime, 1 % of all tonnes
    search.plan = {"cement": (25.0, {2030: 43.4})}
    assert not search._same(before)  # lime was 3 % of all tonnes
    search.plan = {"cement": (31.25, {2030: 43.0}), "lime": (87.5, {2030: 1.2})}
    assert not search._same(before)
    search.plan = {"cement": (25.0, {2030: 40.0}), "lime": (87.5, {2030: 1.2})}
    assert not search._same(before)


def test_premium_and_limit_by_group_in_the_solve(monkeypatch):
    """Two capture units (one of steel) at 30 EUR/t cost: paid 50 EUR/t for steel
    on at most 4 kt, nothing for cement."""
    from scripts.solve_network import (
        add_industrial_bank_limit,
        add_industrial_bank_premium,
        industrial_bank_avoided_mt,
    )

    n = pypsa.Network()
    n.set_snapshots(range(2))
    n.set_investment_periods([2030])
    n.investment_period_weightings["objective"] = 3.0
    for col in n.snapshot_weightings.columns:
        n.snapshot_weightings[col] = 10.0
    n.add("Bus", "co2", carrier="co2")
    n.add("Bus", "co2 stored", carrier="co2 stored")
    for bus in ("co2", "co2 stored"):
        n.add("Store", bus, bus=bus, e_nom=1e9, e_min_pu=-1)
    for s in ("steel", "cement"):
        n.add("Bus", f"{s} emission", carrier=f"{s} emission")
        n.add("Store", s, bus=f"{s} emission", e_nom=1e9, e_min_pu=-1)
        n.add(
            "Link",
            f"{s} emission CC-2030",
            carrier=f"{s} emission CC",
            bus0=f"{s} emission",
            bus1="co2 stored",
            efficiency=1.0,
            p_nom=1000.0,
            build_year=2030,
            lifetime=30.0,
            marginal_cost=30.0,
        )

    def captured(limit):
        setting = ib.bank_env({"2030": {"steel": 50.0}}, limits=limit)
        monkeypatch.setenv("INDUSTRIAL_BANK", setting["INDUSTRIAL_BANK"])
        m = n.copy()
        add_industrial_bank_premium(m)
        m.optimize.create_model(multi_investment_periods=True)
        add_industrial_bank_limit(m)
        m.optimize.solve_model(solver_name="highs")
        avoided = industrial_bank_avoided_mt(m)["2030"]
        return avoided["steel emission CC"]["2030"], avoided["cement emission CC"][
            "2030"
        ]

    assert captured(None) == pytest.approx((0.02, 0.0))
    assert captured({"2030": {"steel": {"2030": 0.004}}}) == pytest.approx((0.004, 0.0))


@pytest.mark.parametrize("first", [2025, 2030])
def test_baseline_without_a_window_before(tmp_path, monkeypatch, first):
    """--start-2030 has no 2025-2030 window: a baseline without look-ahead."""
    import scripts.solve_network as sn

    (tmp_path / "windows").mkdir()
    for y in range(first, 2035, 5):
        (tmp_path / "windows" / f"window_{y}_{y + 5}.nc").touch()
    monkeypatch.setattr(pypsa, "Network", lambda file: file.name)
    monkeypatch.setattr(
        sn,
        "industrial_bank_avoided_mt",
        lambda name: {"2030": {"EAF": {"2030": float(name[7:11])}}},
    )
    monkeypatch.setattr(ib.os, "environ", {})
    ib.write_baseline(str(tmp_path), str(tmp_path / "b.json"), "myopic", [2030])
    base = json.loads((tmp_path / "b.json").read_text())
    assert base["2030"] == {"EAF": {"2030": 2030.0}}
    ahead = {"2030": {"EAF": {"2030": 2025.0}}} if first == 2025 else {}
    assert base["lookahead"] == ahead


def test_perfect_foresight_driver_with_a_premium_by_group(monkeypatch, tmp_path):
    """The whole PF loop with a stand-in model: the group search finishes, its
    premiums and limits are stored and a restart keeps them."""
    monkeypatch.syspath_prepend(str(r.REPO_ROOT / "cluster"))
    import run_perfect_msr_2060 as pf

    for name in ("REVIEW_2026", "INVESTMENT_BOOSTER", "BOOSTER_HANDOUT_MT"):
        monkeypatch.setattr(msr, name, getattr(msr, name))
    for name in ("LINKED_ETS_COUNTRIES", "LINKED_TRANSPORT"):
        monkeypatch.setattr(r, name, getattr(r, name))
    monkeypatch.setattr(pf.os, "environ", dict(pf.os.environ))
    baseline = tmp_path / "baseline.json"
    baseline.write_text('{"2030": {"EAF": {"2030": 5.0, "2035": 5.0}}}')
    solved = []

    def init(self, args, horizons, label):
        self.rr = r.RollingRun(args, suffix=pf.SUFFIX)
        self.rr.results = tmp_path
        self.rr.prepare = lambda: None
        self.rr.seed = lambda: None
        self.horizons = horizons

    def solve(self, overlay, supply_real, bank_real, keep_as, extra_env=None):
        bank = json.loads(extra_env["INDUSTRIAL_BANK"])
        premium = bank["premium_eur_per_t"]["2030"]
        solved.append(bank)
        if isinstance(premium, dict):
            premium = premium.get("steel", 0.0)
        limit = bank.get("limit_mt", {}).get("2030", {}).get("steel", {})
        # 65 Mt/yr of steel from 140 EUR/t on, more than 400 Mt of allowances pay
        steel = min(65.0, limit.get("2030", 65.0)) if premium >= 140 else 5.0
        net = {p: max(900.0 - 30.0 * (p - 2030), 0.0) for p in self.horizons}
        return {
            "net_model_mt": net | {2030: 905.0 - steel},
            "linked_model_mt": dict.fromkeys(self.horizons, 0.0),
            "price_eur_per_t": {p: 70.0 + 5 * (p - 2030) for p in self.horizons},
            "bank_model_mt": dict.fromkeys(self.horizons),
            "industrial_bank_avoided_mt": {
                "2030": {"EAF": dict.fromkeys(("2030", "2035"), steel)}
            },
        }

    monkeypatch.setattr(pf.PerfectRun, "__init__", init)
    monkeypatch.setattr(pf.PerfectRun, "solve", solve)
    monkeypatch.setattr(pf.PerfectRun, "overlay", lambda self, seed, tol: None)
    config = [f"config/config.{c}.yaml" for c in ("ets_eur28", "fuelsupply")]
    argv = [
        "pf",
        "--no-tunnel",
        "--configfile",
        *(str(r.REPO_ROOT / c) for c in config),
    ]
    argv += ["--ets-transport", "--uk-linked", "--ets-review", "--start-2030"]
    argv += ["--investment-booster", "--industrial-bank-baseline", str(baseline)]
    argv += ["--industrial-bank-premium-by-group"]
    monkeypatch.setattr("sys.argv", [*argv, "--skip-final"])
    pf.main()
    state = json.loads((tmp_path / "pfmsr_state.json").read_text())
    assert state["converged"]
    assert len(solved) > len(ib.SCAN_PREMIUMS) + ib.REFINE_SOLVES
    premium = state["industrial_bank_premium"]["2030"]["steel"]
    assert 140 <= premium <= 150
    assert 0 < state["industrial_bank_limit_mt"]["2030"]["steel"]["2030"] < 60
    assert sum(state["booster_handout_mt"]["2030"].values()) <= 400.0 + 1e-6
    # the final solve of a resumed run: at the stored premiums and limits
    monkeypatch.setattr("sys.argv", argv)
    pf.main()
    assert solved[-1] == solved[-2]
    assert json.loads((tmp_path / "pfmsr_state.json").read_text())["final_done"]
