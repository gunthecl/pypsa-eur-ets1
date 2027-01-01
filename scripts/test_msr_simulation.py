# SPDX-FileCopyrightText: : 2023- The PyPSA-Eur Authors
#
# SPDX-License-Identifier: MIT
"""
Tests of the MSR rules in msr_simulation.py against published Commission
figures and the legal text (Decision 2015/1814 as amended).

    pixi run python -m pytest scripts/test_msr_simulation.py -q
"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import msr_simulation as msr  # noqa: E402

ABS = 1e-4


@pytest.mark.parametrize(
    "year, tnac_prev, published",
    [
        (2024, 1111.736535, 266.8167684),  # 24 % of TNAC 2023 ("around 267 million")
        (2025, 1148.049585, 275.5319004),  # 24 % of TNAC 2024 = 275 531 900
        (2026, 1023.494202, 190.494202),  # TNAC 2025 - 833 (C/2026/2957)
    ],
)
def test_decisions_reproduce_published_volumes(year, tnac_prev, published):
    assert msr.intake_decision_mt(year, tnac_prev) == pytest.approx(published, abs=ABS)


def test_decision_bands():
    assert msr.intake_decision_mt(2027, 833.0) == 0.0  # not above 833
    assert msr.intake_decision_mt(2027, 900.0) == pytest.approx(67.0)  # band
    assert msr.intake_decision_mt(2027, 1096.0) == pytest.approx(263.0)  # band top
    assert msr.intake_decision_mt(2027, 1200.0) == pytest.approx(288.0)  # 24 %
    assert msr.intake_decision_mt(2031, 1200.0) == pytest.approx(144.0)  # 12 %


def test_decision_without_the_band(monkeypatch):
    monkeypatch.setattr(msr, "SPECIAL_REGIME_AFTER_CUTOVER", False)
    assert msr.intake_decision_mt(2031, 840.0) == pytest.approx(100.8)


def test_calendar_intake_splits_decisions():
    seed = msr.seed_state_from_published_tnac(2025)
    assert seed.decision_mt == pytest.approx(275.5319004, abs=ABS)
    res = msr.step(prev_state=seed, cap_mt=msr.eu_ets_cap_mt(2026), emissions_mt=1000.0)
    # Jan-Aug 2026: 2/3 of the 2025 decision, Sept-Dec 2026: 1/3 of the 2026 one
    expected = 2 * 275.5319004 / 3 + 190.494202 / 3
    assert res.state.decision_mt == pytest.approx(190.494202, abs=ABS)
    assert res.intake_mt == pytest.approx(expected, abs=ABS)


def test_intake_capped_at_auction_volume():
    state = msr.MsrState(
        year=2038,
        tnac_mt=1500.0,
        msr_stock_mt=400.0,
        prelim_auction_mt=0.0,
        decision_mt=500.0,
    )
    res = msr.step(prev_state=state, cap_mt=50.0, emissions_mt=0.0)
    assert res.intake_mt == pytest.approx(50.0 - msr.free_allocation_mt(2039))


def test_free_allocation_matches_the_commission_volumes():
    """After the CBAM reduction: COM(2026) 596, Section 3.3."""
    published = {2026: 465.71, 2027: 458.74, 2028: 444.75, 2029: 413.94, 2030: 350.94}
    for year, volume in published.items():
        assert msr.free_allocation_mt(year, review=False) == pytest.approx(
            volume, rel=0.005
        )


def test_free_allocation_after_2030():
    # current law: 43 % of the cap, CBAM goods without free allocation from 2034
    cap = msr.eu_ets_cap_mt(2035, review=False)
    assert msr.free_allocation_mt(2035, review=False) == pytest.approx(
        0.43 * cap * 0.49
    )
    # review: slower CBAM path, none after 2040
    assert msr.cbam_factor(2037, review=True) == pytest.approx(0.15)
    assert msr.cbam_factor(2038, review=True) == 0.0
    assert msr.free_allocation_mt(2030, review=True) > msr.free_allocation_mt(
        2030, review=False
    )
    assert msr.free_allocation_mt(2041, review=True) == 0.0


def test_supply_equals_cap_minus_intake_plus_outtake():
    seed = msr.seed_state_from_published_tnac(2025)
    cap = msr.eu_ets_cap_mt(2026)
    res = msr.step(prev_state=seed, cap_mt=cap, emissions_mt=1000.0)
    supply = res.auctioned_mt + res.free_allocated_mt
    assert supply == pytest.approx(cap - res.intake_mt + res.outtake_mt)
    assert res.state.tnac_mt == pytest.approx(seed.tnac_mt + supply - 1000.0)


def test_outtake_also_at_zero_tnac():
    # a running release (100 Mt decided last year): 2/3 of it plus 1/3 of this
    # year's new 100 Mt decision
    state = msr.MsrState(
        year=2041,
        tnac_mt=0.0,
        msr_stock_mt=250.0,
        prelim_auction_mt=0.0,
        release_decision_mt=100.0,
    )
    res = msr.step(prev_state=state, cap_mt=0.0, emissions_mt=0.0)
    assert res.state.release_decision_mt == pytest.approx(100.0)
    assert res.outtake_mt == pytest.approx(100.0)
    assert res.state.msr_stock_mt == pytest.approx(150.0)


def test_release_spread_over_12_months_from_september():
    # Decision 2015/1814 Art. 1(6), (8): 100 Mt released over 12 months, so
    # the first calendar year gets 1/3 and the next 2/3 (+ 1/3 of the next)
    state = msr.MsrState(
        year=2040, tnac_mt=0.0, msr_stock_mt=250.0, prelim_auction_mt=0.0
    )
    years, outtakes = [], []
    for _ in range(5):  # TNAC stays 0: every release is used up
        res = msr.step(prev_state=state, cap_mt=0.0, emissions_mt=1000.0)
        state = res.state
        years.append(res.year)
        outtakes.append(res.outtake_mt)
    # 2041: 100/3; 2042: 2/3*100 + 1/3*100; 2043: 2/3*100 + 1/3*50 (the rest);
    # 2044: 2/3*50; 2045: nothing left
    assert outtakes == pytest.approx([100 / 3, 100.0, 200 / 3 + 50 / 3, 100 / 3, 0.0])
    assert sum(outtakes) == pytest.approx(250.0)
    assert state.msr_stock_mt == pytest.approx(0.0)


def test_cancellation_reproduces_2025():
    # COM(2026) 596, Section 3.5: 400 Mt on 1 January 2025 and 2026, 270 Mt
    # invalidated in 2025
    seed = msr.seed_state_from_published_tnac(2024)
    cap_mt = msr.eu_ets_cap_mt(2025) + msr.eu_aviation_cap_mt(2025)
    res = msr.step(prev_state=seed, cap_mt=cap_mt, emissions_mt=1163.0)
    assert res.cancellation_mt == pytest.approx(270.0, abs=0.5)
    assert res.state.msr_stock_mt == pytest.approx(400.0)


def test_invalidation_rule_applies_on_1_january(monkeypatch):
    """A threshold from 2027 on applies on 1 January 2027, counted in 2026."""
    monkeypatch.setenv("ETS_RULES", '{"msr-invalidation-threshold": {"2027": 1000}}')
    assert msr.invalidation_threshold_mt(2025) == 400.0
    assert msr.invalidation_threshold_mt(2026) == 1000.0


def test_cancellation_above_400():
    state = msr.MsrState(
        year=2027, tnac_mt=500.0, msr_stock_mt=550.0, prelim_auction_mt=0.0
    )
    res = msr.step(prev_state=state, cap_mt=msr.eu_ets_cap_mt(2028), emissions_mt=900.0)
    assert res.cancellation_mt == pytest.approx(150.0 + res.intake_mt - res.outtake_mt)
    assert res.state.msr_stock_mt == pytest.approx(400.0)


def test_interpolation_linear_example():
    # from 100 at 2017 to a 2018-2022 mean of 70 -> 90 ... 50
    annual = msr.interpolate_period_emissions(
        {2020: 70.0}, {2020: list(range(2018, 2023))}, start_value=100.0
    )
    assert [round(annual[y], 6) for y in range(2018, 2023)] == [
        90.0,
        80.0,
        70.0,
        60.0,
        50.0,
    ]


def test_interpolation_keeps_period_means_and_first_period_flat():
    years = {
        2025: [2026, 2027],
        2030: list(range(2028, 2033)),
        2035: list(range(2033, 2038)),
    }
    means = {2025: 1300.0, 2030: 800.0, 2035: 400.0}
    annual = msr.interpolate_period_emissions(means, years)
    assert annual[2026] == annual[2027] == 1300.0
    for p, ys in years.items():
        assert abs(sum(annual[y] for y in ys) / len(ys) - means[p]) < 1e-9
    assert annual[2028] > annual[2032]  # a ramp, not a step


def test_interpolation_never_negative_and_keeps_mean():
    annual = msr.interpolate_period_emissions(
        {2050: 5.0}, {2050: list(range(2048, 2053))}, start_value=100.0
    )
    assert min(annual.values()) >= 0
    assert abs(sum(annual.values()) / 5 - 5.0) < 1e-9


MID_YEARS = {
    2025: [2026, 2027],
    2030: list(range(2028, 2033)),
    2035: list(range(2033, 2038)),
    2040: list(range(2038, 2043)),
}
MID_MEANS = {2025: 1271.3, 2030: 713.8, 2035: 477.6, 2040: 135.4}


def test_midpoint_keeps_period_means():
    annual = msr.interpolate_period_emissions(MID_MEANS, MID_YEARS, method="midpoint")
    for p, ys in MID_YEARS.items():
        assert sum(annual[y] for y in ys) / len(ys) == pytest.approx(MID_MEANS[p])


def test_midpoint_no_zigzag_when_means_fall():
    # the "line" method rises within 2033-2037 for these means; "midpoint" falls
    line = msr.interpolate_period_emissions(MID_MEANS, MID_YEARS, start_value=1271.3)
    mid = msr.interpolate_period_emissions(MID_MEANS, MID_YEARS, method="midpoint")
    assert line[2037] > line[2033]
    assert mid[2037] < mid[2033]


def test_midpoint_linear_path_is_reproduced():
    # means on a straight line give that line back (no rescaling needed)
    years = {2030: list(range(2028, 2033)), 2035: list(range(2033, 2038))}
    annual = msr.interpolate_period_emissions(
        {2030: 500.0, 2035: 400.0}, years, method="midpoint", anchor=(2025.0, 600.0)
    )
    assert [round(annual[y], 6) for y in range(2028, 2033)] == [540, 520, 500, 480, 460]


def test_midpoint_zero_and_negative_means_stay_flat():
    years = {2045: list(range(2043, 2048)), 2050: list(range(2048, 2053))}
    annual = msr.interpolate_period_emissions(
        {2045: 0.0, 2050: -1.0}, years, method="midpoint", anchor=(2040.0, 100.0)
    )
    assert all(annual[y] == 0.0 for y in years[2045])
    assert all(annual[y] == -1.0 for y in years[2050])


def test_unknown_interpolation_method():
    with pytest.raises(ValueError):
        msr.interpolate_period_emissions({2030: 1.0}, {2030: [2030]}, method="spline")


def test_aviation_cap_published_figures_and_zero():
    # COM(2025) 735: 26.233302 M issued in 2025, -1.330226 M a year
    assert msr.eu_aviation_cap_mt(2025) == pytest.approx(26.233302)
    assert msr.eu_aviation_cap_mt(2026) == pytest.approx(26.233302 - 1.330226)
    assert msr.eu_aviation_cap_mt(2024) == pytest.approx(26.233302 + 1.330226)
    assert msr.eu_aviation_cap_mt(2043) > 0 and msr.eu_aviation_cap_mt(2045) == 0


# --- Commission proposal of 17 July 2026 (REVIEW_2026, --ets-review) ---


def test_review_cap_follows_the_proposed_linear_reduction(monkeypatch):
    monkeypatch.setattr(msr, "REVIEW_2026", True)
    ref = msr.EU_ETS_LRF_REFERENCE_MT
    assert all(  # unchanged to 2030
        msr.eu_ets_cap_mt(y) == msr.eu_ets_cap_mt(y, review=False)
        for y in range(2024, 2031)
    )
    assert msr.eu_ets_cap_mt(2030) - msr.eu_ets_cap_mt(2031) == pytest.approx(
        0.037 * ref
    )
    assert msr.eu_ets_cap_mt(2035) - msr.eu_ets_cap_mt(2036) == pytest.approx(
        0.017 * ref
    )
    assert msr.eu_ets_cap_mt(2047) > 0 and msr.eu_ets_cap_mt(2048) == 0


def test_review_msr_thresholds_decline_from_2029(monkeypatch):
    monkeypatch.setattr(msr, "REVIEW_2026", True)
    assert msr.intake_band_mt(2027) == (833.0, 1096.0)
    assert msr.intake_band_mt(2028) == pytest.approx((833.0, 833.0 / 0.88))
    assert msr.upper_threshold_mt(2030) == pytest.approx(833.0 * 0.96**2)
    assert msr.release_volume_mt(2029) == pytest.approx(96.0)
    # 12 % from 2028, no minimum volume
    assert msr.intake_decision_mt(2035, 750.0) == pytest.approx(90.0)
    assert msr.intake_decision_mt(2028, 1000.0) == pytest.approx(120.0)
    assert msr.intake_decision_mt(2028, 900.0) == pytest.approx(67.0)


def test_review_decisions_use_the_published_tnac_until_2027(monkeypatch):
    def decision(year, tnac):
        prev = msr.MsrState(
            year=year - 1, tnac_mt=tnac, msr_stock_mt=400.0, prelim_auction_mt=0.0
        )
        return msr.step(prev, cap_mt=1100.0, emissions_mt=1100.0).state.decision_mt

    monkeypatch.setattr(msr, "REVIEW_2026", True)
    bank = msr.PUBLISHED_TNAC_MT[2025] - 173.0
    assert decision(2026, bank) == pytest.approx(
        msr.PUBLISHED_INTAKE_DECISION_MT[2026], abs=ABS
    )
    assert decision(2027, 800.0) == pytest.approx(140.0)  # 800 + 173 - 833
    assert decision(2028, 900.0) == pytest.approx(67.0)  # 900 - 833
    monkeypatch.setattr(msr, "REVIEW_2026", False)
    assert decision(2028, 900.0) == pytest.approx(67.0)


def test_review_release_fills_the_gap_above_the_buffer(monkeypatch):
    monkeypatch.setattr(msr, "REVIEW_2026", True)
    prev = msr.MsrState(
        year=2027, tnac_mt=350.0, msr_stock_mt=500.0, prelim_auction_mt=0.0
    )
    assert msr.step(
        prev, cap_mt=1000.0, emissions_mt=900.0
    ).state.release_decision_mt == pytest.approx(50.0)
    prev = msr.MsrState(
        year=2027, tnac_mt=250.0, msr_stock_mt=500.0, prelim_auction_mt=0.0
    )
    assert msr.step(
        prev, cap_mt=1000.0, emissions_mt=900.0
    ).state.release_decision_mt == pytest.approx(100.0)


def test_review_invalidation_above_700_from_the_end_of_2026(monkeypatch):
    prev = msr.MsrState(
        year=2025, tnac_mt=500.0, msr_stock_mt=900.0, prelim_auction_mt=0.0
    )
    for review, left in ((False, 400.0), (True, 700.0)):
        monkeypatch.setattr(msr, "REVIEW_2026", review)
        res = msr.step(prev, cap_mt=1000.0, emissions_mt=900.0)
        assert res.cancellation_mt == pytest.approx(900.0 + res.intake_mt - left)
        assert res.state.msr_stock_mt == pytest.approx(left)


def test_review_invalidation_threshold_falls_from_2029(monkeypatch):
    """The value of the next year holds: invalidation is on 1 January."""
    monkeypatch.setattr(msr, "REVIEW_2026", True)
    for year, factor in ((2026, 1), (2027, 1), (2028, 0.96), (2039, 0.96**12)):
        assert msr.invalidation_threshold_mt(year) == pytest.approx(700 * factor)
    monkeypatch.setenv("ETS_RULES", '{"msr-invalidation-threshold": {"2030": 700}}')
    assert msr.invalidation_threshold_mt(2035) == 700.0
    monkeypatch.delenv("ETS_RULES")
    monkeypatch.setattr(msr, "REVIEW_2026", False)
    assert msr.invalidation_threshold_mt(2039) == 400.0


def test_no_invalidation(monkeypatch):
    monkeypatch.setenv("ETS_NO_INVALIDATION", "1")
    prev = msr.MsrState(
        year=2027, tnac_mt=900.0, msr_stock_mt=900.0, prelim_auction_mt=0.0
    )
    for review in (False, True):
        monkeypatch.setattr(msr, "REVIEW_2026", review)
        res = msr.step(prev, cap_mt=1000.0, emissions_mt=900.0)
        assert res.cancellation_mt == 0.0
        assert res.state.msr_stock_mt == pytest.approx(900.0 + res.intake_mt)


def test_extra_supply(monkeypatch):
    assert msr.extra_supply_mt(2035) == 0.0
    # the review's 250 Mt for removals are a credit cap, not extra supply
    monkeypatch.setattr(msr, "REVIEW_2026", True)
    assert sum(msr.extra_supply_mt(y) for y in range(2025, 2050)) == 0.0
    # the Investment Booster on its own switch: 400 Mt in 2028-2030
    monkeypatch.setattr(msr, "INVESTMENT_BOOSTER", True)
    assert msr.extra_supply_mt(2028) == pytest.approx(400.0 / 3)
    assert msr.extra_supply_mt(2031) == 0.0
    monkeypatch.setattr(msr, "REVIEW_2026", False)
    assert sum(msr.extra_supply_mt(y) for y in range(2025, 2050)) == pytest.approx(
        400.0
    )


# --- Scenario rules (ETS_RULES) ---


def _set_rules(monkeypatch, **rules):
    monkeypatch.setenv(
        "ETS_RULES", json.dumps({k.replace("_", "-"): v for k, v in rules.items()})
    )


@pytest.mark.parametrize("review", [False, True])
def test_rules_lrf_from_its_year_on(monkeypatch, review):
    monkeypatch.setattr(msr, "REVIEW_2026", review)
    plain = {y: msr.eu_ets_cap_mt(y) for y in range(2026, 2061)}
    _set_rules(monkeypatch, lrf={"2031": 3.0, "2036": 2})
    ref = msr.EU_ETS_LRF_REFERENCE_MT
    assert all(msr.eu_ets_cap_mt(y) == plain[y] for y in range(2026, 2031))
    assert msr.eu_ets_cap_mt(2030) - msr.eu_ets_cap_mt(2031) == pytest.approx(
        0.03 * ref
    )
    assert msr.eu_ets_cap_mt(2036) - msr.eu_ets_cap_mt(2037) == pytest.approx(
        0.02 * ref
    )
    # with review= the plain rule set, without the scenario rules
    assert msr.eu_ets_cap_mt(2040, review=review) == plain[2040]
    aviation = msr.eu_aviation_cap_mt(2030) - msr.eu_aviation_cap_mt(2031)
    assert aviation == pytest.approx(msr.EU_AVIATION_ANNUAL_REDUCTION_MT * 3.0 / 4.3)


def test_rules_todays_lrf_changes_nothing(monkeypatch):
    plain = [msr.eu_ets_cap_mt(y) for y in range(2026, 2061)]
    _set_rules(monkeypatch, lrf={"2028": 4.4})
    assert [msr.eu_ets_cap_mt(y) for y in range(2026, 2061)] == pytest.approx(plain)


@pytest.mark.parametrize("review", [False, True])
def test_rules_msr(monkeypatch, review):
    monkeypatch.setattr(msr, "REVIEW_2026", review)
    before = (
        msr.intake_band_mt(2030),
        msr.intake_rate_for_year(2030),
        msr.release_volume_mt(2030),
    )
    _set_rules(
        monkeypatch,
        msr_upper_threshold={"2031": 700},
        msr_intake_rate={"2031": 24},
        msr_lower_threshold={"2031": 350},
        msr_release={"2031": 150},
        msr_invalidation_threshold=600,
    )
    assert before == (
        msr.intake_band_mt(2030),
        msr.intake_rate_for_year(2030),
        msr.release_volume_mt(2030),
    )
    # no yearly decline on top, the band ends where the rate takes over
    assert msr.intake_band_mt(2035) == pytest.approx((700.0, 700.0 / 0.76))
    assert msr.intake_decision_mt(2035, 750.0) == pytest.approx(50.0)
    assert msr.intake_decision_mt(2035, 1000.0) == pytest.approx(240.0)
    assert (msr.lower_threshold_mt(2035), msr.release_volume_mt(2035)) == (350.0, 150.0)
    prev = msr.MsrState(
        year=2026, tnac_mt=900.0, msr_stock_mt=900.0, prelim_auction_mt=0.0
    )
    res = msr.step(prev, cap_mt=1000.0, emissions_mt=900.0)
    assert res.state.msr_stock_mt == pytest.approx(600.0)


@pytest.mark.parametrize(
    "rules",
    [
        {"lfr": {"2031": 3}},  # misspelled
        {"lrf": {"2026": 3}},  # history
        {"lrf": {"2031": "3 %"}},
        {"lrf": {"2031": 300}},
        {"msr-intake-rate": {"2031": True}},
        {"removal-credit-from": {"2031": 2035}},
    ],
)
def test_rules_refuse_mistakes(monkeypatch, rules):
    monkeypatch.setenv("ETS_RULES", json.dumps(rules))
    with pytest.raises(ValueError):
        msr.eu_ets_cap_mt(2040)


def test_eu_msr_decides_without_the_linked_part():
    # pool TNAC end-2025 with the UK bank: the 2026 decision stays the
    # published EU one (TNAC - 833 = 190.5), not 1090.9 - 833
    seed = msr.seed_state_from_published_tnac(2025)
    pool = msr.MsrState(
        year=2025,
        tnac_mt=seed.tnac_mt + 67.4,
        msr_stock_mt=seed.msr_stock_mt,
        prelim_auction_mt=0.0,
        decision_mt=seed.decision_mt,
        linked_tnac_mt=67.4,
    )
    res = msr.step(pool, cap_mt=1100.0, emissions_mt=1000.0, linked_cap_mt=80.0)
    assert res.state.decision_mt == pytest.approx(
        msr.PUBLISHED_INTAKE_DECISION_MT[2026]
    )
    # the linked part moves with the linked supply and emissions only
    res = msr.step(
        pool,
        cap_mt=1100.0,
        emissions_mt=1000.0,
        linked_cap_mt=80.0,
        linked_emissions_mt=90.0,
    )
    assert res.state.linked_tnac_mt == pytest.approx(67.4 - 10.0)
    # the UK part stops at zero: EU allowances the UK surrenders leave the EU TNAC
    res = msr.step(
        pool,
        cap_mt=1100.0,
        emissions_mt=1000.0,
        linked_cap_mt=80.0,
        linked_emissions_mt=200.0,
    )
    assert res.state.linked_tnac_mt == 0.0


def test_uk_msr_endowment():
    assert msr.uk_msr_endowment_mt(2027) == 0.0
    assert msr.uk_msr_endowment_mt(2028) == pytest.approx(29.5)
    assert msr.uk_msr_endowment_mt(2030) == pytest.approx(32.0)
    assert msr.uk_msr_endowment_mt(2032) == pytest.approx(34.5)
    # by 2034 at least 6.7 % of the EU reserve of 2029
    assert msr.uk_msr_endowment_mt(2034, 400.0) == pytest.approx(34.5)
    assert msr.uk_msr_endowment_mt(2033, 700.0) == pytest.approx((34.5 + 46.9) / 2)
    assert msr.uk_msr_endowment_mt(2040, 700.0) == pytest.approx(46.9)


def run_uk(years, tnac=1000.0, msr_stock=400.0, cap=1000.0, emissions=1000.0):
    state = msr.MsrState(
        year=years[0] - 1, tnac_mt=tnac, msr_stock_mt=msr_stock, prelim_auction_mt=0.0
    )
    out = []
    for _ in years:
        res = msr.step(
            state, cap_mt=cap, emissions_mt=emissions, linked_cap_mt=60.0, uk_msr=True
        )
        state = res.state
        out.append(res)
    return out


def test_uk_msr_starts_in_2028_and_withholds_its_increases():
    res = run_uk(range(2027, 2034))
    stock = {r.year: r.state.uk_msr_stock_mt for r in res}
    assert stock[2027] == 0.0
    # no EU releases, intake mirrored from 2031 on
    assert stock[2028] == pytest.approx(29.5)
    assert all(r.uk_intake_mt == 0.0 for r in res if r.year < 2031)
    for r in res:
        assert r.uk_endowment_mt == pytest.approx(
            1.25 if 2029 <= r.year <= 2032 else 0.0
        )
        if r.year >= 2031:
            assert r.uk_intake_mt == pytest.approx(0.067 * r.intake_mt)
        withheld = r.uk_intake_mt + r.uk_endowment_mt - r.uk_outtake_mt
        assert r.auctioned_mt == pytest.approx(
            r.state.prelim_auction_mt - r.intake_mt + r.outtake_mt - withheld
        )
    assert stock[2032] == pytest.approx(
        34.5 + sum(r.uk_intake_mt for r in res if r.year <= 2032)
    )


def test_uk_msr_mirrors_releases_and_keeps_the_eu_reserve_of_2029():
    # TNAC below 400 Mt: the EU reserve releases, the UK 6.7 % of it
    res = run_uk(
        range(2028, 2032), tnac=200.0, msr_stock=700.0, cap=500.0, emissions=500.0
    )
    for r in res:
        assert r.uk_outtake_mt == pytest.approx(0.067 * r.outtake_mt)
    eu_2029 = next(r.state.msr_stock_mt for r in res if r.year == 2029)
    assert res[-1].state.eu_msr_reference_mt == pytest.approx(eu_2029)


def test_cap_published_through_2027_then_linear_factor(monkeypatch):
    # COM(2026) 596 Table 1; 4.4 % of the reference from 2028 (Art. 9)
    assert msr.eu_ets_cap_mt(2025) == pytest.approx(1298.127514)
    assert msr.eu_ets_cap_mt(2027) == pytest.approx(1099.279241)
    step = msr.eu_ets_cap_mt(2027) - msr.eu_ets_cap_mt(2028)
    assert step == pytest.approx(87.924231 * 44 / 43)
    assert msr.eu_ets_cap_mt(2039) > 0 and msr.eu_ets_cap_mt(2040) == 0
    # published years stay as they are under a scenario rule, which acts from 2028
    _set_rules(monkeypatch, lrf=2.0)
    assert msr.eu_ets_cap_mt(2027) == pytest.approx(1099.279241)
    assert msr.eu_aviation_cap_mt(2027) == pytest.approx(23.572850)
    assert msr.eu_ets_cap_mt(2027) - msr.eu_ets_cap_mt(2028) == pytest.approx(
        0.02 * msr.EU_ETS_LRF_REFERENCE_MT
    )
    assert msr.eu_aviation_cap_mt(2027) - msr.eu_aviation_cap_mt(2028) == pytest.approx(
        1.330226 * 2 / 4.3
    )
