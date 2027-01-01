# SPDX-FileCopyrightText: : 2023- The PyPSA-Eur Authors
#
# SPDX-License-Identifier: MIT
"""
Tests of the MSR fixed-point loop of a rolling window (run_rolling_msr.py)
with stand-in models instead of PyPSA solves: the real MSR simulation and
update rule, the model replaced by a closed-form response of net emissions to
the window's bank and supply.

    pixi run python -m pytest scripts/test_rolling_msr.py -q
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pypsa
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import ets_workflow as w  # noqa: E402
import msr_simulation as msr  # noqa: E402
import run_rolling_msr as r  # noqa: E402

Y1, Y2 = 2030, 2035
YEARS = {p: r.period_years(p) for p in (Y1, Y2)}
GROWTH = 1.04**5  # price path of a bank with 4 % discounting
COMMITTED = {2026: 900.0, 2027: 880.0}


def result(bank, supply, net, price):
    n1, n2 = len(YEARS[Y1]), len(YEARS[Y2])
    bank1 = bank + n1 * (supply[Y1] - net[Y1])
    bank2 = bank1 + n2 * (supply[Y2] - net[Y2])
    return {
        "net_model_mt": dict(net),
        "linked_model_mt": {Y1: 0.0, Y2: 0.0},
        "price_eur_per_t": {Y1: price, Y2: price * GROWTH},
        "bank_model_mt": {Y1: bank1, Y2: bank2},
    }


def linear_model(a1, a2, slope):
    """net_p = a_p - slope * price_p, bank exhausted at the end of the window."""

    def solve(bank, supply):
        n1, n2 = len(YEARS[Y1]), len(YEARS[Y2])
        budget = bank + n1 * supply[Y1] + n2 * supply[Y2]
        price = max(0.0, (n1 * a1 + n2 * a2 - budget) / (slope * (n1 + n2 * GROWTH)))
        net = {Y1: a1 - slope * price, Y2: a2 - slope * price * GROWTH}
        return result(bank, supply, net, price)

    return solve


def flat_price_model(start_tnac, share, price=52.0):
    """
    Flat stretch of the abatement curve (as the 2030-2035 window of the eur28
    runs, price constant while the bank drifts): a fixed `share` of any change
    of the window's budget goes to P1's emissions, the rest to P2's. P1's
    emissions of the first call put the model bank at the end of P1 at
    `start_tnac`.
    """
    ref = {}

    def solve(bank, supply):
        n1, n2 = len(YEARS[Y1]), len(YEARS[Y2])
        budget = bank + n1 * supply[Y1] + n2 * supply[Y2]
        if not ref:
            ref["budget"] = budget
            ref["net1"] = supply[Y1] - (start_tnac - bank) / n1
        net1 = ref["net1"] + share * (budget - ref["budget"]) / n1
        net = {Y1: net1, Y2: (budget - n1 * net1) / n2}
        return result(bank, supply, net, price)

    return solve


def run_window(
    solve,
    monkeypatch,
    max_iterations=20,
    jump=True,
    gap_tol=50.0,
    interpolation="line",
    bank=None,
    tnac_guess=None,
):
    # the iteration tests were set up with the "line" interpolation (their
    # fixed points depend on the annual path); "midpoint" is tested separately
    monkeypatch.setattr(r, "INTERPOLATION", interpolation)
    monkeypatch.setattr(r, "MAX_ITERATIONS", max_iterations)
    monkeypatch.setattr(r, "GAP_TOL_MT", gap_tol)
    monkeypatch.setattr(r, "BAND_JUMP_AFTER", 3 if jump else 99)
    # EU only: the pool cap is the EU cap
    monkeypatch.setattr(r, "LINKED_ETS_COUNTRIES", [])
    seed = msr.seed_state_from_published_tnac(r.LAST_HISTORIC_YEAR)
    no_linked = dict.fromkeys(COMMITTED, 0.0)
    steps = r.simulate_msr(seed, sorted(COMMITTED), COMMITTED, no_linked)
    start = seed.tnac_mt + sum(
        s.auctioned_mt + s.free_allocated_mt - COMMITTED[s.year] for s in steps
    )
    supply = {
        p: sum(msr.eu_ets_cap_mt(y) for y in ys) / len(ys) for p, ys in YEARS.items()
    }
    return r.iterate_window(
        solve,
        Y1,
        Y2,
        YEARS,
        start,
        COMMITTED,
        no_linked,
        seed,
        supply,
        log=lambda m: None,
        bank=bank,
        tnac_guess=tnac_guess,
    )


def test_fixed_price_year_hands_the_msr_tnac_to_the_bank(monkeypatch):
    starts = []

    def solve(bank, supply):
        starts.append(bank)
        net = {Y1: 900.0, Y2: 400.0}
        bank2 = bank + len(YEARS[Y2]) * (supply[Y2] - net[Y2])
        return {
            "net_model_mt": net,
            "linked_model_mt": {Y1: 0.0, Y2: 0.0},
            "price_eur_per_t": {Y1: 73.43, Y2: 80.0},
            "bank_model_mt": {Y1: None, Y2: bank2},
        }

    out = run_window(solve, monkeypatch, gap_tol=1.0, tnac_guess=100.0)
    assert out.converged
    assert starts[0] == 100.0
    assert out.net_real[Y1] == 900.0
    assert out.model_tnac[Y1] == starts[-1] == pytest.approx(out.msr_tnac[Y1], abs=1.0)
    assert out.model_tnac[Y2] == pytest.approx(out.msr_tnac[Y2], abs=1.0)


def test_window_with_a_third_period(monkeypatch):
    y3 = Y2 + 5
    years = {**YEARS, y3: r.period_years(y3)}
    monkeypatch.setattr(r, "INTERPOLATION", "line")
    monkeypatch.setattr(r, "GAP_TOL_MT", 1.0)
    monkeypatch.setattr(r, "LINKED_ETS_COUNTRIES", [])
    seed = msr.seed_state_from_published_tnac(r.LAST_HISTORIC_YEAR)
    no_linked = dict.fromkeys(COMMITTED, 0.0)
    steps = r.simulate_msr(seed, sorted(COMMITTED), COMMITTED, no_linked)
    start = seed.tnac_mt + sum(
        s.auctioned_mt + s.free_allocated_mt - COMMITTED[s.year] for s in steps
    )
    supply = {p: float(msr.eu_ets_cap_mt(p)) for p in years}
    seen = []

    def solve(bank, supply):
        seen.append(set(supply))
        net = {Y1: 900.0, Y2: 700.0, y3: 500.0}
        banks, total = {}, bank
        for p in years:
            total += len(years[p]) * (supply[p] - net[p])
            banks[p] = total
        return {
            "net_model_mt": net,
            "linked_model_mt": dict.fromkeys(years, 0.0),
            "price_eur_per_t": dict.fromkeys(years, 80.0),
            "bank_model_mt": banks,
        }

    out = r.iterate_window(
        solve,
        Y1,
        Y2,
        years,
        start,
        COMMITTED,
        no_linked,
        seed,
        supply,
        log=lambda m: None,
    )
    assert out.converged
    assert all(s == set(years) for s in seen)
    assert len(out.steps) == sum(map(len, years.values()))
    assert set(out.msr_tnac) == set(years)


def test_only_the_first_window_looks_further_ahead():
    rr = SimpleNamespace(horizons=[2025, 2030, 2035, 2040], first_window_periods=3)
    periods = r.RollingRun.window_periods
    assert periods(rr, 2025, 2030) == (2025, 2030, 2035)
    assert periods(rr, 2030, 2035) == (2030, 2035)


def test_start_2030_takes_the_reported_emissions(monkeypatch):
    monkeypatch.setattr(r, "LINKED_ETS_COUNTRIES", ["CH", "GB"])
    monkeypatch.setattr(r, "LINKED_TRANSPORT", True)
    seed = r.seed_state()
    net, linked, bank, rows = r.reported_start(seed, 2025)
    assert linked[2026] == pytest.approx(79.717 * 0.98 + 1.0)
    assert net[2026] == pytest.approx(1163 * 0.98 + 3.75 + linked[2026])
    assert net[2027] < net[2026]
    # the bank is the published one plus the supply minus the emissions
    supply = sum(row["auctioned_real_mt"] for row in rows)
    steps = r.simulate_msr(seed, [2026, 2027], net, linked)
    free = sum(s.free_allocated_mt for s in steps)
    assert bank == pytest.approx(seed.tnac_mt + supply + free - sum(net.values()))
    assert [row["year"] for row in rows] == [2026, 2027]
    assert sum(row["supply_guess_real_mt"] for row in rows) == pytest.approx(
        supply + free
    )
    assert rows[-1]["model_bank_real_mt"] == bank
    assert {row["period"] for row in rows} == {2025}


def test_resume_from_a_start_2030_run(monkeypatch, tmp_path):
    """Keeps the reported years 2026-2027; refuses another starting bank."""
    monkeypatch.setattr(r, "REPO_ROOT", tmp_path)
    src = tmp_path / "results" / "source"
    years = {str(y): 1.0 for y in range(2026, 2038)}
    windows = ["2030-2035", "2035-2040"]
    progress = {
        "committed_windows": windows,
        "committed_net_by_year": years,
        "committed_linked_by_year": years,
        "rows": [{"window": k} for k in ("reported", *windows)],
        "summary": {k: {"bank_model_mt": {k[:4]: 5.0}} for k in windows},
        "seed_tnac_mt": r.seed_state().tnac_mt,
        "industrial_bank_limit_mt": {"2030": {"steel": {"2030": 5.0}}},
        "industrial_bank_hold": {"2030": {"cement": 40.0}},
    }
    rr = SimpleNamespace(
        results=tmp_path / "results" / "new",
        window_file=lambda y1, y2: rr.results / f"windows/window_{y1}_{y2}.nc",
        committed_file=lambda y1: rr.results / f"committed/committed_{y1}.nc",
    )
    for f in (rr.window_file(2030, 2035), rr.committed_file(2030)):
        f = src / f.relative_to(rr.results)
        f.parent.mkdir(parents=True)
        f.touch()
    r.w.dump_json(src / "rolling_msr_progress.json", progress)
    r.RollingRun.resume_from(rr, "source", 1)
    out = json.loads((rr.results / "rolling_msr_progress.json").read_text())
    assert list(out["committed_net_by_year"]) == [str(y) for y in range(2026, 2033)]
    assert out["rows"] == [{"window": "reported"}, {"window": "2030-2035"}]
    for key in ("industrial_bank_limit_mt", "industrial_bank_hold"):
        assert out[key] == progress[key]
    monkeypatch.setattr(msr, "REVIEW_2026", True)
    with pytest.raises(SystemExit, match="bank started"):
        r.RollingRun.resume_from(rr, "source", 1)


def test_start_2030_builds_on_the_seed_fleet(monkeypatch):
    calls = []
    monkeypatch.setattr(r.w, "window_config", lambda *args: calls.append(args))
    rr = SimpleNamespace(
        horizons=[2025, 2030, 2035, 2040],
        start_2030=True,
        extra={},
        extra_exclude=[],
        results=Path("results"),
        run="run",
        base="base",
        committed_file=lambda y: Path(f"committed_{y}.nc"),
    )
    r.RollingRun.window_overlay(rr, (2030, 2035), Path("seed.nc"))
    r.RollingRun.window_overlay(rr, (2035, 2040), Path("seed.nc"))
    assert [c[4] for c in calls] == [Path("seed.nc"), Path("committed_2030.nc")]
    assert calls[0][5] == {}  # no fixed first horizon


def feed(update, tnacs):
    """Feed P1/P2 TNAC pairs to a SupplyUpdate; return the band-jump targets."""
    return [update.next({Y1: t1, Y2: t2}, Y1) for t1, t2 in tnacs]


def test_change_is_the_raw_tnac_change():
    update = r.SupplyUpdate()
    feed(update, [(500, 0), (600, 0), (550, 0)])
    assert update.change({Y1: 545, Y2: 0}) == pytest.approx(5)


def test_band_jump_to_the_edge_when_the_drift_does_not_shrink():
    update = r.SupplyUpdate()
    out = feed(update, [(860, 0), (880, 0), (900, 0), (920, 0)])
    assert out[-1] == msr.SPECIAL_REGIME_UPPER_MT - r.BAND_EDGE_MARGIN_MT
    assert update.jumps == 1


def test_band_jump_downwards_to_the_lower_edge():
    update = r.SupplyUpdate()
    out = feed(update, [(1050, 0), (1030, 0), (1010, 0), (990, 0)])
    assert out[-1] == msr.UPPER_THRESHOLD_MT + r.BAND_EDGE_MARGIN_MT


def test_band_jump_to_the_extrapolated_fixed_point_when_the_drift_shrinks():
    update = r.SupplyUpdate()
    # changes 40, 32, 25.6 (q = 0.8): fixed point 900 + 25.6 * 4 = 1002.4
    out = feed(update, [(828, 0), (868, 0), (900, 0), (925.6, 0)])
    assert out[-1] == pytest.approx(925.6 + 25.6 * 0.8 / 0.2)


def test_no_band_jump_when_one_step_gets_there():
    update = r.SupplyUpdate()
    # changes 40, 20, 10 (q = 0.5): fixed point only 10 Mt ahead
    out = feed(update, [(840, 0), (880, 0), (900, 0), (910, 0)])
    assert out[-1] is None
    assert update.jumps == 0


def test_no_band_jump_outside_the_band():
    update = r.SupplyUpdate()
    out = feed(update, [(1200, 0), (1220, 0), (1240, 0), (1260, 0)])
    assert all(target is None for target in out)


def test_drift_after_a_sign_flip_is_not_inflated():
    # a sign flip restarts the drift; the next changes count at their raw size
    update = r.SupplyUpdate()
    out = feed(update, [(900, 0), (950, 0), (940, 0), (930, 0), (920, 0)])
    assert update.drift == [-10, -10, -10]
    assert out[-1] == msr.UPPER_THRESHOLD_MT + r.BAND_EDGE_MARGIN_MT


def test_the_change_a_jump_causes_is_no_drift():
    update = r.SupplyUpdate()
    feed(update, [(860, 0), (880, 0), (900, 0), (920, 0)])  # jump
    assert update.next({Y1: 1080, Y2: 0}, Y1) is None
    assert update.drift == []


def test_extend_to_target_hits_the_target():
    def msr_at(net):  # TNAC falls by 5 Mt per Mt/yr of P1 emissions
        return {Y1: 2000 - 5 * net[Y1], Y2: 0.0}, {Y1: 0.0, Y2: 0.0}

    m, tnac, _ = r.extend_to_target(
        msr_at, {Y1: 200.0, Y2: 0.0}, {Y1: 210.0, Y2: 0.0}, Y1, 1101.0
    )
    # 2000 - 5 * (200 - 10 m) = 1101 -> m = 2.02
    assert m == pytest.approx(2.02, abs=1e-6)
    assert tnac[Y1] == pytest.approx(1101.0, abs=1e-6)


def test_extend_to_target_stops_at_the_maximum():
    def msr_at(net):
        return {Y1: 2000 - 5 * net[Y1], Y2: 0.0}, {Y1: 0.0, Y2: 0.0}

    m, _, _ = r.extend_to_target(
        msr_at, {Y1: 200.0, Y2: 0.0}, {Y1: 201.0, Y2: 0.0}, Y1, 1101.0
    )
    assert m == r.MAX_JUMP_FACTOR


def test_uk_bank_in_the_seed_only_when_gb_is_linked(monkeypatch):
    eu = msr.PUBLISHED_TNAC_MT[r.LAST_HISTORIC_YEAR]
    monkeypatch.setattr(r, "LINKED_ETS_COUNTRIES", ["CH"])
    assert r.seed_state().tnac_mt == pytest.approx(eu)
    monkeypatch.setattr(r, "LINKED_ETS_COUNTRIES", ["CH", "GB"])
    seed = r.seed_state()
    assert seed.tnac_mt == pytest.approx(eu + 67.4)
    assert seed.decision_mt == msr.PUBLISHED_INTAKE_DECISION_MT[r.LAST_HISTORIC_YEAR]
    monkeypatch.setattr(msr, "REVIEW_2026", True)
    review = r.seed_state()  # net of the aviation demand 2012-2023
    assert review.tnac_mt == pytest.approx(seed.tnac_mt - 173.0)
    assert review.linked_tnac_mt == seed.linked_tnac_mt
    assert review.decision_mt == seed.decision_mt


def test_linked_uk_cap_takes_the_agreement_ceiling_then_the_msr_share(monkeypatch):
    monkeypatch.setattr(r, "LINKED_ETS_COUNTRIES", ["CH", "GB"])
    assert r.outside_ets_cap_mt("GB", 2027, True) == pytest.approx(70.3 + 2.19)
    assert r.outside_ets_cap_mt("GB", 2028, True) == 62.2
    assert r.outside_ets_cap_mt("GB", 2030, True) == 57.6
    eu = msr.eu_ets_cap_mt(2031) + msr.eu_aviation_cap_mt(2031)
    assert r.outside_ets_cap_mt("GB", 2031, True) == pytest.approx(
        msr.UK_MSR_SHARE * eu
    )
    assert r.outside_ets_cap_mt("GB", 2031, False) != r.outside_ets_cap_mt(
        "GB", 2031, True
    )
    monkeypatch.setattr(r, "LINKED_ETS_COUNTRIES", ["CH"])
    assert r.outside_ets_cap_mt("GB", 2028, True) == pytest.approx(53.5 + 2.12)


def test_linked_uk_maritime_covers_half_the_international_voyages_from_2028():
    gb = {
        linked: w.outside_transport_coverage([2027, 2028], linked)["GB"]
        for linked in (False, True)
    }
    assert gb[True]["2027"] == gb[False]["2027"] == gb[False]["2028"]
    added = (
        gb[True]["2028"]["shipping emissions"] - gb[False]["2028"]["shipping emissions"]
    )
    model = w.OUTSIDE_TRANSPORT_MODEL_MT["GB"]["shipping emissions"]
    assert added == pytest.approx(0.5 * w.UK_INTERNATIONAL_SHIPPING_MT / model)
    assert (
        gb[True]["2028"]["aviation emissions"]
        == gb[False]["2028"]["aviation emissions"]
    )
    assert (
        gb[True]["2028"]["shipping LNG emissions"]
        == gb[True]["2028"]["shipping emissions"]
    )


def test_linear_model_converges_with_model_and_msr_consistent(monkeypatch):
    out = run_window(linear_model(900, 800, 3), monkeypatch, max_iterations=10)
    assert out.converged


def test_drift_in_the_band_converges_with_the_secant_step(monkeypatch):
    # the secant step extrapolates the drift itself
    model = flat_price_model(start_tnac=1300, share=0.6)
    out = run_window(model, monkeypatch)
    assert out.converged and out.iterations <= 10
    # the fixed point (about 1178 Mt, above the band edge; EU cap only)
    assert out.msr_tnac[Y1] == pytest.approx(1178, abs=10)


@pytest.mark.parametrize("start_tnac, share", [(1200, 0.5), (1400, 0.4), (1600, 0.3)])
def test_jump_does_not_slow_down_a_converging_window(monkeypatch, start_tnac, share):
    without = run_window(flat_price_model(start_tnac, share), monkeypatch, jump=False)
    with_jump = run_window(flat_price_model(start_tnac, share), monkeypatch)
    assert without.converged and with_jump.converged
    assert with_jump.iterations <= without.iterations
    assert with_jump.msr_tnac[Y1] == pytest.approx(without.msr_tnac[Y1], abs=10)


def test_secant_factor_extrapolates_a_geometric_approach():
    # full steps with ratio q: f = 1 / (1 - q)
    assert r.secant_factor(370.0, -0.7 * 48, 418.0, -48.0) == pytest.approx(1 / 0.3)
    # slow enough to hit the bound
    assert r.secant_factor(370.0, -0.9 * 48, 418.0, -48.0) == r.MAX_SECANT_FACTOR


def test_secant_factor_damps_an_alternation():
    assert r.secant_factor(370.0, 0.5 * 48, 418.0, -48.0) == pytest.approx(1 / 1.5)


def test_secant_factor_falls_back_to_the_full_step():
    assert r.secant_factor(370.0, -10.0, None, None) == 1.0
    assert r.secant_factor(370.0, -10.0, 370.0, -12.0) == 1.0  # no move
    assert r.secant_factor(370.0, -60.0, 418.0, -48.0) == 1.0  # residual grew


def _swing_history(g1, g2, s2):
    return [({2030: a, 2035: b}, {2030: 900.0, 2035: s}) for a, b, s in zip(g1, g2, s2)]


def test_lookahead_swing_accepts_a_p2_swing_at_nearly_fixed_supply():
    # gaps and P2 supplies of a 2030-2035 window that swung (iterations 6-9)
    h = _swing_history(
        [-26.0, 34.5, 24.3, -10.4],
        [-314.9, 76.8, -84.3, -88.3],
        [217.5, 278.5, 270.7, 276.3],
    )
    assert r.lookahead_swing(h, 2030, 2035, 50.0, 5)
    # one iteration earlier the P2 supply still moved by 61 Mt/yr
    assert not r.lookahead_swing(h[:-1], 2030, 2035, 50.0, 5)


def test_lookahead_swing_needs_p1_within_the_gap_and_a_real_swing():
    s2 = [280.0, 281.0, 279.0, 280.0]
    swing = [-90.0, 80.0, -85.0, 75.0]
    assert r.lookahead_swing(
        _swing_history([5, 5, 5, 5], swing, s2), 2030, 2035, 50.0, 5
    )
    # P1 outside the gap in one of the last three iterations
    assert not r.lookahead_swing(
        _swing_history([5, 60, 5, 5], swing, s2), 2030, 2035, 50.0, 5
    )
    # P2 gap one-sided (a slow approach, not a swing)
    one_sided = [-90.0, -80.0, -70.0, -60.0]
    assert not r.lookahead_swing(
        _swing_history([5] * 4, one_sided, s2), 2030, 2035, 50.0, 5
    )
    # too few iterations
    assert not r.lookahead_swing(
        _swing_history([5] * 3, swing[:3], s2[:3]), 2030, 2035, 50.0, 5
    )


@pytest.mark.parametrize(
    "model",
    [lambda: linear_model(900, 800, 3), lambda: flat_price_model(1400, 0.4)],
)
def test_gap_rule_with_secant_closes_the_gap_in_both_periods(monkeypatch, model):
    out = run_window(model(), monkeypatch)
    assert out.converged and out.iterations <= 5
    # the committed supply is the MSR's within the 50 Mt gap over 5 years
    out_strict = run_window(model(), monkeypatch, gap_tol=1.0)
    for p in (Y1, Y2):
        assert out.supply_real[p] == pytest.approx(out_strict.supply_real[p], abs=10.0)


@pytest.mark.parametrize(
    "model",
    [lambda: linear_model(900, 800, 3), lambda: flat_price_model(1400, 0.4)],
)
def test_gap_rule_converges_with_the_midpoint_interpolation(monkeypatch, model):
    out = run_window(model(), monkeypatch, interpolation="midpoint")
    # 6: the flat-price model ends 2030 at the 833 Mt band edge (kink)
    assert out.converged and out.iterations <= 6
    out_strict = run_window(model(), monkeypatch, gap_tol=1.0, interpolation="midpoint")
    # within the 50 Mt gap over the period's 5 years (plus a margin)
    for p in (Y1, Y2):
        assert out.supply_real[p] == pytest.approx(out_strict.supply_real[p], abs=16.0)


def test_window_annual_midpoint_uses_the_last_committed_period(monkeypatch):
    # committed 2026-2027 at 1271.3 (period 2025): the midpoint line of the window
    # 2030-2035 starts from that period's midpoint 2026.5 and keeps both means
    monkeypatch.setattr(r, "INTERPOLATION", "midpoint")
    years = {2030: r.period_years(2030), 2035: r.period_years(2035)}
    committed = {2026: 1271.3, 2027: 1271.3}
    annual = r.window_annual({2030: 713.8, 2035: 477.6}, years, committed)
    assert sum(annual[y] for y in years[2030]) / 5 == pytest.approx(713.8)
    assert sum(annual[y] for y in years[2035]) / 5 == pytest.approx(477.6)
    assert annual[2028] > annual[2032] > annual[2033] > annual[2037]


def test_fuel_mandates_period_means():
    m = r.fuel_mandates([2025, 2030, 2050, 2060])
    # 2025 period = 2026-2027: 2 % SAF, no synthetic share yet
    assert m["2025"]["saf"] == pytest.approx(0.02)
    assert m["2025"]["synthetic"] == 0.0
    # 2030 period = 2028-2032: SAF 2, 2, 6, 6, 6 %; synthetic 0, 0, 1.2, 1.2, 2 %
    assert m["2030"]["saf"] == pytest.approx(0.044)
    assert m["2030"]["synthetic"] == pytest.approx(0.0088)
    # 2050 period = 2048-2052: 42, 42, 70, 70, 70 %; shipping cut x coverage
    assert m["2050"]["saf"] == pytest.approx(0.588)
    assert m["2050"]["shipping"] == pytest.approx(
        0.728 * r.w.MARITIME_ETS_COVERAGE, abs=1e-4
    )
    assert m["2060"] == {
        "saf": 0.7,
        "synthetic": 0.35,
        "shipping": pytest.approx(0.8 * r.w.MARITIME_ETS_COVERAGE, abs=1e-4),
    }


def test_review_credit_cap(monkeypatch):
    # current law: 50 Mt/yr to 2045, linear to 100 in 2060, from 2040
    assert r.credit_max_real_mt(2040) == pytest.approx(50.0)
    assert r.credit_from_year() == 2040
    monkeypatch.setattr(msr, "REVIEW_2026", True)
    # review: 250 Mt in 2031-2040 rising to 48 Mt, then linear to 100 in 2060
    annual = [r.review_credit_max_annual_mt(y) for y in range(2031, 2041)]
    assert annual[0] == pytest.approx(2.0) and annual[-1] == pytest.approx(48.0)
    assert sum(annual) == pytest.approx(250.0)
    assert r.review_credit_max_annual_mt(2030) == 0.0
    assert r.review_credit_max_annual_mt(2050) == pytest.approx(74.0)
    assert r.review_credit_max_annual_mt(2070) == pytest.approx(100.0)
    # period caps: means over t-2..t+2, from period 2030
    assert r.credit_max_real_mt(2030) == pytest.approx((2.0 + 2.0 + 46 / 9) / 5)
    assert 5 * sum(r.credit_max_real_mt(p) for p in (2030, 2035)) + sum(
        r.review_credit_max_annual_mt(y) for y in (2038, 2039, 2040)
    ) == pytest.approx(250.0)
    env = r.credit_env([2025, 2030, 2035])
    assert env["ETS_CREDIT_REMOVALS_FROM_YEAR"] == "2030"


class SlowBank:
    """Industrial bank whose premium needs `solves` solves."""

    extra_solves = 0

    def __init__(self, solves):
        self.left = solves

    def issue(self, res, log):
        pass

    def observe(self, res, log):
        self.left -= 1
        return self.left <= 0


def test_a_settled_msr_is_no_limit_cycle_while_the_premium_is_searched(monkeypatch):
    out = run_window(linear_model(1500.0, 1400.0, 2.0), monkeypatch, bank=SlowBank(12))
    assert out.converged
    assert out.iterations == 12


def test_rules_credit_start_and_gb_factor(monkeypatch):
    """A changed LRF moves neither the credit start nor the GB factor; the rule does."""
    monkeypatch.setattr(r, "LINKED_ETS_COUNTRIES", ["CH", "GB"])
    horizons = list(range(2025, 2061, 5))
    plain = r.credit_env(horizons)
    monkeypatch.setenv("ETS_RULES", '{"lrf": {"2028": 2.0}}')
    assert r.credit_env(horizons) == plain
    monkeypatch.setenv("ETS_RULES", '{"removal-credit-from": 2035}')
    assert r.credit_from_year() == 2035
    assert r.credit_env(horizons)["ETS_CREDIT_REMOVALS_FROM_YEAR"] == "2035"


@pytest.mark.parametrize("own", [False, True])
@pytest.mark.parametrize("driver", ["rolling", "perfect"])
def test_load_shedding(monkeypatch, tmp_path, driver, own):
    """Both drivers and their seed: shedding on a few carriers (run suffix _lsr)
    unless the config sets its own; other solver settings kept."""
    monkeypatch.syspath_prepend(str(r.REPO_ROOT / "cluster"))
    import run_perfect_msr_2060 as pf

    config = {
        "run": {"name": "base"},
        "planning_horizons": [2025, 2030, 2035],
        "solving": {"options": {"load_shedding": {"enable": own}}},
    }
    configfile = tmp_path / "config.yaml"
    configfile.write_text(json.dumps(config))
    monkeypatch.setattr(
        "sys.argv", ["run", "--threads", "3", "--configfile", str(configfile)]
    )
    overlays = []
    monkeypatch.setattr(r.w, "window_config", lambda *args: overlays.append(args[5]))
    seed = r.REPO_ROOT / "results" / "seed.nc"
    if driver == "rolling":
        rr = r.RollingRun(r.parse_args())
        rr.window_overlay((2025, 2030), seed)
    else:
        monkeypatch.setattr(pf, "run", lambda args: overlays.append(args))
        monkeypatch.setattr("sys.argv", [*sys.argv, "--no-tunnel"])
        pf.main()
        run = pf.PerfectRun(overlays.pop(), [2025, 2030, 2035], "capguess")
        run.overlay(seed, 1e-4)
        rr = run.rr
    for extra in (rr.extra, *overlays):
        solving = extra["solving"]
        assert solving["solver_options"][rr.solver_options]["threads"] == 3
        assert solving.get("options") == (
            None if own else {"load_shedding": r.LOAD_SHEDDING}
        )
    assert len(overlays) == 1
    assert ("_lsr" in rr.run, "_lsr" in rr.seed_run) == (not own, not own)


def test_grid_vintages_merge_with_their_flows():
    """Committed networks keep the cross-border flows of the merged vintages."""
    n = pypsa.Network(snapshots=range(2))
    n.add("Bus", ["DE", "FR"])
    vintages = {"1-2025": (2025, 10.0), "1-2030": (2030, 5.0)}
    for name, (year, p_nom) in vintages.items():
        n.add(
            "Link", name, bus0="DE", bus1="FR", carrier="DC", build_year=year,
            p_nom=p_nom, p_nom_opt=p_nom,
        )  # fmt: skip
    n.add("Link", "other", bus0="DE", bus1="FR", carrier="heat")
    p0 = pd.DataFrame({"1-2025": [4.0, 0.0], "1-2030": [2.0, 1.0], "other": 7.0})
    n.links_t.p0, n.links_t.p1 = p0, -p0

    r.w.collapse_grid_vintages(n)

    assert n.links.p_nom_opt["1"] == 15.0
    assert set(n.links_t.p0) == {"1", "other"}
    assert n.links_t.p0["1"].tolist() == [6.0, 1.0]
    assert n.links_t.p1["1"].tolist() == [-6.0, -1.0]
    assert n.links_t.p0["other"].tolist() == [7.0, 7.0]


def test_run_folder_keeps_its_unnamed_options(monkeypatch, tmp_path):
    """A run that has started cannot go on with another value of an option that
    its name does not show, unless it starts afresh."""
    config = {
        "run": {"name": "base"},
        "planning_horizons": [2025, 2030],
        "solving": {"options": {"load_shedding": {"enable": True}}},
    }
    configfile = tmp_path / "config.yaml"
    configfile.write_text(json.dumps(config))
    argv = ["run", "--configfile", str(configfile), "--tag", "_itl"]

    def check(limit, *options):
        monkeypatch.setattr("sys.argv", [*argv, *options])
        monkeypatch.setenv("INDUSTRY_TRANSITION_LIMIT", limit)
        rr = r.RollingRun(r.parse_args())
        rr.results = tmp_path / rr.run
        rr.check_run_options()
        return rr.results

    check("0.2")
    results = check("0.25")  # nothing solved yet
    (results / "rolling_msr_progress.json").write_text("{}")
    check("0.25")
    with pytest.raises(SystemExit, match="INDUSTRY_TRANSITION_LIMIT: 0.25 -> 0.33"):
        check("0.33")
    check("0.33", "--fresh")
    assert not (results / "rolling_msr_progress.json").exists()


def test_perfect_foresight_msr_after_the_reported_years(monkeypatch):
    """--start-2030 in the PF driver: the MSR steps through 2026-2027 at the
    reported emissions first, as in the rolling run."""
    monkeypatch.syspath_prepend(str(r.REPO_ROOT / "cluster"))
    import run_perfect_msr_2060 as pf

    seed = r.seed_state()
    net, linked, bank, rows = r.reported_start(seed, 2025)
    means = {2030: 900.0, 2035: 600.0}
    uk = {2030: 70.0, 2035: 50.0}
    tnac, supply, steps, unfloored = pf.msr_response(
        means, uk, [2030, 2035], "midpoint", (net, linked)
    )
    assert [s.year for s in steps] == list(range(2026, 2038))
    assert steps[1].state.tnac_mt == pytest.approx(bank)
    monkeypatch.setattr(r, "INTERPOLATION", "midpoint")
    years = {p: r.period_years(p) for p in means}
    annual = net | r.window_annual(means, years, net)
    expected = r.simulate_msr(
        seed, sorted(annual), annual, linked | r.window_annual(uk, years, linked)
    )
    assert tnac[2035] == pytest.approx(expected[-1].state.tnac_mt)
    assert supply[2030] == pytest.approx(
        sum(s.auctioned_mt + s.free_allocated_mt for s in expected[2:7]) / 5
    )
    # bank of the model at the end of 2032: start + supply - emissions
    assert unfloored[2030] == pytest.approx(bank + 5 * (supply[2030] - 900.0), abs=1e-6)
