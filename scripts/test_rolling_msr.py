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

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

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
    s = r.SCOPE_SCALE
    return {
        "net_model_mt": {p: s * v for p, v in net.items()},
        "price_eur_per_t": {Y1: price, Y2: price * GROWTH},
        "bank_model_mt": {Y1: s * bank1, Y2: s * bank2},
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


def run_window(solve, monkeypatch, max_iterations=20, jump=True):
    monkeypatch.setattr(r, "MAX_ITERATIONS", max_iterations)
    monkeypatch.setattr(r, "BAND_JUMP_AFTER", 3 if jump else 99)
    seed = msr.seed_state_from_published_tnac(r.LAST_HISTORIC_YEAR)
    steps = r.simulate_msr(seed, sorted(COMMITTED), COMMITTED)
    bank = seed.tnac_mt + sum(
        s.auctioned_mt + s.free_allocated_mt - COMMITTED[s.year] for s in steps
    )
    supply = {
        p: sum(msr.eu_ets_cap_mt(y) for y in ys) / len(ys) for p, ys in YEARS.items()
    }
    return r.iterate_window(
        solve, Y1, Y2, YEARS, bank, COMMITTED, seed, supply, log=lambda m: None
    )


def feed(update, tnacs):
    """Feed P1/P2 TNAC pairs to a SupplyUpdate; return the (factor, target) pairs."""
    return [update.next({Y1: t1, Y2: t2}, Y1) for t1, t2 in tnacs]


def test_monotone_drift_keeps_the_full_step():
    update = r.SupplyUpdate()
    out = feed(update, [(500, 100), (560, 90), (610, 80), (650, 70)])
    assert [f for f, _ in out] == [1.0] * 4
    assert update.relaxation == 1.0


def test_sign_flip_halves_the_step_down_to_the_minimum():
    update = r.SupplyUpdate()
    out = feed(update, [(500, 0), (600, 0), (550, 0), (580, 0), (560, 0), (570, 0)])
    assert [f for f, _ in out] == [1.0, 1.0, 0.5, 0.25, 0.25, 0.25]


def test_change_is_scaled_by_a_damped_step():
    update = r.SupplyUpdate()
    feed(update, [(500, 0), (600, 0), (550, 0)])  # flip: next step 0.5
    raw, scaled = update.change({Y1: 545, Y2: 0})
    assert raw == pytest.approx(5)
    assert scaled == pytest.approx(10)


def test_band_jump_to_the_edge_when_the_drift_does_not_shrink():
    update = r.SupplyUpdate()
    out = feed(update, [(860, 0), (880, 0), (900, 0), (920, 0)])
    assert out[-1] == (
        1.0,
        msr.SPECIAL_REGIME_UPPER_MT - r.BAND_EDGE_MARGIN_MT,
    )
    assert update.jumps == 1


def test_band_jump_downwards_to_the_lower_edge():
    update = r.SupplyUpdate()
    out = feed(update, [(1050, 0), (1030, 0), (1010, 0), (990, 0)])
    assert out[-1][1] == msr.UPPER_THRESHOLD_MT + r.BAND_EDGE_MARGIN_MT


def test_band_jump_to_the_extrapolated_fixed_point_when_the_drift_shrinks():
    update = r.SupplyUpdate()
    # changes 40, 32, 25.6 (q = 0.8): fixed point 900 + 25.6 * 4 = 1002.4
    out = feed(update, [(828, 0), (868, 0), (900, 0), (925.6, 0)])
    assert out[-1][1] == pytest.approx(925.6 + 25.6 * 0.8 / 0.2)


def test_no_band_jump_when_one_step_gets_there():
    update = r.SupplyUpdate()
    # changes 40, 20, 10 (q = 0.5): fixed point only 10 Mt ahead
    out = feed(update, [(840, 0), (880, 0), (900, 0), (910, 0)])
    assert out[-1] == (1.0, None)
    assert update.jumps == 0


def test_no_band_jump_outside_the_band():
    update = r.SupplyUpdate()
    out = feed(update, [(1200, 0), (1220, 0), (1240, 0), (1260, 0)])
    assert all(target is None for _, target in out)


def test_no_damping_for_the_overshoot_of_a_jump():
    update = r.SupplyUpdate()
    feed(update, [(860, 0), (880, 0), (900, 0), (920, 0)])  # jump
    factor, _ = update.next({Y1: 1080, Y2: 0}, Y1)  # jump moved it up
    assert factor == 1.0
    factor, _ = update.next({Y1: 1070, Y2: 0}, Y1)  # overshoot comes back
    assert factor == 1.0
    assert update.relaxation == 1.0
    factor, _ = update.next({Y1: 1080, Y2: 0}, Y1)  # a real oscillation
    assert factor == 0.5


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


def test_linear_model_converges_with_model_and_msr_consistent(monkeypatch):
    out = run_window(linear_model(900, 800, 3), monkeypatch, max_iterations=10)
    assert out.converged


def test_drift_in_the_band_converges_only_with_the_jump(monkeypatch):
    model = flat_price_model(start_tnac=1300, share=0.6)
    without = run_window(model, monkeypatch, jump=False)
    model = flat_price_model(start_tnac=1300, share=0.6)
    with_jump = run_window(model, monkeypatch)
    assert not without.converged
    assert with_jump.converged and with_jump.jumps > 0
    assert (
        msr.SPECIAL_REGIME_UPPER_MT - 15
        < with_jump.msr_tnac[Y1]
        <= msr.SPECIAL_REGIME_UPPER_MT
    )


@pytest.mark.parametrize("start_tnac, share", [(1200, 0.5), (1400, 0.4), (1600, 0.3)])
def test_jump_does_not_slow_down_a_converging_window(monkeypatch, start_tnac, share):
    without = run_window(flat_price_model(start_tnac, share), monkeypatch, jump=False)
    with_jump = run_window(flat_price_model(start_tnac, share), monkeypatch)
    assert without.converged and with_jump.converged
    assert with_jump.iterations <= without.iterations
    assert with_jump.msr_tnac[Y1] == pytest.approx(without.msr_tnac[Y1], abs=10)
