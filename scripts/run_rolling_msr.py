# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""
Rolling-window optimisation (two periods per window) with allowance banking
(TNAC) and the Market Stability Reserve (see msr_simulation.py).

Window (P1, P2) is a two-period perfect-foresight run of the workflow
(scripts/ets_workflow.py); P1 starts from the committed state of the previous
window. After the window has converged, P1's investments are committed and the
window moves on by one period. Within a window:

1. Supply guess per period (annual, real units): the real EU ETS1 cap
   averaged over the period's years, or, from the second window on, the MSR's
   supply for the previous window's planned net emissions.
2. The window is solved with a cumulative allowance bank instead of caps
   (ETS_TNAC_WINDOW -> TnacBalance in data/custom_extra_functionality.py): it
   starts at the committed bank of the previous window and must stay >= 0 at
   the end of both periods. Emissions are net of credited carbon removals.
3. The MSR simulation (msr_simulation.py, current EU law) runs again from
   history (end-2025) through the window's last year, with the committed net
   emissions of earlier windows and this window's net emissions, and returns
   the allowances actually auctioned/allocated and the TNAC.
4. New supply guess per period = the MSR's mean annual supply over that period,
   undamped unless the TNAC change flips sign (then halved); a steady drift of
   the TNAC inside the 833-1096 Mt band is shortened by a band jump (see
   BAND_JUMP_AFTER). --warm-start takes the first guesses from the converged
   supply of another run. Converged when
   the simulated TNAC changes by less than 0.003 GtC (11 Mt) between two
   iterations and the model's bank agrees with the MSR TNAC (see the
   tolerances below), at the end of both periods.
5. Commit: P1's capacities are written to committed/committed_<P1>.nc (the
   brownfield of the next window), P1's net emissions join the MSR history,
   and the model's own bank at the end of P1 is the next window's starting
   bank.

The first period's fleet is fixed at the optimum of a myopic solve of that
year with the stylised cap SEED_CAP_MT (+1 %, seed run <base>_seed<year>), so
the first window only dispatches it. The transmission grid follows the grid
path (scripts/build_grid_path.py): existing grid in the first period, then the
TYNDP/NEP projects.

Units: the MSR simulation runs in real EU ETS1 units; model quantities are
converted with SCOPE_SCALE (the model's share of real ETS1 emissions, see
ets_workflow.py): emissions enter the MSR divided by it, supply and the
starting bank leave it multiplied by it.

Periods (centred): a period's representative year t stands for
t-2..t+2 (2030 -> 2028-2032), so the period's mean real cap is the cap of t.
Years up to the last published TNAC (end-2025) are history: the 2025 period
only covers 2026-2027 in the ETS balance, its discount weight and the price
conversion (PF_PERIOD_YEARS, see solve_network.apply_period_years), and the
bank starts at the published end-2025 TNAC with the published 2025 MSR intake
decision (2/3 of it is withheld in 2026).

Run from the repo root inside the pixi environment:

    pixi run python scripts/run_rolling_msr.py --fixed-price-2025 73

Results in results/<base>_<SUFFIX><tag>/: windows/window_<P1>_<P2>.nc,
committed/committed_<P1>.nc, msr_state.csv, rolling_msr_summary.json.
Resumable: after each committed window the handed-on bank, the committed net
emissions by year, the summary and the yearly rows are stored in
rolling_msr_progress.json; a new start skips the committed windows (--fresh
starts over).
"""

import argparse
import csv
import json
import math
import os
import shutil
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pypsa

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import build_grid_path  # noqa: E402
import ets_workflow as w  # noqa: E402
import msr_simulation as msr  # noqa: E402

SCOPE_SCALE = w.SCOPE_SCALE
DEFAULT_CONFIG = REPO_ROOT / "config" / "config.ets_eur28.yaml"

# policy cap on credited carbon removals, real EU ETS Mt/yr per period
# (anchors {year: Mt/yr}, linear in between, flat outside): 50 until 2045, then
# up to 100 in 2060; credits count from the first period with
# zero cap (2040)
CREDIT_MAX_REAL_MT = {2045: 50.0, 2060: 100.0}
CREDIT_TAG = "_cr50to100"

# stylised ETS cap of the myopic seed solve of the first period (model Mt/yr)
SEED_CAP_MT = 1000.0
SEED_MARGIN = 0.01
# power and heat additions of the seed (2026-27) at most this share of the
# existing capacity per country and technology
SEED_BUILD_CAP = 0.25

# _cr<N>: credit cap
# _cov: ETS coverage revision (process emissions + steam cracker process share in
# ETS_CO2_PORTS, SCOPE_SCALE from EEA activity data without refining/coke)
# _crk: cracker furnace CC (HVC process emissions bus) + steel BOF CC cost fix
# _tg: grid = existing in 2025, then TYNDP/NEP projects (GRID_PATH_FILE)
# _lh: handover of the model's bank - the next window starts from it, the MSR is
# simulated again from history each iteration, TNAC-change convergence criterion
# _li: annual emissions interpolated linearly within each period for the MSR
# _dc: damping when a window does not settle, committed only when both tests pass
# _bj: damping only on a sign flip, band jump for a drift in the 833-1096 Mt band
SUFFIX = "rolling_msrc" + CREDIT_TAG + "_cov_crk_tg_lh_li_dc_bj"
LAST_HISTORIC_YEAR = max(msr.PUBLISHED_TNAC_MT)  # end-2025 TNAC is published
# A window converges when BOTH hold at the end of both periods:
# - the simulated TNAC changes by less than 0.003 GtC
#   (= 11 Mt CO2) between two iterations (scaled by the step, see below);
# - model and MSR agree: |model TNAC - MSR TNAC - inherited gap| <= 5 % x
#   max(MSR TNAC, 220 Mt), both without the floor at zero, so a deficit the MSR
#   floor hides still counts; the inherited gap is the one handed on by an
#   earlier unconverged window (zero otherwise). The 220 Mt floor makes the
#   smallest tolerance 11 Mt, as the TNAC criterion (with 50 Mt: 2.5 Mt at an
#   empty bank at the end of P2, which alone kept windows iterating)
TNAC_ITERATION_TOL_MT = 0.003 * 1000 * 44 / 12
CONSISTENCY_TOLERANCE = 0.05
TNAC_REF_FLOOR_MT = 220.0
# a slow drift in the 833-1096 Mt band needs 11-13 iterations with the band jump
MAX_ITERATIONS = 15
# weight of the MSR supply in the updated guess: undamped (1), halved (down to
# MIN_RELAXATION) only when the TNAC change flips sign (oscillation); a
# one-directional drift keeps the full step. Damping cannot fake convergence:
# the change is scaled by the step and the consistency test must hold too
SUPPLY_RELAXATION = 1.0
MIN_RELAXATION = 0.25
# band jump: in the 833-1096 Mt band the intake is TNAC - 833, so the TNAC at the
# end of P1 feeds back almost one to one and drifts by nearly the same amount
# every iteration. After BAND_JUMP_AFTER changes of the same sign with that TNAC
# in the band, the target is the fixed point extrapolated from the last changes
# d (geometric series, T + d q / (1 - q), q the smaller of the last two ratios
# d_k / d_k-1, as the decay is uneven), but at most up to BAND_EDGE_MARGIN_MT
# inside the band edge in the drift's direction - and that point when the change
# does not shrink (q >= 1). Inside, not beyond: past the upper edge the intake
# drops from 263 to 131.5 Mt (12 % rate after 2030), a jump across it bounces
# back; if the fixed point lies beyond the edge, the normal steps continue from
# there. The model's last change of net emissions is extended (at most
# MAX_JUMP_FACTOR times) until the
# simulated TNAC reaches the target; the next supply guess is the MSR's supply
# for these emissions. No jump when one normal step gets as far.
BAND_JUMP_AFTER = 3
BAND_EDGE_MARGIN_MT = 5.0
MAX_JUMP_FACTOR = 10.0


# --fixed-price-2025: periods with a fixed allowance price instead of the bank
# balance (for history-near years); the bank then starts after them from
# the MSR TNAC of their last year. First guess of their net emissions (real Mt/yr):
FIXED_PRICE: dict[int, float] = {}
FIXED_PRICE_FIRST_GUESS_MT = 1200.0


def credit_max_real_mt(period: int) -> float:
    """Credit cap (real Mt/yr) of a period, from the CREDIT_MAX_REAL_MT anchors."""
    years = sorted(CREDIT_MAX_REAL_MT)
    if period <= years[0]:
        return CREDIT_MAX_REAL_MT[years[0]]
    if period >= years[-1]:
        return CREDIT_MAX_REAL_MT[years[-1]]
    lo = max(y for y in years if y <= period)
    hi = min(y for y in years if y > period)
    return CREDIT_MAX_REAL_MT[lo] + (
        CREDIT_MAX_REAL_MT[hi] - CREDIT_MAX_REAL_MT[lo]
    ) * (period - lo) / (hi - lo)


def credit_env(horizons) -> dict[str, str]:
    """
    Environment for crediting carbon removals against the ETS cap: from the
    first period in which the real cap is 0, up to the credit cap of each
    period (ETS_CREDIT_MAX_MT, model units).
    """
    zero_cap = [y for y in horizons if msr.eu_ets_cap_mt(y) <= 0.0]
    if not zero_cap:  # runs ending before the cap reaches 0
        return {}
    return {
        "ETS_CREDIT_REMOVALS": "1",
        "ETS_CREDIT_REMOVALS_FROM_YEAR": str(min(zero_cap)),
        "ETS_CREDIT_MAX_MT": json.dumps(
            {str(p): SCOPE_SCALE * credit_max_real_mt(p) for p in horizons}
        ),
    }


def period_years(period: int) -> list[int]:
    """Future calendar years a period stands for: t-2..t+2 without history."""
    return [y for y in range(period - 2, period + 3) if y > LAST_HISTORIC_YEAR]


def check_bank(period: int, bank_real: float, bank_model_mt: float | None) -> None:
    """
    The bank implied by supply and measured net emissions must match the
    model's own EtsBank variable; a mismatch means the solve counted emissions
    differently from the driver (e.g. a stale constraint module).
    """
    if bank_model_mt is None:
        return
    model_real = bank_model_mt / SCOPE_SCALE
    if abs(model_real - bank_real) > max(5.0, 0.01 * abs(model_real)):
        raise RuntimeError(
            f"bank mismatch in {period}: driver {bank_real:.1f} Mt vs model EtsBank "
            f"{model_real:.1f} Mt (real units) - emissions accounting differs"
        )


def window_annual(
    net_real: dict[int, float],
    years: dict[int, list[int]],
    committed_net: dict[int, float],
) -> dict[int, float]:
    """
    Annual net emissions of a window's years, interpolated within each period
    (period means kept), starting from the last committed year.
    """
    start = committed_net[max(committed_net)] if committed_net else None
    return msr.interpolate_period_emissions(net_real, years, start_value=start)


def simulate_msr(state, years, net_real_by_year):
    """Step the MSR through `years`; return step results (real units)."""
    steps = []
    for year in years:
        result = msr.step(
            prev_state=state,
            cap_mt=msr.eu_ets_cap_mt(year),
            emissions_mt=net_real_by_year[year],
        )
        steps.append(result)
        state = result.state
    return steps


class SupplyUpdate:
    """
    Update rule of a window's supply guess: x_next = x + factor * (x_msr - x)
    for the supply of both periods (and the TNAC guess of a priced period), or
    a band jump (see BAND_JUMP_AFTER).
    """

    def __init__(self):
        self.relaxation = SUPPLY_RELAXATION
        self.step = 1.0  # factor of the update that produced the current guess
        self.previous_tnac: dict[int, float] | None = None
        self.previous_signed: dict[int, float] | None = None
        self.previous_from_jump = False  # previous_signed is a jump's own move
        # same-sign changes of the P1 TNAC inside the band, per unit step
        self.drift: list[float] = []
        self.jumps = 0
        self.kind = "step"

    def change(self, msr_tnac: dict[int, float]) -> tuple[float, float]:
        """
        Largest change of the MSR TNAC since the last iteration, raw and scaled
        by the step: a damped update moves the TNAC only by that fraction.
        """
        if self.previous_tnac is None:
            return math.inf, math.inf
        raw = max(abs(msr_tnac[p] - self.previous_tnac[p]) for p in msr_tnac)
        return raw, raw / self.step

    def next(self, msr_tnac: dict[int, float], y1: int) -> tuple[float, float | None]:
        """
        Record this iteration's MSR TNAC; return the weight of the MSR supply in
        the next guess and, for a band jump, the TNAC target at the end of P1.
        """
        signed = (
            {p: msr_tnac[p] - self.previous_tnac[p] for p in msr_tnac}
            if self.previous_tnac is not None
            else None
        )
        jumped = self.kind == "band jump"
        factor, target, self.kind = self.relaxation, None, "step"
        if signed is not None:
            # the jump's own move and the reversal right after it (an
            # overshoot) are no oscillation of the iteration: no damping
            if (
                self.previous_signed is not None
                and not jumped
                and not self.previous_from_jump
            ):
                p = max(signed, key=lambda q: abs(signed[q]))
                if signed[p] * self.previous_signed[p] < 0:  # oscillation
                    self.relaxation = max(MIN_RELAXATION, self.relaxation / 2)
                    factor, self.kind = self.relaxation, "damped step"
            lower, upper = msr.UPPER_THRESHOLD_MT, msr.SPECIAL_REGIME_UPPER_MT
            rate = signed[y1] / self.step
            if jumped or not lower < msr_tnac[y1] <= upper or rate == 0:
                # the change a jump causes says nothing about the drift
                self.drift = []
            elif self.drift and rate * self.drift[-1] < 0:
                self.drift = [rate]
            else:
                self.drift.append(rate)
            if len(self.drift) >= max(BAND_JUMP_AFTER, 3):
                edge = (
                    upper - BAND_EDGE_MARGIN_MT
                    if rate > 0
                    else lower + BAND_EDGE_MARGIN_MT
                )
                d = self.drift
                q = min(d[-1] / d[-2], d[-2] / d[-3])
                estimate = msr_tnac[y1] + rate * q / (1 - q) if q < 1 else edge
                goal = min(estimate, edge) if rate > 0 else max(estimate, edge)
                if abs(goal - msr_tnac[y1]) > abs(rate):
                    target, factor, self.kind = goal, 1.0, "band jump"
                    self.jumps += 1
        self.previous_tnac, self.previous_signed = msr_tnac, signed
        self.previous_from_jump = jumped
        self.step = factor
        return factor, target


def extend_to_target(
    msr_at: Callable[[dict[int, float]], tuple[dict, dict]],
    net: dict[int, float],
    previous_net: dict[int, float],
    y1: int,
    target: float,
) -> tuple[float, dict[int, float], dict[int, float]]:
    """
    Extend the last change of net emissions, net + m * (net - previous_net)
    with 0 <= m <= MAX_JUMP_FACTOR, until the MSR TNAC at the end of P1
    reaches `target` (bisection; the TNAC is monotone in m along the drift).
    Returns m and the MSR TNAC and supply for these emissions.
    """

    def at(m):
        return msr_at({p: net[p] + m * (net[p] - previous_net[p]) for p in net})

    def gap(m):
        return at(m)[0][y1] - target

    lo, hi = 0.0, MAX_JUMP_FACTOR
    if gap(lo) * gap(hi) > 0:  # target not reached: as far as allowed
        m = hi if abs(gap(hi)) < abs(gap(lo)) else lo
    else:
        for _ in range(40):
            mid = (lo + hi) / 2
            if gap(lo) * gap(mid) <= 0:
                hi = mid
            else:
                lo = mid
        m = hi
    tnac, supply = at(m)
    return m, tnac, supply


@dataclass
class WindowResult:
    iterations: int
    converged: bool
    res: dict
    supply_real: dict[int, float]
    net_real: dict[int, float]
    annual: dict[int, float]
    steps: list
    msr_tnac: dict[int, float]
    model_tnac: dict[int, float]
    jumps: int


def iterate_window(
    solve: Callable[[float, dict[int, float]], dict],
    y1: int,
    y2: int,
    years: dict[int, list[int]],
    bank_real: float,
    committed_net: dict[int, float],
    seed,
    supply_real: dict[int, float],
    tnac_guess: float | None = None,
    log: Callable[[str], None] = lambda m: print(m, flush=True),
) -> WindowResult:
    """
    MSR fixed-point loop of one window. `solve(start, supply_real)` solves the
    window from the bank (or, for a priced P1, the TNAC guess) `start` and
    returns the result dict of RollingRun.solve_window; `tnac_guess` is given
    for a window whose P1 has a fixed price.
    """
    priced = tnac_guess is not None
    window_years = years[y1] + years[y2]

    def msr_at(net_real: dict[int, float]):
        """MSR TNAC and mean annual supply per period for the window's net emissions."""
        annual = window_annual(net_real, years, committed_net)
        net_by_year = {**committed_net, **annual}
        all_steps = simulate_msr(seed, sorted(net_by_year), net_by_year)
        steps = all_steps[-len(window_years) :]
        tnac, supply, offset = {}, {}, 0
        for p in (y1, y2):
            period_steps = steps[offset : offset + len(years[p])]
            offset += len(years[p])
            tnac[p] = period_steps[-1].state.tnac_mt
            supply[p] = sum(
                s.auctioned_mt + s.free_allocated_mt for s in period_steps
            ) / len(years[p])
        return tnac, supply

    update = SupplyUpdate()
    converged = False
    previous_net = None
    for iteration in range(1, MAX_ITERATIONS + 1):
        log(
            f"[rolling-msr] window {y1}-{y2} iter {iteration}: bank={bank_real:.1f} "
            f"supply={ {p: round(s, 1) for p, s in supply_real.items()} } (real Mt/yr)"
        )
        res = solve(tnac_guess if priced else bank_real, supply_real)
        net_real = {p: res["net_model_mt"][p] / SCOPE_SCALE for p in (y1, y2)}
        annual = window_annual(net_real, years, committed_net)
        net_by_year = {**committed_net, **annual}
        all_steps = simulate_msr(seed, sorted(net_by_year), net_by_year)
        steps = all_steps[-len(window_years) :]

        # MSR TNAC without the floor at zero (a deficit the floor hides stays visible)
        unfloored, running = {}, seed.tnac_mt
        for s in all_steps:
            running += s.auctioned_mt + s.free_allocated_mt - net_by_year[s.year]
            unfloored[s.year] = running
        # gap the window starts with: the model bank handed on vs the MSR at the
        # end of the committed years (non-zero after an unconverged window); the
        # window cannot close it, so the consistency test measures the gap on top
        inherited = bank_real - (
            unfloored[max(committed_net)] if committed_net else seed.tnac_mt
        )
        model_tnac, msr_tnac, msr_supply, model_raw, msr_raw = {}, {}, {}, {}, {}
        cum, offset = bank_real, 0
        for p in (y1, y2):
            if priced and p == y1:
                cum = tnac_guess  # no bank in the priced period: the model starts from this TNAC
            else:
                cum += len(years[p]) * (supply_real[p] - net_real[p])
                check_bank(p, cum, res["bank_model_mt"][p])
            model_tnac[p] = max(cum, 0.0)
            model_raw[p], msr_raw[p] = cum, unfloored[years[p][-1]]
            period_steps = steps[offset : offset + len(years[p])]
            offset += len(years[p])
            msr_tnac[p] = period_steps[-1].state.tnac_mt
            msr_supply[p] = sum(
                s.auctioned_mt + s.free_allocated_mt for s in period_steps
            ) / len(years[p])
        raw_change, change = update.change(msr_tnac)
        log(
            f"[rolling-msr] window {y1}-{y2} iter {iteration}: net={ {p: round(v, 1) for p, v in net_real.items()} } "
            f"price={res['price_eur_per_t']} model_tnac={ {p: round(v, 1) for p, v in model_tnac.items()} } "
            f"msr_tnac={ {p: round(v, 1) for p, v in msr_tnac.items()} } "
            f"model-msr={ {p: round(model_tnac[p] - msr_tnac[p], 1) for p in (y1, y2)} } "
            f"unfloored model-msr={ {p: round(model_raw[p] - msr_raw[p], 1) for p in (y1, y2)} } "
            f"inherited={inherited:.1f} msr_tnac_change={raw_change:.1f} Mt (/step {update.step:g} = {change:.1f})"
        )
        consistent = all(
            abs(model_raw[p] - msr_raw[p] - inherited)
            <= CONSISTENCY_TOLERANCE * max(abs(msr_raw[p]), TNAC_REF_FLOOR_MT)
            for p in (y1, y2)
        )
        if change <= TNAC_ITERATION_TOL_MT and consistent:
            converged = True
            break
        if iteration == MAX_ITERATIONS:
            break
        factor, target = update.next(msr_tnac, y1)
        if target is not None and previous_net is not None:
            m, jump_tnac, jump_supply = extend_to_target(
                msr_at, net_real, previous_net, y1, target
            )
            log(
                f"[rolling-msr] window {y1}-{y2}: band jump - TNAC end of {years[y1][-1]} "
                f"{msr_tnac[y1]:.1f} Mt -> {jump_tnac[y1]:.1f} Mt (target {target:.0f}) with "
                f"{m:.2f} x the last change of net emissions"
            )
            supply_real = jump_supply
            if priced:
                tnac_guess = jump_tnac[y1]
        else:
            if update.kind != "step":
                log(
                    f"[rolling-msr] window {y1}-{y2}: {update.kind} with factor {factor:.2f} "
                    f"(TNAC end of {years[y1][-1]} {msr_tnac[y1]:.1f} Mt)"
                )
            supply_real = {
                p: supply_real[p] + factor * (msr_supply[p] - supply_real[p])
                for p in (y1, y2)
            }
            if priced:
                tnac_guess += factor * (msr_tnac[y1] - tnac_guess)
        previous_net = net_real
    if not converged:
        log(
            f"[rolling-msr] WARNING: window {y1}-{y2} not converged after {MAX_ITERATIONS} iterations"
        )
    return WindowResult(
        iteration,
        converged,
        res,
        supply_real,
        net_real,
        annual,
        steps,
        msr_tnac,
        model_tnac,
        update.jumps,
    )


class RollingRun:
    """
    Paths, config overlays and environment of one run on the shared resources
    of the base config (also used by cluster/run_perfect_msr_2060.py).
    """

    def __init__(self, args, suffix: str = SUFFIX):
        self.configfiles = [Path(f).resolve() for f in args.configfile]
        config = w.load_config(self.configfiles)
        self.base = config["run"]["name"]
        self.horizons = [int(y) for y in config["planning_horizons"]]
        self.windows = list(zip(self.horizons[:-1], self.horizons[1:]))
        self.run = f"{self.base}_{suffix}{args.tag}"
        self.seed_run = f"{self.base}_seed{self.horizons[0]}{getattr(args, 'seed_tag', '')}"
        self.shared = REPO_ROOT / "resources" / self.base
        self.results = REPO_ROOT / "results" / self.run
        self.cores = args.cores
        self.grid_path = (
            Path(args.grid_path).resolve()
            if args.grid_path
            else self.shared / "grid_path.csv"
        )
        self.extra = {"ets_window": {"grid_path_file": w.repo_path(self.grid_path)}}
        self.solver_options = config["solving"]["solver"]["options"]
        if args.threads is not None:
            self.extra["solving"] = {
                "solver_options": {self.solver_options: {"threads": args.threads}}
            }
        if args.seq_limit:
            limits = {int(y): float(v) for y, v in json.loads(args.seq_limit).items()}
            self.extra["sector"] = {"co2_sequestration_potential": limits}
            print(f"[ets] CO2 sequestration limits: {limits} Mt/yr", flush=True)
        self.env = {}

    def snakemake(self, overlay: Path, targets, env: dict, rebuild: bool | None = True):
        w.run_snakemake(
            [*self.configfiles, overlay], targets, env, self.cores, rebuild=rebuild
        )

    def common_env(self) -> dict:
        env = w.base_env()
        env["ETS_SPARSE_EMISSIONS"] = "1"
        env["GRID_PATH_FILE"] = w.repo_path(self.grid_path)
        env.update(self.env)
        return env

    def prepare(self) -> None:
        """
        Shared resources needed before the first solve: the grid path (from
        the clustered network), the industrial demand of every horizon
        (ETS_EU_LEVEL_SHARE) and the processed costs of every horizon. All are
        brought up to date here (Snakemake compares file dates), so no later
        solve rebuilds a shared file - a run in parallel on the same shared
        resources would otherwise hit Snakemake's lock.
        """
        overlay = w.write_overlay(
            self.results / "config" / "base.yaml", {"run": {"name": self.base}}
        )
        self.snakemake(
            overlay,
            [
                self.shared / "networks" / "clustered.nc",
                self.shared / "transmission_projects" / "new_lines.csv",
                *[
                    self.shared / f"industrial_energy_demand_{y}.csv"
                    for y in self.horizons
                ],
                *[self.shared / f"costs_{y}_processed.csv" for y in self.horizons],
            ],
            w.base_env(),
            rebuild=None,
        )
        if not self.grid_path.exists():
            path = build_grid_path.build(self.shared)
            path.to_csv(self.grid_path, index=False)
            print(f"[rolling-msr] grid path written to {self.grid_path}", flush=True)
        self.env["ETS_EU_LEVEL_SHARE"] = json.dumps(
            w.eu_level_shares(self.shared, self.horizons)
        )
        # also for the emission measurement in this process (ets_scope)
        os.environ["ETS_EU_LEVEL_SHARE"] = self.env["ETS_EU_LEVEL_SHARE"]

    def seed(self) -> Path:
        """
        Myopic solve of the first period with the stylised cap; the first
        window fixes its fleet at this optimum. Its emissions are the
        reference of the non-ETS cap path (--non-ets-reduction).
        """
        y0 = self.horizons[0]
        solved = REPO_ROOT / "results" / self.seed_run / "networks" / f"solved_{y0}.nc"
        overlay = w.write_overlay(
            REPO_ROOT / "results" / self.seed_run / "config" / "seed.yaml",
            w.merge(
                {
                    "run": {
                        "name": self.seed_run,
                        "shared_resources": {
                            "policy": self.base,
                            "exclude": w.PER_RUN,
                        },
                    },
                    "foresight": "myopic",
                    "planning_horizons": [y0],
                },
                self.extra,
            ),
        )
        env = self.common_env()
        env["ETS_CAP_MT"] = str(SEED_CAP_MT)
        env["FIRST_HORIZON_BUILD_CAP"] = str(SEED_BUILD_CAP)
        self.snakemake(overlay, solved, env, rebuild=False)
        emissions_json = solved.parent.parent / f"emissions_{y0}.json"
        if not emissions_json.exists():
            n = pypsa.Network(str(solved))
            total = w.atmosphere_emissions_mt(n)
            ets = w.ets_emissions_mt(n, y0)
            emissions = {"total_mt": total, "ets_mt": ets, "non_ets_mt": total - ets}
            w.dump_json(emissions_json, emissions)
            print(
                f"[rolling-msr] seed {y0}: ETS price "
                f"{n.meta.get('ets_cap_shadow_price_eur_per_t')} EUR/t, "
                f"emissions (Mt/yr) {emissions}",
                flush=True,
            )
        return solved

    def non_ets_caps(self, reduction: float) -> dict[str, float]:
        """
        Cap on all emissions outside the ETS, falling linearly from the level
        of the seed solve by `reduction` until 2050, then flat.
        """
        y0 = self.horizons[0]
        reference = json.loads(
            (REPO_ROOT / "results" / self.seed_run / f"emissions_{y0}.json").read_text()
        )["non_ets_mt"]
        caps = {
            str(y): reference * (1 - reduction * min(y - y0, 2050 - y0) / (2050 - y0))
            for y in self.horizons
            if y > y0
        }
        print(
            f"[rolling-msr] non-ETS cap (Mt/yr, {y0} level {reference:.1f}): "
            f"{ {y: round(c, 1) for y, c in caps.items()} }",
            flush=True,
        )
        return caps

    def window_file(self, y1: int, y2: int) -> Path:
        return self.results / "windows" / f"window_{y1}_{y2}.nc"

    def committed_file(self, period: int) -> Path:
        return self.results / "committed" / f"committed_{period}.nc"

    def window_overlay(self, years: tuple[int, int], seed: Path) -> Path:
        y1, y2 = years
        extra = self.extra
        brownfield = None
        if y1 == self.horizons[0]:
            extra = w.merge(
                extra,
                {
                    "ets_window": {
                        "fixed_first_horizon": w.repo_path(seed),
                        "fixed_first_horizon_margin": SEED_MARGIN,
                    }
                },
            )
        else:
            brownfield = self.committed_file(self.horizons[self.horizons.index(y1) - 1])
        return w.window_config(
            self.results / "config" / f"window_{y1}_{y2}.yaml",
            self.run,
            self.base,
            years,
            brownfield,
            extra,
        )

    def clear_composed(self, years) -> None:
        """Composed networks of the run (rebuilt for every window)."""
        for y in years:
            (
                REPO_ROOT / "resources" / self.run / "networks" / f"composed_{y}.nc"
            ).unlink(missing_ok=True)

    def solve_window(
        self,
        overlay: Path,
        years: tuple[int, int],
        bank_real: float,
        supply_real: dict[int, float],
    ) -> dict:
        env = self.common_env()
        env["PYPSA_SKIP_IIS"] = "1"  # infeasible window: fail at once, no IIS
        env["GRID_PATH_IDLE_FIX"] = "1"  # no capacity for links not yet active
        env["ETS_TNAC_WINDOW"] = json.dumps(
            {
                "initial_tnac_mt": SCOPE_SCALE * bank_real,
                "supply_by_year": {
                    str(y): SCOPE_SCALE * supply_real[y]
                    for y in years
                    if y not in FIXED_PRICE
                },
            }
        )
        env["ETS_FIXED_PRICE"] = json.dumps(
            {str(y): FIXED_PRICE[y] for y in years if y in FIXED_PRICE}
        )
        env["PF_PERIOD_YEARS"] = json.dumps({str(p): period_years(p) for p in years})
        target = self.results / "networks" / f"solved_{years[1]}.nc"
        self.snakemake(overlay, target, env)
        n = pypsa.Network(str(target))
        gross = w.ets_emissions_by_period_mt(n)
        total = w.atmosphere_emissions_by_period_mt(n)
        credit = n.meta.get("ets_removal_credit_mt", {})
        net_model = {
            y: gross[y] - credit.get(f"EtsRemovalCredit-{y}", 0.0) for y in years
        }
        out = {
            "net_model_mt": net_model,
            "gross_model_mt": {y: gross[y] for y in years},
            # everything outside the ETS (all non-EU emissions included), and its
            # cap's price where NON_ETS_CAP_MT is set
            "non_ets_model_mt": {y: total[y] - net_model[y] for y in years},
            "non_ets_price_eur_per_t": {
                y: n.meta.get("non_ets_price_eur_per_t_by_year", {}).get(str(y))
                for y in years
            },
            "price_eur_per_t": {
                y: n.meta.get("ets_tnac_price_eur_per_t_by_year", {}).get(str(y))
                for y in years
            },
            "bank_model_mt": {
                y: n.meta.get("ets_bank_mt_by_year", {}).get(str(y)) for y in years
            },
        }
        del n
        return out

    def resume_from(self, source_run: str, n_windows: int) -> None:
        """
        Take over the first n committed windows of another run (windows,
        committed networks and progress) so this run continues from there with
        its own settings.
        """
        src = REPO_ROOT / "results" / source_run
        progress = json.loads((src / "rolling_msr_progress.json").read_text())
        keep = progress["committed_windows"][:n_windows]
        windows = [tuple(int(y) for y in k.split("-")) for k in keep]
        for y1, y2 in windows:
            for f in (self.window_file(y1, y2), self.committed_file(y1)):
                f.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src / f.relative_to(self.results), f)
        years = {y for y1, _ in windows for y in period_years(y1)}
        summary = {k: v for k, v in progress["summary"].items() if k in keep}
        last_y1 = windows[-1][0]
        bank_real = summary[keep[-1]]["bank_model_mt"][str(last_y1)] / SCOPE_SCALE
        w.dump_json(
            self.results / "rolling_msr_progress.json",
            {
                "committed_windows": keep,
                "bank_real": bank_real,
                "committed_net_by_year": {
                    y: v
                    for y, v in progress["committed_net_by_year"].items()
                    if int(y) in years
                },
                "rows": [r for r in progress["rows"] if r["window"] in keep],
                "summary": summary,
                "resumed_from": source_run,
            },
        )
        print(
            f"[rolling-msr] took over windows {keep} from {source_run}; "
            f"bank {bank_real:.1f} Mt (real)",
            flush=True,
        )


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--configfile",
        nargs="+",
        default=[str(DEFAULT_CONFIG)],
        help="base config files (run.name = shared resources of all windows)",
    )
    parser.add_argument(
        "--max-windows",
        type=int,
        default=None,
        help="stop after this many windows (testing)",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="solver threads (default: as in the config)",
    )
    parser.add_argument("--cores", type=int, default=4, help="Snakemake cores")
    parser.add_argument(
        "--fresh", action="store_true", help="ignore stored progress and start at 2025"
    )
    parser.add_argument(
        "--tag", default="", help="appended to the run name, e.g. _seq450"
    )
    parser.add_argument(
        "--seed-tag",
        default="",
        help="appended to the seed run name (a seed for config overlays that change the network)",
    )
    parser.add_argument(
        "--seq-limit",
        default=None,
        help='JSON {"year": Mt/yr} overriding co2_sequestration_potential, e.g. {"2055": 450}',
    )
    parser.add_argument(
        "--resume-from",
        default=None,
        help="suffix of a run whose first committed windows are taken over (with --resume-windows)",
    )
    parser.add_argument("--resume-windows", type=int, default=None)
    parser.add_argument(
        "--warm-start",
        default=None,
        help="suffix of a run whose converged supply per window is the first guess "
        "(sensitivity variants of a base run; same fixed point, fewer iterations)",
    )
    parser.add_argument(
        "--fixed-price-2025",
        type=float,
        default=None,
        help="fixed allowance price (EUR/t) for the 2025 period instead of the bank (test _p25)",
    )
    parser.add_argument(
        "--non-ets-reduction",
        type=float,
        default=None,
        help="cap on all emissions outside the ETS, falling linearly from the 2025 level "
        "(myopic 2025 optimum of the seed run) by this fraction until 2050, then flat",
    )
    parser.add_argument(
        "--grid-path",
        default=None,
        help="transmission path CSV instead of the one built from the shared resources",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rr = RollingRun(args)
    if args.fixed_price_2025 is not None:
        FIXED_PRICE[rr.horizons[0]] = args.fixed_price_2025

    rr.prepare()
    seed_network = rr.seed()
    rr.env.update(credit_env(rr.horizons))
    if args.non_ets_reduction is not None:
        rr.env["NON_ETS_CAP_MT"] = json.dumps(rr.non_ets_caps(args.non_ets_reduction))

    out_csv = rr.results / "msr_state.csv"
    summary_path = rr.results / "rolling_msr_summary.json"
    progress_path = rr.results / "rolling_msr_progress.json"
    print(f"[rolling-msr] run={rr.run} scope scale={SCOPE_SCALE:.4f}", flush=True)
    if args.resume_from and not progress_path.exists():
        source = rr.run[: -len(SUFFIX + args.tag)] + args.resume_from
        rr.resume_from(source, args.resume_windows)
    warm = {}
    if args.warm_start:
        source = rr.run[: -len(SUFFIX + args.tag)] + args.warm_start
        warm = json.loads(
            (REPO_ROOT / "results" / source / "rolling_msr_summary.json").read_text()
        )
        print(f"[rolling-msr] first supply guesses from {source}", flush=True)

    # the next window starts from the model's own bank at the end of the
    # committed period, and in every iteration the MSR is simulated again from
    # history (end-2025) over all committed years and the window's years
    seed = msr.seed_state_from_published_tnac(LAST_HISTORIC_YEAR)
    bank_real = seed.tnac_mt
    committed_net = {}  # calendar year -> committed net ETS emissions (real Mt/yr)
    rows, summary, committed_windows = [], {}, []
    if progress_path.exists() and not args.fresh:
        progress = json.loads(progress_path.read_text())
        bank_real = progress["bank_real"]
        committed_net = {
            int(y): v for y, v in progress["committed_net_by_year"].items()
        }
        rows, summary, committed_windows = (
            progress["rows"],
            progress["summary"],
            progress["committed_windows"],
        )
        print(f"[rolling-msr] resuming after windows {committed_windows}", flush=True)

    for y1, y2 in rr.windows[: args.max_windows]:
        if f"{y1}-{y2}" in committed_windows:
            continue
        overlay = rr.window_overlay((y1, y2), seed_network)
        rr.clear_composed((y1, y2))

        years = {y1: period_years(y1), y2: period_years(y2)}
        priced = y1 in FIXED_PRICE
        if priced:  # the bank starts after y1: TNAC at the end of y1 from the MSR
            guess = window_annual(
                {y1: FIXED_PRICE_FIRST_GUESS_MT}, {y1: years[y1]}, committed_net
            )
            tnac_guess = simulate_msr(
                seed, sorted({**committed_net, **guess}), {**committed_net, **guess}
            )[-1].state.tnac_mt
            print(
                f"[rolling-msr] window {y1}-{y2}: {y1} at a fixed price of {FIXED_PRICE[y1]:g} EUR/t, "
                f"bank from the end of {years[y1][-1]} (first guess {tnac_guess:.1f} Mt)",
                flush=True,
            )
        window_years = years[y1] + years[y2]
        supply_real = {
            p: sum(msr.eu_ets_cap_mt(y) for y in ys) / len(ys)
            for p, ys in years.items()
        }
        # better first guess (same fixed point): the MSR's supply for the
        # previous window's planned net emissions in y1, which counts the
        # releases from the reserve that the bare cap leaves out (e.g. ~400 Mt
        # in 2038-2047 once the TNAC is below 400 Mt)
        previous = (
            f"{rr.horizons[rr.horizons.index(y1) - 1]}-{y1}"
            if y1 > rr.horizons[0]
            else None
        )
        if previous in summary:
            estimate = summary[previous]["net_model_mt"][str(y1)] / SCOPE_SCALE
            guess_net = {
                **committed_net,
                **window_annual({y1: estimate, y2: estimate}, years, committed_net),
            }
            guess_steps = simulate_msr(seed, sorted(guess_net), guess_net)[
                -len(window_years) :
            ]
            offset = 0
            for p in (y1, y2):
                period_steps = guess_steps[offset : offset + len(years[p])]
                offset += len(years[p])
                supply_real[p] = sum(
                    s.auctioned_mt + s.free_allocated_mt for s in period_steps
                ) / len(years[p])
            print(
                f"[rolling-msr] window {y1}-{y2}: first supply guess from the MSR with net {estimate:.1f} Mt/yr "
                f"(previous window's {y1})",
                flush=True,
            )
        if f"{y1}-{y2}" in warm:
            base = warm[f"{y1}-{y2}"]
            supply_real = {p: base["supply_real_mt"][str(p)] for p in (y1, y2)}
            if priced:
                tnac_guess = base["msr_tnac_real_mt"][str(y1)]
            print(
                f"[rolling-msr] window {y1}-{y2}: first supply guess from the warm start "
                f"{ {p: round(v, 1) for p, v in supply_real.items()} }",
                flush=True,
            )

        def solve(start: float, supply: dict[int, float]) -> dict:
            res = rr.solve_window(overlay, (y1, y2), start, supply)
            if priced:
                res["price_eur_per_t"][y1] = FIXED_PRICE[y1]
            return res

        out = iterate_window(
            solve,
            y1,
            y2,
            years,
            bank_real,
            committed_net,
            seed,
            supply_real,
            tnac_guess if priced else None,
        )
        iteration, res, supply_real = out.iterations, out.res, out.supply_real
        annual, steps, msr_tnac, model_tnac = (
            out.annual,
            out.steps,
            out.msr_tnac,
            out.model_tnac,
        )

        window_nc = rr.window_file(y1, y2)
        window_nc.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(rr.results / "networks" / f"solved_{y2}.nc", window_nc)
        summary[f"{y1}-{y2}"] = {
            "iterations": iteration,
            **{k: {str(p): v for p, v in res[k].items()} for k in res},
            "supply_real_mt": {str(p): v for p, v in supply_real.items()},
            "msr_tnac_real_mt": {str(p): v for p, v in msr_tnac.items()},
            "model_tnac_real_mt": {str(p): v for p, v in model_tnac.items()},
        }
        w.dump_json(summary_path, summary)

        # commit P1 (and, in the last window, P2 as well): its net emissions enter
        # every later MSR simulation, its model bank is the next window's start
        committed = (y1, y2) if (y1, y2) == rr.windows[-1] else (y1,)
        n_commit = sum(len(years[p]) for p in committed)
        for msr_step, year in zip(steps[:n_commit], window_years[:n_commit]):
            period = y1 if year in years[y1] else y2
            committed_net[year] = annual[year]
            rows.append(
                {
                    "year": year,
                    "period": period,
                    "window": f"{y1}-{y2}",
                    "iterations": iteration,
                    "real_cap_mt": msr.eu_ets_cap_mt(year),
                    "supply_guess_real_mt": supply_real[period],
                    "net_emissions_real_mt": annual[year],
                    "price_eur_per_t": res["price_eur_per_t"][period],
                    "auctioned_real_mt": msr_step.auctioned_mt,
                    "intake_real_mt": msr_step.intake_mt,
                    "outtake_real_mt": msr_step.outtake_mt,
                    "cancellation_real_mt": msr_step.cancellation_mt,
                    "intake_decision_real_mt": msr_step.state.decision_mt,
                    "tnac_real_mt": msr_step.state.tnac_mt,
                    "msr_stock_real_mt": msr_step.state.msr_stock_mt,
                    "model_bank_real_mt": model_tnac[period]
                    if year == years[period][-1]
                    else None,
                }
            )
        bank_model = res["bank_model_mt"].get(y1)
        if priced:  # no model bank in a priced period: hand on the MSR TNAC
            bank_real = msr_tnac[y1]
        else:
            bank_real = (
                bank_model / SCOPE_SCALE if bank_model is not None else model_tnac[y1]
            )
        with open(out_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

        w.committed_network(window_nc, y1, rr.committed_file(y1))
        committed_windows.append(f"{y1}-{y2}")
        w.dump_json(
            progress_path,
            {
                "committed_windows": committed_windows,
                "bank_real": bank_real,
                "committed_net_by_year": {str(y): v for y, v in committed_net.items()},
                "rows": rows,
                "summary": summary,
            },
        )
        print(
            f"[rolling-msr] window {y1}-{y2} committed after {iteration} iterations; end of {years[y1][-1]}: "
            f"model bank {bank_real:.1f} Mt (handed on), MSR TNAC {msr_tnac[y1]:.1f} Mt (real)",
            flush=True,
        )

    print(f"[rolling-msr] done: {out_csv}, {summary_path}", flush=True)


if __name__ == "__main__":
    main()
