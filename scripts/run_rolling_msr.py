# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""
Rolling-window optimisation (two periods per window, three in the first one
with --first-window-periods 3) with allowance banking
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
3. The MSR simulation (msr_simulation.py; current EU law, or the review
   proposal with --ets-review) runs again from
   history (end-2025) through the window's last year, with the committed net
   emissions of earlier windows and this window's net emissions, and returns
   the allowances actually auctioned/allocated and the TNAC.
4. New supply guess per period = the MSR's mean annual supply over that period,
   by a secant step per period; a steady drift of the TNAC inside the
   833-1096 Mt band is shortened by a band jump (see BAND_JUMP_AFTER).
   --warm-start takes the first guesses from the converged supply of another
   run. Converged when the model's bank and the MSR TNAC, both unfloored, agree
   within GAP_TOL_MT (50 Mt, after the inherited gap) at the end of both
   periods, at a fixed point, or on a look-ahead swing (see below).
5. Commit: P1's capacities are written to committed/committed_<P1>.nc (the
   brownfield of the next window), P1's net emissions join the MSR history,
   and the model's own bank at the end of P1 is the next window's starting
   bank.

The first period's fleet is fixed at the optimum of a myopic solve of that
year with the stylised cap SEED_CAP_MT (+1 %, seed run <base>_seed<year>), so
the first window only dispatches it. The transmission grid follows the grid
path (scripts/build_grid_path.py): existing grid in the first period, then the
TYNDP/NEP projects.

Units: the model and the MSR simulation both work in real EU ETS1 units: the
model covers the ETS scope (aviation and maritime, --ets-transport; refining
and oil and gas production, config/config.fuelsupply.yaml; see
ets_workflow.py for what stays outside).

Periods (centred): a period's representative year t stands for
t-2..t+2 (2030 -> 2028-2032), so the period's mean real cap is the cap of t.
Years up to the last published TNAC (end-2025) are history: the 2025 period
only covers 2026-2027 in the ETS balance, its discount weight and the price
conversion (PF_PERIOD_YEARS, see solve_network.apply_period_years), and the
bank starts at the published end-2025 TNAC (seed_state; 173 Mt less with
--ets-review) with the published 2025 MSR intake decision (2/3 of it is
withheld in 2026).

Run from the repo root inside the pixi environment:

    pixi run python scripts/run_rolling_msr.py

Results in results/<base>_<SUFFIX><tag>/: windows/window_<P1>_<P2>.nc,
committed/committed_<P1>.nc, msr_state.csv, rolling_msr_summary.json.
Resumable: after each committed window the handed-on bank, the committed net
emissions by year, the summary and the yearly rows are stored in
rolling_msr_progress.json; a new start skips the committed windows (--fresh
starts over).
"""

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import sys
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import pypsa
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import build_grid_path  # noqa: E402
import ets_workflow as w  # noqa: E402
import industrial_bank as ib  # noqa: E402
import msr_simulation as msr  # noqa: E402

DEFAULT_CONFIG = REPO_ROOT / "config" / "config.ets_eur28.yaml"

# policy cap on credited carbon removals, real EU ETS Mt/yr per period
# (anchors {year: Mt/yr}, linear in between, flat outside): 50 until 2045, then
# up to 100 in 2060; credits count from the first period with
# zero cap (2040)
CREDIT_MAX_REAL_MT = {2045: 50.0, 2060: 100.0}
CREDIT_TAG = "_cr50to100"
# --uk-linked: addition to the credit cap for GB in the pool (own assumption,
# user decision 2026-12-24): the UK reserve's share of the EU reserve flows
UK_CREDIT_SHARE = msr.UK_MSR_SHARE
# with --ets-review: annual cap (real Mt/yr, anchors {year: Mt/yr}, linear in
# between, 0 before the first, flat after the last) in place of the 250 Mt of
# COM(2026) 616 Art. 9c(1) auctioned in 2031-2040 for removals: 2 Mt in 2031
# rising to 48 Mt in 2040 (Art. 9c(4)), 250 Mt in all; then up to 100 Mt in
# 2060 (assumption). A period's cap is the mean over its years (period_years)
REVIEW_CREDIT_MAX_REAL_MT = {2031: 2.0, 2040: 48.0, 2060: 100.0}

# stylised ETS cap of the myopic seed solve of the first period (model Mt/yr)
SEED_CAP_MT = 1000.0
# --ets-transport: aviation and maritime in the EU ETS (ETS_TRANSPORT_COVERAGE);
# the seed cap grows by their covered emissions of the seed year: aviation
# 62.0 + maritime 87.0 x 0.7 (phase-in 2025) Mt
SEED_TRANSPORT_MT = 62.0 + 87.0 * 0.7
# fuel supply in the model (_fs, config/config.fuelsupply.yaml): the seed cap
# grows by its 2024 verified emissions in the EU ETS countries modelled
# (refining 102.77 + 1.62 Mt NO, Norwegian oil and gas installations 10.94 Mt;
# GB's fuel supply is in GB's cap, added with --uk-linked)
SEED_FUEL_SUPPLY_MT = 102.77 + 1.62 + 10.94
SEED_MARGIN = 0.01
# power and decentral heating additions of the seed (2026-27) at most this
# share of the existing capacity per country and technology
SEED_BUILD_CAP = 0.25
# minimum oil use of decentral oil boilers in the first period (seed, and the
# first period of the windows and perfect foresight): Eurostat 2024
SEED_OIL_HEAT = REPO_ROOT / "data" / "heating_oil_eurostat_2024.csv"
# the same for the solid biomass of power and district heating plants
SEED_BIOMASS_PLANTS = REPO_ROOT / "data" / "biomass_plants_eurostat_2024.csv"

# --- policies outside the EU ETS (--non-ets-policy) ---
# modelled countries with their own carbon market: the UK ETS is separate
# (not linked), so GB's ETS sectors are capped on their own
# (OUTSIDE_ETS_CAP_MT) from the seed year on, with the legislated caps through
# 2030, scaled to the model's scope, and after 2030 a straight line to zero in
# UK_NET_ZERO_YEAR (UK net zero target, Climate Change Act 2008 as amended
# 2019; no cap legislated after 2030). The Swiss ETS is linked to the EU ETS
# (one allowance pool): CH is an ETS country (custom_extra_functionality.
# ETS_COUNTRIES) and its cap, on the EU cap's relative path after 2030, is
# added to the pool's cap (pool_cap_mt).
OUTSIDE_ETS_COUNTRIES = ["GB"]
LINKED_ETS_COUNTRIES = ["CH"]
UK_NET_ZERO_YEAR = 2050
# Legislated caps (Mt/yr, real scope). UK ETS (installations and aviation, net
# zero consistent cap, 936 M over 2021-2030): 2025 86.7 (ICAP; NAO: 87), 2026
# 77.4 (ICAP), 2028-2030 53.5 / 50.9 / 49.3 (DESNZ); 2027 = second allocation
# period 2027-2030 of 224 (ICAP) minus 2028-2030. Swiss ETS (stationary
# installations): about 4 in 2025 (BAFU), 3.75 in 2026 (ICAP), then the EU
# linear reduction factors (4.3 %, 4.4 % from 2028; ICAP), taken as the
# 2025-2026 step of 0.25 Mt/yr.
OUTSIDE_ETS_CAP_REAL_MT = {
    "GB": {2025: 86.7, 2026: 77.4, 2027: 70.3, 2028: 53.5, 2029: 50.9, 2030: 49.3},
    "CH": {2025: 4.0, 2026: 3.75, 2027: 3.5, 2028: 3.24, 2029: 2.98, 2030: 2.72},
}
# The caps count in full (real units, no scope share; the model covers the UK
# ETS scope: industry, power, fuel supply with config/config.fuelsupply.yaml,
# aviation with --ets-transport). --ets-transport: UK domestic maritime from
# 1 July 2026 with the cap additions of the UK ETS Authority (9,323,546
# allowances over 2026-2030; split per year from the response's table 3); CH:
# the aviation cap (1.06 Mt in 2026, ICAP) on the relative path of the
# stationary cap.
UK_MARITIME_CAP_ADDITION_MT = {
    2026: 1.00,
    2027: 2.19,
    2028: 2.12,
    2029: 2.05,
    2030: 1.96,
}
CH_AVIATION_CAP_2026_MT = 1.06
# Linked GB with --ets-transport: the UK-EU linking agreement (draft legal text
# of 26 Nov 2026, UK Parliament deposited paper DEP2026-0718, Art. 8) caps the
# UK allowances for the activities within the scope of Directive 2003/87/EC
# (international maritime included) at 62.2 / 59.5 / 57.6 M in 2028-2030; the
# UK has not set its own figures yet, so the ceilings are taken. From 2031 (Art. 8(3):
# at most 7.1 % of the EU cap): UK_MSR_SHARE (6.7 %) of the EU cap with
# aviation.
UK_LINKED_CAP_CEILING_MT = {2028: 62.2, 2029: 59.5, 2030: 57.6}


def outside_ets_cap_mt(country: str, year: int, transport: bool = False) -> float:
    """
    Cap of a carbon market other than the EU ETS (real Mt/yr): UK ETS
    (installations and aviation), Swiss ETS (installations); with `transport`
    the UK maritime and Swiss aviation additions. After 2030: GB on its own
    (OUTSIDE_ETS_COUNTRIES) on a line to 0 in UK_NET_ZERO_YEAR, a linked system
    on the EU cap's relative path. Linked GB (--uk-linked) with `transport`:
    the agreement ceilings in 2028-2030 (UK_LINKED_CAP_CEILING_MT), from 2031
    UK_MSR_SHARE of the EU cap with aviation.
    """
    if country == "GB" and country in LINKED_ETS_COUNTRIES and transport:
        if year in UK_LINKED_CAP_CEILING_MT:
            return UK_LINKED_CAP_CEILING_MT[year]
        if year > max(UK_LINKED_CAP_CEILING_MT):
            return msr.UK_MSR_SHARE * (
                msr.eu_ets_cap_mt(year) + msr.eu_aviation_cap_mt(year)
            )
    caps = OUTSIDE_ETS_CAP_REAL_MT[country]
    last = max(caps)

    def legislated(y: int) -> float:
        y = min(max(y, min(caps)), last)
        cap = caps[y]
        if transport and country == "GB":
            cap += UK_MARITIME_CAP_ADDITION_MT.get(y, 0.0)
        if transport and country == "CH":
            cap += CH_AVIATION_CAP_2026_MT * caps[y] / caps[2026]
        return cap

    if year <= last:
        return legislated(year)
    if country in OUTSIDE_ETS_COUNTRIES:  # GB on its own: net zero line
        return (
            legislated(last)
            * max(UK_NET_ZERO_YEAR - year, 0)
            / (UK_NET_ZERO_YEAR - last)
        )
    return legislated(last) * msr.eu_ets_cap_mt(year) / msr.eu_ets_cap_mt(last)


# UK ETS bank at the end of 2025 (Mt): UKAs issued minus emissions over
# 2021-2025, 547.8 - 480.4. Issued: 467 over 2021-2024 (NAO, "UK Emissions
# Trading Scheme", HC 950, June 2025, Figure 9, rounded) and 24.8 free + 56.0
# auctioned in 2025; emissions: installations 442.80 + aviation 37.63
# cumulative 2021-2025 (DESNZ, "Report on the functioning of the UK carbon
# market for 2025", 2026). The UK publishes no TNAC; this is the surplus held
# in accounts, as the EU TNAC (without the UK reserve pots). With --uk-linked
# it is added to the pool's TNAC at the end of 2025 (run suffix _ukb), as the
# linked part the EU MSR does not count (msr.MsrState.linked_tnac_mt). The
# Swiss bank is not added (small, not published).
UK_BANK_END_2025_MT = 547.8 - 480.4


def seed_state() -> msr.MsrState:
    """
    MSR state at the end of LAST_HISTORIC_YEAR: the published EU TNAC and
    intake decision, plus the UK bank when GB is in the pool. Review rules:
    less the net aviation demand 2012-2023 (msr.REVIEW_TNAC_ADJUSTMENT_MT).
    """
    seed = msr.seed_state_from_published_tnac(LAST_HISTORIC_YEAR)
    if msr.REVIEW_2026:
        seed = replace(seed, tnac_mt=seed.tnac_mt + msr.REVIEW_TNAC_ADJUSTMENT_MT)
    if "GB" in LINKED_ETS_COUNTRIES:
        seed = replace(
            seed,
            tnac_mt=seed.tnac_mt + UK_BANK_END_2025_MT,
            linked_tnac_mt=UK_BANK_END_2025_MT,
        )
    return seed


# --start-2030: ETS emissions of 2026-2027 as an input. Reported emissions of 2025
# (Mt): EU ETS 1163 (stationary installations, aviation, maritime transport in
# full; COM(2026) 596, Section 3.1.1), UK ETS 71.125 installations + 8.592
# aviation (DESNZ, "Report on the functioning of the UK carbon market for 2025",
# Section 7.2). From 2026 on both change by REPORTED_TREND a year, the fall of
# the EU ETS emissions from 2024 to 2025 (2 %, same section); its continuation,
# also for the UK, is an assumption.
REPORTED_EMISSIONS_2025_MT = {"EU": 1163.0, "GB": 71.125 + 8.592}
REPORTED_TREND = -0.02


def reported_emissions(year: int) -> tuple[float, float]:
    """
    ETS emissions of the pool and their UK part (msr_outside_countries) in a
    year before the first window of --start-2030 (real Mt). UK maritime (from
    July 2026) and the Swiss installations count at their cap (assumption;
    Swiss aviation is in the EU figure).
    """
    factor = (1 + REPORTED_TREND) ** (year - 2025)
    linked = 0.0
    if "GB" in LINKED_ETS_COUNTRIES:
        linked = REPORTED_EMISSIONS_2025_MT["GB"] * factor
        linked += UK_MARITIME_CAP_ADDITION_MT.get(year, 0.0)
    swiss = OUTSIDE_ETS_CAP_REAL_MT["CH"][year]
    return REPORTED_EMISSIONS_2025_MT["EU"] * factor + swiss + linked, linked


def link_gb() -> None:
    """--uk-linked: GB in the pool with CH, no separate UK ETS cap."""
    global OUTSIDE_ETS_COUNTRIES, LINKED_ETS_COUNTRIES
    OUTSIDE_ETS_COUNTRIES = []
    LINKED_ETS_COUNTRIES = ["CH", "GB"]


# --ets-transport: the linked caps include their aviation (set in
# apply_policy_options)
LINKED_TRANSPORT = False


def linked_cap_mt(year: int, countries=None) -> float:
    """Caps of the linked systems (default LINKED_ETS_COUNTRIES), real Mt/yr."""
    countries = LINKED_ETS_COUNTRIES if countries is None else countries
    return sum(outside_ets_cap_mt(c, year, LINKED_TRANSPORT) for c in countries)


def msr_outside_countries() -> list[str]:
    """
    Linked systems the EU MSR leaves out of its TNAC: GB when linked. CH counts
    as an EU ETS country there (about 0.3 % of the pool, simplification).
    """
    return [c for c in LINKED_ETS_COUNTRIES if c != "CH"]


def pool_cap_mt(year: int) -> float:
    """
    Cap of the allowance pool (real Mt/yr): the EU ETS cap plus the caps of the
    linked systems (linked_cap_mt). The EU MSR decides on the pool's TNAC
    without the UK part (msr_outside_countries); with GB linked the UK reserve
    mirrors it (msr.step). With --ets-transport (aviation in the
    model's ETS scope) the EU aviation allowances count too (run suffix _av),
    with --investment-booster its 400 Mt (msr.extra_supply_mt).
    """
    aviation = msr.eu_aviation_cap_mt(year) if LINKED_TRANSPORT else 0.0
    return (
        msr.eu_ets_cap_mt(year)
        + aviation
        + msr.extra_supply_mt(year)
        + linked_cap_mt(year)
    )


# Effort Sharing (ESR_CAP_MT): emissions relative to 2005. 2025 about -20 %
# (EEA: -19.8 % in 2023, broadly unchanged in 2024), target -40 % in 2030; no
# legislation after 2030, so the path falls linearly from the 2030 target to
# zero in 2050 (net zero of the European Climate Law, applied to this scope).
# The cap is the model's seed-year level in this scope scaled with the path.
# Option ESR_ZERO_YEAR (e.g. 2045 = the 2025-2030 pace of -4 % of 2005 per
# year continued) moves the zero year.
ESR_LEVEL_2025 = 0.80
ESR_LEVEL_2030 = 0.60
ESR_ZERO_YEAR_DEFAULT = 2050


def esr_level(year: int) -> float:
    """Effort Sharing emissions relative to 2005 (path of ESR_CAP_MT)."""
    if year <= 2030:
        pace = (ESR_LEVEL_2025 - ESR_LEVEL_2030) / 5
        return ESR_LEVEL_2025 - pace * (year - 2025)
    zero_year = int(os.environ.get("ESR_ZERO_YEAR", ESR_ZERO_YEAR_DEFAULT))
    if zero_year <= 2030:
        raise ValueError(f"ESR_ZERO_YEAR must be after 2030, got {zero_year}")
    return max(ESR_LEVEL_2030 * (zero_year - year) / (zero_year - 2030), 0.0)


# _cr<N>: credit cap
# _cov: ETS coverage revision (process emissions + steam cracker process share in
# ETS_CO2_PORTS)
# _crk: cracker furnace CC (HVC process emissions bus) + steel BOF CC cost fix
# _tg: grid = existing in 2025, then TYNDP/NEP projects (GRID_PATH_FILE)
# _lh: handover of the model's bank - the next window starts from it, the MSR is
# simulated again from history each iteration
# _li: annual emissions interpolated linearly within each period for the MSR
# _dc: damping when a window does not settle
# _bj: damping only on a sign flip, band jump for a drift in the 833-1096 Mt band
# _rt: MSR release spread over 12 months from September
# _ns: no scope scale, model and cap in real units
# _av: EU aviation allowances in the pool cap with --ets-transport
SUFFIX = "rolling_msrc" + CREDIT_TAG + "_cov_crk_tg_lh_li_dc_bj_rt_ns_av"
LAST_HISTORIC_YEAR = max(msr.PUBLISHED_TNAC_MT)  # end-2025 TNAC is published
# Convergence: a window converges when |model TNAC - MSR TNAC - inherited gap|
# <= GAP_TOL_MT (absolute, Mt, --gap-tol, run suffix _gt<tol>swr) at the end of
# BOTH periods, unfloored, or at a fixed point; the inherited gap is the one
# handed on by earlier windows (the window cannot close it). The gap equals the
# cumulative supply change the next update would make (model TNAC uses the
# solved supply, MSR TNAC the MSR supply for the same emissions), so it tests
# the fixed point directly. P2 must be tested too: the model empties its bank
# at the window end, so both floored TNACs are 0 there whatever the P2 supply,
# while the P1 price follows the P2 supply through banking. Only the unfloored
# MSR TNAC (a deficit below zero) sees a P2 supply that is still too high; it
# is a test quantity only, the model bank (LP variable, lower bound 0) and the
# MSR simulation stay floored. The PF driver tests the same gap in every period
# (no inherited gap there)
GAP_TOL_MT = 50.0
# the supply update is a secant step per period on the residual
# r = MSR supply - supply guess: x + f r with f = dx / (r_prev - r) (Aitken for a
# geometric approach: f = 1 / (1 - q)), bounded to [MIN_RELAXATION,
# MAX_SECANT_FACTOR]. A slow one-directional approach (q ~ 0.75) is
# extrapolated, an alternation (q < 0) damped (f ~ 1 / (1 + |q|)). A
# non-positive f (residual grew in the direction moved) falls back to f = 1
MAX_SECANT_FACTOR = 4.0
# look-ahead swing (run suffix sw): a window is also accepted when the
# committed period P1 meets the gap test in the last SWING_P1_ITERATIONS
# iterations while the P2 gap keeps changing sign (at least SWING_SIGN_CHANGES
# changes over the last SWING_SIGN_CHANGES + 2 gaps) for P2 supply guesses
# within 2 x GAP_TOL_MT / |Y_P2| Mt/yr of each other (last SWING_P1_ITERATIONS
# guesses). The P2 gap then jumps across the tolerance band: the MSR intake is
# discontinuous at the upper end of the intake band (1096 Mt: 263 -> 131.5 Mt
# after 2030), so a tiny P2 supply change moves a threshold crossing by a year, and the P1 price varies with the stopping iteration within the
# swing
SWING_P1_ITERATIONS = 3
SWING_SIGN_CHANGES = 2


def lookahead_swing(
    history: list[tuple[dict[int, float], dict[int, float]]],
    y1: int,
    y2: int,
    tol: float,
    p2_years: int,
) -> bool:
    """
    True when P1 meets the gap test in the last SWING_P1_ITERATIONS iterations
    and the P2 gap swings in sign for nearly unchanged P2 supply guesses.
    `history` holds (gap, supply guess) per iteration, oldest first.
    """
    n_sign = SWING_SIGN_CHANGES + 2
    if len(history) < max(SWING_P1_ITERATIONS, n_sign):
        return False
    recent = history[-SWING_P1_ITERATIONS:]
    if any(abs(gap[y1]) > tol for gap, _ in recent):
        return False
    supplies = [supply[y2] for _, supply in recent]
    if max(supplies) - min(supplies) > 2 * tol / p2_years:
        return False
    signs = [gap[y2] > 0 for gap, _ in history[-n_sign:]]
    changes = sum(a != b for a, b in zip(signs, signs[1:]))
    return changes >= SWING_SIGN_CHANGES


# a slow drift in the 833-1096 Mt band needs 11-13 iterations with the band jump
MAX_ITERATIONS = 15
# limit cycle: at an MSR threshold the TNAC can alternate between two values
# for a change of net emissions below 1 Mt, so no fixed point exists. Stop once
# the unfloored TNAC has repeated the value of two iterations before (within
# CYCLE_TOL_MT = 0.003 GtC = 11 Mt) CYCLE_REPEATS times in a row; the window is
# then committed as after MAX_ITERATIONS (not converged, the gap is handed on as
# inherited)
CYCLE_TOL_MT = 0.003 * 1000 * 44 / 12
CYCLE_REPEATS = 2
# a solve whose MSR supply equals the supply it was solved with is a fixed point: the
# next solve would have the same inputs and repeat it, so the window is
# converged after it
FIXED_POINT_TOL_MT = 0.01
# lower bound of the secant step factor
MIN_RELAXATION = 0.25
# --fuel-mandates (run suffix _fm): transport fuel mandates in every
# multi-period solve (data/custom_extra_functionality.py
# _transport_fuel_mandates, TRANSPORT_FUEL_MANDATES), from the year given on:
# ReFuelEU Aviation (Regulation (EU) 2023/2405, Annex I) minimum share of
# sustainable aviation fuels and its synthetic sub-share (averages 2030-2031
# and 2032-2034), on all kerosene for aviation (the mandate covers all fuel
# taken on at EU airports); FuelEU Maritime (Regulation (EU) 2023/1805,
# Art. 4(2)) GHG intensity reduction against 91.16 gCO2e/MJ, taken as the
# non-fossil share of the covered shipping energy (100 % intra-EU, 50 %
# extra-EU voyages = the maritime ETS coverage). Sources: EASA "Fit for 55
# and ReFuelEU Aviation", European Parliament procedure summary, European
# Commission FuelEU Maritime page.
REFUELEU_SAF = {2025: 0.02, 2030: 0.06, 2035: 0.20, 2040: 0.34, 2045: 0.42, 2050: 0.70}
REFUELEU_SYNTHETIC = {
    2030: 0.012,
    2032: 0.02,
    2035: 0.05,
    2040: 0.10,
    2045: 0.15,
    2050: 0.35,
}
FUELEU_GHG_CUT = {
    2025: 0.02,
    2030: 0.06,
    2035: 0.145,
    2040: 0.31,
    2045: 0.62,
    2050: 0.80,
}


def _from_year(table: dict[int, float], year: int) -> float:
    """Value of a 'from year on' table in `year` (0 before its first year)."""
    keys = [k for k in table if k <= year]
    return table[max(keys)] if keys else 0.0


def _period_mean(table: dict[int, float], years: list[int]) -> float:
    return sum(_from_year(table, y) for y in years) / len(years)


def fuel_mandates(horizons: list[int]) -> dict[str, dict[str, float]]:
    """TRANSPORT_FUEL_MANDATES per period: mean of the annual shares over the
    period's calendar years."""
    out = {}
    for p in horizons:
        ys = period_years(p)
        out[str(p)] = {
            "saf": round(_period_mean(REFUELEU_SAF, ys), 5),
            "synthetic": round(_period_mean(REFUELEU_SYNTHETIC, ys), 5),
            "shipping": round(
                _period_mean(FUELEU_GHG_CUT, ys) * w.MARITIME_ETS_COVERAGE, 5
            ),
        }
    return out


# annual emissions from period means for the MSR (--interpolation, default
# "midpoint", run suffix _im; "line": no suffix), see
# msr.INTERPOLATION_METHODS
INTERPOLATION = "midpoint"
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
# MAX_JUMP_FACTOR times) until the simulated TNAC reaches the target; the next supply guess is the MSR's supply
# for these emissions. No jump when one normal step gets as far.
BAND_JUMP_AFTER = 3
BAND_EDGE_MARGIN_MT = 5.0
MAX_JUMP_FACTOR = 10.0


def _interp(anchors: dict[int, float], x: int, before: float | None = None) -> float:
    """Linear between {x: value} anchors, flat after the last; before the
    first: `before` if given, else flat."""
    xs = sorted(anchors)
    if x < xs[0] and before is not None:
        return before
    if x <= xs[0]:
        return anchors[xs[0]]
    if x >= xs[-1]:
        return anchors[xs[-1]]
    lo = max(y for y in xs if y <= x)
    hi = min(y for y in xs if y > x)
    return anchors[lo] + (anchors[hi] - anchors[lo]) * (x - lo) / (hi - lo)


def credit_max_real_mt(period: int) -> float:
    """
    Credit cap (real Mt/yr) of a period, from the CREDIT_MAX_REAL_MT anchors
    (review rules, msr.REVIEW_2026: the mean of
    REVIEW_CREDIT_MAX_REAL_MT over the period's years), times
    ETS_CREDIT_CAP_SCALE (sensitivity tests; default 1).
    """
    scale = float(os.environ.get("ETS_CREDIT_CAP_SCALE", "1"))
    if msr.REVIEW_2026:
        years = period_years(period)
        return scale * sum(map(review_credit_max_annual_mt, years)) / len(years)
    return scale * _interp(CREDIT_MAX_REAL_MT, period)


def review_credit_max_annual_mt(year: int) -> float:
    """Annual credit cap of --ets-review (real Mt/yr), REVIEW_CREDIT_MAX_REAL_MT."""
    return _interp(REVIEW_CREDIT_MAX_REAL_MT, year, before=0.0)


def credit_from_year() -> int:
    """
    First period year of the removal credit: the year the current-law EU cap
    reaches 0 (2040); under the review rules (msr.REVIEW_2026) the
    first period whose years (t-2..t+2) reach the first year of
    REVIEW_CREDIT_MAX_REAL_MT (2029, so from period 2030). ETS_RULES can set
    another year (removal-credit-from); a changed LRF does not move it.
    """
    year = msr.rule("removal-credit-from", 2100)
    if year is not None:
        return int(year)
    if msr.REVIEW_2026:
        return min(REVIEW_CREDIT_MAX_REAL_MT) - 2
    return next(
        y for y in range(2025, 2101) if msr.eu_ets_cap_mt(y, review=False) <= 0.0
    )


def credit_env(horizons) -> dict[str, str]:
    """
    Environment for crediting carbon removals against the ETS cap: from
    period credit_from_year() on (2040 under current law, 2030 with
    --ets-review), up to the credit cap of each period (ETS_CREDIT_MAX_MT,
    real Mt/yr: credit_max_real_mt, plus UK_CREDIT_SHARE when GB is linked).
    """
    credit_years = [y for y in horizons if y >= credit_from_year()]
    if not credit_years:  # runs ending before the credit starts
        return {}
    factor = 1.0 + (UK_CREDIT_SHARE if "GB" in LINKED_ETS_COUNTRIES else 0.0)
    return {
        "ETS_CREDIT_REMOVALS": "1",
        "ETS_CREDIT_REMOVALS_FROM_YEAR": str(min(credit_years)),
        "ETS_CREDIT_MAX_MT": json.dumps(
            {str(p): credit_max_real_mt(p) * factor for p in horizons}
        ),
    }


def period_years(period: int) -> list[int]:
    """Future calendar years a period stands for: t-2..t+2 without history."""
    return [y for y in range(period - 2, period + 3) if y > LAST_HISTORIC_YEAR]


def check_bank(period: int, bank_real: float, bank_model_mt: float | None) -> None:
    """
    The bank implied by supply and measured net emissions must match the
    model's own TNAC_model variable (the bank); a mismatch means the solve
    counted emissions differently from the driver (e.g. a stale constraint
    module).
    """
    if bank_model_mt is None:
        return
    if abs(bank_model_mt - bank_real) > max(5.0, 0.01 * abs(bank_model_mt)):
        raise RuntimeError(
            f"bank mismatch in {period}: driver {bank_real:.1f} Mt vs model TNAC_model "
            f"{bank_model_mt:.1f} Mt (real units) - emissions accounting differs"
        )


def window_annual(
    net_real: dict[int, float],
    years: dict[int, list[int]],
    committed_net: dict[int, float],
) -> dict[int, float]:
    """
    Annual net emissions of a window's years, interpolated within each period
    (period means kept, msr.interpolate_period_emissions with INTERPOLATION):
    "line" starts from the last committed year, "midpoint" draws its line from
    the midpoint and mean of the last committed period.
    """
    if INTERPOLATION == "midpoint":
        before = period_years(min(years) - 5)
        anchor = None
        if before and all(y in committed_net for y in before):
            anchor = (
                sum(before) / len(before),
                sum(committed_net[y] for y in before) / len(before),
            )
        return msr.interpolate_period_emissions(
            net_real, years, method="midpoint", anchor=anchor
        )
    start = committed_net[max(committed_net)] if committed_net else None
    return msr.interpolate_period_emissions(net_real, years, start_value=start)


def simulate_msr(state, years, net_real_by_year, linked_real_by_year):
    """
    Step the MSR through `years` with the pool's net emissions and the UK part
    of them (msr_outside_countries); return step results (real units).
    """
    steps = []
    for year in years:
        result = msr.step(
            prev_state=state,
            cap_mt=pool_cap_mt(year),
            emissions_mt=net_real_by_year[year],
            linked_cap_mt=linked_cap_mt(year, msr_outside_countries()),
            linked_emissions_mt=linked_real_by_year[year],
            uk_msr="GB" in LINKED_ETS_COUNTRIES,
        )
        steps.append(result)
        state = result.state
    return steps


def secant_factor(
    x: float, r: float, x_prev: float | None, r_prev: float | None
) -> float:
    """
    Weight f of the residual r = msr_supply - x in the next guess x + f r: the
    root of the line through (x_prev, r_prev) and (x, r), bounded to
    [MIN_RELAXATION, MAX_SECANT_FACTOR]; 1 without a previous point, without
    a move, or if the residual grew in the direction moved.
    """
    if x_prev is None or r_prev is None:
        return 1.0
    dx, dr = x - x_prev, r_prev - r
    if abs(dx) < 1e-6:
        return 1.0
    if abs(dr) < 1e-9:  # the move did not change the residual: go further
        return MAX_SECANT_FACTOR
    f = dx / dr
    if f <= 0:
        return 1.0
    return min(max(f, MIN_RELAXATION), MAX_SECANT_FACTOR)


class SupplyUpdate:
    """
    Band jump of a window (see BAND_JUMP_AFTER): tracks the change of the MSR
    TNAC between iterations and returns a TNAC target when it drifts in the band.
    The supply itself moves by the secant step (secant_factor).
    """

    def __init__(self):
        self.previous_tnac: dict[int, float] | None = None
        # same-sign changes of the P1 TNAC inside the band
        self.drift: list[float] = []
        self.jumps = 0
        self.jumped = False  # the current guess comes from a band jump

    def change(self, msr_tnac: dict[int, float]) -> float:
        """Largest change of the MSR TNAC since the last iteration."""
        if self.previous_tnac is None:
            return math.inf
        return max(
            abs(msr_tnac[p] - self.previous_tnac[p])
            for p in msr_tnac
            if p in self.previous_tnac  # a warm start can have fewer periods
        )

    def next(self, msr_tnac: dict[int, float], y1: int) -> float | None:
        """
        Record this iteration's MSR TNAC; return the TNAC target at the end of
        P1 for a band jump, or None.
        """
        jumped, self.jumped = self.jumped, False
        target = None
        if self.previous_tnac is not None:
            lower, upper = msr.intake_band_mt(period_years(y1)[-1] + 1)
            rate = msr_tnac[y1] - self.previous_tnac[y1]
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
                    target, self.jumped = goal, True
                    self.jumps += 1
        self.previous_tnac = msr_tnac
        return target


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
    linked_annual: dict[int, float]
    steps: list
    msr_tnac: dict[int, float]
    model_tnac: dict[int, float]


def iterate_window(
    solve: Callable[[float, dict[int, float]], dict],
    y1: int,
    y2: int,
    years: dict[int, list[int]],
    bank_real: float,
    committed_net: dict[int, float],
    committed_linked: dict[int, float],
    seed,
    supply_real: dict[int, float],
    log: Callable[[str], None] = lambda m: print(m, flush=True),
    guess_msr_tnac: dict[int, float] | None = None,
    bank: ib.Bank | None = None,
    tnac_guess: float | None = None,
) -> WindowResult:
    """
    MSR fixed-point loop of one window. `solve(start, supply_real)` solves the
    window from the bank `start` and returns the result dict of
    RollingRun.solve_window. `guess_msr_tnac` is the MSR TNAC per period that
    produced `supply_real` (a converged warm start): the first iteration's
    TNAC change is then measured against it. `bank`: the premiums of the
    Industrial Decarbonisation Bank, updated after every solve; the window
    converges only when its committed vintage meets its budget too.
    `committed_linked`: the UK part of `committed_net` (msr_outside_countries).
    `tnac_guess`: y1 has a fixed allowance price and no bank balance; the bank
    of the solve starts after it from this guess of the TNAC at its end, which
    follows the MSR simulation. `years`: the calendar years of the window's
    periods, y1, y2 and any further look-ahead period (--first-window-periods).
    """
    priced = tnac_guess is not None
    periods = tuple(years)
    window_years = [y for ys in years.values() for y in ys]
    linked_by_year = dict(committed_linked)

    def msr_at(net_real: dict[int, float]):
        """MSR TNAC and mean annual supply per period for the window's net emissions."""
        annual = window_annual(net_real, years, committed_net)
        net_by_year = {**committed_net, **annual}
        all_steps = simulate_msr(seed, sorted(net_by_year), net_by_year, linked_by_year)
        steps = all_steps[-len(window_years) :]
        tnac, supply, offset = {}, {}, 0
        for p in periods:
            period_steps = steps[offset : offset + len(years[p])]
            offset += len(years[p])
            tnac[p] = period_steps[-1].state.tnac_mt
            supply[p] = sum(
                s.auctioned_mt + s.free_allocated_mt for s in period_steps
            ) / len(years[p])
        return tnac, supply

    update = SupplyUpdate()
    if guess_msr_tnac is not None:
        update.previous_tnac = dict(guess_msr_tnac)
    converged = False
    previous_net = None
    tnac_history: list[dict[int, float]] = []
    repeats = 0
    secant_prev = None  # (supply guess, residual) per period of the last iteration
    gap_history: list[tuple[dict[int, float], dict[int, float]]] = []
    max_iterations = MAX_ITERATIONS + (bank.extra_solves if bank else 0)
    for iteration in range(1, max_iterations + 1):
        start = tnac_guess if priced else bank_real
        log(
            f"[rolling-msr] window {y1}-{y2} iter {iteration}: bank={start:.1f} "
            f"supply={ {p: round(s, 1) for p, s in supply_real.items()} } (real Mt/yr)"
        )
        res = solve(start, supply_real)
        if bank:  # handout rule: the booster supply of this solve
            bank.issue(res, log)
        net_real = {p: res["net_model_mt"][p] for p in periods}
        annual = window_annual(net_real, years, committed_net)
        net_by_year = {**committed_net, **annual}
        linked_annual = window_annual(
            {p: res["linked_model_mt"][p] for p in periods}, years, committed_linked
        )
        linked_by_year.update(linked_annual)
        all_steps = simulate_msr(seed, sorted(net_by_year), net_by_year, linked_by_year)
        steps = all_steps[-len(window_years) :]

        # MSR TNAC without the floor at zero (a deficit the floor hides stays visible)
        unfloored, running = {}, seed.tnac_mt
        for s in all_steps:
            running += s.auctioned_mt + s.free_allocated_mt - net_by_year[s.year]
            unfloored[s.year] = running
        # gap the window starts with: the model bank handed on vs the MSR at the
        # end of the committed years (non-zero after an unconverged window); the
        # window cannot close it, so the gap test measures the gap on top
        inherited = bank_real - (
            unfloored[max(committed_net)] if committed_net else seed.tnac_mt
        )
        model_tnac, msr_tnac, msr_supply, model_raw, msr_raw = {}, {}, {}, {}, {}
        cum, offset = bank_real, 0
        for p in periods:
            if priced and p == y1:
                cum = start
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
        change = update.change(msr_tnac)
        log(
            f"[rolling-msr] window {y1}-{y2} iter {iteration}: net={ {p: round(v, 1) for p, v in net_real.items()} } "
            f"price={res['price_eur_per_t']} model_tnac={ {p: round(v, 1) for p, v in model_tnac.items()} } "
            f"msr_tnac={ {p: round(v, 1) for p, v in msr_tnac.items()} } "
            f"model-msr={ {p: round(model_tnac[p] - msr_tnac[p], 1) for p in periods} } "
            f"unfloored model-msr={ {p: round(model_raw[p] - msr_raw[p], 1) for p in periods} } "
            f"inherited={inherited:.1f} msr_tnac_change={change:.1f} Mt"
        )
        fixed_point = all(
            abs(msr_supply[p] - supply_real[p]) <= FIXED_POINT_TOL_MT for p in periods
        )
        gap = {p: model_raw[p] - msr_raw[p] - inherited for p in periods}
        if priced:  # the supply of y1 is not in the solve, its TNAC guess is
            fixed_point = abs(gap[y1]) <= FIXED_POINT_TOL_MT and all(
                abs(msr_supply[p] - supply_real[p]) <= FIXED_POINT_TOL_MT
                for p in periods[1:]
            )
        budget_met = bank is None or bank.observe(res, log)
        # all periods: the P2 supply sets the P1 price through banking
        if budget_met and (
            fixed_point or all(abs(g) <= GAP_TOL_MT for g in gap.values())
        ):
            log(
                f"[rolling-msr] window {y1}-{y2}: model-MSR gap "
                f"{ {p: round(g, 1) for p, g in gap.items()} } Mt within "
                f"{GAP_TOL_MT:g} Mt{' (fixed point)' if fixed_point else ''} - "
                f"converged after {iteration} iterations"
            )
            converged = True
            break
        gap_history.append((gap, dict(supply_real)))
        if (
            budget_met
            and lookahead_swing(gap_history, y1, y2, GAP_TOL_MT, len(years[y2]))
            and all(abs(gap[p]) <= GAP_TOL_MT for p in periods[2:])
        ):
            recent = [s[y2] for _, s in gap_history[-SWING_P1_ITERATIONS:]]
            log(
                f"[rolling-msr] window {y1}-{y2}: model-MSR gap "
                f"{ {p: round(g, 1) for p, g in gap.items()} } Mt; {y1} within "
                f"{GAP_TOL_MT:g} Mt, {y2} swinging (signs "
                f"{[round(g[y2], 1) for g, _ in gap_history[-SWING_SIGN_CHANGES - 2 :]]} Mt "
                f"for {y2} supply {min(recent):.1f}-{max(recent):.1f} Mt/yr) - "
                f"accepted (look-ahead swing) after {iteration} iterations"
            )
            converged = True
            break
        if iteration == max_iterations:
            break
        tnac_history.append(dict(msr_raw))  # unfloored: an empty P2 bank is no cycle
        # while the premium search runs, a steady TNAC is no cycle
        if (
            budget_met
            and len(tnac_history) >= 3
            and all(
                abs(tnac_history[-1][p] - tnac_history[-3][p]) <= CYCLE_TOL_MT
                for p in periods
            )
        ):
            repeats += 1
        else:
            repeats = 0
        if repeats >= CYCLE_REPEATS:
            log(
                f"[rolling-msr] window {y1}-{y2}: limit cycle of the MSR TNAC "
                f"({tnac_history[-2][y1]:.1f} <-> {tnac_history[-1][y1]:.1f} Mt), "
                f"stopped after {iteration} iterations"
            )
            break
        target = update.next(msr_tnac, y1)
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
            secant_prev = None  # a jump is no step along the residual
            if priced:
                tnac_guess = jump_tnac[y1]
        else:
            residual = {p: msr_supply[p] - supply_real[p] for p in periods}
            factors = {
                p: secant_factor(
                    supply_real[p],
                    residual[p],
                    *(secant_prev[p] if secant_prev else (None, None)),
                )
                for p in periods
            }
            secant_prev = {p: (supply_real[p], residual[p]) for p in periods}
            log(
                f"[rolling-msr] window {y1}-{y2}: secant step, residual "
                f"{ {p: round(v, 1) for p, v in residual.items()} } Mt/yr, factor "
                f"{ {p: round(f, 2) for p, f in factors.items()} }"
            )
            supply_real = {
                p: supply_real[p] + factors[p] * residual[p] for p in periods
            }
            if priced:
                tnac_guess = msr_tnac[y1]
        previous_net = net_real
    if not converged:
        log(
            f"[rolling-msr] WARNING: window {y1}-{y2} not converged after {max_iterations} iterations"
        )
    return WindowResult(
        iteration,
        converged,
        res,
        supply_real,
        net_real,
        annual,
        linked_annual,
        steps,
        msr_tnac,
        model_tnac,
    )


# net generation from coal, lignite and gas per country in 2025 (Eurostat,
# scripts/retrieve_eurostat_fossil_power.py), --observed-power-2025
OBSERVED_FOSSIL_POWER = REPO_ROOT / "data" / "fossil_power_eurostat_2025.csv"

# run tags of the options that are set in the job environment
ENV_OPTION_TAGS = {
    "INDUSTRY_EARLY_RETIREMENT": "_er",
    "INDUSTRY_TRANSITION_LIMIT": "_itl",
    "INDUSTRY_TRANSITION_PROCESS_CC": "_itp",
    "ESR_NO_REMOVALS": "_esrnr",
    "ETS_NO_MSR": "_nomsr",
}


# load shedding (EUR per MWh or t) only on the carriers that can fall short: on
# all carriers it slows perfect foresight down. In the seed and all solves, suffix
# _lsr; a config that enables load shedding itself keeps its own setting
LOAD_SHEDDING = {
    "enable": True,
    "all_carriers": False,
    "carriers": dict.fromkeys(
        (
            "HVC",
            "steel",
            "DRI reduction agent",
            "rural heat",
            "urban decentral heat",
        ),
        10000,
    ),
}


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
        self.first_window_periods = getattr(args, "first_window_periods", 2)
        self.start_2030 = bool(getattr(args, "start_2030", False))
        if self.start_2030:
            self.windows = self.windows[1:]
        self.efuel_zero_rating = bool(getattr(args, "efuel_zero_rating", False))
        # _ef: e-fuels zero-rated in the ETS; _bm: with biomethane zero-rated as
        # well (default, ETS_BIOMETHANE_ZERO_RATING); _fc: the fossil CCU
        # source charge, on in every ETS solve, kept in the name of the
        # zero-rating runs
        bm = os.environ.get("ETS_BIOMETHANE_ZERO_RATING", "1") == "1"
        ef = ("_ef_bm_fc" if bm else "_ef_fc") if self.efuel_zero_rating else ""
        # _ukl: GB linked to the EU ETS (one pool) instead of its own cap
        self.uk_linked = bool(getattr(args, "uk_linked", False))
        self.linked_shares = (
            None  # country_shares of msr_outside_countries, on first use
        )
        self.fuel_mandates = bool(getattr(args, "fuel_mandates", False))
        self.ets_review = bool(getattr(args, "ets_review", False))
        self.investment_booster = args.investment_booster
        self.ccfds = args.industrial_bank_ccfds
        # default: the handout rule for the booster alone, else budget
        self.bank_rule = args.industrial_bank_rule or (
            "handout" if self.investment_booster and not self.ccfds else "budget"
        )
        if self.bank_rule == "handout" and (self.ccfds or not self.investment_booster):
            raise SystemExit(
                "--industrial-bank-rule handout is for --investment-booster alone"
            )
        self.bank_baseline = args.industrial_bank_baseline
        self.bank_wacc_cut = args.industrial_bank_wacc_cut
        self.bank_by_group = args.industrial_bank_premium_by_group
        if self.bank_by_group and not (
            self.bank_rule == "handout" and self.bank_baseline
        ):
            raise SystemExit(
                "--industrial-bank-premium-by-group needs --investment-booster with "
                "the handout rule and --industrial-bank-baseline"
            )
        self.bank_hold = args.industrial_bank_hold_baseline
        if self.bank_hold and not self.bank_by_group:
            raise SystemExit(
                "--industrial-bank-hold-baseline needs --industrial-bank-premium-by-group"
            )
        ef += "_ukl" if self.uk_linked else ""
        # _fs: refining and oil and gas production emissions in the model
        # (industry.oil_refining_emissions and gas_upstream_emissions), so the
        # ETS scope covers them (needed without a scope scale)
        industry = config.get("industry", {})
        self.fuel_supply = (
            industry.get("oil_refining_emissions", 0) > 0
            and industry.get("gas_upstream_emissions", 0) > 0
        )
        ef += "_fs" if self.fuel_supply else ""
        # _lsr: load shedding on a few carriers (LOAD_SHEDDING)
        own_shedding = config["solving"]["options"]["load_shedding"]["enable"]
        ef += "" if own_shedding else "_lsr"
        # _gt<tol>swr: gap rule with secant step, look-ahead swing and band
        # jump on the raw TNAC drift (rolling);
        # _gt<tol>: the same gap test in the PF driver (run only, the seed is
        # the same)
        gap_tol = getattr(args, "gap_tol", None)
        conv = ""
        if gap_tol is not None:
            conv = f"_gt{gap_tol:g}" + ("swr" if suffix == SUFFIX else "")
        # _ukb: linked GB brings its end-2025 bank into the pool (run only)
        conv += "_ukb" if self.uk_linked else ""
        # _im: annual emissions for the MSR through the period midpoints (run only)
        conv += (
            "_im" if getattr(args, "interpolation", INTERPOLATION) == "midpoint" else ""
        )
        # _fm: ReFuelEU Aviation and FuelEU Maritime mandates (run only; the
        # single-period seed has no mandate)
        conv += "_fm" if self.fuel_mandates else ""
        # _rvf: cap and MSR of the Commission's ETS review proposal, its 250 Mt
        # for removals as a removal credit cap (run only)
        conv += "_rvf" if self.ets_review else ""
        # Industrial Decarbonisation Bank (scripts/industrial_bank.py; run only):
        # _ib phase 1, _ccfd phase 2, _al allowance rule, _ho handout rule,
        # _add baseline, _pg premium per product group, _hb holding premium,
        # _wc<x> WACC cut in percentage points
        conv += "_ib" if self.investment_booster else ""
        conv += "_ccfd" if self.ccfds else ""
        if self.investment_booster or self.ccfds:
            conv += {"allowance": "_al", "handout": "_ho"}.get(self.bank_rule, "")
            conv += "_add" if self.bank_baseline else ""
            conv += "_pg" if self.bank_by_group else ""
            conv += "_hb" if self.bank_hold else ""
            conv += f"_wc{self.bank_wacc_cut:g}" if self.bank_wacc_cut else ""
        # _p25: 2025 at a fixed allowance price (--fixed-price-2025) (run only)
        price = getattr(args, "fixed_price_2025", None)
        self.fixed_price = {} if price is None else {self.horizons[0]: price}
        conv += f"_p25x{price:g}" if self.fixed_price else ""
        # _fw<n>: periods of the first window (--first-window-periods) (run only)
        n = self.first_window_periods
        if not 2 <= n <= len(self.horizons):
            raise SystemExit(f"--first-window-periods: 2 to {len(self.horizons)}")
        conv += f"_fw{n}" if n != 2 else ""
        # _pw<x>: coal, lignite and gas power of the first model year within x %
        # of the observed output (--observed-power-2025) (run only)
        self.power_range = getattr(args, "observed_power_2025", None)
        conv += "" if self.power_range is None else f"_pw{self.power_range:g}"
        # _st30: first window 2030-2035 (--start-2030) (run only)
        if self.start_2030:
            if self.fixed_price or n != 2 or self.power_range is not None:
                raise SystemExit(
                    "--start-2030 solves no 2025 period to set options for"
                )
            if not getattr(args, "ets_transport", False):
                raise SystemExit(
                    "--start-2030 needs --ets-transport (scope of the reported emissions)"
                )
        conv += "_st30" if self.start_2030 else ""
        # _cs<x>: removal credit cap scaled (ETS_CREDIT_CAP_SCALE); _nocr: no
        # removal credit (--no-credit) (run only)
        scale = float(os.environ.get("ETS_CREDIT_CAP_SCALE", "1"))
        conv += f"_cs{scale:g}" if scale != 1 else ""
        conv += "_nocr" if args.no_credit else ""
        # _noinv: the MSR cancels no allowances (ETS_NO_INVALIDATION=1; run only)
        conv += "_noinv" if os.environ.get("ETS_NO_INVALIDATION") == "1" else ""
        # _rules<hash>: single cap and MSR rules changed (ETS_RULES; run only)
        rules = msr.parse_rules(os.environ.get("ETS_RULES", ""))
        if rules:
            text = json.dumps(rules, sort_keys=True)
            conv += f"_rules{hashlib.sha256(text.encode()).hexdigest()[:6]}"
        self.run = f"{self.base}_{suffix}{args.tag}{ef}{conv}"
        # options set in the job environment that only show in the run name
        # through --tag: stop if the tag is missing, so that two runs with
        # different options cannot share one results folder
        for var, tag in ENV_OPTION_TAGS.items():
            if os.environ.get(var) and tag not in args.tag:
                raise SystemExit(f"{var} is set: add {tag} to --tag")
        if os.environ.get("INDUSTRY_TRANSITION_PROCESS_CC") and not os.environ.get(
            "INDUSTRY_TRANSITION_LIMIT"
        ):
            raise SystemExit(
                "INDUSTRY_TRANSITION_PROCESS_CC needs INDUSTRY_TRANSITION_LIMIT"
            )
        self.non_ets_policy = bool(getattr(args, "non_ets_policy", False))
        self.ets_transport = bool(getattr(args, "ets_transport", False))
        self.seed_run = (
            f"{self.base}_seed{self.horizons[0]}{getattr(args, 'seed_tag', '')}"
            + ("_uk" if self.non_ets_policy else "")
            + ("_avm" if self.ets_transport else "")
            + ef
            # _ns: seed cap in real units (no scope scale); _dhc: decentral
            # heating under the seed build cap; _ohm: oil heating minimum;
            # _bpm: biomass minimum of power and district heating plants
            + "_ns_dhc_ohm_bpm"
        )
        self.shared = REPO_ROOT / "resources" / self.base
        self.results = REPO_ROOT / "results" / self.run
        self.cores = args.cores
        self.grid_path = (
            # absolute, not resolved: w.repo_path keeps symlinked paths
            Path(os.path.abspath(args.grid_path))
            if args.grid_path
            else self.shared / "grid_path.csv"
        )
        self.extra = {"ets_window": {"grid_path_file": w.repo_path(self.grid_path)}}
        self.solver_options = config["solving"]["solver"]["options"]
        solving = {}
        if not own_shedding:
            solving["options"] = {"load_shedding": LOAD_SHEDDING}
        if args.threads is not None:
            solving["solver_options"] = {self.solver_options: {"threads": args.threads}}
        self.extra["solving"] = solving
        if args.seq_limit:
            limits = {int(y): float(v) for y, v in json.loads(args.seq_limit).items()}
            self.extra["sector"] = {"co2_sequestration_potential": limits}
            print(f"[ets] CO2 sequestration limits: {limits} Mt/yr", flush=True)
        # shared resources built per run on top of PER_RUN (windows and seed):
        # snapshot_weightings for a run at another temporal resolution than
        # the base (coarse pass of --warm-start)
        self.extra_exclude = list(getattr(args, "extra_exclude", None) or [])
        self.env = {}
        # options whose value the run name does not show (check_run_options)
        self.unnamed_options = {
            **{
                var: os.environ.get(var) or None
                for var in [*ENV_OPTION_TAGS, "ESR_ZERO_YEAR"]
            },
            "--industrial-bank-baseline": self.bank_baseline
            and str(Path(self.bank_baseline).resolve()),
            "--seq-limit": args.seq_limit and json.loads(args.seq_limit),
            "--grid-path": args.grid_path and str(Path(args.grid_path).resolve()),
            "--non-ets-policy": bool(getattr(args, "non_ets_policy", False)),
            "--non-ets-reduction": getattr(args, "non_ets_reduction", None),
            "--seed-tag": getattr(args, "seed_tag", ""),
        }
        self.fresh = bool(getattr(args, "fresh", False))

    def check_run_options(self) -> None:
        """
        Stop if the run continues a folder made with other values of the options
        that the run name does not show; else store them in run_options.json.
        """
        path = self.results / "run_options.json"
        if self.fresh:  # else a restart would go on with the old windows
            (self.results / "rolling_msr_progress.json").unlink(missing_ok=True)
        progress = ["rolling_msr_progress.json", "pfmsr_state.json"]
        started = any((self.results / name).exists() for name in progress)
        if started and not path.exists():
            print(f"[ets] WARNING: options of the first part of {self.run} unknown")
        elif started:
            old = json.loads(path.read_text())
            changed = [
                f"{key}: {old.get(key)} -> {value}"
                for key, value in self.unnamed_options.items()
                if old.get(key) != value
            ]
            if changed:
                raise SystemExit(
                    f"{self.run} exists with other options ({'; '.join(changed)}): "
                    "use another --tag, or --fresh (rolling)"
                )
        self.results.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.unnamed_options, indent=2))

    def snakemake(self, overlay: Path, targets, env: dict, rebuild: bool | None = True):
        w.run_snakemake(
            [*self.configfiles, overlay], targets, env, self.cores, rebuild=rebuild
        )

    def common_env(self) -> dict:
        env = w.base_env()
        env["ETS_SPARSE_EMISSIONS"] = "1"
        env["GRID_PATH_FILE"] = w.repo_path(self.grid_path)
        # also for the multi-period solves, so their first period burns the
        # seed's oil and biomass
        env["FIRST_HORIZON_BIOMASS_PLANTS"] = str(SEED_BIOMASS_PLANTS)
        env["FIRST_HORIZON_OIL_HEAT"] = str(SEED_OIL_HEAT)
        env["FIRST_HORIZON_OIL_HEAT_YEAR"] = str(self.horizons[0])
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
        self.check_run_options()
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
                            # --extra-exclude as for the windows (see __init__)
                            "exclude": w.PER_RUN + self.extra_exclude,
                        },
                    },
                    "foresight": "myopic",
                    "planning_horizons": [y0],
                },
                self.extra,
            ),
        )
        env = self.common_env()
        env["ETS_CAP_MT"] = str(
            SEED_CAP_MT
            + (SEED_TRANSPORT_MT if self.ets_transport else 0.0)
            # --uk-linked: GB's seed-year UK ETS cap in model scope
            + (
                outside_ets_cap_mt("GB", y0, self.ets_transport)
                if self.uk_linked
                else 0.0
            )
            + (SEED_FUEL_SUPPLY_MT if self.fuel_supply else 0.0)
        )
        env["FIRST_HORIZON_BUILD_CAP"] = str(SEED_BUILD_CAP)
        if self.non_ets_policy:
            env.update(self.outside_ets_env([y0]))
        self.snakemake(overlay, solved, env, rebuild=False)
        emissions_json = solved.parent.parent / f"emissions_{y0}.json"
        stored = (
            json.loads(emissions_json.read_text()) if emissions_json.exists() else {}
        )
        if not stored or (self.non_ets_policy and "esr_mt" not in stored):
            n = pypsa.Network(str(solved))
            total = w.atmosphere_emissions_mt(n)
            # net of zero-rated e-fuels (single-year solve: Mt over one year)
            ets = (
                w.ets_emissions_mt(n, y0)
                - n.meta.get("ets_efuel_zero_rating_mt", {}).get(
                    "EtsEfuelZeroRating", 0.0
                )
                + n.meta.get("ets_fossil_ccu_charge_mt", {}).get(
                    "EtsFossilCcuCharge", 0.0
                )
            )
            emissions = {"total_mt": total, "ets_mt": ets, "non_ets_mt": total - ets}
            if self.non_ets_policy:
                emissions["esr_mt"] = w.esr_emissions_mt(n)
            if self.non_ets_policy and OUTSIDE_ETS_COUNTRIES:
                shares = w.country_shares(self.shared, [y0], OUTSIDE_ETS_COUNTRIES)
                emissions["outside_ets_mt"] = w.outside_ets_emissions_mt(
                    n, y0, OUTSIDE_ETS_COUNTRIES, shares
                )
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

    def outside_ets_env(self, years) -> dict[str, str]:
        """
        OUTSIDE_ETS_CAP_MT for `years`: per country in OUTSIDE_ETS_COUNTRIES,
        outside_ets_cap_mt (legislated cap in model scope), with
        OUTSIDE_ETS_COUNTRY_SHARE for the EU-level links.
        """
        if not OUTSIDE_ETS_COUNTRIES:  # --uk-linked: no separate cap left
            return {}
        caps = {
            str(y): {
                c: outside_ets_cap_mt(c, y, self.ets_transport)
                for c in OUTSIDE_ETS_COUNTRIES
            }
            for y in years
        }
        print(
            f"[rolling-msr] UK ETS cap (Mt/yr, model scope): "
            f"{ {y: {c: round(v, 1) for c, v in cap.items()} for y, cap in caps.items()} }",
            flush=True,
        )
        return {
            "OUTSIDE_ETS_CAP_MT": json.dumps(caps),
            "OUTSIDE_ETS_COUNTRY_SHARE": json.dumps(
                w.country_shares(self.shared, self.horizons, OUTSIDE_ETS_COUNTRIES)
            ),
        }

    def non_ets_policy_env(self) -> dict[str, str]:
        """
        Caps of --non-ets-policy for the solves after the seed:
        - OUTSIDE_ETS_CAP_MT: UK and Swiss ETS sectors per country, every
          horizon incl. the seed year's period of the first window;
        - ESR_CAP_MT: emissions in the Effort Sharing-like scope (all countries,
          one pool) of the seed x esr_level(year) / esr_level(seed year).
        """
        y0 = self.horizons[0]
        seed = json.loads(
            (REPO_ROOT / "results" / self.seed_run / f"emissions_{y0}.json").read_text()
        )
        esr = {
            str(y): seed["esr_mt"] * esr_level(y) / esr_level(y0)
            for y in self.horizons
            if y > y0
        }
        print(
            f"[rolling-msr] ESR cap (Mt/yr, {y0} level {seed['esr_mt']:.1f}): "
            f"{ {y: round(c, 1) for y, c in esr.items()} }",
            flush=True,
        )
        return {**self.outside_ets_env(self.horizons), "ESR_CAP_MT": json.dumps(esr)}

    def window_file(self, y1: int, y2: int) -> Path:
        return self.results / "windows" / f"window_{y1}_{y2}.nc"

    def committed_file(self, period: int) -> Path:
        return self.results / "committed" / f"committed_{period}.nc"

    def window_periods(self, y1: int, y2: int) -> tuple[int, ...]:
        """Periods solved in the window y1-y2; the first window can look
        further ahead (--first-window-periods)."""
        if y1 == self.horizons[0]:
            return tuple(self.horizons[: self.first_window_periods])
        return (y1, y2)

    def window_overlay(self, years: tuple[int, ...], seed: Path) -> Path:
        y1, y2 = years[:2]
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
            before = self.horizons[self.horizons.index(y1) - 1]
            # --start-2030: the first window builds on the fleet of the seed
            from_seed = self.start_2030 and before == self.horizons[0]
            brownfield = seed if from_seed else self.committed_file(before)
        return w.window_config(
            self.results / "config" / f"window_{y1}_{y2}.yaml",
            self.run,
            self.base,
            years,
            brownfield,
            extra,
            self.extra_exclude,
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
        years: tuple[int, ...],
        bank_real: float,
        supply_real: dict[int, float],
        extra_env: dict[str, str] | None = None,
    ) -> dict:
        env = self.common_env()
        env.update(extra_env or {})
        env["PYPSA_SKIP_IIS"] = "1"  # infeasible window: fail at once, no IIS
        env["GRID_PATH_IDLE_FIX"] = "1"  # no capacity for links not yet active
        env["ETS_TNAC_WINDOW"] = json.dumps(
            {
                "initial_tnac_mt": bank_real,
                "supply_by_year": {
                    str(y): supply_real[y] for y in years if y not in self.fixed_price
                },
            }
        )
        env["ETS_FIXED_PRICE"] = json.dumps(
            {str(y): p for y, p in self.fixed_price.items() if y in years}
        )
        env["PF_PERIOD_YEARS"] = json.dumps({str(p): period_years(p) for p in years})
        if self.power_range is not None:
            env["OBSERVED_FOSSIL_POWER"] = json.dumps(
                {
                    "file": str(OBSERVED_FOSSIL_POWER),
                    "period": self.horizons[0],
                    "range": self.power_range / 100,
                }
            )
        target = self.results / "networks" / f"solved_{years[-1]}.nc"
        self.snakemake(overlay, target, env)
        n = pypsa.Network(str(target))
        # solve_network stores the ETS results (prices, credit, bank) only for
        # an optimal solve: a sub-optimal barrier stop is solved once more with
        # the homogeneous barrier, and never committed
        if "ets_tnac_price_eur_per_t_by_year" not in n.meta:
            retry = overlay.with_name(overlay.stem + "_retry.yaml")
            w.write_overlay(
                retry,
                w.merge(
                    yaml.safe_load(overlay.read_text(encoding="utf-8")),
                    {
                        "solving": {
                            "solver_options": {
                                self.solver_options: {"BarHomogeneous": 1}
                            }
                        }
                    },
                ),
            )
            print(
                f"[rolling-msr] window {years[0]}-{years[1]}: not solved to optimality, "
                "solving again with BarHomogeneous=1",
                flush=True,
            )
            self.snakemake(retry, target, env)
            n = pypsa.Network(str(target))
            if "ets_tnac_price_eur_per_t_by_year" not in n.meta:
                raise RuntimeError(
                    f"window {years[0]}-{years[1]} not solved to optimality "
                    "(no ETS results in the solved network)"
                )
        gross = w.ets_emissions_by_period_mt(n)
        total = w.atmosphere_emissions_by_period_mt(n)
        credit = n.meta.get("ets_removal_credit_mt", {})
        zero_rated = n.meta.get("ets_efuel_zero_rating_mt", {})
        charged = n.meta.get("ets_fossil_ccu_charge_mt", {})
        net_model = {
            y: gross[y]
            - credit.get(f"EtsRemovalCredit-{y}", 0.0)
            - zero_rated.get(f"EtsEfuelZeroRating-{y}", 0.0)
            + charged.get(f"EtsFossilCcuCharge-{y}", 0.0)
            for y in years
        }
        if self.linked_shares is None:
            self.linked_shares = w.country_shares(
                self.shared, self.horizons, msr_outside_countries()
            )
        linked = w.linked_ets_emissions_by_period_mt(
            n, msr_outside_countries(), self.linked_shares
        )
        out = {
            "net_model_mt": net_model,
            "gross_model_mt": {y: gross[y] for y in years},
            # the UK part of the ETS emissions (msr_outside_countries)
            "linked_model_mt": {y: linked[y] for y in years},
            # everything outside the ETS (all non-EU emissions included), and its
            # cap's price where NON_ETS_CAP_MT is set
            "non_ets_model_mt": {y: total[y] - net_model[y] for y in years},
            "non_ets_price_eur_per_t": {
                y: n.meta.get("non_ets_price_eur_per_t_by_year", {}).get(str(y))
                for y in years
            },
            "price_eur_per_t": {
                y: self.fixed_price.get(
                    y, n.meta.get("ets_tnac_price_eur_per_t_by_year", {}).get(str(y))
                )
                for y in years
            },
            "bank_model_mt": {
                y: n.meta.get("ets_bank_mt_by_year", {}).get(str(y)) for y in years
            },
            "industrial_bank_avoided_mt": n.meta.get("industrial_bank_avoided_mt", {}),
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
        if "committed_linked_by_year" not in progress:
            raise SystemExit(
                f"{source_run}: progress file without the linked systems' emissions "
                "(made before the EU-only MSR TNAC), cannot resume from it"
            )
        # runs without the entry were made before the lower bank of the review
        seed_mt = seed_state().tnac_mt
        correction = msr.REVIEW_TNAC_ADJUSTMENT_MT if msr.REVIEW_2026 else 0.0
        source_mt = progress.get("seed_tnac_mt", seed_mt - correction)
        if abs(source_mt - seed_mt) > 0.1:
            raise SystemExit(
                f"{source_run}: its bank started at {source_mt:.1f} Mt, this run's at "
                f"{seed_mt:.1f} Mt, cannot resume from it"
            )
        keep = progress["committed_windows"][:n_windows]
        windows = [tuple(int(y) for y in k.split("-")) for k in keep]
        for y1, y2 in windows:
            for f in (self.window_file(y1, y2), self.committed_file(y1)):
                f.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src / f.relative_to(self.results), f)
        summary = {k: v for k, v in progress["summary"].items() if k in keep}
        last_y1 = windows[-1][0]
        last_year = max(period_years(last_y1))
        bank_real = summary[keep[-1]]["bank_model_mt"][str(last_y1)]
        w.dump_json(
            self.results / "rolling_msr_progress.json",
            {
                "committed_windows": keep,
                "bank_real": bank_real,
                **{
                    key: {y: v for y, v in progress[key].items() if int(y) <= last_year}
                    for key in ("committed_net_by_year", "committed_linked_by_year")
                },
                "rows": [
                    r for r in progress["rows"] if r["window"] in (*keep, "reported")
                ],
                "seed_tnac_mt": seed_mt,
                "summary": summary,
                "industrial_bank_premium": progress.get("industrial_bank_premium", {}),
                # later windows pay their years again
                **{
                    key: progress.get(key)
                    for key in (
                        "booster_handout_mt",
                        "industrial_bank_limit_mt",
                        "industrial_bank_hold",
                    )
                },
                "resumed_from": source_run,
            },
        )
        print(
            f"[rolling-msr] took over windows {keep} from {source_run}; "
            f"bank {bank_real:.1f} Mt (real)",
            flush=True,
        )


def msr_row(
    msr_step,
    year: int,
    period: int,
    net: float,
    linked: float,
    window: str,
    iterations: int = 0,
    supply_guess_real_mt: float | None = None,
    price_eur_per_t: float | None = None,
    model_bank_real_mt: float | None = None,
) -> dict:
    """One year of msr_state.csv: the MSR step with the year's net emissions
    (`linked`: their UK part) and the values of its window."""
    return {
        "year": year,
        "period": period,
        "window": window,
        "iterations": iterations,
        "real_cap_mt": pool_cap_mt(year),
        "supply_guess_real_mt": supply_guess_real_mt,
        "net_emissions_real_mt": net,
        "linked_emissions_real_mt": linked,
        "price_eur_per_t": price_eur_per_t,
        "auctioned_real_mt": msr_step.auctioned_mt,
        "intake_real_mt": msr_step.intake_mt,
        "outtake_real_mt": msr_step.outtake_mt,
        "cancellation_real_mt": msr_step.cancellation_mt,
        "intake_decision_real_mt": msr_step.state.decision_mt,
        "tnac_real_mt": msr_step.state.tnac_mt,
        "msr_stock_real_mt": msr_step.state.msr_stock_mt,
        "linked_tnac_real_mt": msr_step.state.linked_tnac_mt,
        "uk_msr_stock_real_mt": msr_step.state.uk_msr_stock_mt,
        "model_bank_real_mt": model_bank_real_mt,
    }


def reported_start(seed, period: int):
    """
    Start of --start-2030: net emissions per year of `period` and their UK part
    (reported_emissions), the bank at its end (MSR TNAC) and the years' rows of
    msr_state.csv (window "reported").
    """
    pairs = {y: reported_emissions(y) for y in period_years(period)}
    net = {y: v[0] for y, v in pairs.items()}
    linked = {y: v[1] for y, v in pairs.items()}
    steps = simulate_msr(seed, sorted(net), net, linked)
    rows = [
        msr_row(
            s,
            s.year,
            period,
            net[s.year],
            linked[s.year],
            window="reported",
            supply_guess_real_mt=s.auctioned_mt + s.free_allocated_mt,
            model_bank_real_mt=s.state.tnac_mt if s is steps[-1] else None,
        )
        for s in steps
    ]
    return net, linked, steps[-1].state.tnac_mt, rows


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
        "--extra-exclude",
        nargs="*",
        default=None,
        help="shared resources the windows build per run (e.g. snapshot_weightings "
        "for a coarse pass at another temporal resolution than the base)",
    )
    parser.add_argument(
        "--ets-transport",
        action="store_true",
        help="aviation (intra-EEA) and maritime (with the 2024-2025 phase-in) in the EU "
        "ETS: coverage shares ETS_TRANSPORT_COVERAGE, seed cap + their covered 2025 "
        "emissions (required: the cap counts them; needs "
        "sector.transport_emission_buses; seed run <seed>_avm)",
    )
    parser.add_argument(
        "--efuel-zero-rating",
        action="store_true",
        help="zero-rate e-fuels burnt by ETS users (ETS_EFUEL_ZERO_RATING) made from "
        "CO2 of direct air capture, biogenic capture or fossil capture charged at "
        "its source (the source charge is on in every ETS solve), jointly bounded "
        "with the removal credit so no captured tonne counts twice; biomethane "
        "zero-rated too unless ETS_BIOMETHANE_ZERO_RATING=0 (run and seed suffix "
        "_ef_bm_fc, _ef_fc)",
    )
    parser.add_argument(
        "--non-ets-policy",
        action="store_true",
        help="policies outside the EU ETS: UK and Swiss ETS sectors capped per country "
        "from the seed year on (legislated caps to 2030 in model scope, then the EU "
        "ETS cap's relative reduction; seed run <seed>_uk), and after the seed year "
        "an Effort Sharing cap (-40 %% vs 2005 in 2030, the 2025-2030 pace after) on "
        "all non-ETS emissions without aviation, shipping and cracker plastics carbon",
    )
    parser.add_argument(
        "--uk-linked",
        action="store_true",
        help="GB's UK ETS linked to the EU ETS over the whole horizon (UK-EU linking "
        "agreement): one allowance pool with the UK cap (pool_cap_mt), GB emitters "
        "in the ETS like CH, no separate UK cap (run and seed suffix _ukl)",
    )
    parser.add_argument(
        "--non-ets-reduction",
        type=float,
        default=None,
        help="cap on all emissions outside the ETS, falling linearly from the 2025 level "
        "(myopic 2025 optimum of the seed run) by this fraction until 2050, then flat",
    )
    parser.add_argument(
        "--gap-tol",
        type=float,
        default=GAP_TOL_MT,
        help="convergence tolerance in Mt (default 50): commit a window when |model TNAC - MSR TNAC - inherited gap| <= this "
        "many Mt at the end of both periods, unfloored (or at a fixed point); supply "
        "update by a secant step per period; also accepted when "
        "the committed period meets it and the look-ahead gap swings in sign for nearly "
        "unchanged look-ahead supply (run suffix _gt<tol>swr)",
    )
    parser.add_argument(
        "--fuel-mandates",
        action="store_true",
        help="ReFuelEU Aviation (SAF and synthetic shares) and FuelEU Maritime "
        "mandates in every window (run suffix _fm), see fuel_mandates",
    )
    parser.add_argument(
        "--no-credit",
        action="store_true",
        help="no removal credit against the ETS cap (run suffix _nocr)",
    )
    parser.add_argument(
        "--ets-review",
        action="store_true",
        help="cap and MSR of the European Commission's ETS review proposal of "
        "17 July 2026 (run suffix _rvf), see msr.REVIEW_2026",
    )
    add_bank_arguments(parser)
    parser.add_argument(
        "--fixed-price-2025",
        type=float,
        default=None,
        help="fixed allowance price (EUR/t) of the first model year instead of the bank "
        "balance (run suffix _p25x<price>); the bank starts after it from the MSR's "
        "TNAC. 73.43 = average auction price of 2025, COM(2026) 596",
    )
    parser.add_argument(
        "--first-window-periods",
        type=int,
        default=2,
        help="periods solved together in the first window (run suffix _fw<n>); only the "
        "first is committed, the later windows keep two periods",
    )
    parser.add_argument(
        "--start-2030",
        action="store_true",
        help="no 2025 period: the first window is 2030-2035, on the fleet of the 2025 "
        "seed; the ETS emissions of 2026-2027 are an input (reported 2025 emissions and "
        "trend) and set the bank at the end of 2027 through the MSR (run suffix _st30)",
    )
    parser.add_argument(
        "--observed-power-2025",
        type=float,
        default=None,
        metavar="PERCENT",
        help="coal, lignite and gas power per country in the first model year within this "
        "range of the net generation observed in 2025 (Eurostat; run suffix _pw<x>), the "
        "allowance price stays free",
    )
    parser.add_argument(
        "--interpolation",
        choices=msr.INTERPOLATION_METHODS,
        default=INTERPOLATION,
        help="annual emissions for the MSR from the period means: 'midpoint' (default: a "
        "line through the period midpoints, each period rescaled to its mean; run "
        "suffix _im) or 'line' (a straight line per period from the previous year; "
        "no suffix)",
    )
    parser.add_argument(
        "--grid-path",
        default=None,
        help="transmission path CSV instead of the one built from the shared resources",
    )
    return parser.parse_args()


def add_bank_arguments(parser) -> None:
    """Switches of the Industrial Decarbonisation Bank (also in the PF driver)."""
    parser.add_argument(
        "--investment-booster",
        action="store_true",
        help="Industrial Decarbonisation Bank phase 1 (run suffix _ib): 400 Mt from "
        "the reserves paid as a premium per tonne avoided by new industrial plants in "
        "the EU and Norway, as extra supply, see scripts/industrial_bank.py",
    )
    parser.add_argument(
        "--industrial-bank-ccfds",
        action="store_true",
        help="Industrial Decarbonisation Bank phase 2 (run suffix _ccfd): 400 Mt within "
        "the cap in 2031-2040 paid as contracts for difference (a premium per tonne "
        "avoided by new industrial plants), see scripts/industrial_bank.py",
    )
    parser.add_argument(
        "--industrial-bank-rule",
        choices=ib.RULES,
        default=None,
        help="handout (default with --investment-booster alone, run suffix _ho): premium "
        "paid in allowances (premium x tonnes / ETS price) in 2028-2037, summing to the "
        "400 Mt, which are the extra supply; budget (default otherwise): premium spends "
        "allowances x ETS price; allowance (run suffix _al): premium = ETS price (one "
        "allowance per tonne avoided), tonnes paid capped at the allowances, see "
        "scripts/industrial_bank.py",
    )
    parser.add_argument(
        "--industrial-bank-baseline",
        default=None,
        help="JSON of avoided emissions per vintage, route and period without the bank "
        "(python scripts/industrial_bank.py); only the tonnes above it are paid (run "
        "suffix _add)",
    )
    parser.add_argument(
        "--industrial-bank-premium-by-group",
        action="store_true",
        help="each product group gets the lowest premium at which its additional plants "
        "are built, the 400 Mt go to the steps with the fewest allowances per "
        "additional tonne first (run suffix _pg; needs --industrial-bank-baseline), see "
        "scripts/industrial_bank.py",
    )
    parser.add_argument(
        "--industrial-bank-hold-baseline",
        action="store_true",
        help="a product group that would lose plants of the baseline, because the "
        "booster lowers the ETS price, gets the lowest premium that keeps them, paid on "
        "its baseline tonnes (run suffix _hb; needs --industrial-bank-premium-by-group), "
        "see scripts/industrial_bank.py",
    )
    parser.add_argument(
        "--industrial-bank-wacc-cut",
        type=float,
        default=0.0,
        help="percentage points by which the WACC of the plants that get the premium is "
        "lower (run suffix _wc<x>), see scripts/industrial_bank.py",
    )


def industrial_bank(
    rr: RollingRun, premiums=None, handouts=None, limits=None, holds=None
) -> ib.Bank | None:
    """The run's Bank, or None without --investment-booster and
    --industrial-bank-ccfds."""
    volumes = ib.volumes_by_vintage(
        rr.investment_booster, rr.ccfds, rr.horizons, period_years
    )
    if not volumes:
        if rr.bank_rule != "budget" or rr.bank_baseline or rr.bank_wacc_cut:
            raise SystemExit(
                "the --industrial-bank-* options need --investment-booster or "
                "--industrial-bank-ccfds"
            )
        return None
    print(
        f"[industrial-bank] allowances per vintage (Mt): {volumes}, rule {rr.bank_rule}",
        flush=True,
    )
    baseline = (
        json.loads(Path(rr.bank_baseline).read_text()) if rr.bank_baseline else None
    )
    return ib.Bank(
        volumes,
        rr.horizons,
        premiums,
        rule=rr.bank_rule,
        baseline=baseline,
        wacc_cut=rr.bank_wacc_cut / 100,
        period_years=period_years,
        handouts=handouts,
        by_group=rr.bank_by_group,
        limits=limits,
        hold_baseline=rr.bank_hold,
        holds=holds,
    )


def apply_policy_options(rr: RollingRun, args) -> None:
    """
    Scope and environment of --ets-transport and --efuel-zero-rating (also
    used by cluster/run_perfect_msr_2060.py, which
    reads pool_cap_mt from this module). Before rr.seed().
    """
    global LINKED_TRANSPORT
    msr.REVIEW_2026 = rr.ets_review
    msr.INVESTMENT_BOOSTER = rr.investment_booster
    # no scope scale: the real cap only fits a model that covers the whole ETS
    # scope, aviation and maritime included and the fuel supply
    if not args.ets_transport or not rr.fuel_supply:
        raise SystemExit(
            "the real ETS cap needs the whole ETS scope in the model: run with "
            "--ets-transport and config/config.fuelsupply.yaml "
            "(industry.oil_refining_emissions and gas_upstream_emissions > 0)"
        )
    if rr.uk_linked:
        link_gb()
        # the driver's own emission accounting (ets_workflow) reads it too
        rr.env["ETS_LINKED_EXTRA_COUNTRIES"] = json.dumps(["GB"])
        os.environ["ETS_LINKED_EXTRA_COUNTRIES"] = rr.env["ETS_LINKED_EXTRA_COUNTRIES"]
    if args.ets_transport:
        # aviation and maritime in the EU ETS: every solve counts their
        # coverage share
        LINKED_TRANSPORT = True
        rr.env["ETS_TRANSPORT_COVERAGE"] = json.dumps(w.transport_coverage(rr.horizons))
        # UK and Swiss ETS aviation and maritime (used with --non-ets-policy)
        rr.env["OUTSIDE_ETS_TRANSPORT_COVERAGE"] = json.dumps(
            w.outside_transport_coverage(rr.horizons, rr.uk_linked)
        )
        # the driver's own emission accounting (ets_workflow) reads them too
        for key in ["ETS_TRANSPORT_COVERAGE", "OUTSIDE_ETS_TRANSPORT_COVERAGE"]:
            os.environ[key] = rr.env[key]
    if rr.efuel_zero_rating:
        rr.env["ETS_EFUEL_ZERO_RATING"] = "1"
    if rr.fuel_mandates:
        rr.env["TRANSPORT_FUEL_MANDATES"] = json.dumps(fuel_mandates(rr.horizons))
        print(
            f"[rolling-msr] fuel mandates {rr.env['TRANSPORT_FUEL_MANDATES']}",
            flush=True,
        )


def main() -> None:
    global GAP_TOL_MT, INTERPOLATION
    args = parse_args()
    GAP_TOL_MT = args.gap_tol
    INTERPOLATION = args.interpolation
    rr = RollingRun(args)
    apply_policy_options(rr, args)

    rr.prepare()
    seed_network = rr.seed()
    if not args.no_credit:
        rr.env.update(credit_env(rr.horizons))
    if args.non_ets_reduction is not None and args.non_ets_policy:
        raise SystemExit("--non-ets-reduction and --non-ets-policy exclude each other")
    if args.non_ets_reduction is not None:
        rr.env["NON_ETS_CAP_MT"] = json.dumps(rr.non_ets_caps(args.non_ets_reduction))
    if args.non_ets_policy:
        rr.env.update(rr.non_ets_policy_env())

    out_csv = rr.results / "msr_state.csv"
    summary_path = rr.results / "rolling_msr_summary.json"
    progress_path = rr.results / "rolling_msr_progress.json"
    print(f"[rolling-msr] run={rr.run}", flush=True)
    if args.resume_from and not progress_path.exists():
        source = f"{rr.base}_{args.resume_from}"
        rr.resume_from(source, args.resume_windows)
    warm = {}
    if args.warm_start:
        source = f"{rr.base}_{args.warm_start}"
        warm = json.loads(
            (REPO_ROOT / "results" / source / "rolling_msr_summary.json").read_text()
        )
        print(f"[rolling-msr] first supply guesses from {source}", flush=True)
    # premiums of the warm start; a vintage's own window overrides its look-ahead
    saved_premiums = {
        v: r["premium_eur_per_t"]
        for window in warm.values()
        for v, r in window.get("industrial_bank", {}).items()
    }

    # the next window starts from the model's own bank at the end of the
    # committed period, and in every iteration the MSR is simulated again from
    # history (end-2025) over all committed years and the window's years
    seed = seed_state()
    bank_real = seed.tnac_mt
    committed_net = {}  # calendar year -> committed net ETS emissions (real Mt/yr)
    committed_linked = {}  # its UK part (msr_outside_countries)
    rows, summary, committed_windows, committed_premiums = [], {}, [], {}
    handouts = limits = holds = None
    if progress_path.exists():
        progress = json.loads(progress_path.read_text())
        if "committed_linked_by_year" not in progress:
            raise SystemExit(
                "progress file without the linked systems' emissions (made before the "
                "EU-only MSR TNAC): start with --fresh"
            )
        bank_real = progress["bank_real"]
        committed_net = {
            int(y): v for y, v in progress["committed_net_by_year"].items()
        }
        committed_linked = {
            int(y): v for y, v in progress["committed_linked_by_year"].items()
        }
        rows, summary, committed_windows = (
            progress["rows"],
            progress["summary"],
            progress["committed_windows"],
        )
        committed_premiums = progress.get("industrial_bank_premium", {})
        saved_premiums.update(committed_premiums)
        handouts = progress.get("booster_handout_mt")
        limits = progress.get("industrial_bank_limit_mt")
        holds = progress.get("industrial_bank_hold")
        print(f"[rolling-msr] resuming after windows {committed_windows}", flush=True)
    elif rr.start_2030:
        committed_net, committed_linked, bank_real, rows = reported_start(
            seed, rr.horizons[0]
        )
        print(
            "[rolling-msr] start at 2030: reported ETS emissions "
            f"{ {y: round(v, 1) for y, v in committed_net.items()} } Mt (UK part "
            f"{ {y: round(v, 1) for y, v in committed_linked.items()} }), bank at the end "
            f"of {max(committed_net)} {bank_real:.1f} Mt",
            flush=True,
        )
    bank = industrial_bank(rr, saved_premiums, handouts, limits, holds)
    if bank:
        built = {int(k.split("-")[0]) for k in committed_windows} & set(bank.volumes)
        if missing := sorted(v for v in built if str(v) not in committed_premiums):
            raise SystemExit(
                f"plants of {missing} were built without the industrial bank"
            )

    for y1, y2 in rr.windows[: args.max_windows]:
        if f"{y1}-{y2}" in committed_windows:
            continue
        periods = rr.window_periods(y1, y2)
        overlay = rr.window_overlay(periods, seed_network)
        rr.clear_composed(periods)

        years = {p: period_years(p) for p in periods}
        window_years = [y for ys in years.values() for y in ys]
        supply_real = {
            p: sum(pool_cap_mt(y) for y in ys) / len(ys) for p, ys in years.items()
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
            estimate = summary[previous]["net_model_mt"][str(y1)]
            linked = summary[previous]["linked_model_mt"][str(y1)]
            guess_net = {
                **committed_net,
                **window_annual(dict.fromkeys(periods, estimate), years, committed_net),
            }
            guess_linked = {
                **committed_linked,
                **window_annual(
                    dict.fromkeys(periods, linked), years, committed_linked
                ),
            }
            guess_steps = simulate_msr(
                seed, sorted(guess_net), guess_net, guess_linked
            )[-len(window_years) :]
            offset = 0
            for p in periods:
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
        guess_msr_tnac = None
        if f"{y1}-{y2}" in warm:
            base = warm[f"{y1}-{y2}"]
            supply_real |= {
                int(p): v
                for p, v in base["supply_real_mt"].items()
                if int(p) in periods
            }
            guess_msr_tnac = {int(p): v for p, v in base["msr_tnac_real_mt"].items()}
            print(
                f"[rolling-msr] window {y1}-{y2}: first supply guess from the warm start "
                f"{ {p: round(v, 1) for p, v in supply_real.items()} }",
                flush=True,
            )

        tnac_guess = None
        if y1 in rr.fixed_price:  # the bank starts after y1; first guess: the cap
            net = {**committed_net, **{y: supply_real[y1] for y in years[y1]}}
            uk = {y: linked_cap_mt(y, msr_outside_countries()) for y in years[y1]}
            linked = {**committed_linked, **uk}
            tnac_guess = simulate_msr(seed, sorted(net), net, linked)[-1].state.tnac_mt
            print(
                f"[rolling-msr] window {y1}-{y2}: {y1} at a fixed price of "
                f"{rr.fixed_price[y1]:g} EUR/t, bank from the end of {years[y1][-1]} "
                f"(first guess {tnac_guess:.1f} Mt)",
                flush=True,
            )

        if bank:  # the committed vintage must meet its budget, P2 is a look-ahead
            bank.start(update=list(periods), required=[y1])

        def solve(start: float, supply: dict[int, float]) -> dict:
            return rr.solve_window(
                overlay, periods, start, supply, bank.env(periods) if bank else None
            )

        out = iterate_window(
            solve,
            y1,
            y2,
            years,
            bank_real,
            committed_net,
            committed_linked,
            seed,
            supply_real,
            guess_msr_tnac=guess_msr_tnac,
            bank=bank,
            tnac_guess=tnac_guess,
        )
        iteration, res, supply_real = out.iterations, out.res, out.supply_real
        annual, steps, msr_tnac, model_tnac = (
            out.annual,
            out.steps,
            out.msr_tnac,
            out.model_tnac,
        )
        if y1 in rr.fixed_price:  # no bank in the solve: hand on the MSR's TNAC
            res["bank_model_mt"][y1] = msr_tnac[y1]

        window_nc = rr.window_file(y1, y2)
        window_nc.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(rr.results / "networks" / f"solved_{periods[-1]}.nc", window_nc)
        summary[f"{y1}-{y2}"] = {
            "iterations": iteration,
            **{k: {str(p): v for p, v in res[k].items()} for k in res},
            "supply_real_mt": {str(p): v for p, v in supply_real.items()},
            "msr_tnac_real_mt": {str(p): v for p, v in msr_tnac.items()},
            "model_tnac_real_mt": {str(p): v for p, v in model_tnac.items()},
            **({"industrial_bank": bank.report()} if bank else {}),
        }
        w.dump_json(summary_path, summary)
        if bank:
            bank.commit(y1)

        # commit P1 (and, in the last window, P2 as well): its net emissions enter
        # every later MSR simulation, its model bank is the next window's start
        committed = periods if (y1, y2) == rr.windows[-1] else (y1,)
        n_commit = sum(len(years[p]) for p in committed)
        for msr_step, year in zip(steps[:n_commit], window_years[:n_commit]):
            period = y1 if year in years[y1] else y2
            committed_net[year] = annual[year]
            committed_linked[year] = out.linked_annual[year]
            rows.append(
                msr_row(
                    msr_step,
                    year,
                    period,
                    annual[year],
                    out.linked_annual[year],
                    window=f"{y1}-{y2}",
                    iterations=iteration,
                    supply_guess_real_mt=supply_real[period],
                    price_eur_per_t=res["price_eur_per_t"][period],
                    model_bank_real_mt=model_tnac[period]
                    if year == years[period][-1]
                    else None,
                )
            )
        bank_model = res["bank_model_mt"].get(y1)
        bank_real = bank_model if bank_model is not None else model_tnac[y1]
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
                "committed_linked_by_year": {
                    str(y): v for y, v in committed_linked.items()
                },
                "rows": rows,
                "summary": summary,
                **(
                    {
                        "industrial_bank_premium": bank.saved(),
                        "booster_handout_mt": bank.saved_handouts(),
                        "industrial_bank_limit_mt": bank.saved_limits(),
                        "industrial_bank_hold": bank.saved_holds(),
                    }
                    if bank
                    else {}
                ),
                "seed_tnac_mt": seed.tnac_mt,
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
