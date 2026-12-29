# SPDX-FileCopyrightText: : 2023- The PyPSA-Eur Authors
#
# SPDX-License-Identifier: MIT
"""
Pure, PyPSA-independent simulation of the EU ETS Market Stability Reserve (MSR).

The MSR is simulated year by year outside the optimisation and coupled to it in
the rolling-window and perfect-foresight drivers. Parameters follow current EU
ETS law:

  - Upper threshold: 833 MtCO2 (bank size, i.e. TNAC at end of previous year)
  - "Special regime" upper threshold: 1096 MtCO2 (introduced 2024, Fit-for-55 revision)
  - Lower threshold: 400 MtCO2
  - Intake rate: 24% of TNAC, extended through 2030 by the Fit-for-55 revision;
    the rate drops to 12% only after 2030
  - Outtake rate: 100 MtCO2, released like the intake over 12 months from
    1 September (Art. 1(6) and (8)): R_y/3 + 2 R_{y-1}/3 in calendar year y
  - Invalidation (cancellation): starts in 2023. In 2023, allowances held in the
    MSR above the volume AUCTIONED in 2022 are invalidated. From 2024 onward,
    the threshold is FIXED at 400 MtCO2 (not tied to any auction volume).

INTAKE TIMING: the Commission decides an intake volume V_x
in May of year x from the TNAC at the end of x-1 (intake_decision_mt) and
withholds it from 1 Sept x to 31 Aug x+1, so the calendar-year intake is
I_y = V_y/3 + 2 V_{y-1}/3, capped at the EU auctioned volume. The decision rule
reproduces all three published decisions exactly:
24% of TNAC 2023 (1111.74) = 266.82 (2024), 24% of TNAC 2024 (1148.05) =
275.53 (2025), TNAC 2025 - 833 = 190.49 (2026); see test_msr_simulation.py.

LINKED SYSTEMS: the allowances of the linked systems (Swiss ETS; UK ETS with
--uk-linked) form one pool with the EU allowances, but the EU MSR decides on
the EU TNAC only: the pool's TNAC minus the UK part (MsrState.linked_tnac_mt,
floored at zero); the Swiss ETS counts as EU (about 0.3 % of the pool). With
GB linked, the UK reserve mirrors the EU reserve's intake and releases (see
the UK_MSR constants below).

The auction share of the cap rises linearly from 50 % (2025) to 100 % (2040)
(assumption); it only limits the intake.

REVIEW_2026 (drivers: --ets-review, run suffix _rve) switches the cap and the
MSR to the European Commission's proposal of 17 July 2026 for the ETS 1 after
2030 (see the constants below the cap functions).

ETS_RULES (environment, JSON) replaces single rules of either rule set from a
given year on, see rule() below.

Data:
  - MSR stock at the end of 2025: 400 Mt, the holdings on 1 January 2026 after
    that day's invalidation (C/2026/2957).
  - The EU ETS cap is a fixed, exogenous trajectory: the published caps of
    2024-2027 (COM(2026) 596 Table 1), then the Linear Reduction Factor of
    4.4 % of the reference quantity a year (90.0 Mt). See eu_ets_cap_mt()
    below. The cap is a different quantity from the allowance SUPPLY fed into
    the PyPSA solve (the cap minus MSR intake plus releases) - see
    scripts/run_rolling_msr.py's module docstring for how the two relate.
"""

import json
import os
from dataclasses import dataclass
from functools import lru_cache

UPPER_THRESHOLD_MT = 833.0
SPECIAL_REGIME_UPPER_MT = 1096.0
LOWER_THRESHOLD_MT = 400.0
OUTTAKE_RATE_MT = 100.0
SPECIAL_REGIME_START_YEAR = 2024  # 833-1096 band: intake = TNAC - 833
INTAKE_RATE_CUTOVER_YEAR = 2030  # 24% through this year, 12% after (Fit-for-55)
INTAKE_RATE_BEFORE_CUTOVER = 0.24
INTAKE_RATE_AFTER_CUTOVER = 0.12
# The 833-1096 band also applies after 2030 (Decision 2015/1814 Art. 1(5): only
# the doubling of the rate ends in 2030); with the 12% rate it creates a step
# at 1096 Mt: 263 vs 131.5 Mt.
SPECIAL_REGIME_AFTER_CUTOVER = True
# Free allocation to stationary installations (EU ETS, Mt). It only limits the
# intake (allowances can only be withheld from auctions); total supply is the
# cap either way. 2025: actual; 2026-2030: final allocation before the CBAM
# reduction (COM(2026) 596, Table 4 and Section 3.3). After 2030: the 2030
# volume, at most the non-auctioned share of the cap: 43 % (Directive
# 2003/87/EC Art. 10(1): 57 % auctioned; current law sets no allocation rules
# after 2030, assumption: the share stays), with the review 4 % more
# (COM(2026) 616, Art. 10a(5a)) and none after 2040.
FREE_ALLOCATION_MT = {
    2025: 480.6,
    2026: 471.672725,
    2027: 470.667744,
    2028: 468.596642,
    2029: 467.591502,
    2030: 466.586354,
}
FREE_SHARE_MAX = 0.43
REVIEW_FREE_SHARE_MAX = 0.47
REVIEW_FREE_LAST_YEAR = 2040
# Share of the free allocation of CBAM goods still given (Art. 10a(1a)); 0 from
# 2034, with the review (COM(2026) 616) from 2038
CBAM_FACTOR = {
    2025: 1.0, 2026: 0.975, 2027: 0.95, 2028: 0.90, 2029: 0.775,
    2030: 0.515, 2031: 0.39, 2032: 0.265, 2033: 0.14,
}  # fmt: skip
REVIEW_CBAM_FACTOR = {
    2025: 1.0, 2026: 0.975, 2027: 0.95, 2028: 0.915, 2029: 0.81,
    2030: 0.59, 2031: 0.48, 2032: 0.375, 2033: 0.27,
    2034: 0.15, 2035: 0.15, 2036: 0.15, 2037: 0.15,
}  # fmt: skip
# CBAM goods' share of the free allocation, implied by the 211.0 Mt not
# allocated in 2026-2030 due to the CBAM factor (COM(2026) 596, Section 3.3)
CBAM_SHARE_OF_FREE = 0.51

# Invalidation (cancellation) parameters - see module docstring. Distinct start
# year from SPECIAL_REGIME_START_YEAR above; the two rules changed independently.
INVALIDATION_START_YEAR = 2023
INVALIDATION_THRESHOLD_FROM_2024_MT = 400.0
# Real volume of allowances AUCTIONED in 2022 (not "preliminary auction") - the
# 2023-specific invalidation threshold. NOT YET SOURCED from a published figure;
# supply it before simulating 2023 itself. The simulated years (2026 on) only
# use the fixed 400 Mt threshold.
AUCTIONED_MT_2022 = None

# Real published TNAC figures (European Commission, Climate Action), MtCO2,
# keyed by the year at whose end the TNAC is measured (published in May of the
# following year).
PUBLISHED_TNAC_MT = {
    2023: 1111.736535,
    2024: 1148.049585,
    2025: 1023.494202,
}
# Published MSR intake decisions (MtCO2), keyed by decision year x: decided in
# May x from the TNAC at the end of x-1, withheld from 1 Sept x to 31 Aug x+1.
#   2024: 24% of 1111.736535 (EC, "around 267 million", 2024-06-01)
#   2025: 24% of 1148.049585 = 275.531900 (EC, 2025-05-28)
#   2026: 1023.494202 - 833 = 190.494202 (C/2026/2957)
PUBLISHED_INTAKE_DECISION_MT = {
    2024: 0.24 * 1111.736535,
    2025: 275.5319004,
    2026: 190.494202,
}

# MSR holdings on 1 January 2026, after that day's invalidation (Commission
# Communication C/2026/2957, OJ C 1.6.2026, point 3: "On 1 January 2026, there
# were 400 000 000 allowances in the MSR.")
DEFAULT_INITIAL_MSR_STOCK_MT = 400.0

# --- UK market stability reserve (draft EU-UK ETS linking agreement of
# 26 Nov 2026, Art. 11 and Annex 1 B): the EU MSR keeps counting EU allowances
# only (its TNAC rules do not apply to the UK); the UK reserve has no TNAC
# rule of its own but places 6.7 % of the EU reserve's monthly intake (from
# 2031) and releases 6.7 % of its releases. Endowment: at least 29.5 M at the
# start (link aimed at 1 Jan 2028), 34.5 M by end-2032, and by end-2034 at
# least 6.7 % of the EU reserve in 2029 (Joint Committee decision before
# 2030). Assumptions: the initial 29.5 M come from UK allowances outside
# circulation (not in the UK bank); the later increases are withheld from UK
# auctions, evenly over 2029-2032 and 2033-2034; no invalidation (Art. 1(5a)
# does not apply to the UK).
UK_MSR_START_YEAR = 2028
UK_MSR_INITIAL_MT = 29.5
UK_MSR_2032_MT = 34.5
UK_MSR_SHARE = 0.067
UK_MSR_INTAKE_FROM_YEAR = 2031
UK_MSR_REFERENCE_YEAR = 2029  # EU reserve size the 2034 endowment refers to
UK_MSR_ADJUSTMENT_YEAR = 2034

# --- Real EU ETS cap trajectory (Linear Reduction Factor), MtCO2 ---
# This is the FIXED, exogenous cap - NOT the iterated supply guess fed into PyPSA
# as ETS_CAP_MT. Stationary installations and maritime transport, EEA.
# 2024-2027 as published (COM(2026) 596 Table 1; 2024: Decision (EU) 2023/1575),
# with the rebasing of 2024 and 2026, maritime and the small-installation
# exclusions. From 2028 the cap falls each year by the linear factor (Directive
# Art. 9: 4.4 % from 2028) times the reference quantity, the 2008-2012 average
# plus maritime 2018-2019, whose 4.3 % are 87,924,231 a year (Decision (EU)
# 2023/1575 recital 3; the yearly falls in COM(2026) 596 Table 1 fit it).
EU_ETS_CAP_PUBLISHED_MT = {
    2024: 1386.051745,
    2025: 1298.127514,
    2026: 1185.420090,
    2027: 1099.279241,
}
EU_ETS_CAP_BASE_YEAR = min(EU_ETS_CAP_PUBLISHED_MT)
EU_ETS_LRF_REFERENCE_MT = 87.924231 / 0.043
EU_ETS_LRF = 0.044


# --- Commission proposal COM(2026) 616 of 17 July 2026 (ETS Directive
# 2003/87/EC and MSR Decision (EU) 2015/1814), source except for the invalidation:
# https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:52026PC0616
# Cap: Art. 1(12)(b) (Art. 9): linear factor 3.7 % in 2031-2035 and 1.7 %
# from 2036; the factor applies to the unchanged Art. 9 reference
# (EU_ETS_LRF_REFERENCE_MT). Not modelled: 2.7 % from 2036 without
# international credits (Art. 9b(4)), the 260 Mt for international credits
# 2036-2040 (Art. 9b(1)), the waste incineration cap increase (Art. 9).
# MSR: Art. 2(2) intake 12 %, band 833-947 Mt; Art. 2(3) release = 400 Mt -
# TNAC between 300 and 400 Mt, 100 Mt below 300 Mt; from 2029 all these
# thresholds and the release fall by 4 % a year (Annex, rounded to the
# nearest Mt there, not here; it ends in 2040, the decline goes on here).
# 12 % rate and lower buffer from 2028 (detailed explanation of the proposal).
# Art. 2(1) (Decision Art. 1(4a)): the TNAC includes the net aviation demand of
# 2012-2023, which lowers the TNAC of 2027 by 173 Mt and applies from 2028
# (detailed explanation). Only the TNAC the MSR decides on changes, from the
# 2028 decision on (decision_tnac_mt); the bank starts as under current law.
# Invalidation is not in COM(2026) 616: holdings above 700 Mt from 2027
# (COM(2026) 153 as adopted, PE-CONS 67/26: from its entry into force, assumed
# before the 2027 invalidation; its recital 4 asks for an annual decrease, not
# specified, not modelled).
# Art. 9c(1): 250 Mt auctioned 2031-2040 to buy removals, cancelled by the
# Commission. Not extra supply here: the drivers credit removals against the
# cap instead, up to the same volume in 2031-2040 (run_rolling_msr.
# REVIEW_CREDIT_MAX_REAL_MT); the 10 Mt contingency of Art. 9c(2) not modelled.
REVIEW_2026 = False
REVIEW_LRF = {2031: 0.037, 2036: 0.017}  # from the year given on
REVIEW_MSR_FROM_YEAR = 2028  # 12 % intake rate, lower buffer
REVIEW_DECLINE_FROM_YEAR = 2029  # thresholds, buffer and release -4 %/yr
REVIEW_DECLINE_RATE = 0.04
REVIEW_LOWER_BUFFER_MT = 300.0
REVIEW_INVALIDATION_FROM_YEAR = 2027
REVIEW_INVALIDATION_THRESHOLD_MT = 700.0
REVIEW_TNAC_ADJUSTMENT_MT = -173.0
# Investment Booster, phase 1 of the Industrial Decarbonisation Bank
# (COM(2026) 616 Art. 10cc(1), --investment-booster): 400 Mt auctioned in
# 2028-2030 from what is left of the free-allocation buffer (Art. 10a(5b)) and
# then the New Entrants Reserve (Art. 10a(7)). Neither the published TNAC nor
# the cap here holds these reserves, so it is extra supply, spread evenly
# (budget and allowance rules; the handout rule replaces the spread by
# BOOSTER_HANDOUT_MT)
INVESTMENT_BOOSTER = False
INVESTMENT_BOOSTER_MT = (400.0, range(2028, 2031))
# handout rule (industrial_bank.py): the allowances paid to the plants per
# year (Mt) instead of the even spread; set by the driver after every solve
BOOSTER_HANDOUT_MT: dict[int, float] | None = None


# --- Scenario rules: ETS_RULES = JSON {rule: {year: value}}, e.g.
# {"lrf": {"2031": 3.0}, "msr-intake-rate": {"2031": 24}}. A value holds from its
# year until the rule's next year, instead of the rule of current law or of the
# review proposal (whose 4 % yearly decline does not apply to it); a plain number
# holds from RULES_FROM_YEAR on. Earlier years are history: the intake decision of
# May 2026 is published, and so are the caps through 2027, so "lrf" acts from 2028
# (a value for 2027 holds from 2028). Allowed range per rule:
RULES = {
    # linear reduction, % a year of EU_ETS_LRF_REFERENCE_MT
    "lrf": (0.0, 20.0),
    "msr-upper-threshold": (0.0, 5000.0),  # Mt
    "msr-lower-threshold": (0.0, 5000.0),  # Mt
    "msr-intake-rate": (0.0, 99.0),  # % of the TNAC
    "msr-release": (0.0, 5000.0),  # Mt per decision
    "msr-invalidation-threshold": (0.0, 100000.0),  # Mt of MSR holdings
    "removal-credit-from": (
        2030.0,
        2100.0,
    ),  # year, see run_rolling_msr.credit_from_year
}
RULES_FROM_YEAR = 2027


@lru_cache
def parse_rules(text: str) -> dict[str, dict[int, float]]:
    """ETS_RULES as {rule: {year: value}}; ValueError for a rule that is not valid."""
    rules = {}
    for name, steps in json.loads(text or "{}").items():
        if name not in RULES:
            raise ValueError(
                f"ETS_RULES: unknown rule '{name}', allowed: {', '.join(RULES)}"
            )
        if name == "removal-credit-from" and isinstance(steps, dict):
            raise ValueError("ETS_RULES: 'removal-credit-from' takes one year")
        if not isinstance(steps, dict):
            steps = {RULES_FROM_YEAR: steps}
        low, high = RULES[name]
        rules[name] = {}
        for year, value in steps.items():
            if not str(year).isdigit() or not RULES_FROM_YEAR <= int(year) <= 2100:
                raise ValueError(
                    f"ETS_RULES: '{name}' needs years from {RULES_FROM_YEAR}, got {year}"
                )
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"ETS_RULES: '{name}' needs a number, got {value!r}")
            if not low <= value <= high:
                raise ValueError(
                    f"ETS_RULES: '{name}' must be {low:g} to {high:g}, got {value}"
                )
            rules[name][int(year)] = float(value)
    return rules


def rule(name: str, year: int) -> float | None:
    """Value of a scenario rule in `year`, None where ETS_RULES does not set it."""
    steps = parse_rules(os.environ.get("ETS_RULES", "")).get(name, {})
    started = [y for y in steps if y <= year]
    return steps[max(started)] if started else None


def _changed_lrf(year: int, review: bool | None = None) -> float | None:
    """
    LRF in `year` where it differs from current law: scenario rule or review
    proposal, else None. With `review` given, that rule set without ETS_RULES.
    """
    lrf = rule("lrf", year) if review is None else None
    if lrf is not None:
        return lrf / 100
    keys = [k for k in REVIEW_LRF if k <= year]
    on = REVIEW_2026 if review is None else review
    return REVIEW_LRF[max(keys)] if on and keys else None


def _eu_ets_annual_reduction_mt(year: int, review: bool | None = None) -> float:
    lrf = _changed_lrf(year, review)
    return (EU_ETS_LRF if lrf is None else lrf) * EU_ETS_LRF_REFERENCE_MT


def extra_supply_mt(year: int) -> float:
    """
    Allowances brought to market in `year` outside the cap: the Investment
    Booster with INVESTMENT_BOOSTER (also under current law), its handouts
    with BOOSTER_HANDOUT_MT.
    """
    if INVESTMENT_BOOSTER and BOOSTER_HANDOUT_MT is not None:
        return BOOSTER_HANDOUT_MT.get(year, 0.0)
    total, years = INVESTMENT_BOOSTER_MT
    return total / len(years) if INVESTMENT_BOOSTER and year in years else 0.0


def eu_ets_cap_mt(year: int, review: bool | None = None) -> float:
    """
    Real EU ETS cap (MtCO2) for `year`: published through 2027, then reduced by
    the Linear Reduction Factor. Not valid before 2024.

    Under current law the 4.4 % (90.0 Mt/yr) continue after 2030 (Art. 9 sets no
    end), floored at 0 (2040). The published caps are history: scenario rules
    and the review proposal change the cap from 2028 on only.
    review: True or False for the plain review proposal or current law; default:
    the rules of the run (REVIEW_2026 and ETS_RULES).
    """
    if year < EU_ETS_CAP_BASE_YEAR:
        raise ValueError(f"eu_ets_cap_mt only covers year >= {EU_ETS_CAP_BASE_YEAR}")
    last = max(EU_ETS_CAP_PUBLISHED_MT)
    if year <= last:
        return EU_ETS_CAP_PUBLISHED_MT[year]
    cap = EU_ETS_CAP_PUBLISHED_MT[last]
    for y in range(last + 1, year + 1):
        cap = max(cap - _eu_ets_annual_reduction_mt(y, review), 0.0)
    return cap


# --- EU aviation cap (allowances issued for aviation), MtCO2 ---
# Separate from the cap above (stationary installations and maritime), but in
# the same pool: the TNAC counts aviation allowances and verified aviation
# emissions from 2024 on (MSR Decision Art. 1(4a), C/2026/2957). 2025:
# 26.233302 M issued, reduced by 1.330226 M a year (COM(2025) 735: 2024-2026);
# from 2028 the reduction is scaled by 4.4/4.3 like the stationary linear
# reduction factor (assumption: the Directive's aviation LRF follows Art. 9),
# floored at 0 (around 2044). The 20 M SAF allowances 2024-2030 are inside it.
EU_AVIATION_CAP_BASE_YEAR = 2025
EU_AVIATION_CAP_BASE_MT = 26.233302
EU_AVIATION_ANNUAL_REDUCTION_MT = 1.330226


def eu_aviation_cap_mt(year: int) -> float:
    """EU ETS aviation allowances issued in `year` (MtCO2), from 2024."""
    if year < EU_AVIATION_CAP_BASE_YEAR - 1:
        raise ValueError(
            f"eu_aviation_cap_mt only covers year >= {EU_AVIATION_CAP_BASE_YEAR - 1}"
        )
    cap = EU_AVIATION_CAP_BASE_MT
    if year < EU_AVIATION_CAP_BASE_YEAR:
        return cap + EU_AVIATION_ANNUAL_REDUCTION_MT
    for y in range(EU_AVIATION_CAP_BASE_YEAR + 1, year + 1):
        scale = 1.0
        if y > max(EU_ETS_CAP_PUBLISHED_MT):
            lrf = _changed_lrf(y)
            scale = (EU_ETS_LRF if lrf is None else lrf) / 0.043
        cap -= EU_AVIATION_ANNUAL_REDUCTION_MT * scale
    return max(cap, 0.0)


def _review_msr(year: int) -> bool:
    return REVIEW_2026 and year >= REVIEW_MSR_FROM_YEAR


def _review_decline(year: int) -> float:
    """Factor on the MSR thresholds and release volume (1 under current law)."""
    if not REVIEW_2026:
        return 1.0
    return (1 - REVIEW_DECLINE_RATE) ** max(year - REVIEW_DECLINE_FROM_YEAR + 1, 0)


def upper_threshold_mt(year: int) -> float:
    value = rule("msr-upper-threshold", year)
    return UPPER_THRESHOLD_MT * _review_decline(year) if value is None else value


def lower_threshold_mt(year: int) -> float:
    value = rule("msr-lower-threshold", year)
    return LOWER_THRESHOLD_MT * _review_decline(year) if value is None else value


def release_volume_mt(year: int) -> float:
    value = rule("msr-release", year)
    return OUTTAKE_RATE_MT * _review_decline(year) if value is None else value


def intake_band_mt(year: int) -> tuple[float, float]:
    """
    TNAC band (lower, upper] in which the intake is TNAC - upper threshold.
    Current law: 833-1096 Mt. Proposal: up to where the rate takes over,
    upper threshold / (1 - 12 %) (947 Mt at 833 Mt); the same where ETS_RULES
    sets the upper threshold or the intake rate.
    """
    lower = upper_threshold_mt(year)
    changed = any(
        rule(r, year) is not None for r in ("msr-upper-threshold", "msr-intake-rate")
    )
    if _review_msr(year) or changed:
        return lower, lower / (1 - intake_rate_for_year(year))
    return lower, SPECIAL_REGIME_UPPER_MT


def intake_rate_for_year(year: int) -> float:
    value = rule("msr-intake-rate", year)
    if value is not None:
        return value / 100
    if _review_msr(year):
        return INTAKE_RATE_AFTER_CUTOVER
    return (
        INTAKE_RATE_BEFORE_CUTOVER
        if year <= INTAKE_RATE_CUTOVER_YEAR
        else INTAKE_RATE_AFTER_CUTOVER
    )


def invalidation_threshold_mt(year: int) -> float:
    """MSR holdings above this volume are invalidated in `year` (from 2024)."""
    value = rule("msr-invalidation-threshold", year)
    if value is not None:
        return value
    if REVIEW_2026 and year >= REVIEW_INVALIDATION_FROM_YEAR:
        return REVIEW_INVALIDATION_THRESHOLD_MT
    return INVALIDATION_THRESHOLD_FROM_2024_MT


def decision_tnac_mt(year: int, tnac_prev_mt: float) -> float:
    """
    TNAC the MSR decisions of `year` use (`tnac_prev_mt`: allowances in
    circulation at the end of year - 1). Review rules: net of the aviation
    demand 2012-2023 from the 2028 decision (TNAC of 2027) on.
    """
    if _review_msr(year):
        return max(tnac_prev_mt + REVIEW_TNAC_ADJUSTMENT_MT, 0.0)
    return tnac_prev_mt


def cbam_factor(year: int, review: bool | None = None) -> float:
    """Share of the free allocation of CBAM goods still given in `year`."""
    review = REVIEW_2026 if review is None else review
    return (REVIEW_CBAM_FACTOR if review else CBAM_FACTOR).get(year, 0.0)


def free_allocation_before_cbam_mt(year: int, review: bool | None = None) -> float:
    """Free allocation (Mt) before the CBAM reduction, see FREE_ALLOCATION_MT."""
    review = REVIEW_2026 if review is None else review
    last = max(FREE_ALLOCATION_MT)
    if year <= last:
        return FREE_ALLOCATION_MT[max(year, min(FREE_ALLOCATION_MT))]
    if review and year > REVIEW_FREE_LAST_YEAR:
        return 0.0
    share = REVIEW_FREE_SHARE_MAX if review else FREE_SHARE_MAX
    return min(FREE_ALLOCATION_MT[last], share * eu_ets_cap_mt(year, review))


def free_allocation_mt(year: int, review: bool | None = None) -> float:
    """
    Free allocation (Mt) after the CBAM reduction; the allowances not allocated
    are auctioned (Innovation Fund).
    """
    reduction = CBAM_SHARE_OF_FREE * (1.0 - cbam_factor(year, review))
    return free_allocation_before_cbam_mt(year, review) * (1.0 - reduction)


def uk_msr_endowment_mt(year: int, eu_msr_reference_mt: float = 0.0) -> float:
    """
    Endowment of the UK reserve at the end of `year` (Mt; flows from the EU
    mirror not included): 29.5 from 2028, rising evenly to 34.5 in 2032, then to
    the larger of 34.5 and 6.7 % of the EU reserve of 2029 in 2034.
    """
    if year < UK_MSR_START_YEAR:
        return 0.0
    if year <= 2032:
        return UK_MSR_INITIAL_MT + (UK_MSR_2032_MT - UK_MSR_INITIAL_MT) * (
            year - UK_MSR_START_YEAR
        ) / (2032 - UK_MSR_START_YEAR)
    end = max(UK_MSR_2032_MT, UK_MSR_SHARE * eu_msr_reference_mt)
    share = min(year - 2032, UK_MSR_ADJUSTMENT_YEAR - 2032) / (
        UK_MSR_ADJUSTMENT_YEAR - 2032
    )
    return UK_MSR_2032_MT + (end - UK_MSR_2032_MT) * share


def intake_decision_mt(year: int, tnac_prev_mt: float) -> float:
    """
    Intake volume decided in May of `year` from the TNAC at the end of year-1
    (Decision 2015/1814 Art. 1(5) as amended), withheld from 1 Sept `year` to
    31 Aug `year`+1:
      TNAC > 1096 (or > 833 before the band existed): rate * TNAC
      833 < TNAC <= 1096: TNAC - 833
      otherwise: 0
    """
    band = year >= SPECIAL_REGIME_START_YEAR and (
        year <= INTAKE_RATE_CUTOVER_YEAR or SPECIAL_REGIME_AFTER_CUTOVER
    )
    upper, band_upper = intake_band_mt(year)
    if band and upper < tnac_prev_mt <= band_upper:
        return tnac_prev_mt - upper
    if tnac_prev_mt > upper:
        return intake_rate_for_year(year) * tnac_prev_mt
    return 0.0


@dataclass(frozen=True)
class MsrState:
    """Annual MSR state, one instance per simulated year t2."""

    year: int
    tnac_mt: float
    msr_stock_mt: float
    prelim_auction_mt: (
        float  # this year's preliminary auction volume (not read by step)
    )
    # intake volume decided in May of this year (2/3 of it is withheld next year)
    decision_mt: float = 0.0
    # release volume decided in May of this year (2/3 of it is released next year)
    release_decision_mt: float = 0.0
    # part of tnac_mt held in the UK (UK bank, UK supply minus UK emissions,
    # at least 0); the EU MSR decides on tnac_mt minus this
    linked_tnac_mt: float = 0.0
    uk_msr_stock_mt: float = 0.0
    eu_msr_reference_mt: float = 0.0  # EU reserve at the end of UK_MSR_REFERENCE_YEAR


@dataclass(frozen=True)
class MsrStepResult:
    year: int
    intake_mt: float
    outtake_mt: float
    cancellation_mt: float
    auctioned_mt: float
    free_allocated_mt: float
    state: MsrState  # resulting state to feed into the next step
    # UK reserve: intake and release (EU mirror), endowment withheld from auctions
    uk_intake_mt: float = 0.0
    uk_outtake_mt: float = 0.0
    uk_endowment_mt: float = 0.0


def step(
    prev_state: MsrState,
    cap_mt: float | None = None,
    emissions_mt: float | None = None,
    linked_cap_mt: float = 0.0,
    linked_emissions_mt: float = 0.0,
    uk_msr: bool = False,
) -> MsrStepResult:
    """
    Advance the MSR simulation by one calendar year.

    Intake follows the Commission's annual decisions: the volume V_y decided in
    May of year y from the TNAC at the end of y-1 (intake_decision_mt) is
    withheld from 1 Sept y to 31 Aug y+1, so the calendar-year intake is
    I_y = V_y / 3 + 2 V_{y-1} / 3, capped at the
    year's preliminary auction volume (allowances are withheld from auctions).

    Parameters
    ----------
    prev_state : MsrState
        State at the end of year y-1 (TNAC, MSR stock, intake decided in y-1).
    cap_mt : float
        This year's cap of the allowance pool (MtCO2): EU ETS plus linked systems.
    emissions_mt : float
        This year's (net) emissions covered by the pool (MtCO2).
    linked_cap_mt, linked_emissions_mt : float
        The UK ETS parts of cap_mt and emissions_mt; the EU MSR decides on the
        TNAC without them.
    uk_msr : bool
        Simulate the UK reserve (GB linked).

    Returns
    -------
    MsrStepResult with this year's intake/outtake/cancellation/auctioned volumes
    and the resulting MsrState for year y.
    """
    if cap_mt is None or emissions_mt is None:
        raise TypeError("step() needs cap_mt and emissions_mt")
    year = prev_state.year + 1
    eu_cap_mt = cap_mt - linked_cap_mt
    free_allocated_mt = min(free_allocation_mt(year), eu_cap_mt)
    prelim_auction_mt = cap_mt - free_allocated_mt

    # --- Intake: 1/3 of this year's decision (Sept-Dec) + 2/3 of last year's
    # (Jan-Aug), at most the EU volume up for auction; decided on the EU TNAC ---
    tnac_prev = prev_state.tnac_mt
    tnac_decision = decision_tnac_mt(year, tnac_prev - prev_state.linked_tnac_mt)
    decision_mt = intake_decision_mt(year, tnac_decision)
    intake_mt = min(
        decision_mt / 3 + 2 * prev_state.decision_mt / 3, eu_cap_mt - free_allocated_mt
    )

    # --- Outtake: decided in May from the TNAC at the end of y-1 (also at
    # TNAC = 0), 100 Mt or what the reserve still holds after the release
    # still running from the last decision; released, like the intake, over
    # 12 months from 1 September (Decision 2015/1814 Art. 1(6), (8)): 1/3 of
    # this year's decision (Sept-Dec) + 2/3 of last year's (Jan-Aug) ---
    pending_mt = 2 * prev_state.release_decision_mt / 3
    lower = lower_threshold_mt(year)
    if tnac_decision < lower:
        volume = release_volume_mt(year)
        # proposal: between the lower buffer and the lower threshold only the
        # gap to the threshold is released
        if _review_msr(
            year
        ) and tnac_decision >= REVIEW_LOWER_BUFFER_MT * _review_decline(year):
            volume = min(volume, lower - tnac_decision)
        release_decision_mt = min(
            volume, max(prev_state.msr_stock_mt - pending_mt, 0.0)
        )
    else:
        release_decision_mt = 0.0
    outtake_mt = min(release_decision_mt / 3 + pending_mt, prev_state.msr_stock_mt)

    # --- Invalidation / cancellation (see module docstring: starts 2023,
    # threshold fixed at 400Mt from 2024 on) ---
    if year == INVALIDATION_START_YEAR:
        if AUCTIONED_MT_2022 is None:
            raise ValueError(
                "Simulating 2023 requires AUCTIONED_MT_2022 (real 2022 auctioned "
                "volume) to be set - it has not been sourced yet. Not needed for "
                "years >= 2024, which use the fixed 400Mt threshold instead."
            )
        cancellation_mt = max(prev_state.msr_stock_mt - AUCTIONED_MT_2022, 0.0)
    elif year > INVALIDATION_START_YEAR:
        cancellation_mt = max(
            prev_state.msr_stock_mt - invalidation_threshold_mt(year), 0.0
        )
    else:
        cancellation_mt = 0.0

    # --- Sensitivity (ETS_NO_INVALIDATION=1): no cancellation ---
    if os.environ.get("ETS_NO_INVALIDATION") == "1":
        cancellation_mt = 0.0

    # --- No MSR (ETS_NO_MSR=1): supply = the legislated cap, the reserve is
    # frozen (no intake, release or cancellation) ---
    if os.environ.get("ETS_NO_MSR") == "1":
        intake_mt = outtake_mt = cancellation_mt = release_decision_mt = 0.0

    # --- MSR stock (no extra intake term - not modeled here) ---
    msr_stock_mt = prev_state.msr_stock_mt + intake_mt - outtake_mt - cancellation_mt

    # --- UK reserve: the EU mirror plus the endowment increases, both from UK
    # auctions; the initial endowment comes from outside circulation ---
    uk_stock_mt = prev_state.uk_msr_stock_mt
    reference_mt = prev_state.eu_msr_reference_mt
    uk_intake_mt = uk_outtake_mt = uk_endowment_mt = 0.0
    if uk_msr and year >= UK_MSR_START_YEAR and os.environ.get("ETS_NO_MSR") != "1":
        if year == UK_MSR_START_YEAR:
            uk_stock_mt = UK_MSR_INITIAL_MT
        uk_outtake_mt = min(UK_MSR_SHARE * outtake_mt, uk_stock_mt)
        if year >= UK_MSR_INTAKE_FROM_YEAR:
            uk_intake_mt = min(UK_MSR_SHARE * intake_mt, linked_cap_mt)
        if year > UK_MSR_START_YEAR:
            uk_endowment_mt = min(
                uk_msr_endowment_mt(year, reference_mt)
                - uk_msr_endowment_mt(year - 1, reference_mt),
                linked_cap_mt - uk_intake_mt,
            )
        uk_stock_mt += uk_intake_mt + uk_endowment_mt - uk_outtake_mt
    if year == UK_MSR_REFERENCE_YEAR:
        reference_mt = msr_stock_mt
    uk_withheld_mt = uk_intake_mt + uk_endowment_mt - uk_outtake_mt

    # --- Final auctioned volume ---
    auctioned_mt = prelim_auction_mt - intake_mt + outtake_mt - uk_withheld_mt

    # --- TNAC evolution ---
    # Floored at 0: TNAC counts allowances actually in circulation, which can't go
    # negative (you can't surrender allowances that don't exist). The UK part too:
    # once the UK has used its own allowances, the EU allowances it surrenders
    # leave the EU TNAC like EU emissions.
    tnac_mt = max(tnac_prev + auctioned_mt + free_allocated_mt - emissions_mt, 0.0)
    linked_tnac_mt = max(
        prev_state.linked_tnac_mt
        + linked_cap_mt
        - uk_withheld_mt
        - linked_emissions_mt,
        0.0,
    )

    new_state = MsrState(
        year=year,
        tnac_mt=tnac_mt,
        msr_stock_mt=msr_stock_mt,
        prelim_auction_mt=prelim_auction_mt,
        decision_mt=decision_mt,
        release_decision_mt=release_decision_mt,
        linked_tnac_mt=linked_tnac_mt,
        uk_msr_stock_mt=uk_stock_mt,
        eu_msr_reference_mt=reference_mt,
    )
    return MsrStepResult(
        year=year,
        intake_mt=intake_mt,
        outtake_mt=outtake_mt,
        cancellation_mt=cancellation_mt,
        auctioned_mt=auctioned_mt,
        free_allocated_mt=free_allocated_mt,
        state=new_state,
        uk_intake_mt=uk_intake_mt,
        uk_outtake_mt=uk_outtake_mt,
        uk_endowment_mt=uk_endowment_mt,
    )


# methods of interpolate_period_emissions (drivers: --interpolation, run suffix _im)
INTERPOLATION_METHODS = ("line", "midpoint")


def interpolate_period_emissions(
    period_means: dict[int, float],
    years_of: dict[int, list[int]],
    start_value: float | None = None,
    method: str = "line",
    anchor: tuple[float, float] | None = None,
) -> dict[int, float]:
    """
    Annual emissions from period means, each period's mean kept.

    method "line": within each period a straight line that starts from the
    previous period's last annual value a and keeps the period mean b,
    E_k = a + k * s for the period's years k = 1..n with s = 2 (b - a) / (n + 1)
    (n = 5: s = (b - a) / 3). Negative values are set to zero and the rest
    rescaled so the mean stays b. The first period is flat unless start_value
    (the last annual value before it) is given.

    method "midpoint": see interpolate_midpoint; `anchor` is the (midpoint year,
    mean) of the period before the first one, start_value is not used.

    Parameters
    ----------
    period_means : dict[int, float]
        Mean annual emissions per period (Mt/yr), e.g. the model's net
        emissions of each period.
    years_of : dict[int, list[int]]
        Calendar years each period stands for, in order.
    start_value : float, optional
        Annual emissions in the year before the first period ("line").
    method : str
        One of INTERPOLATION_METHODS.
    anchor : (float, float), optional
        Midpoint year and mean of the period before the first one ("midpoint").

    Returns
    -------
    dict[int, float] of annual emissions by calendar year.
    """
    if method == "midpoint":
        return interpolate_midpoint(period_means, years_of, anchor)
    if method != "line":
        raise ValueError(f"unknown interpolation method {method!r}")
    annual, previous = {}, start_value
    for p in sorted(period_means):
        years, b = years_of[p], period_means[p]
        n = len(years)
        if previous is None:
            values = [b] * n
        else:
            slope = 2 * (b - previous) / (n + 1)
            values = [previous + k * slope for k in range(1, n + 1)]
            if min(values) < 0:
                positive = [max(v, 0.0) for v in values]
                total = sum(positive)
                values = (
                    [v * b * n / total for v in positive]
                    if total > 0 and b > 0
                    else [b] * n
                )
        annual.update(zip(years, values))
        previous = values[-1]
    return annual


def interpolate_midpoint(
    period_means: dict[int, float],
    years_of: dict[int, list[int]],
    anchor: tuple[float, float] | None = None,
) -> dict[int, float]:
    """
    Annual emissions from a straight line through the points
    (midpoint of each period's years, period mean), flat before the first and
    after the last point, then each period's years rescaled so that their mean
    equals the period mean. `anchor` adds the point of the period before (the
    last committed one in a rolling window). Negative only where a period
    mean is negative (net removals; that period is then flat).
    """
    points = sorted(
        [
            (sum(ys) / len(ys), period_means[p])
            for p, ys in years_of.items()
            if p in period_means
        ]
        + ([anchor] if anchor is not None else [])
    )
    xs, vs = [x for x, _ in points], [v for _, v in points]

    def line(year: float) -> float:
        if year <= xs[0]:
            return vs[0]
        if year >= xs[-1]:
            return vs[-1]
        k = next(i for i in range(1, len(xs)) if year <= xs[i])
        w = (year - xs[k - 1]) / (xs[k] - xs[k - 1])
        return vs[k - 1] + w * (vs[k] - vs[k - 1])

    annual = {}
    for p in sorted(period_means):
        years, b = years_of[p], period_means[p]
        raw = [max(line(y), 0.0) for y in years]
        mean = sum(raw) / len(raw)
        # a zero or negative mean (net removals) stays flat, so the mean is kept
        values = [v * b / mean for v in raw] if mean > 0 and b > 0 else [b] * len(years)
        annual.update(zip(years, values))
    return annual


def seed_state_from_published_tnac(
    year: int, msr_stock_mt: float = DEFAULT_INITIAL_MSR_STOCK_MT
) -> MsrState:
    """
    Build an MsrState seeded with the real published TNAC at the end of
    `year` and the published intake decision of `year` (2/3 of it is withheld
    in the following year).
    """
    if year not in PUBLISHED_TNAC_MT or year not in PUBLISHED_INTAKE_DECISION_MT:
        raise KeyError(
            f"No published TNAC/intake decision for {year}; add it or seed manually with MsrState(...)."
        )
    return MsrState(
        year=year,
        tnac_mt=PUBLISHED_TNAC_MT[year],
        msr_stock_mt=msr_stock_mt,
        prelim_auction_mt=0.0,  # unknown for a bare seed year (not read by step)
        decision_mt=PUBLISHED_INTAKE_DECISION_MT[year],
        # no release decided in the seed years (TNAC above 400 Mt)
        release_decision_mt=0.0,
    )
