# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""
Industrial Decarbonisation Bank of the European Commission's ETS review
proposal COM(2026) 616 of 17 July 2026 (Art. 10cc-10ce): allowances that
pay a premium per tonne of emissions avoided by new industrial plants.

- Phase 1, Investment Booster (--investment-booster, run suffix _ib): 400 Mt
  from the reserves (Art. 10cc(1)), extra supply (msr_simulation); in reality
  a fixed premium per use case, first come first served (Art. 10cd).
- Phase 2 (--industrial-bank-ccfds, run suffix _ccfd): 400 Mt earmarked
  within the cap in 2031-2040 (Art. 10cc(2)), no extra supply; carbon
  contracts for difference and premium auctions.

Without uncertainty a contract for difference pays strike - ETS price per
tonne avoided, a premium; a competitive auction makes it the lowest uniform
premium that spends the budget. Rule "budget" (the default except for
--investment-booster alone) models both phases alike: the budget of
a vintage (plants built in a period, the auction years mapped to the model
periods) is its allowances times the ETS price of that period from the last
solve; the premium is found by iteration so that premium x avoided emissions
over the contract (CONTRACT_YEARS) equals the budget. A premium that a
budget cannot be spent at (no project at MAX_PREMIUM) stays there.

Rule "handout" (the default with --investment-booster alone, run suffix
_ho): the premium is paid in allowances (Art. 10cd(6)), each year premium x
tonnes avoided / ETS price of its period, in HANDOUT_YEARS (the plants built
in the 2030 period, paid over 10 years); the premium is found so that these
allowances sum to the 400 Mt. They are the booster's extra supply in the
years they are paid (msr_simulation.BOOSTER_HANDOUT_MT, updated after every
solve, at most the 400 Mt in total; the budget and allowance rules spread
the 400 Mt over 2028-2030, msr_simulation.INVESTMENT_BOOSTER_MT). A
period not solved yet continues the last solved period's tonnes and price
(rolling look-ahead); the window of a later period pays its years again
with the tonnes and price solved there.

Rule "allowance" (--industrial-bank-rule allowance, run suffix _al) instead
pays one allowance per tonne avoided: the premium is the ETS price of the
vintage's period from the last solve, and the tonnes paid over the contract
may not exceed the vintage's allowances; where they would, the premium is
lowered until they equal them (MIN_PREMIUM if plants built without support
already exceed them).

Additionality (--industrial-bank-baseline, run suffix _add, any rule): only
the tonnes above a baseline are paid, the avoided emissions per vintage,
route (link carrier) and period of the same scenario without the bank
(write_baseline). Tonnes are netted within a product group (product_group), so
a switch between supported routes of one product is not additional. A plant
built earlier than without the bank is additional for its whole contract (its
vintage is compared, not the stock). The premium still applies to every tonne
of a plant under contract in the solve (the incentive at the margin is the
same), so the baseline changes the payment and thus the premium that clears
the budget. That premium is higher and the payment jumps more: the search ends
on the lower side of a jump (no overspending) and at MAX_PREMIUM_ADDITIONAL.
Rolling: a window that only looks ahead to a vintage (its last period) builds
other plants than the window that commits it, so it has its own baseline
("lookahead" in the file).

Premium per product group (--industrial-bank-premium-by-group, run suffix _pg;
handout rule with a baseline): instead of one uniform premium each group gets
the lowest one at which its plants are built (GroupSearch). The window that
commits the vintage is first solved at the uniform premiums SCAN_PREMIUMS,
which gives the additional tonnes of every group at each premium, then
REFINE_SOLVES times with the premiums of the funded groups lowered halfway to
the next lower one tried. The 400 Mt go to the steps with the fewest
allowances per additional tonne first (own assumption, the proposal is first
come, first served); the last step gets what is left, a limit on the tonnes
paid. The gaps are updated with the tonnes and the ETS price of every further
solve until the choice stays the same. Groups without additional tonnes get
no premium. Hydrogen has its own premium, also for hydrogen used in steel.

Holding premium (--industrial-bank-hold-baseline, run suffix _hb, with _pg): the
booster's allowances lower the ETS price, so a group without a premium can lose
plants of its baseline (cement capture). Such a group gets the lowest premium
that keeps them (within HOLD_STEP), paid on the baseline tonnes too, although
they are not additional. It competes for the 400 Mt with the other steps, by its
allowances per tonne kept.

Replacement: standing plants (fixed capacity) on the supported routes get at
least the premium of newer ones in the objective (not paid), so that idling
them and building new ones earns nothing. In perfect foresight only the
2025 plants are fixed; later ones would anticipate the premium.

WACC cut (--industrial-bank-wacc-cut, percentage points, run suffix _wc<x>):
the plants that get the premium are also financed at a lower interest rate
over their lifetime (the contract lowers the revenue risk), see
scripts/solve_network.py lower_industrial_bank_wacc.

The premiums reach the solves through INDUSTRIAL_BANK; the avoided emissions
are defined in scripts/solve_network.py (industrial_bank_coefficients).
"""

import json
import os
import sys
from pathlib import Path

import msr_simulation as msr
from definitions.industrial_bank import product_group

CCFD_MT = (400.0, range(2031, 2041))  # phase 2
CONTRACT_YEARS = 10  # contracts for difference: up to 10 years
PERIOD_LENGTH = 5  # years per model period (2030 = 2028-2032)
INITIAL_PREMIUM = 50.0  # EUR/t, first guess
MAX_PREMIUM = 2000.0  # EUR/t: no project takes the budget below it
MAX_PREMIUM_ADDITIONAL = 500.0  # EUR/t: the same with a baseline, own assumption
MIN_PREMIUM = (
    0.5  # EUR/t: allowance rule, tonnes avoided without support exceed the allowances
)
BUDGET_TOL = 0.05  # payment (allowance rule: tonnes) within 5 % of the budget
SCAN_PREMIUMS = (25.0, 50.0, 75.0, 100.0, 125.0, 150.0, 175.0, 200.0)  # EUR/t
REFINE_SOLVES = 2  # solves at premiums between those of the scan
HOLD_STEP = 6.25  # EUR/t: a holding premium is this close to one that is too low
HOLD_SOLVES = 4  # further solves allowed for the holding premiums
GROUP_TOL = 0.05  # tonnes of a group within 5 %: unchanged
PLAN_TOL = 0.01  # ... or within 1 % of the tonnes of all groups
MIN_GROUP_MT = 0.5  # additional tonnes over the contract below it: none
RULES = ("budget", "allowance", "handout")
HANDOUT_YEARS = range(2028, 2038)  # handout rule: the years allowances are paid
MIN_HANDOUT_PRICE = 1.0  # EUR/t: allowances per tonne at an ETS price near 0
MAX_STEP = 4.0  # largest factor of one premium step without a bracket
BRACKET_TOL = 1.02  # premiums within 2 %: payment jumps there, accepted
STALE_BRACKET_TOL = 1.1  # width at which a side from another ETS price is dropped


def volumes_by_vintage(
    booster: bool, ccfd: bool, horizons: list[int], period_years
) -> dict[int, float]:
    """Allowances (Mt) per vintage: each phase's annual volume summed over the
    calendar years of each period."""
    phases = ([msr.INVESTMENT_BOOSTER_MT] if booster else []) + (
        [CCFD_MT] if ccfd else []
    )
    out: dict[int, float] = {}
    for total, years in phases:
        for year in years:
            period = next((p for p in horizons if year in period_years(p)), None)
            if period is None:
                raise ValueError(
                    f"Industrial Bank volume of {year} is outside the model years {horizons}"
                )
            out[period] = out.get(period, 0.0) + total / len(years)
    return out


def contract_periods(vintage: int, horizons: list[int]) -> list[int]:
    return [p for p in horizons if vintage <= p < vintage + CONTRACT_YEARS]


class PremiumSearch:
    """
    Premium (EUR/t) of one vintage at which the payment equals the budget
    (allowance rule: tonnes paid and allowances): a step by the inverse ratio
    until the root is bracketed, then interpolation in the log of the premium,
    or the midpoint when the same side moves twice in a row. The payment grows
    with the premium (more projects, each paid more), in steps: brackets
    within BRACKET_TOL are accepted. The payment at a premium also grows with
    the ETS price (more projects pay off), so a bracket closing on a side
    measured at another ETS price (BUDGET_TOL) drops that side instead, once
    per search: where the payment jumps, the bracket would never close.
    settle_low: a closed bracket is accepted on its lower side only, which is
    solved again if the last solve was on the upper one.
    """

    def __init__(self, premium: float, settle_low: bool = False):
        self.premium = premium
        self.settle_low = settle_low
        # (premium, payment, ETS price) with payment below / above the budget
        self.lo: tuple[float, float, float] | None = None
        self.hi: tuple[float, float, float] | None = None
        self.last_low: bool | None = None
        self.dropped = False

    def observe(
        self,
        payment: float,
        budget: float,
        price: float,
        max_premium: float = MAX_PREMIUM,
    ) -> bool:
        """Payment and ETS price of the solve at self.premium; True if accepted,
        else the next premium is set. max_premium: upper bound (allowance rule: the
        ETS price, which moves between solves)."""
        p = self.premium
        if budget <= 0:
            return True
        if p > max_premium * (1 + BUDGET_TOL):  # bound fell below the premium
            self.premium = max_premium
            self.lo = self.hi = None
            return False
        if abs(payment / budget - 1) <= BUDGET_TOL:
            return True
        low = payment < budget
        if low and p >= max_premium * (1 - BUDGET_TOL):  # budget cannot be spent
            return True
        if not low and p <= MIN_PREMIUM:
            return True
        # the budget moves with the ETS price: forget a side it contradicts
        if self.lo and (self.lo[1] >= budget or (not low and self.lo[0] >= p)):
            self.lo = None
        if self.hi and (self.hi[1] <= budget or (low and self.hi[0] <= p)):
            self.hi = None
        if low:
            self.lo = (p, payment, price)
        else:
            self.hi = (p, payment, price)
        max_step = MAX_STEP
        if self.lo and self.hi and self.hi[0] / self.lo[0] <= STALE_BRACKET_TOL:
            other = self.hi if low else self.lo
            if not self.dropped and abs(other[2] - price) > BUDGET_TOL * price:
                self.dropped = True
                max_step = STALE_BRACKET_TOL**2  # the dropped side was close
                self.lo, self.hi = (self.lo, None) if low else (None, self.hi)
        if self.lo and self.hi:
            (p_lo, pay_lo, _), (p_hi, pay_hi, _) = self.lo, self.hi
            if p_hi / p_lo <= BRACKET_TOL:
                if low or not self.settle_low:
                    return True
                self.premium = p_lo
                self.last_low = low
                return False
            same_side = low == self.last_low
            x = 0.5 if same_side else (budget - pay_lo) / (pay_hi - pay_lo)
            # at least a quarter of the bracket goes in every solve
            self.premium = p_lo * (p_hi / p_lo) ** min(max(x, 0.25), 0.75)
        else:
            factor = budget / payment if payment > 0 else MAX_STEP
            self.premium = p * min(max(factor, 1 / max_step), max_step)
        self.last_low = low
        self.premium = min(max(self.premium, MIN_PREMIUM), max_premium)
        return False


Levels = dict[int, float]  # {period: Mt/yr}


class GroupSearch:
    """
    Premium per product group of one vintage: `points` holds the additional
    tonnes per group and premium solved so far; `allocate` spends the
    allowances on them. The next solve uses `premium` (scan: one for all
    groups) and `limits`, the additional tonnes paid of a group (Mt/yr) that
    gets only part of its step. With `hold`, `lost` holds the groups that fell
    below their baseline and `holds` the holding premiums of the plan.
    """

    def __init__(self, hold: bool = False):
        self.hold = hold
        # {group: [highest premium it lost plants at, lowest one that keeps them,
        # most Mt/yr lost, baseline Mt/yr]}
        self.lost: dict[str, list] = {}
        self.kept_at: dict[str, float] = {}  # lowest scan premium without a loss
        self.holds: dict[str, float] = {}
        self.points: dict[str, dict[float, Levels]] = {}
        self.tried: list[float | dict[str, float]] = []  # premiums of the solves
        self.scan = list(SCAN_PREMIUMS)
        self.refine = REFINE_SOLVES
        self.checking = False  # the last solve was at the plan's premiums
        self.plan: dict[str, tuple[float, Levels]] = {}
        self.premium: float | dict[str, float] = self.scan[0]
        self.limits: dict[str, Levels] = {}

    @property
    def scanning(self) -> bool:
        return bool(self.scan)

    def _record(self, additional: dict[str, Levels]) -> None:
        """Tonnes of a solve as new points; lower premiums that promised more
        are dropped."""
        self.tried.append(self.premium)
        for g in {**self.points, **additional}:
            levels = additional.get(g, {})  # no plant at all: none
            if isinstance(self.premium, dict):
                p = self.premium.get(g, 0.0)
                limit = sum(self.limits.get(g, {}).values())
                if p == 0 or (
                    limit and sum(levels.values()) >= limit * (1 - GROUP_TOL)
                ):
                    continue  # unpaid, or stopped by its limit: no new information
            else:
                p = self.premium
            points = self.points.setdefault(g, {})
            points[p] = levels
            most = sum(levels.values()) * (1 + GROUP_TOL)
            for q in [q for q, x in points.items() if q < p and sum(x.values()) > most]:
                del points[q]

    def allocate(self, allowances, total: float) -> None:
        """Plan and limits: from no premium, the step (group and premium) with
        the fewest allowances per additional tonne next, until `total` (Mt) is
        spent. allowances(premium, levels): Mt paid."""
        plan: dict[str, tuple[float, Levels]] = {}
        limits: dict[str, Levels] = {}
        left = total
        closed: set[tuple[str, float]] = set()
        self.holds = {}
        while True:
            steps = []
            for g, (_, _, lost, base) in self.lost.items():
                p = self._hold_premium(g)
                if g not in self.holds and (g, 0.0) not in closed and p:
                    cost = allowances(p, base)
                    kept = PERIOD_LENGTH * sum(lost.values())
                    steps.append((cost / kept, cost, g, 0.0, base))
            for g, points in self.points.items():
                p0, now = plan.get(g, (0.0, {}))
                floor = (self._hold_premium(g) or 0.0) if g in self.lost else 0.0
                for p, levels in points.items():
                    if p < floor:  # the group loses its baseline there
                        continue
                    more = PERIOD_LENGTH * (sum(levels.values()) - sum(now.values()))
                    if p > p0 and more > MIN_GROUP_MT and (g, p) not in closed:
                        cost = allowances(p, levels) - allowances(p0, now)
                        steps.append((cost / more, cost, g, p, levels))
            if not steps:
                break
            _, cost, g, p, levels = min(steps, key=lambda s: s[:4])
            if p == 0:  # holding premium: all or none
                if cost <= left:
                    self.holds[g] = self._hold_premium(g)
                    left -= cost
                else:
                    closed.add((g, p))
                continue
            if cost <= left:
                plan[g] = (p, levels)
                left -= cost
                continue
            p0, now = plan.get(g, (0.0, {}))
            part = (left + allowances(p0, now)) / allowances(p, levels)
            partial = {t: part * x for t, x in levels.items()}
            if (
                PERIOD_LENGTH * (sum(partial.values()) - sum(now.values()))
                > MIN_GROUP_MT
            ):
                plan[g], limits[g] = (p, partial), partial
                break
            closed.add((g, p))  # paying all its tonnes more leaves fewer of them
        self.plan, self.limits = plan, limits
        self.premium = self._with_holds({g: p for g, (p, _) in plan.items()})

    def _with_holds(self, premium: dict[str, float]) -> dict[str, float]:
        return premium | {g: max(p, premium.get(g, 0.0)) for g, p in self.holds.items()}

    def _hold_premium(self, g: str) -> float | None:
        """Next holding premium to solve with: the midpoint, or the kept side of a
        bracket within HOLD_STEP; None if no premium of the scan's range holds
        the group."""
        low, high, *_ = self.lost[g]
        if low >= SCAN_PREMIUMS[-1]:
            return None
        return high if high - low <= HOLD_STEP else (low + high) / 2

    def _settled(self) -> bool:
        """No holding premium left to narrow down; one below the premium the
        plan pays the group anyway has no effect."""
        return all(
            self.lost[g][1] - self.lost[g][0] <= HOLD_STEP
            or (g in self.plan and self.plan[g][0] >= p)
            for g, p in self.holds.items()
        )

    def _watch(self, short: dict[str, Levels], base: dict[str, Levels]) -> bool:
        """Groups below their baseline (`short`, Mt/yr) in the solve; True if a
        premium turned out too low, so its tonnes do not compare."""
        news = False
        for g, levels in base.items():
            missing = sum(short.get(g, {}).values())
            fell = PERIOD_LENGTH * missing > MIN_GROUP_MT and missing > GROUP_TOL * sum(
                levels.values()
            )
            if self.scan:  # one premium for all groups
                if not fell:
                    self.kept_at.setdefault(g, self.premium)
                continue
            p = self.premium.get(g, 0.0)
            if fell:
                high = self.kept_at.get(g, SCAN_PREMIUMS[-1])
                old = self.lost.get(g, [-1.0, high, {}, levels])
                if p > old[0]:
                    high = old[1] if old[1] > p else p + SCAN_PREMIUMS[0]
                    # the loss without a premium counts, not what is left of it
                    most = {t: max(x, old[2].get(t, 0.0)) for t, x in short[g].items()}
                    self.lost[g] = [p, high, most, levels]
                    news = True
            elif g in self.holds and self.lost[g][0] < p < self.lost[g][1]:
                self.lost[g][1] = p
        return news

    def _next_lower(self, g: str, premium: float) -> float:
        """Highest premium below `premium` solved with for the group."""
        tried = [q.get(g, 0.0) if isinstance(q, dict) else q for q in self.tried]
        return max((q for q in tried if q < premium), default=0.0)

    def _same(self, other: dict[str, tuple[float, Levels]]) -> bool:
        """The plan has the premiums and tonnes of `other`, but for changes
        below PLAN_TOL of all its tonnes (a small group at the margin)."""

        def tonnes(plan, g):
            return sum(plan[g][1].values()) if g in plan else 0.0

        small = PLAN_TOL * sum(tonnes(other, g) for g in other)
        for g in {**self.plan, **other}:
            now, then = tonnes(self.plan, g), tonnes(other, g)
            if max(now, then) <= small:
                continue
            if g not in self.plan or g not in other:
                return False
            if self.plan[g][0] != other[g][0]:
                return False
            if abs(now - then) > max(GROUP_TOL * then, small):
                return False
        return True

    def observe(
        self, additional, paid: float, allowances, total: float, short=None, base=None
    ) -> bool:
        """Additional tonnes per group (without limits) and allowances paid
        (Mt) of the solve; True if accepted, else the next premiums are set.
        short, base: tonnes below the baseline and the baseline per group."""
        news = self.hold and self._watch(short or {}, base or {})
        if not news:
            self._record(additional)
        if self.scan:
            self.scan.pop(0)
            if self.scan:
                self.premium = self.scan[0]
                return False
        before = (self.plan, self.limits, self.premium, self.holds)
        self.allocate(allowances, total)
        if self.refine or not self._settled():
            if self.refine:
                self.refine -= not news  # solved again if a group was lost
                self.premium = self._with_holds(
                    {
                        g: (p + self._next_lower(g, p)) / 2
                        for g, (p, _) in self.plan.items()
                    }
                )
                self.limits = {}
            self.checking = False
            return False
        if (
            self.checking
            and self._same(before[0])
            and self.holds == before[3]
            and paid <= total * (1 + BUDGET_TOL)
        ):
            self.plan, self.limits, self.premium, self.holds = before
            return True
        self.checking = True  # the next solve is at the plan's premiums
        return False


class Bank:
    """Premiums of all vintages; the searches of the vintages being updated."""

    def __init__(
        self,
        volumes: dict[int, float],
        horizons: list[int],
        premiums=None,
        rule: str = "budget",
        baseline: dict | None = None,
        wacc_cut: float = 0.0,
        period_years=None,
        handouts: dict | None = None,
        by_group: bool = False,
        limits: dict | None = None,
        hold_baseline: bool = False,
        holds: dict | None = None,
    ):
        assert rule in RULES, rule
        if by_group and (rule != "handout" or baseline is None or len(volumes) > 1):
            raise ValueError(
                "a premium per product group needs the handout rule and a baseline"
            )
        if hold_baseline and not by_group:
            raise ValueError("a holding premium needs a premium per product group")
        if rule == "handout" and period_years is None:
            raise ValueError("the handout rule needs period_years")
        self.rule = rule
        self.period_years = period_years
        self.wacc_cut = wacc_cut
        # avoided emissions without the bank (Mt/yr): {vintage: {route: {period: Mt}}}
        # and of the window that only looks ahead to the vintage (rolling)
        baseline = None if baseline is None else dict(baseline)
        self.lookahead = _int_keys((baseline or {}).pop("lookahead", {}))
        self.baseline = None if baseline is None else _int_keys(baseline)
        # the shared steps' charge is split between the vintages: same set needed
        if baseline is not None and set(volumes) != set(self.baseline):
            raise ValueError(
                f"Industrial Bank baseline with the vintages {sorted(self.baseline)}, "
                f"the run has {sorted(volumes)}"
            )
        self.max_premium = MAX_PREMIUM if baseline is None else MAX_PREMIUM_ADDITIONAL
        self.volumes = volumes
        self.horizons = horizons
        self.by_group = by_group
        # {vintage: {group: {period: Mt/yr}}}: additional tonnes paid at most
        self.limits = _int_keys(limits or {})
        self.hold_baseline = hold_baseline
        # {vintage: {group: EUR/t}}: holding premium on the baseline tonnes
        self.holds: dict[int, dict[str, float]] = {
            int(v): dict(groups) for v, groups in (holds or {}).items()
        }
        # EUR/t, one value or {group: value}
        self.premiums = {v: INITIAL_PREMIUM for v in volumes}
        self.premiums.update(
            {int(v): p for v, p in (premiums or {}).items() if int(v) in volumes}
        )
        self.searches: dict[int, PremiumSearch | GroupSearch] = {}
        self.required: list[int] = []
        self.last: dict[int, dict] = {}
        # handout rule: allowances paid per vintage and year (Mt), first guess
        # the volume spread evenly over HANDOUT_YEARS
        self.handouts: dict[int, dict[int, float]] = {}
        if rule == "handout":
            self.handouts = {v: self._even(v) for v in volumes}
            self.handouts.update(
                {
                    int(v): {int(y): x for y, x in by.items()}
                    for v, by in (handouts or {}).items()
                    if int(v) in volumes
                }
            )
            self._publish()

    def _even(self, v: int) -> dict[int, float]:
        return {y: self.volumes[v] / len(HANDOUT_YEARS) for y in HANDOUT_YEARS}

    def start(self, update: list[int], required: list[int]) -> None:
        """New searches for the vintages in `update`; `required` must meet
        the budget for observe to return True."""
        update = [v for v in update if v in self.volumes]
        for v in update:  # saved by a run with a premium per product group
            if isinstance(self.premiums[v], dict):
                self.premiums[v] = INITIAL_PREMIUM
        self.searches = {
            v: PremiumSearch(self.premiums[v], settle_low=self.baseline is not None)
            for v in update
        }
        self.required = [v for v in required if v in update]
        if self.by_group:  # a window that only looks ahead keeps one premium
            for v in self.required:
                self.searches[v] = GroupSearch(self.hold_baseline)
                self.holds[v] = {}
                self.limits.pop(v, None)
                self.premiums[v] = self.searches[v].premium
                self.handouts[v] = self._even(v)  # kept during the scan
                self._publish()
        self.last = {}

    @property
    def extra_solves(self) -> int:
        """Solves of the group search before its premiums are checked."""
        groups = any(isinstance(s, GroupSearch) for s in self.searches.values())
        hold = HOLD_SOLVES if self.hold_baseline else 0
        return len(SCAN_PREMIUMS) + REFINE_SOLVES + hold if groups else 0

    def commit(self, vintage: int) -> None:
        """Keep the premium the vintage was last solved with (rolling: its
        window is committed, also when not converged)."""
        if vintage in self.last:
            last = self.last[vintage]
            self.premiums[vintage] = last.get(
                "premium_by_group", last["premium_eur_per_t"]
            )
            self.limits[vintage] = _int_keys({0: last.get("limit_mt", {})})[0]
            self.holds[vintage] = dict(last.get("hold_by_group", {}))

    def saved(self) -> dict[str, float | dict[str, float]]:
        return {str(v): p for v, p in self.premiums.items()}

    def saved_limits(self) -> dict:
        return {
            str(v): _str_keys(groups) for v, groups in self.limits.items() if groups
        }

    def saved_holds(self) -> dict[str, dict[str, float]]:
        return {str(v): groups for v, groups in self.holds.items() if groups}

    def saved_handouts(self) -> dict[str, dict[str, float]]:
        return {
            str(v): {str(y): x for y, x in by.items()}
            for v, by in self.handouts.items()
        }

    def _publish(self) -> None:
        """Handouts of all vintages as the booster's supply in the MSR."""
        total: dict[int, float] = {}
        for by in self.handouts.values():
            for y, x in by.items():
                total[y] = total.get(y, 0.0) + x
        msr.BOOSTER_HANDOUT_MT = total

    def env(self, periods) -> dict[str, str]:
        """INDUSTRIAL_BANK for a solve over `periods`: the vintages whose
        contract covers one of them."""
        premium = {
            str(v): p
            for v, p in self.premiums.items()
            if any(t in periods for t in contract_periods(v, self.horizons))
        }
        limits = {  # all tonnes of the group, those of the baseline included
            str(v): {
                g: {
                    str(t): x + self._base(v).get(g, {}).get(t, 0.0)
                    for t, x in by.items()
                }
                for g, by in self.limits[v].items()
            }
            for v in self.premiums
            if str(v) in premium and self.limits.get(v)
        }
        return bank_env(premium, self.wacc_cut, limits) if premium else {}

    def _by_group(self, v: int, routes) -> dict[str, Levels]:
        """Mt/yr per product group in each contract period of vintage v: the
        solved periods' levels, the last one continued after them."""
        periods = contract_periods(v, self.horizons)
        groups: dict[str, Levels] = {}
        for r, levels in routes.items():
            group = groups.setdefault(product_group(r), dict.fromkeys(periods, 0.0))
            last = 0.0
            for t in periods:
                last = levels.get(t, last)
                group[t] += last
        return groups

    def _base(self, v: int, ahead: bool = False) -> dict[str, Levels]:
        if self.baseline is None:
            return {}
        return self._by_group(v, (self.lookahead if ahead else self.baseline)[v])

    def _base_of(self, v: int, routes) -> dict[str, Levels]:
        """Baseline of the window the routes were solved in."""
        solved = {t for levels in routes.values() for t in levels}
        return self._base(v, ahead=v in self.lookahead and solved == {v})

    def held(self, v: int, routes) -> dict[str, Levels]:
        """Baseline tonnes built in the groups with a holding premium (Mt/yr)."""
        base, built = self._base_of(v, routes), self._by_group(v, routes)
        return {
            g: {t: max(min(x, base[g][t]), 0.0) for t, x in built[g].items()}
            for g in self.holds.get(v, {})
            if g in base and g in built
        }

    def additional(self, v: int, routes, limited: bool = True) -> dict[str, Levels]:
        """Tonnes above the baseline per product group (Mt/yr), at most the
        group's limit."""
        base = self._base_of(v, routes)
        limits = self.limits.get(v, {}) if limited else {}
        return {
            g: {
                t: min(
                    max(x - base.get(g, {}).get(t, 0.0), 0.0),
                    limits.get(g, {}).get(t, float("inf")),
                )
                for t, x in levels.items()
            }
            for g, levels in self._by_group(v, routes).items()
        }

    def paid_levels(
        self, v: int, routes: dict[str, dict[int, float]]
    ) -> dict[int, float]:
        """Tonnes paid per year (Mt/yr) in each contract period of vintage v:
        per route the solved periods' levels, the last one continued after
        them (rolling look-ahead); with a baseline only the tonnes above it,
        netted within a product group, and those of a holding premium."""
        paid = list(self._by_group(v, routes).values())
        if self.baseline is not None:
            paid = [
                *self.additional(v, routes).values(),
                *self.held(v, routes).values(),
            ]
        periods = contract_periods(v, self.horizons)
        return {t: sum(g[t] for g in paid) for t in periods}

    def _payments(self, v: int, premium, routes) -> Levels:
        """Premium x tonnes paid (MEUR/yr) in each contract period."""
        if not isinstance(premium, dict):
            return {t: premium * x for t, x in self.paid_levels(v, routes).items()}
        paid, held = self.additional(v, routes), self.held(v, routes)
        return {
            t: sum(premium.get(g, 0.0) * by[t] for g, by in paid.items())
            + sum(self.holds[v][g] * by[t] for g, by in held.items())
            for t in contract_periods(v, self.horizons)
        }

    def contract_tonnes(self, v: int, routes: dict[str, dict[int, float]]) -> float:
        """Tonnes paid over the contract of vintage v (Mt)."""
        return PERIOD_LENGTH * sum(self.paid_levels(v, routes).values())

    def _handouts(self, v: int, payments: Levels, prices: dict) -> dict[int, float]:
        """Allowances paid per year (Mt) from the first solved contract
        period on: payment (MEUR/yr) / ETS price, the last solved price
        continued (rolling look-ahead)."""
        if all(prices.get(t) is None for t in payments):
            raise ValueError(
                f"Industrial Bank: no ETS price for vintage {v} in the solve "
                f"(prices: {prices})"
            )
        out, price = {}, None
        for t, payment in payments.items():
            price = prices.get(t) if prices.get(t) is not None else price
            if price is None:  # before the solved periods: paid as before
                continue
            per_year = payment / max(price, MIN_HANDOUT_PRICE)
            out.update(
                {y: per_year for y in self.period_years(t) if y in HANDOUT_YEARS}
            )
        return out

    def issue(self, res: dict, log=print) -> None:
        """Handout rule: the allowances paid to the vintages under contract in
        the solve, at the premiums it was solved with, as the booster supply
        of the MSR (before the MSR simulation of the solve). Years before the
        solved periods keep their handouts; the total is capped at the
        vintage's allowances, the latest years cut first."""
        if self.rule != "handout":
            return
        avoided = _int_keys(res.get("industrial_bank_avoided_mt", {}))
        prices = res["price_eur_per_t"]
        for v, routes in avoided.items():
            if v not in self.handouts:
                continue
            search = self.searches.get(v)
            if isinstance(search, GroupSearch) and search.scanning:
                continue  # the first guess, so that the scan's prices compare
            payments = self._payments(v, self.premiums[v], routes)
            new = self._handouts(v, payments, prices)
            by = {y: x for y, x in self.handouts[v].items() if y not in new} | new
            left = self.volumes[v]
            for y in sorted(by):
                by[y] = min(max(by[y], 0.0), left)
                left -= by[y]
            self.handouts[v] = by
            log(
                f"[industrial-bank] vintage {v}: handouts (Mt) "
                f"{ {y: round(x, 1) for y, x in sorted(by.items())} }, "
                f"total {sum(by.values()):.0f} of {self.volumes[v]:.0f} Mt"
            )
        self._publish()

    def observe(self, res: dict, log=print) -> bool:
        """Payment vs budget of the searched vintages after a solve; next
        premiums set. True when all required vintages are accepted."""
        avoided = _int_keys(res.get("industrial_bank_avoided_mt", {}))
        prices = res["price_eur_per_t"]
        ok = True
        for v, search in self.searches.items():
            routes = avoided.get(v, {})
            by_period: dict[int, float] = {}
            for levels in routes.values():
                for t, a in levels.items():
                    by_period[t] = by_period.get(t, 0.0) + a
            total = self.contract_tonnes(v, routes)
            premium, detail = search.premium, {}
            price = prices.get(v)
            if price is None:
                raise ValueError(
                    f"Industrial Bank: no ETS price for vintage {v} in the solve "
                    f"(prices: {prices})"
                )
            payments = self._payments(v, self.premiums[v], routes)
            payment = PERIOD_LENGTH * sum(payments.values())  # MEUR (Mt x EUR/t)
            budget = self.volumes[v] * price
            if self.rule == "allowance":  # tonnes paid vs allowances, premium <= price
                accepted = search.observe(
                    total,
                    self.volumes[v],
                    price,
                    min(max(price, MIN_PREMIUM), self.max_premium),
                )
            elif self.rule == "handout":  # allowances paid vs allowances
                handed = sum(self._handouts(v, payments, prices).values())
                if isinstance(search, GroupSearch):
                    detail = self._group_report(v, routes)
                    base, built = self._base_of(v, routes), self._by_group(v, routes)
                    short = {
                        g: {
                            t: max(x - built.get(g, {}).get(t, 0.0), 0.0)
                            for t, x in by.items()
                        }
                        for g, by in base.items()
                    }
                    accepted = search.observe(
                        self.additional(v, routes, limited=False),
                        handed,
                        lambda p, levels, v=v: (
                            sum(
                                self._handouts(
                                    v, {t: p * x for t, x in levels.items()}, prices
                                ).values()
                            )
                            if levels
                            else 0.0
                        ),
                        self.volumes[v],
                        short,
                        base,
                    )
                    self.limits[v], self.holds[v] = search.limits, search.holds
                    # mean of the premiums paid
                    premium = payment / total if total > 0 else 0.0
                else:
                    accepted = search.observe(
                        handed, self.volumes[v], price, self.max_premium
                    )
            else:
                accepted = search.observe(payment, budget, price, self.max_premium)
            self.premiums[v] = search.premium
            self.last[v] = {
                "premium_eur_per_t": premium,
                "avoided_mt": {str(t): a for t, a in by_period.items()},
                "avoided_contract_mt": total,
                "payment_meur": payment,
                "budget_meur": budget,
                "accepted": accepted,
                **detail,
                **(
                    {
                        "handout_mt": handed,
                        "handout_by_year_mt": {
                            str(y): x for y, x in self.handouts[v].items()
                        },
                    }
                    if self.rule == "handout"
                    else {}
                ),
            }
            log(
                f"[industrial-bank] vintage {v}: premium {premium:.1f} EUR/t, avoided "
                f"{ {t: round(a, 1) for t, a in by_period.items()} } Mt/yr "
                f"({total:.0f} Mt {'additional ' if self.baseline is not None and not detail.get('hold_by_group') else ''}paid over the contract vs {self.volumes[v]:.0f} Mt allowances), "
                + (
                    f"allowances paid {handed:.0f} vs {self.volumes[v]:.0f} Mt "
                    if self.rule == "handout"
                    else f"payment {payment / 1e3:.1f} bn vs budget {budget / 1e3:.1f} bn EUR "
                )
                + f"(ETS price {price:.0f} EUR/t)"
                + (
                    " - accepted"
                    if accepted
                    else f" -> premium {_fmt(search.premium)} EUR/t"
                )
            )
            if detail:
                log(
                    f"[industrial-bank] vintage {v}: additional over the contract (Mt) "
                    f"{ {g: round(x, 1) for g, x in detail['additional_mt'].items() if x > 0.05} } "
                    f"at {_fmt(detail['premium_by_group'])} EUR/t, limits (Mt/yr) "
                    f"{ {g: _fmt(by) for g, by in detail['limit_mt'].items()} }"
                    + (
                        f", held at the baseline (Mt) {_fmt(detail['held_mt'])} "
                        f"at {_fmt(detail['hold_by_group'])} EUR/t"
                        if detail["hold_by_group"]
                        else ""
                    )
                )
            if v in self.required and not accepted:
                ok = False
        return ok

    def _group_report(self, v: int, routes) -> dict:
        """Premium, tonnes paid over the contract and limits per product group
        of the last solve."""
        premium, paid = self.premiums[v], self.additional(v, routes)
        if not isinstance(premium, dict):  # scan
            premium = dict.fromkeys(paid, premium)
        return {
            "premium_by_group": dict(premium),
            "additional_mt": {
                g: PERIOD_LENGTH * sum(by.values()) for g, by in paid.items()
            },
            "limit_mt": _str_keys(self.limits.get(v, {})),
            "hold_by_group": dict(self.holds.get(v, {})),
            "held_mt": {
                g: PERIOD_LENGTH * sum(by.values())
                for g, by in self.held(v, routes).items()
            },
        }

    def report(self) -> dict[str, dict]:
        return {str(v): r for v, r in self.last.items()}


def bank_env(premium: dict, wacc_cut: float = 0.0, limits=None) -> dict[str, str]:
    """INDUSTRIAL_BANK for the solves: contract years, premium per vintage (one
    value or per product group), WACC cut (as a fraction) and the tonnes paid at
    most (Mt/yr) per vintage, product group and period."""
    return {
        "INDUSTRIAL_BANK": json.dumps(
            {
                "contract_years": CONTRACT_YEARS,
                "premium_eur_per_t": premium,
                "wacc_cut": wacc_cut,
                **({"limit_mt": limits} if limits else {}),
            }
        )
    }


def _fmt(values) -> str:
    if not isinstance(values, dict):
        return f"{values:.1f}"
    return str({k: round(x, 1) for k, x in values.items()})


def _str_keys(groups: dict[str, Levels]) -> dict[str, dict[str, float]]:
    return {g: {str(t): x for t, x in by.items()} for g, by in groups.items()}


def _int_keys(by_vintage: dict) -> dict[int, dict[str, dict[int, float]]]:
    """{vintage: {route: {period: Mt}}} with int vintages and periods."""
    return {
        int(v): {r: {int(t): a for t, a in by.items()} for r, by in routes.items()}
        for v, routes in by_vintage.items()
    }


def write_baseline(results: str, out: str, foresight: str, vintages: list[int]) -> None:
    """Baseline for additionality from a run without the bank: avoided
    emissions per vintage, route and period of the vintages the bank supports.
    PF: networks/solved_2060.nc; rolling: each vintage from the window that
    builds it (windows/window_<v>_<v+5>.nc, both contract periods), and as
    "lookahead" from the window before it, if there is one (not with
    --start-2030)."""
    import pypsa

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from scripts.solve_network import industrial_bank_avoided_mt

    os.environ.update(bank_env({str(v): 0.0 for v in vintages}))
    if foresight == "perfect":
        n = pypsa.Network(Path(results) / "networks" / "solved_2060.nc")
        base = industrial_bank_avoided_mt(n)
    else:

        def path(first: int) -> Path:
            file = f"window_{first}_{first + PERIOD_LENGTH}.nc"
            return Path(results) / "windows" / file

        def window(v: int, first: int) -> dict[str, dict[str, float]]:
            return industrial_bank_avoided_mt(pypsa.Network(path(first)))[str(v)]

        base = {str(v): window(v, v) for v in vintages}
        base["lookahead"] = {
            str(v): window(v, v - PERIOD_LENGTH)
            for v in vintages
            if path(v - PERIOD_LENGTH).exists()
        }
    Path(out).write_text(json.dumps(base, indent=1))
    ahead = {f"{v} (look-ahead)": r for v, r in base.pop("lookahead", {}).items()}
    for v, routes in (base | ahead).items():
        print(
            v,
            {
                r: {t: round(a, 1) for t, a in by.items()}
                for r, by in routes.items()
                if any(abs(a) > 0.05 for a in by.values())
            },
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="baseline for --industrial-bank-baseline"
    )
    parser.add_argument("results", help="results folder of the run without the bank")
    parser.add_argument("out", help="JSON file to write")
    parser.add_argument("--foresight", choices=["perfect", "myopic"], required=True)
    parser.add_argument(
        "--vintages",
        type=int,
        nargs="+",
        default=[2030],
        help="plants the bank supports: 2030 (default, booster alone), "
        "2030 2035 2040 with the contracts for difference",
    )
    a = parser.parse_args()
    write_baseline(a.results, a.out, a.foresight, a.vintages)
