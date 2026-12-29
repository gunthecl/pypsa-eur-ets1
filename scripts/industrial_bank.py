# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""
Industrial Decarbonisation Bank of the European Commission's ETS review
proposal COM(2026) 616 of 17 July 2026 (Art. 10cc, 10ce): allowances
auctioned to pay a premium per tonne of emissions avoided by new industrial
plants.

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
(write_baseline). The premium still applies to every tonne of a plant under
contract in the solve (the incentive at the margin is the same), so the
baseline changes the payment and thus the premium that clears the budget.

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

CCFD_MT = (400.0, range(2031, 2041))  # phase 2
CONTRACT_YEARS = 10  # contracts for difference: up to 10 years
PERIOD_LENGTH = 5  # years per model period (2030 = 2028-2032)
INITIAL_PREMIUM = 50.0  # EUR/t, first guess
MAX_PREMIUM = 2000.0  # EUR/t: no project takes the budget below it
MIN_PREMIUM = (
    0.5  # EUR/t: allowance rule, tonnes avoided without support exceed the allowances
)
BUDGET_TOL = 0.05  # payment (allowance rule: tonnes) within 5 % of the budget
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
    """

    def __init__(self, premium: float):
        self.premium = premium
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
                return True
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
    ):
        assert rule in RULES, rule
        if rule == "handout" and period_years is None:
            raise ValueError("the handout rule needs period_years")
        self.rule = rule
        self.period_years = period_years
        self.wacc_cut = wacc_cut
        # avoided emissions without the bank (Mt/yr): {vintage: {route: {period: Mt}}}
        self.baseline = None if baseline is None else _int_keys(baseline)
        if baseline is not None and (missing := set(volumes) - set(self.baseline)):
            raise ValueError(
                f"Industrial Bank baseline without the vintages {sorted(missing)}"
            )
        self.volumes = volumes
        self.horizons = horizons
        self.premiums = {v: INITIAL_PREMIUM for v in volumes}
        self.premiums.update(
            {int(v): p for v, p in (premiums or {}).items() if int(v) in volumes}
        )
        self.searches: dict[int, PremiumSearch] = {}
        self.required: list[int] = []
        self.last: dict[int, dict] = {}
        # handout rule: allowances paid per vintage and year (Mt), first guess
        # the volume spread evenly over HANDOUT_YEARS
        self.handouts: dict[int, dict[int, float]] = {}
        if rule == "handout":
            self.handouts = {
                v: {y: total / len(HANDOUT_YEARS) for y in HANDOUT_YEARS}
                for v, total in volumes.items()
            }
            self.handouts.update(
                {
                    int(v): {int(y): x for y, x in by.items()}
                    for v, by in (handouts or {}).items()
                    if int(v) in volumes
                }
            )
            self._publish()

    def start(self, update: list[int], required: list[int]) -> None:
        """New searches for the vintages in `update`; `required` must meet
        the budget for observe to return True."""
        update = [v for v in update if v in self.volumes]
        self.searches = {v: PremiumSearch(self.premiums[v]) for v in update}
        self.required = [v for v in required if v in update]
        self.last = {}

    def commit(self, vintage: int) -> None:
        """Keep the premium the vintage was last solved with (rolling: its
        window is committed, also when not converged)."""
        if vintage in self.last:
            self.premiums[vintage] = self.last[vintage]["premium_eur_per_t"]

    def saved(self) -> dict[str, float]:
        return {str(v): p for v, p in self.premiums.items()}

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
        return bank_env(premium, self.wacc_cut) if premium else {}

    def paid_levels(
        self, v: int, routes: dict[str, dict[int, float]]
    ) -> dict[int, float]:
        """Tonnes paid per year (Mt/yr) in each contract period of vintage v:
        per route the solved periods' levels, the last one continued after
        them (rolling look-ahead); with a baseline only the tonnes above it
        (the shared steps' charge is not baselined)."""
        base = None if self.baseline is None else self.baseline[v]
        periods = contract_periods(v, self.horizons)
        out = dict.fromkeys(periods, 0.0)
        for r, levels in routes.items():
            last = b_last = 0.0
            for t in periods:
                last = levels.get(t, last)
                if base is None or r == "shared":
                    out[t] += last
                else:
                    b_last = base.get(r, {}).get(t, b_last)
                    out[t] += max(last - b_last, 0.0)
        return out

    def contract_tonnes(self, v: int, routes: dict[str, dict[int, float]]) -> float:
        """Tonnes paid over the contract of vintage v (Mt)."""
        return PERIOD_LENGTH * sum(self.paid_levels(v, routes).values())

    def _handouts(
        self, v: int, premium: float, routes, prices: dict
    ) -> dict[int, float]:
        """Allowances paid per year (Mt) from the first solved contract
        period on: premium x tonnes / ETS price, the last solved price
        continued (rolling look-ahead)."""
        levels = self.paid_levels(v, routes)
        if all(prices.get(t) is None for t in levels):
            raise ValueError(
                f"Industrial Bank: no ETS price for vintage {v} in the solve "
                f"(prices: {prices})"
            )
        out, price = {}, None
        for t, level in levels.items():
            price = prices.get(t) if prices.get(t) is not None else price
            if price is None:  # before the solved periods: paid as before
                continue
            per_year = premium * level / max(price, MIN_HANDOUT_PRICE)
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
            new = self._handouts(v, self.premiums[v], routes, prices)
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
            premium = search.premium
            price = prices.get(v)
            if price is None:
                raise ValueError(
                    f"Industrial Bank: no ETS price for vintage {v} in the solve "
                    f"(prices: {prices})"
                )
            payment = premium * total  # MEUR (Mt x EUR/t)
            budget = self.volumes[v] * price
            if self.rule == "allowance":  # tonnes paid vs allowances, premium <= price
                accepted = search.observe(
                    total, self.volumes[v], price, max(price, MIN_PREMIUM)
                )
            elif self.rule == "handout":  # allowances paid vs allowances
                handed = sum(self._handouts(v, premium, routes, prices).values())
                accepted = search.observe(handed, self.volumes[v], price)
            else:
                accepted = search.observe(payment, budget, price)
            self.premiums[v] = search.premium
            self.last[v] = {
                "premium_eur_per_t": premium,
                "avoided_mt": {str(t): a for t, a in by_period.items()},
                "avoided_contract_mt": total,
                "payment_meur": payment,
                "budget_meur": budget,
                "accepted": accepted,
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
                f"({total:.0f} Mt {'additional ' if self.baseline is not None else ''}paid over the contract vs {self.volumes[v]:.0f} Mt allowances), "
                + (
                    f"allowances paid {handed:.0f} vs {self.volumes[v]:.0f} Mt "
                    if self.rule == "handout"
                    else f"payment {payment / 1e3:.1f} bn vs budget {budget / 1e3:.1f} bn EUR "
                )
                + f"(ETS price {price:.0f} EUR/t)"
                + (
                    " - accepted"
                    if accepted
                    else f" -> premium {search.premium:.1f} EUR/t"
                )
            )
            if v in self.required and not accepted:
                ok = False
        return ok

    def report(self) -> dict[str, dict]:
        return {str(v): r for v, r in self.last.items()}


def bank_env(premium: dict[str, float], wacc_cut: float = 0.0) -> dict[str, str]:
    """INDUSTRIAL_BANK for the solves: contract years, premium per vintage and
    WACC cut (as a fraction)."""
    return {
        "INDUSTRIAL_BANK": json.dumps(
            {
                "contract_years": CONTRACT_YEARS,
                "premium_eur_per_t": premium,
                "wacc_cut": wacc_cut,
            }
        )
    }


def _int_keys(by_vintage: dict) -> dict[int, dict[str, dict[int, float]]]:
    """{vintage: {route: {period: Mt}}} with int vintages and periods."""
    return {
        int(v): {r: {int(t): a for t, a in by.items()} for r, by in routes.items()}
        for v, routes in by_vintage.items()
    }


def write_baseline(results: str, out: str, foresight: str) -> None:
    """Baseline for additionality from a run without the bank: avoided
    emissions per vintage, route and period of the vintages of both phases.
    PF: networks/solved_2060.nc; rolling: each vintage from the window that
    builds it (windows/window_<v>_<v+5>.nc, both contract periods)."""
    import pypsa

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from scripts.solve_network import industrial_bank_avoided_mt

    vintages = [2030, 2035, 2040]
    os.environ.update(bank_env({str(v): 0.0 for v in vintages}))
    if foresight == "perfect":
        n = pypsa.Network(Path(results) / "networks" / "solved_2060.nc")
        base = industrial_bank_avoided_mt(n)
    else:
        base = {}
        for v in vintages:
            n = pypsa.Network(
                Path(results) / "windows" / f"window_{v}_{v + PERIOD_LENGTH}.nc"
            )
            base[str(v)] = industrial_bank_avoided_mt(n)[str(v)]
    for routes in base.values():
        routes.pop("shared", None)
    Path(out).write_text(json.dumps(base, indent=1))
    for v, routes in base.items():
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
    a = parser.parse_args()
    write_baseline(a.results, a.out, a.foresight)
