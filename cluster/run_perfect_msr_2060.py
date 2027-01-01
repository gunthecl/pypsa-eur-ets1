# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""
Perfect foresight over all planning horizons (2025-2060, from 2030 with
--start-2030) with allowance
banking (TNAC) and the EU ETS Market Stability Reserve (see
scripts/msr_simulation.py), for a cluster node.

Per iteration:
1. One solve over all periods with a cumulative allowance bank
   (ETS_TNAC_WINDOW -> TnacBalance): it starts at the published end-2025 TNAC
   (173 Mt less with --ets-review, rolling.seed_state) and must stay >= 0 at the end of every period; supply
   per period comes from the current guess. Emissions are net of carbon
   removals credited from the first year the real cap is 0 (2040).
2. The MSR simulation (scripts/msr_simulation.py; current EU law, or the
   review proposal with --ets-review) steps year by year through 2026-2062 with the solve's net emissions and the real cap.
3. New supply guess per period = the MSR's mean annual supply over the period
   undamped unless the gap stops shrinking (then halved). Converged when the
   solve's and the MSR's TNAC, both without the floor at zero, agree within
   50 Mt (--gap-tol) at the end of every period, or at a fixed point - the
   same test as the rolling driver - and, with --investment-booster or
   --industrial-bank-ccfds, every vintage's premium meets its budget
   (scripts/industrial_bank.py).
Intermediate iterations use BarConvTol 1e-4; after convergence one final solve
with the converged supply uses 1e-5. All solves use Gurobi's homogeneous
barrier (BarHomogeneous=1; --gurobi BarHomogeneous=0 switches it off).

Same setup as the rolling runs (scripts/run_rolling_msr.py): shared resources
of the base config, 2025 fleet fixed at the seed optimum, grid path, real cap
in real units (the model covers the ETS scope, see scripts/ets_workflow.py).
Centred periods: t stands for t-2..t+2 (2030 -> 2028-2032); the 2025 period
only covers its future years 2026-2027 (history up to the published end-2025
TNAC), in the ETS balance, its discount weight and the price conversion
(PF_PERIOD_YEARS).

Resumable: the state after each iteration is stored in
results/<run>/pfmsr_state.json; a new job continues from the last finished
iteration.

    pixi run python cluster/run_perfect_msr_2060.py --threads 64

Options for shorter test runs (e.g. on the laptop): --end-year truncates the
horizon (2025..end-year), --initial-guess rolling:<rolling_msr_summary.json>
starts from the converged supply of a rolling-window MSR run instead of the
cap, --initial-guess pf:<pfmsr_state.json> from another PF run (coarse then
fine: 200-segment PF first, then 730 segments), --no-tunnel skips the cluster
licence tunnel, --skip-final skips the final tight solve. Each combination gets
its own run name.
"""

import argparse
import json
import logging
import os
import shutil
import sys
from pathlib import Path

import pypsa
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import ets_workflow as w  # noqa: E402
import msr_simulation as msr  # noqa: E402
import run_rolling_msr as rolling  # noqa: E402
from gurobi_hpc import (  # noqa: E402
    check_gurobi_license,
    ensure_tunnel,
    setup_gurobi_tunnel_and_env,
)

# no GitHub version check when loading networks (urlopen without timeout
# through the licence proxy)
pypsa.options.general.allow_network_requests = False

# _cov: ETS coverage revision, _crk: cracker CC + BOF CC cost fix, _tg: TYNDP
# grid path, _li: annual emissions interpolated within each period,
# _rt: MSR release spread over 12 months from September, _ns: model and cap in
# real units (no scope scale), _av: aviation cap
SUFFIX = "pfmsrc" + rolling.CREDIT_TAG + "_cov_crk_tg_li_rt_ns_av"
# converged (same test as the rolling driver) when |model TNAC - MSR TNAC| <=
# --gap-tol (Mt, run suffix _gt<tol>) at the end of every period, both without
# the floor at zero, or at a fixed point (MSR supply = supply guess within
# FIXED_POINT_TOL_MT in every period). Unfloored: the model empties its bank by
# 2060, so both floored TNACs are 0 there whatever the late supply. No
# inherited gap (one horizon) and no look-ahead swing (no committed period)
GAP_TOL_MT = rolling.GAP_TOL_MT
FIXED_POINT_TOL_MT = rolling.FIXED_POINT_TOL_MT
MAX_ITERATIONS = rolling.MAX_ITERATIONS
SUPPLY_RELAXATION = 1.0  # weight of the MSR supply in the updated guess (halved if the gap does not shrink)
MIN_RELAXATION = 0.25

period_years = rolling.period_years


class PerfectRun:
    """The perfect-foresight run on the shared resources of the base config."""

    def __init__(self, args, horizons: list[int], label: str):
        tag = (
            ("" if args.end_year is None else f"_to{args.end_year}")
            + ("" if label == "capguess" else f"_{label}")
            + args.tag
        )
        self.rr = rolling.RollingRun(
            argparse.Namespace(**{**vars(args), "tag": tag}), suffix=SUFFIX
        )
        self.horizons = horizons
        self.bar_order = args.bar_order
        self.gurobi = dict(kv.split("=", 1) for kv in args.gurobi)

    def overlay(self, seed: Path, bar_conv_tol: float) -> Path:
        rr = self.rr
        # homogeneous barrier: the default barrier stalls with "numerical
        # trouble" once the MSR has cut the late-period supply (50seg test)
        options = {"BarConvTol": bar_conv_tol, "BarHomogeneous": 1}
        if self.bar_order is not None:
            options["BarOrder"] = self.bar_order
        options.update({k: gurobi_value(v) for k, v in self.gurobi.items()})
        extra = w.merge(
            rr.extra, {"solving": {"solver_options": {rr.solver_options: options}}}
        )
        if not rr.start_2030:  # else the first period builds on the seed's fleet
            extra = w.merge(
                extra,
                {
                    "ets_window": {
                        "fixed_first_horizon": w.repo_path(seed),
                        "fixed_first_horizon_margin": rolling.SEED_MARGIN,
                    }
                },
            )
        return w.window_config(
            rr.results / "config" / f"perfect_tol{bar_conv_tol:g}.yaml",
            rr.run,
            rr.base,
            self.horizons,
            seed if rr.start_2030 else None,
            extra,
            rr.extra_exclude,
        )

    def solve(
        self,
        overlay: Path,
        supply_real: dict[int, float],
        bank_real: float,
        keep_as: Path,
        extra_env: dict[str, str] | None = None,
    ) -> dict:
        """One solve over all periods, the bank starting at bank_real."""
        rr, horizons = self.rr, self.horizons
        env = rr.common_env()
        env.update(extra_env or {})
        env["PYPSA_SKIP_IIS"] = "1"  # infeasible: fail at once, no IIS
        env["GRID_PATH_IDLE_FIX"] = (
            "1"  # no capacity for links not active in any period
        )
        env["ETS_TNAC_WINDOW"] = json.dumps(
            {
                "initial_tnac_mt": bank_real,
                "supply_by_year": {str(p): supply_real[p] for p in horizons},
            }
        )
        env["PF_PERIOD_YEARS"] = json.dumps({str(p): period_years(p) for p in horizons})
        target = rr.results / "networks" / f"solved_{horizons[-1]}.nc"
        rr.snakemake(overlay, target, env)
        n = pypsa.Network(str(target))
        if "ets_tnac_price_eur_per_t_by_year" not in n.meta:
            raise RuntimeError(
                "not solved to optimality (suboptimal, time or iteration limit): "
                "no ETS results in the solved network"
            )
        shutil.copy2(target, keep_as)
        gross = w.ets_emissions_by_period_mt(n)
        if rr.linked_shares is None:
            rr.linked_shares = w.country_shares(
                rr.shared, horizons, rolling.msr_outside_countries()
            )
        linked = w.linked_ets_emissions_by_period_mt(
            n, rolling.msr_outside_countries(), rr.linked_shares
        )
        credit = n.meta.get("ets_removal_credit_mt", {})
        zero_rated = n.meta.get("ets_efuel_zero_rating_mt", {})
        charged = n.meta.get("ets_fossil_ccu_charge_mt", {})
        out = {
            "net_model_mt": {
                p: gross[p]
                - credit.get(f"EtsRemovalCredit-{p}", 0.0)
                - zero_rated.get(f"EtsEfuelZeroRating-{p}", 0.0)
                + charged.get(f"EtsFossilCcuCharge-{p}", 0.0)
                for p in horizons
            },
            "gross_model_mt": {p: gross[p] for p in horizons},
            # the UK part of the ETS emissions (msr_outside_countries)
            "linked_model_mt": {p: linked[p] for p in horizons},
            "price_eur_per_t": {
                p: n.meta.get("ets_tnac_price_eur_per_t_by_year", {}).get(str(p))
                for p in horizons
            },
            "bank_model_mt": {
                p: n.meta.get("ets_bank_mt_by_year", {}).get(str(p)) for p in horizons
            },
            "industrial_bank_avoided_mt": n.meta.get("industrial_bank_avoided_mt", {}),
        }
        del n
        return out


def msr_response(
    net_real: dict[int, float],
    linked_real: dict[int, float],
    horizons: list[int],
    method: str,
    before: tuple[dict, dict] = ({}, {}),
) -> tuple[dict, dict, list, dict]:
    """
    Step the MSR through the periods' years (2026-2062) with the pool's net
    emissions and the UK part of them (`linked_real`), after the years in
    `before` (both per year; --start-2030: the reported 2026-2027); return TNAC
    at the end of each period, mean annual supply per period, the yearly steps
    and the TNAC at the end of each period without the floor at zero (real
    units).
    """
    state = rolling.seed_state()  # with the UK bank when GB is linked
    # annual emissions interpolated within each period (period means kept)
    years = {p: period_years(p) for p in horizons}
    annual, linked = (
        known
        | msr.interpolate_period_emissions(
            means,
            years,
            start_value=known[max(known)] if known else None,
            method=method,
            anchor=(
                (sum(known) / len(known), sum(known.values()) / len(known))
                if known
                else None
            ),
        )
        for means, known in zip((net_real, linked_real), before)
    )
    tnac, supply, steps, unfloored = {}, {}, [], {}
    running = state.tnac_mt
    yearly = rolling.simulate_msr(state, sorted(annual), annual, linked)
    offset = len(before[0])
    for result in yearly[:offset]:
        running += result.auctioned_mt + result.free_allocated_mt - annual[result.year]
        steps.append(result)
    for p in horizons:
        period_steps = yearly[offset : offset + len(years[p])]
        offset += len(years[p])
        for result in period_steps:
            year = result.year
            # the same flows without the floor (a deficit stays visible)
            running += result.auctioned_mt + result.free_allocated_mt - annual[year]
        tnac[p] = period_steps[-1].state.tnac_mt
        unfloored[p] = running
        supply[p] = sum(
            s.auctioned_mt + s.free_allocated_mt for s in period_steps
        ) / len(period_steps)
        steps += period_steps
    return tnac, supply, steps, unfloored


def initial_label(guess: str) -> str:
    """Label of the first supply guess for the run name."""
    if guess == "cap":
        return "capguess"
    if guess.startswith("rolling:"):
        return "rollguess"
    if guess.startswith("pf:"):
        return "pfguess"
    raise ValueError(f"unknown initial guess {guess}")


def initial_supply(guess: str, horizons: list[int]) -> dict[int, float]:
    """
    First supply guess (real Mt/yr): the pool's real
    cap averaged over each period ("cap"), or the converged supply of a
    rolling-window MSR run ("rolling:<summary json>"), taken from the window in
    which the period was committed (its first period; for the last period
    covered, the second period of the last window). Periods the rolling run
    does not cover fall back to the cap.

    "pf:<pfmsr_state.json>": the supply of another perfect-foresight run, e.g. a
    converged coarse (200-segment) run as the start of the 730-segment run
    (coarse then fine): the converged supply, or the next guess if that run
    stopped unconverged. Periods it does not cover fall back to the cap.
    """
    cap = {
        p: sum(rolling.pool_cap_mt(y) for y in period_years(p)) / len(period_years(p))
        for p in horizons
    }
    if guess == "cap":
        return cap
    if guess.startswith("pf:"):
        source = json.loads(Path(guess.removeprefix("pf:")).read_text())
        pf_supply = {int(p): v for p, v in source["supply_real"].items()}
        print(
            f"[pfmsr] PF guess ({'converged' if source.get('converged') else 'NOT converged'}"
            f" after {source.get('iteration')} iterations) for "
            f"{sorted(p for p in horizons if p in pf_supply)}, "
            f"cap guess for {[p for p in horizons if p not in pf_supply]}",
            flush=True,
        )
        return {p: pf_supply.get(p, cap[p]) for p in horizons}
    windows = json.loads(Path(guess.removeprefix("rolling:")).read_text())
    rolling_supply = {}
    for key in sorted(windows, key=lambda k: int(k.split("-")[0])):
        p1, p2 = (int(y) for y in key.split("-"))
        supply = windows[key]["supply_real_mt"]
        rolling_supply[p1] = supply[str(p1)]
        # replaced if a later window commits p2
        rolling_supply.setdefault(p2, supply[str(p2)])
    print(
        f"[pfmsr] rolling guess for {sorted(p for p in horizons if p in rolling_supply)}, "
        f"cap guess for {[p for p in horizons if p not in rolling_supply]}",
        flush=True,
    )
    return {p: rolling_supply.get(p, cap[p]) for p in horizons}


def gurobi_value(value: str) -> int | float | str:
    """Gurobi parameter value from the command line: int, float or string."""
    for convert in (int, float):
        try:
            return convert(value)
        except ValueError:
            pass
    return value


def run(args) -> None:
    config = w.load_config([Path(f).resolve() for f in args.configfile])
    all_horizons = [int(y) for y in config["planning_horizons"]]
    horizons = [y for y in all_horizons if args.end_year is None or y <= args.end_year]
    if args.start_2030:
        horizons = horizons[1:]
    label = initial_label(args.initial_guess)
    pr = PerfectRun(args, horizons, label)
    rr = pr.rr
    rolling.apply_policy_options(rr, args)  # before the pool cap is read
    supply0 = initial_supply(args.initial_guess, horizons)
    rr.prepare()
    seed = rr.seed()
    if not args.no_credit:
        rr.env.update(rolling.credit_env(all_horizons))
    if args.non_ets_policy:
        rr.env.update(rr.non_ets_policy_env())
    networks = rr.results / "networks"
    networks.mkdir(parents=True, exist_ok=True)
    state_file = rr.results / "pfmsr_state.json"

    bank_real, before = rolling.seed_state().tnac_mt, ({}, {})
    if args.start_2030:
        *before, bank_real, _ = rolling.reported_start(
            rolling.seed_state(), all_horizons[0]
        )
    if state_file.exists():
        state = json.loads(state_file.read_text())
        print(f"[pfmsr] resuming after iteration {state['iteration']}", flush=True)
    else:
        state = {
            "iteration": 0,
            "converged": False,
            "final_done": False,
            "initial_guess": args.initial_guess,
            "supply_real": {str(p): v for p, v in supply0.items()},
            "relaxation": SUPPLY_RELAXATION,
            "history": [],
        }
        # first premiums of the industrial bank: those of the PF guess, if any
        if args.initial_guess.startswith("pf:"):
            source = json.loads(
                Path(args.initial_guess.removeprefix("pf:")).read_text()
            )
            state["industrial_bank_premium"] = source.get("industrial_bank_premium", {})
            state["booster_handout_mt"] = source.get("booster_handout_mt")
    bank = rolling.industrial_bank(
        rr,
        state.get("industrial_bank_premium"),
        state.get("booster_handout_mt"),
        state.get("industrial_bank_limit_mt"),
        state.get("industrial_bank_hold"),
    )
    # a resumed search starts again, a converged run keeps its premiums
    if bank and not state["converged"]:
        vintages = [v for v in bank.volumes if v in horizons]
        bank.start(update=vintages, required=vintages)
    loose = pr.overlay(seed, 1.0e-4)
    tight = pr.overlay(seed, 1.0e-5)
    print(
        f"[pfmsr] run={rr.run} bank start={bank_real:.1f} Mt (real)",
        flush=True,
    )

    max_iterations = args.max_iterations
    if bank and bank.extra_solves:  # a resumed search needs all its solves again
        max_iterations += state["iteration"] + bank.extra_solves
    while not state["converged"] and state["iteration"] < max_iterations:
        k = state["iteration"] + 1
        supply_real = {p: state["supply_real"][str(p)] for p in horizons}
        print(
            f"[pfmsr] iteration {k}: supply (real Mt/yr) { {p: round(s, 1) for p, s in supply_real.items()} }",
            flush=True,
        )
        res = pr.solve(
            loose,
            supply_real,
            bank_real,
            networks / f"iteration_{k:02d}.nc",
            bank.env(horizons) if bank else None,
        )
        if bank:  # handout rule: the booster supply of this solve
            bank.issue(res)
        net_real = {p: res["net_model_mt"][p] for p in horizons}
        msr_tnac, msr_supply, _, msr_raw = msr_response(
            net_real, res["linked_model_mt"], horizons, args.interpolation, before
        )
        cum, model_tnac, gap = bank_real, {}, {}
        for p in horizons:
            cum += len(period_years(p)) * (supply_real[p] - net_real[p])
            rolling.check_bank(p, cum, res["bank_model_mt"][p])
            model_tnac[p] = max(cum, 0.0)
            gap[p] = cum - msr_raw[p]  # both unfloored
        worst = max(abs(g) for g in gap.values())
        fixed_point = all(
            abs(msr_supply[p] - supply_real[p]) <= FIXED_POINT_TOL_MT for p in horizons
        )
        print(
            f"[pfmsr] iteration {k}: net { {p: round(v, 1) for p, v in net_real.items()} }\n"
            f"        price { {p: (round(v, 1) if v is not None else None) for p, v in res['price_eur_per_t'].items()} }\n"
            f"        model TNAC { {p: round(v, 1) for p, v in model_tnac.items()} }\n"
            f"        MSR TNAC   { {p: round(v, 1) for p, v in msr_tnac.items()} }\n"
            f"        gap (unfloored) { {p: round(g, 1) for p, g in gap.items()} } Mt, "
            f"max {worst:.1f} Mt (tolerance {args.gap_tol:g}){' fixed point' if fixed_point else ''}",
            flush=True,
        )
        state["history"].append(
            {
                "iteration": k,
                "supply_real": {str(p): v for p, v in supply_real.items()},
                "net_real": {str(p): v for p, v in net_real.items()},
                "price_eur_per_t": {
                    str(p): v for p, v in res["price_eur_per_t"].items()
                },
                "model_tnac_real": {str(p): v for p, v in model_tnac.items()},
                "msr_tnac_real": {str(p): v for p, v in msr_tnac.items()},
                "gap_mt": {str(p): g for p, g in gap.items()},
                "max_gap_mt": worst,
            }
        )
        budget_met = True
        if bank:
            budget_met = bank.observe(res)
            state["history"][-1]["industrial_bank"] = bank.report()
            state["industrial_bank_premium"] = bank.saved()
            state["booster_handout_mt"] = bank.saved_handouts()
            state["industrial_bank_limit_mt"] = bank.saved_limits()
            state["industrial_bank_hold"] = bank.saved_holds()
        state["iteration"] = k
        if budget_met and (worst <= args.gap_tol or fixed_point):
            state["converged"] = True
        else:
            # halve the step when the largest gap stops shrinking
            if len(state["history"]) > 1 and state["history"][-1][
                "max_gap_mt"
            ] >= state["history"][-2].get("max_gap_mt", float("inf")):
                state["relaxation"] = max(
                    MIN_RELAXATION, state.get("relaxation", SUPPLY_RELAXATION) / 2
                )
            r = state.setdefault("relaxation", SUPPLY_RELAXATION)
            state["supply_real"] = {
                str(p): (1 - r) * supply_real[p] + r * msr_supply[p] for p in horizons
            }
        w.dump_json(state_file, state)

    if not state["converged"]:
        print(
            f"[pfmsr] WARNING: not converged after {state['iteration']} iterations",
            flush=True,
        )
    if not state["final_done"] and args.skip_final:
        print(
            f"[pfmsr] done after {state['iteration']} iterations (final solve skipped); state: {state_file}",
            flush=True,
        )
        return
    if not state["final_done"]:
        supply_real = {p: state["supply_real"][str(p)] for p in horizons}
        print("[pfmsr] final solve with BarConvTol 1e-5", flush=True)
        res = pr.solve(
            tight,
            supply_real,
            bank_real,
            networks / "final.nc",
            bank.env(horizons) if bank else None,
        )
        if bank:
            bank.issue(res)
            state["booster_handout_mt"] = bank.saved_handouts()
        net_real = {p: res["net_model_mt"][p] for p in horizons}
        msr_tnac, _, steps, _ = msr_response(
            net_real, res["linked_model_mt"], horizons, args.interpolation, before
        )
        state["final"] = {
            "price_eur_per_t": {str(p): v for p, v in res["price_eur_per_t"].items()},
            "net_real": {str(p): v for p, v in net_real.items()},
            "bank_model_mt": {str(p): v for p, v in res["bank_model_mt"].items()},
            "msr_yearly": [
                {
                    "year": s.year,
                    "auctioned": s.auctioned_mt,
                    "intake": s.intake_mt,
                    "outtake": s.outtake_mt,
                    "cancellation": s.cancellation_mt,
                    "decision": s.state.decision_mt,
                    "tnac": s.state.tnac_mt,
                    "msr_stock": s.state.msr_stock_mt,
                    "linked_tnac": s.state.linked_tnac_mt,
                    "uk_msr_stock": s.state.uk_msr_stock_mt,
                }
                for s in steps
            ],
        }
        state["final_done"] = True
        w.dump_json(state_file, state)
    print(
        f"[pfmsr] done after {state['iteration']} iterations; final prices {state['final']['price_eur_per_t']}",
        flush=True,
    )
    print(
        f"[pfmsr] state: {state_file}; final network: {networks / 'final.nc'}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--configfile",
        nargs="+",
        default=[str(rolling.DEFAULT_CONFIG)],
        help="base config files (run.name = shared resources)",
    )
    parser.add_argument(
        "--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 12))
    )
    parser.add_argument("--cores", type=int, default=None, help="Snakemake cores")
    parser.add_argument(
        "--tunnel-config", default=str(Path(__file__).with_name("gurobi_tunnel.yaml"))
    )
    parser.add_argument(
        "--end-year", type=int, default=None, help="last planning horizon (testing)"
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=MAX_ITERATIONS,
        help="stop after this many iterations (testing)",
    )
    parser.add_argument(
        "--initial-guess",
        default="cap",
        help='"cap", "rolling:<rolling_msr_summary.json>" or "pf:<pfmsr_state.json>" '
        "(e.g. a converged 200-segment PF run: coarse then fine, run name _pfguess; "
        "also gives the first industrial bank premiums)",
    )
    parser.add_argument(
        "--no-tunnel", action="store_true", help="local run: no licence tunnel"
    )
    parser.add_argument(
        "--gap-tol",
        type=float,
        default=GAP_TOL_MT,
        help="convergence tolerance in Mt (default 50): |model TNAC - MSR TNAC| at the "
        "end of every period, both unfloored, or a fixed point; same test as the "
        "rolling driver (run suffix _gt<tol>)",
    )
    parser.add_argument(
        "--interpolation",
        choices=msr.INTERPOLATION_METHODS,
        default=rolling.INTERPOLATION,
        help="annual emissions for the MSR from the period means, as in the rolling "
        "driver (default 'midpoint', run suffix _im; 'line': no suffix)",
    )
    parser.add_argument(
        "--skip-final", action="store_true", help="skip the final BarConvTol 1e-5 solve"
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
        "--bar-order",
        type=int,
        default=None,
        help="Gurobi BarOrder (0: minimum degree, needs less memory than the "
        "default nested dissection for the full eur28 model)",
    )
    parser.add_argument(
        "--gurobi",
        action="append",
        default=[],
        metavar="PARAM=VALUE",
        help="further Gurobi parameter (repeatable), e.g. BarIterLimit=0 for an ordering test",
    )
    parser.add_argument(
        "--no-credit",
        action="store_true",
        help="no removal credit against the ETS cap (diagnostics, run suffix _nocr)",
    )
    parser.add_argument(
        "--seq-limit",
        default=None,
        help='JSON {"year": Mt/yr} overriding co2_sequestration_potential, e.g. {"2055": 450}',
    )
    parser.add_argument(
        "--grid-path",
        default=None,
        help="transmission path CSV instead of the one built from the shared resources",
    )
    # policies of the rolling runs (see scripts/run_rolling_msr.py)
    parser.add_argument("--ets-transport", action="store_true")
    parser.add_argument("--non-ets-policy", action="store_true")
    parser.add_argument("--uk-linked", action="store_true")
    parser.add_argument(
        "--ets-review",
        action="store_true",
        help="cap and MSR of the Commission's ETS review proposal (run suffix _rvg), "
        "see run_rolling_msr --ets-review",
    )
    parser.add_argument(
        "--fuel-mandates",
        action="store_true",
        help="ReFuelEU Aviation and FuelEU Maritime mandates (run suffix _fm), "
        "see run_rolling_msr.fuel_mandates",
    )
    parser.add_argument(
        "--start-2030",
        action="store_true",
        help="no 2025 period: 2026-2027 at the reported emissions, 2030 builds on the "
        "fleet of the seed (run suffix _st30), see run_rolling_msr --start-2030",
    )
    rolling.add_bank_arguments(parser)
    parser.add_argument("--efuel-zero-rating", action="store_true")
    parser.add_argument(
        "--extra-exclude",
        nargs="*",
        default=[],
        help="resources built for this run instead of shared, e.g. snapshot_weightings",
    )
    args = parser.parse_args()
    if args.cores is None:
        args.cores = args.threads
    logging.basicConfig(level=logging.INFO, format="[pfmsr] %(message)s")
    if args.no_tunnel:
        run(args)
        return
    tunnel_config = yaml.safe_load(Path(args.tunnel_config).read_text(encoding="utf-8"))
    tunnel = setup_gurobi_tunnel_and_env(tunnel_config)
    # reopen the licence tunnel before every Snakemake call if it has dropped
    run_snakemake = w.run_snakemake

    def run_snakemake_with_tunnel(*a, **k):
        ensure_tunnel(tunnel_config)
        return run_snakemake(*a, **k)

    w.run_snakemake = run_snakemake_with_tunnel
    try:
        if not check_gurobi_license():
            raise SystemExit(
                "No Gurobi licence available - check tunnel and licence paths."
            )
        run(args)
    finally:
        if tunnel is not None:
            tunnel.terminate()


if __name__ == "__main__":
    main()
