# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""
Perfect foresight over all planning horizons (2025-2060) with allowance
banking (TNAC) and the EU ETS Market Stability Reserve (see
scripts/msr_simulation.py), for a cluster node.

Per iteration:
1. One solve over all periods with a cumulative allowance bank
   (ETS_TNAC_WINDOW -> TnacBalance): it starts at the published end-2025 TNAC
   (scaled to the model) and must stay >= 0 at the end of every period; supply
   per period comes from the current guess. Emissions are net of carbon
   removals credited from the first year the real cap is 0 (2040).
2. The MSR simulation (scripts/msr_simulation.py, current EU law) steps year by
   year through 2026-2062 with the solve's net emissions and the real cap.
3. New supply guess per period = the MSR's mean annual supply over the period
   undamped unless the gap stops shrinking (then halved). Converged when the
   solve's and the MSR's TNAC agree within 5 % at the end of every period.
Intermediate iterations use BarConvTol 1e-4; after convergence one final solve
with the converged supply uses 1e-5.

Same setup as the rolling runs (scripts/run_rolling_msr.py): shared resources
of the base config, 2025 fleet fixed at the seed optimum, grid path, real cap
scaled to the model's coverage (SCOPE_SCALE, see scripts/ets_workflow.py).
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
cap, --no-tunnel skips the cluster licence tunnel, --skip-final skips the final
tight solve. Each combination gets its own run name.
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

SCOPE_SCALE = w.SCOPE_SCALE
# _cov: ETS coverage revision, _crk: cracker CC + BOF CC cost fix, _tg: TYNDP
# grid path, _li: annual emissions interpolated within each period
SUFFIX = "pfmsrc" + rolling.CREDIT_TAG + "_cov_crk_tg_li"
LAST_HISTORIC_YEAR = max(msr.PUBLISHED_TNAC_MT)  # end-2025 TNAC is published
# converged when |model TNAC - MSR TNAC| <= 5 % x max(MSR TNAC, 220 Mt) in every
# period: relative above 220 Mt, at least 11 Mt near an empty bank (as the
# TNAC criterion of the rolling driver), no jump
CONVERGENCE_TOLERANCE = 0.05
TNAC_REF_FLOOR_MT = rolling.TNAC_REF_FLOOR_MT
MAX_ITERATIONS = rolling.MAX_ITERATIONS
SUPPLY_RELAXATION = 1.0  # weight of the MSR supply in the updated guess (halved if the gap does not shrink)
MIN_RELAXATION = 0.25

period_years = rolling.period_years


def rel_error(model_tnac: float, msr_tnac: float) -> float:
    """TNAC gap relative to the MSR TNAC, but never to less than TNAC_REF_FLOOR_MT."""
    return abs(model_tnac - msr_tnac) / max(abs(msr_tnac), TNAC_REF_FLOOR_MT)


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
        options = {"BarConvTol": bar_conv_tol}
        if self.bar_order is not None:
            options["BarOrder"] = self.bar_order
        options.update({k: gurobi_value(v) for k, v in self.gurobi.items()})
        extra = w.merge(
            rr.extra,
            {
                "ets_window": {
                    "fixed_first_horizon": w.repo_path(seed),
                    "fixed_first_horizon_margin": rolling.SEED_MARGIN,
                },
                "solving": {"solver_options": {rr.solver_options: options}},
            },
        )
        return w.window_config(
            rr.results / "config" / f"perfect_tol{bar_conv_tol:g}.yaml",
            rr.run,
            rr.base,
            self.horizons,
            None,
            extra,
        )

    def solve(
        self,
        overlay: Path,
        supply_real: dict[int, float],
        bank_real: float,
        keep_as: Path,
        fixed_price: dict[int, float],
    ) -> dict:
        """
        One solve over all periods. Periods in fixed_price have that
        allowance price instead of the bank balance; the bank then starts
        after them at bank_real (the TNAC guess at their end).
        """
        rr, horizons = self.rr, self.horizons
        env = rr.common_env()
        env["PYPSA_SKIP_IIS"] = "1"  # infeasible: fail at once, no IIS
        env["GRID_PATH_IDLE_FIX"] = (
            "1"  # no capacity for links not active in any period
        )
        env["ETS_TNAC_WINDOW"] = json.dumps(
            {
                "initial_tnac_mt": SCOPE_SCALE * bank_real,
                "supply_by_year": {
                    str(p): SCOPE_SCALE * supply_real[p]
                    for p in horizons
                    if p not in fixed_price
                },
            }
        )
        env["ETS_FIXED_PRICE"] = json.dumps({str(p): v for p, v in fixed_price.items()})
        env["PF_PERIOD_YEARS"] = json.dumps({str(p): period_years(p) for p in horizons})
        target = rr.results / "networks" / f"solved_{horizons[-1]}.nc"
        rr.snakemake(overlay, target, env)
        shutil.copy2(target, keep_as)
        n = pypsa.Network(str(target))
        gross = w.ets_emissions_by_period_mt(n)
        credit = n.meta.get("ets_removal_credit_mt", {})
        out = {
            "net_model_mt": {
                p: gross[p] - credit.get(f"EtsRemovalCredit-{p}", 0.0) for p in horizons
            },
            "gross_model_mt": {p: gross[p] for p in horizons},
            "price_eur_per_t": {
                p: fixed_price.get(
                    p, n.meta.get("ets_tnac_price_eur_per_t_by_year", {}).get(str(p))
                )
                for p in horizons
            },
            "bank_model_mt": {
                p: n.meta.get("ets_bank_mt_by_year", {}).get(str(p)) for p in horizons
            },
        }
        del n
        return out


def msr_response(
    net_real: dict[int, float], horizons: list[int]
) -> tuple[dict, dict, list]:
    """
    Step the MSR through the periods' years (2026-2062); return TNAC at the
    end of each period, mean annual supply per period and the yearly steps
    (real units).
    """
    state = msr.seed_state_from_published_tnac(LAST_HISTORIC_YEAR)
    # annual emissions interpolated within each period (period means kept)
    annual = msr.interpolate_period_emissions(
        net_real, {p: period_years(p) for p in horizons}
    )
    tnac, supply, steps = {}, {}, []
    for p in horizons:
        period_steps = []
        for year in period_years(p):
            result = msr.step(
                prev_state=state,
                cap_mt=msr.eu_ets_cap_mt(year),
                emissions_mt=annual[year],
            )
            period_steps.append(result)
            state = result.state
        tnac[p] = period_steps[-1].state.tnac_mt
        supply[p] = sum(
            s.auctioned_mt + s.free_allocated_mt for s in period_steps
        ) / len(period_steps)
        steps += period_steps
    return tnac, supply, steps


def initial_supply(guess: str, horizons: list[int]) -> tuple[dict[int, float], str]:
    """
    First supply guess (real Mt/yr) and a label for the run name: the real
    cap averaged over each period ("cap"), or the converged supply of a
    rolling-window MSR run ("rolling:<summary json>"), taken from the window in
    which the period was committed (its first period; for the last period
    covered, the second period of the last window). Periods the rolling run
    does not cover fall back to the cap.
    """
    cap = {
        p: sum(msr.eu_ets_cap_mt(y) for y in period_years(p)) / len(period_years(p))
        for p in horizons
    }
    if guess == "cap":
        return cap, "capguess"
    if not guess.startswith("rolling:"):
        raise ValueError(f"unknown initial guess {guess}")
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
    return {p: rolling_supply.get(p, cap[p]) for p in horizons}, "rollguess"


def gurobi_value(value: str) -> int | float | str:
    """Gurobi parameter value from the command line: int, float or string."""
    for convert in (int, float):
        try:
            return convert(value)
        except ValueError:
            pass
    return value


def initial_tnac(guess: str, horizons: list[int]) -> float:
    """
    First guess of the TNAC at the end of the fixed-price first period (real
    Mt): the MSR TNAC of the rolling run's first window if it covers that
    period, otherwise the MSR response to a flat first-guess emission path.
    """
    y0 = horizons[0]
    if guess.startswith("rolling:"):
        windows = json.loads(Path(guess.removeprefix("rolling:")).read_text())
        for key, window in windows.items():
            if int(key.split("-")[0]) == y0:
                tnac = window["msr_tnac_real_mt"][str(y0)]
                print(f"[pfmsr] TNAC guess end of {period_years(y0)[-1]} from rolling: {tnac:.1f} Mt", flush=True)
                return tnac
    first = {p: rolling.FIXED_PRICE_FIRST_GUESS_MT for p in horizons}
    return msr_response(first, horizons)[0][y0]


def run(args) -> None:
    config = w.load_config([Path(f).resolve() for f in args.configfile])
    all_horizons = [int(y) for y in config["planning_horizons"]]
    horizons = [y for y in all_horizons if args.end_year is None or y <= args.end_year]
    supply0, label = initial_supply(args.initial_guess, horizons)
    pr = PerfectRun(args, horizons, label)
    rr = pr.rr
    rr.prepare()
    seed = rr.seed()
    if not args.no_credit:
        rr.env.update(rolling.credit_env(all_horizons))
    networks = rr.results / "networks"
    networks.mkdir(parents=True, exist_ok=True)
    state_file = rr.results / "pfmsr_state.json"

    bank_real = msr.PUBLISHED_TNAC_MT[LAST_HISTORIC_YEAR]
    # --fixed-price-2025: the first period at a fixed allowance price (as the
    # rolling runs' _p25); the bank starts after it from the MSR TNAC at its
    # end, which is iterated like the supply
    y0 = horizons[0]
    fixed_price = {} if args.fixed_price_2025 is None else {y0: args.fixed_price_2025}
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
        if fixed_price:
            state["tnac_guess"] = initial_tnac(args.initial_guess, horizons)
    loose = pr.overlay(seed, 1.0e-4)
    tight = pr.overlay(seed, 1.0e-5)
    print(
        f"[pfmsr] run={rr.run} scope scale={SCOPE_SCALE:.4f} bank start={bank_real:.1f} Mt (real)",
        flush=True,
    )

    while not state["converged"] and state["iteration"] < args.max_iterations:
        k = state["iteration"] + 1
        supply_real = {p: state["supply_real"][str(p)] for p in horizons}
        start = state["tnac_guess"] if fixed_price else bank_real
        print(
            f"[pfmsr] iteration {k}: supply (real Mt/yr) { {p: round(s, 1) for p, s in supply_real.items()} }"
            + (
                f", {y0} at {fixed_price[y0]:g} EUR/t, bank from the end of "
                f"{period_years(y0)[-1]}: {start:.1f} Mt"
                if fixed_price
                else ""
            ),
            flush=True,
        )
        res = pr.solve(
            loose, supply_real, start, networks / f"iteration_{k:02d}.nc", fixed_price
        )
        net_real = {p: res["net_model_mt"][p] / SCOPE_SCALE for p in horizons}
        msr_tnac, msr_supply, _ = msr_response(net_real, horizons)
        cum, model_tnac, errors = bank_real, {}, {}
        for p in horizons:
            if p in fixed_price:  # no bank in the priced period
                cum = start
            else:
                cum += len(period_years(p)) * (supply_real[p] - net_real[p])
                rolling.check_bank(p, cum, res["bank_model_mt"][p])
            model_tnac[p] = max(cum, 0.0)
            errors[p] = rel_error(model_tnac[p], msr_tnac[p])
        worst = max(errors.values())
        print(
            f"[pfmsr] iteration {k}: net { {p: round(v, 1) for p, v in net_real.items()} }\n"
            f"        price { {p: (round(v, 1) if v is not None else None) for p, v in res['price_eur_per_t'].items()} }\n"
            f"        model TNAC { {p: round(v, 1) for p, v in model_tnac.items()} }\n"
            f"        MSR TNAC   { {p: round(v, 1) for p, v in msr_tnac.items()} }  max rel error {worst:.3f}",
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
                "max_rel_error": worst,
                "max_gap_mt": max(abs(model_tnac[p] - msr_tnac[p]) for p in horizons),
            }
        )
        state["iteration"] = k
        if worst <= CONVERGENCE_TOLERANCE:
            state["converged"] = True
        else:
            # progress by the largest absolute TNAC gap (Mt): the relative error
            # is inf whenever the MSR TNAC is ~0 and would read as "not shrinking"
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
            if fixed_price:
                state["tnac_guess"] = (1 - r) * start + r * msr_tnac[y0]
        w.dump_json(state_file, state)

    if not state["converged"]:
        print(
            f"[pfmsr] WARNING: not converged after {args.max_iterations} iterations",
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
        start = state["tnac_guess"] if fixed_price else bank_real
        print("[pfmsr] final solve with BarConvTol 1e-5", flush=True)
        res = pr.solve(tight, supply_real, start, networks / "final.nc", fixed_price)
        net_real = {p: res["net_model_mt"][p] / SCOPE_SCALE for p in horizons}
        msr_tnac, _, steps = msr_response(net_real, horizons)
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
        "--fixed-price-2025",
        type=float,
        default=None,
        help="fixed allowance price (EUR/t) for the first period instead of the bank "
        "(as the rolling runs' --fixed-price-2025; use with --tag _p25)",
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
        help='"cap" or "rolling:<rolling_msr_summary.json>"',
    )
    parser.add_argument(
        "--no-tunnel", action="store_true", help="local run: no licence tunnel"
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
        help="no removal credit against the ETS cap (diagnostics)",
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
