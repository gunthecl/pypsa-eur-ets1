# SPDX-FileCopyrightText: : 2023- The PyPSA-Eur Authors
#
# SPDX-License-Identifier: MIT
"""
Perfect foresight 2025-2060 (8 periods, 730 segments) with allowance banking
(TNAC) and the EU ETS Market Stability Reserve (see scripts/msr_simulation.py),
for a cluster node.

Per iteration:
1. One solve over all 8 periods with a cumulative allowance bank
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

Same setup as the myopic and rolling runs: 2025 fleet fixed, transport grid
model, real cap scaled to the model's coverage (SCOPE_SCALE ~0.76, see
scripts/run_msr_myopic_fixed25.py). Centred periods: t stands for
t-2..t+2 (2030 -> 2028-2032); the 2025 period only covers its future years
2026-2027 (history up to the published end-2025 TNAC), in the ETS balance, its
discount weight and the price conversion (PF_PERIOD_YEARS).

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
import copy
import json
import logging
import os
import re
import shutil
import sys
from pathlib import Path

import pypsa
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "data"))

import msr_simulation as msr  # noqa: E402
import run_myopia_vs_perfect_eu27 as base  # noqa: E402
import run_myopia_vs_perfect_eu27_frozen25 as d  # noqa: E402
from gurobi_hpc import (  # noqa: E402
    check_gurobi_license,
    ensure_tunnel,
    setup_gurobi_tunnel_and_env,
)
from run_msr_myopic_fixed25 import SCOPE_SCALE  # noqa: E402
from run_rolling_msr_fixed25 import CREDIT_TAG as ROLLING_CREDIT_TAG  # noqa: E402
from run_rolling_msr_fixed25 import (  # noqa: E402
    credit_env,
    patch_scenario_sequestration,
    patch_sequestration,
)

SEQ_LIMITS: dict[
    int, float
] = {}  # --seq-limit: CO2 sequestration limits overriding the config (Mt/yr)

# no GitHub version check when loading networks (urlopen without timeout
# through the licence proxy)
pypsa.options.general.allow_network_requests = False

# base variant with TYNDP 2026 commodity prices (data/custom_costs_tyndp.csv)
SOURCE = "pathway_myopia_vs_perfect_eu27_fixed25_730seg_2060_tyndp"
# policy cap on credited carbon removals, real EU ETS Mt/yr (None: no cap)
# credit cap per period (real Mt/yr) as in the rolling driver: 50 until 2045, 100 in 2060
CREDIT_TAG = (
    ROLLING_CREDIT_TAG + "_cov_crk_tg_li"
)  # _cov: ETS coverage revision, _crk: cracker CC + BOF CC cost fix, _tg: TYNDP grid path
RUN = (
    f"{SOURCE}_pfmsrc{CREDIT_TAG}"  # set in run() from the options (c: centred periods)
)
SOURCE_CONFIG = (
    REPO_ROOT
    / "config"
    / "_myopia_vs_perfect_eu27_fixed25_730seg_2060_tyndp_perfect.generated.yaml"
)
SCENARIOS_FILE = REPO_ROOT / "config" / "scenarios_pathway_2025.yaml"
ALL_HORIZONS = list(range(2025, 2061, 5))
HORIZONS = ALL_HORIZONS  # set in run() from --end-year
CLUSTERS = 29
LAST_HISTORIC_YEAR = max(msr.PUBLISHED_TNAC_MT)  # end-2025 TNAC is published
# converged when |model TNAC - MSR TNAC| <= 5 % x max(MSR TNAC, 50 Mt) in every
# period: relative above 50 Mt, at most 2.5 Mt near an empty bank, no jump
CONVERGENCE_TOLERANCE = 0.05
TNAC_REF_FLOOR_MT = 50.0
MAX_ITERATIONS = 10
SUPPLY_RELAXATION = 1.0  # weight of the MSR supply in the updated guess (halved if the gap does not shrink)
MIN_RELAXATION = 0.25


def setup_run() -> None:
    """
    Scenario block and resources of the run, copied (once) from the
    myopic/perfect 2025-2060 run so its results are never overwritten.
    """
    scenarios = yaml.safe_load(SCENARIOS_FILE.read_text(encoding="utf-8"))
    if RUN not in scenarios:
        block = copy.deepcopy(scenarios[SOURCE])
        with open(SCENARIOS_FILE, "a", encoding="utf-8") as f:
            f.write(
                f"\n{RUN}:\n  # Perfect foresight with TNAC/MSR iteration (cluster/run_perfect_msr_2060.py), copy of {SOURCE}.\n"
                + "".join(
                    f"  {line}\n"
                    for line in yaml.safe_dump(block, sort_keys=False).splitlines()
                )
            )
    resources = REPO_ROOT / "resources" / RUN
    if not resources.exists():
        shutil.copytree(REPO_ROOT / "resources" / SOURCE, resources)
        (
            resources / "networks" / f"base_s_{CLUSTERS}___brownfield_all_years.nc"
        ).unlink(missing_ok=True)


def write_config(threads: int, bar_conv_tol: str) -> Path:
    text = SOURCE_CONFIG.read_text(encoding="utf-8")
    horizons_block = (
        "  planning_horizons:\n"
        + "".join(f"  - {y}\n" for y in ALL_HORIZONS)
        + "  sector_opts:"
    )
    replacements = [
        (f"  - {SOURCE}\n", f"  - {RUN}\n"),
        (
            horizons_block,
            "  planning_horizons:\n"
            + "".join(f"  - {y}\n" for y in HORIZONS)
            + "  sector_opts:",
        ),
    ]
    for old, new in replacements:
        if old not in text:
            raise ValueError(f"'{old.strip()}' not found in {SOURCE_CONFIG}")
        text = text.replace(old, new, 1)
    # threads and tolerance only in the solver option set that is actually used
    active = re.search(r"\n  solver:\n    name: gurobi\n    options: (\S+)\n", text)
    if active is None:
        raise ValueError(f"active gurobi option set not found in {SOURCE_CONFIG}")
    block = re.search(rf"\n    {re.escape(active.group(1))}:\n((?:      .*\n)+)", text)
    if block is None:
        raise ValueError(f"option set {active.group(1)} not found in {SOURCE_CONFIG}")
    body, n_threads = re.subn(
        r"(      threads: )\d+", rf"\g<1>{threads}", block.group(1), count=1
    )
    body, n_tol = re.subn(
        r"(      BarConvTol: )\S+", rf"\g<1>{bar_conv_tol}", body, count=1
    )
    if n_threads != 1 or n_tol != 1:
        raise ValueError(
            f"threads/BarConvTol not found in option set {active.group(1)}"
        )
    text = text[: block.start(1)] + body + text[block.end(1) :]
    if SEQ_LIMITS:
        lines = text.splitlines(keepends=True)
        patch_sequestration(lines, SEQ_LIMITS)
        text = "".join(lines)
    path = (
        REPO_ROOT
        / "config"
        / f"_{RUN.removeprefix('pathway_')}_t{threads}_tol{bar_conv_tol}.generated.yaml"
    )
    path.write_text(text, encoding="utf-8")
    return path


def period_years(period: int) -> list[int]:
    """Future calendar years a period stands for: t-2..t+2 without history."""
    return [y for y in range(period - 2, period + 3) if y > LAST_HISTORIC_YEAR]


def rel_error(model_tnac: float, msr_tnac: float) -> float:
    """TNAC gap relative to the MSR TNAC, but never to less than 50 Mt."""
    return abs(model_tnac - msr_tnac) / max(abs(msr_tnac), TNAC_REF_FLOOR_MT)


def solve(
    cfg: Path, supply_real: dict[int, float], bank_real: float, keep_as: Path
) -> dict:
    env = d.base_env()
    env["ETS_MSR_ALLOW_PYPSA1_PERFECT"] = "1"
    env["PYPSA_SKIP_IIS"] = "1"  # infeasible window: fail at once, no IIS
    env["GRID_PATH_IDLE_FIX"] = "1"  # no capacity for links not active in any period
    env["ETS_TNAC_WINDOW"] = json.dumps(
        {
            "initial_tnac_mt": SCOPE_SCALE * bank_real,
            "supply_by_year": {str(p): SCOPE_SCALE * supply_real[p] for p in HORIZONS},
        }
    )
    env["PF_PERIOD_YEARS"] = json.dumps({str(p): period_years(p) for p in HORIZONS})
    target = (
        REPO_ROOT
        / "results"
        / RUN
        / "networks"
        / f"base_s_{CLUSTERS}___brownfield_all_years.nc"
    )
    d.run_snakemake(str(cfg), env, target)
    shutil.copy2(target, keep_as)
    n = pypsa.Network(str(target))
    gross = base.measure_ets_emissions_by_period_mt(n)
    credit = n.meta.get("ets_removal_credit_mt", {})
    out = {
        "net_model_mt": {
            p: gross[p] - credit.get(f"EtsRemovalCredit-{p}", 0.0) for p in HORIZONS
        },
        "gross_model_mt": {p: gross[p] for p in HORIZONS},
        "price_eur_per_t": {
            p: n.meta.get("ets_tnac_price_eur_per_t_by_year", {}).get(str(p))
            for p in HORIZONS
        },
        "bank_model_mt": {
            p: n.meta.get("ets_bank_mt_by_year", {}).get(str(p)) for p in HORIZONS
        },
    }
    del n
    return out


def msr_response(net_real: dict[int, float]) -> tuple[dict, dict, list]:
    """
    Step the MSR through the periods' years (2026-2062); return TNAC at the
    end of each period, mean annual supply per period and the yearly steps
    (real units).
    """
    state = msr.seed_state_from_published_tnac(LAST_HISTORIC_YEAR)
    # annual emissions interpolated within each period (period means kept)
    annual = msr.interpolate_period_emissions(
        net_real, {p: period_years(p) for p in HORIZONS}
    )
    tnac, supply, steps = {}, {}, []
    for p in HORIZONS:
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


def initial_supply(guess: str) -> tuple[dict[int, float], str]:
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
        for p in HORIZONS
    }
    if guess == "cap":
        return cap, "capguess"
    if not guess.startswith("rolling:"):
        raise ValueError(f"unknown initial guess {guess}")
    windows = json.loads(Path(guess.removeprefix("rolling:")).read_text())
    rolling = {}
    for key in sorted(windows, key=lambda k: int(k.split("-")[0])):
        p1, p2 = (int(y) for y in key.split("-"))
        supply = windows[key]["supply_real_mt"]
        rolling[p1] = supply[str(p1)]
        rolling.setdefault(p2, supply[str(p2)])  # replaced if a later window commits p2
    print(
        f"[pfmsr] rolling guess for {sorted(p for p in HORIZONS if p in rolling)}, "
        f"cap guess for {[p for p in HORIZONS if p not in rolling]}",
        flush=True,
    )
    return {p: rolling.get(p, cap[p]) for p in HORIZONS}, "rollguess"


def run(args) -> None:
    global HORIZONS, RUN
    HORIZONS = [y for y in ALL_HORIZONS if y <= args.end_year]
    supply0, label = initial_supply(args.initial_guess)
    RUN = (
        f"{SOURCE}_pfmsrc{CREDIT_TAG}"
        + ("" if args.end_year == ALL_HORIZONS[-1] else f"_to{args.end_year}")
        + ("" if label == "capguess" else f"_{label}")
        + args.tag
    )
    if args.seq_limit:
        SEQ_LIMITS.update(
            {int(y): float(v) for y, v in json.loads(args.seq_limit).items()}
        )
    os.environ["ETS_SPARSE_EMISSIONS"] = "1"
    os.environ.update(credit_env(ALL_HORIZONS))
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    setup_run()
    if SEQ_LIMITS:  # the run's scenario block overrides the generated config
        patch_scenario_sequestration(SCENARIOS_FILE, RUN, SEQ_LIMITS)
        print(
            f"[pfmsr] CO2 sequestration limits overridden: {SEQ_LIMITS} Mt/yr",
            flush=True,
        )
    d.RUN_NAME = RUN
    d.RESULTS_DIR = REPO_ROOT / "results" / RUN
    d.RESOURCES_DIR = REPO_ROOT / "resources" / RUN
    networks = d.RESULTS_DIR / "networks"
    networks.mkdir(parents=True, exist_ok=True)
    state_file = d.RESULTS_DIR / "pfmsr_state.json"

    bank_real = msr.PUBLISHED_TNAC_MT[LAST_HISTORIC_YEAR]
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
    loose = write_config(args.threads, "1.0e-04")
    tight = write_config(args.threads, "1.0e-05")
    print(
        f"[pfmsr] run={RUN} scope scale={SCOPE_SCALE:.4f} bank start={bank_real:.1f} Mt (real)",
        flush=True,
    )

    while not state["converged"] and state["iteration"] < MAX_ITERATIONS:
        k = state["iteration"] + 1
        supply_real = {p: state["supply_real"][str(p)] for p in HORIZONS}
        print(
            f"[pfmsr] iteration {k}: supply (real Mt/yr) { {p: round(s, 1) for p, s in supply_real.items()} }",
            flush=True,
        )
        res = solve(loose, supply_real, bank_real, networks / f"iteration_{k:02d}.nc")
        net_real = {p: res["net_model_mt"][p] / SCOPE_SCALE for p in HORIZONS}
        msr_tnac, msr_supply, _ = msr_response(net_real)
        cum, model_tnac, errors = bank_real, {}, {}
        for p in HORIZONS:
            cum += len(period_years(p)) * (supply_real[p] - net_real[p])
            bank_model = res["bank_model_mt"][p]
            if bank_model is not None and abs(bank_model / SCOPE_SCALE - cum) > max(
                5.0, 0.01 * abs(bank_model / SCOPE_SCALE)
            ):
                raise RuntimeError(
                    f"bank mismatch in {p}: driver {cum:.1f} Mt vs model EtsBank "
                    f"{bank_model / SCOPE_SCALE:.1f} Mt (real units) - emissions accounting differs"
                )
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
                "max_gap_mt": max(abs(model_tnac[p] - msr_tnac[p]) for p in HORIZONS),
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
                str(p): (1 - r) * supply_real[p] + r * msr_supply[p] for p in HORIZONS
            }
        state_file.write_text(json.dumps(state, indent=1))

    if not state["converged"]:
        print(
            f"[pfmsr] WARNING: not converged after {MAX_ITERATIONS} iterations",
            flush=True,
        )
    if not state["final_done"] and args.skip_final:
        print(
            f"[pfmsr] done after {state['iteration']} iterations (final solve skipped); state: {state_file}",
            flush=True,
        )
        return
    if not state["final_done"]:
        supply_real = {p: state["supply_real"][str(p)] for p in HORIZONS}
        print("[pfmsr] final solve with BarConvTol 1e-5", flush=True)
        res = solve(tight, supply_real, bank_real, networks / "final.nc")
        net_real = {p: res["net_model_mt"][p] / SCOPE_SCALE for p in HORIZONS}
        msr_tnac, _, steps = msr_response(net_real)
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
        state_file.write_text(json.dumps(state, indent=1))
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
        "--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 12))
    )
    parser.add_argument(
        "--tunnel-config", default=str(Path(__file__).with_name("gurobi_tunnel.yaml"))
    )
    parser.add_argument(
        "--end-year", type=int, default=ALL_HORIZONS[-1], choices=ALL_HORIZONS[1:]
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
        "--seq-limit",
        default=None,
        help='JSON {"year": Mt/yr} overriding co2_sequestration_potential, e.g. {"2055": 450}',
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="[pfmsr] %(message)s")
    if args.no_tunnel:
        run(args)
        return
    tunnel_config = yaml.safe_load(Path(args.tunnel_config).read_text(encoding="utf-8"))
    tunnel = setup_gurobi_tunnel_and_env(tunnel_config)
    # reopen the licence tunnel before every Snakemake call if it has dropped
    run_snakemake = d.run_snakemake

    def run_snakemake_with_tunnel(*a, **k):
        ensure_tunnel(tunnel_config)
        return run_snakemake(*a, **k)

    d.run_snakemake = run_snakemake_with_tunnel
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
