# SPDX-FileCopyrightText: : 2023- The PyPSA-Eur Authors
#
# SPDX-License-Identifier: MIT
"""
Rolling-window optimisation (two periods per window) with allowance banking
(TNAC) and the Market Stability Reserve (see msr_simulation.py).

Windows and fixing as in run_rolling_window_fixed25.py: window (P1, P2) is a
two-period perfect-foresight solve, then P1's investments are fixed and the
window moves on by one period. Within a window:

1. Supply guess per period (annual, real units): the real EU ETS1 cap
   averaged over the period's years.
2. The window is solved with a cumulative allowance bank instead of caps
   (ETS_TNAC_WINDOW -> TnacBalance in custom_extra_functionality.py): it starts
   at the committed TNAC from the previous window and must stay >= 0 at the end
   of both periods. Emissions are net of credited carbon removals.
3. The MSR simulation (msr_simulation.py, current EU law) runs again from
   history (end-2025) through the window's last year, with the committed net
   emissions of earlier windows and this window's net emissions, and returns
   the allowances actually auctioned/allocated and the TNAC.
4. New supply guess per period = the MSR's mean annual supply over that period,
   undamped unless the change stops shrinking (then halved). Converged when
   the simulated TNAC changes by less than 0.003 GtC (11 Mt) between two
   iterations and the model's bank agrees with the MSR TNAC (see the
   tolerances below), at the end of both periods.
5. Commit: P1's investments are fixed, P1's net emissions join the MSR
   history, and the model's own bank at the end of P1 is the next window's
   starting bank.

Units: the MSR simulation runs in real EU ETS1 units; model quantities are
converted with SCOPE_SCALE (the model's share of real ETS1 emissions, ~76 %,
see run_msr_myopic_fixed25.py): emissions enter the MSR divided by it, supply
and the starting bank leave it multiplied by it.

Periods (centred): a period's representative year t stands for
t-2..t+2 (2030 -> 2028-2032), so the period's mean real cap is the cap of t.
Years up to the last published TNAC (end-2025) are history: the 2025 period
only covers 2026-2027 in the ETS balance, its discount weight and the price
conversion (PF_PERIOD_YEARS, see solve_network.apply_period_years), and the
bank starts at the published end-2025 TNAC with the published 2025 MSR intake
decision (2/3 of it is withheld in 2026).

Run from the repo root inside the pixi environment:

    pixi run python scripts/run_rolling_msr_fixed25.py --resolution 730seg

Resumable: after each committed window the handed-on bank, the committed net
emissions by year, the summary and the
yearly rows are stored in results/<run>/rolling_msr_progress.json; a new start
skips the committed windows (--fresh starts over).
"""

import argparse
import csv
import json
import os
import re
import shutil
import sys
from pathlib import Path

import pypsa

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "data"))

import msr_simulation as msr  # noqa: E402
import run_myopia_vs_perfect_eu27 as base  # noqa: E402
import run_myopia_vs_perfect_eu27_frozen25 as d  # noqa: E402
import run_rolling_window_fixed25 as rw  # noqa: E402
from run_msr_myopic_fixed25 import SCOPE_SCALE  # noqa: E402

# policy cap on credited carbon removals, real EU ETS Mt/yr per period
# (anchors {year: Mt/yr}, linear in between, flat outside): 50 until 2045, then
# up to 100 in 2060; credits count from the first period with
# zero cap (2040)
CREDIT_MAX_REAL_MT = {2045: 50.0, 2060: 100.0}
CREDIT_TAG = "_cr50to100"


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


def credit_max_env(horizons) -> str:
    """ETS_CREDIT_MAX_MT: per-period credit cap in model units (JSON)."""
    return json.dumps({str(p): SCOPE_SCALE * credit_max_real_mt(p) for p in horizons})


def credit_env(horizons) -> dict[str, str]:
    """
    Environment for crediting carbon removals against the ETS cap: from the
    first period in which the real cap is 0, up to the credit cap of each period.
    """
    return {
        "ETS_CREDIT_REMOVALS": "1",
        "ETS_CREDIT_REMOVALS_FROM_YEAR": str(
            min(y for y in horizons if msr.eu_ets_cap_mt(y) <= 0.0)
        ),
        "ETS_CREDIT_MAX_MT": credit_max_env(horizons),  # model units, per period
    }


# centred periods (earlier runs: rolling_msr, forward periods); _cr<N>: credit cap
# _cov: ETS coverage revision (process emissions + steam cracker process share in
# ETS_CO2_PORTS, SCOPE_SCALE from EEA activity data without refining/coke)
# _crk: cracker furnace CC (HVC process emissions bus) + steel BOF CC cost fix
# _tg: grid = existing in 2025, then TYNDP/NEP projects (GRID_PATH_FILE)
# _lh: handover of the model's bank - the next window starts from it, the MSR is
# simulated again from history each iteration, TNAC-change convergence criterion
# _li: annual emissions interpolated linearly within each period for the MSR
# _dc: damping when a window does not settle, committed only when both tests pass
SUFFIX = "rolling_msrc" + CREDIT_TAG + "_cov_crk_tg_lh_li_dc"
LAST_HISTORIC_YEAR = max(msr.PUBLISHED_TNAC_MT)  # end-2025 TNAC is published
rw.SOURCE_TAG = "2060_tyndp"  # base variant: TYNDP 2026 commodity prices (data/custom_costs_tyndp.csv)
# A window converges when BOTH hold at the end of both periods:
# - the simulated TNAC changes by less than 0.003 GtC
#   (= 11 Mt CO2) between two iterations (scaled by the step, see below);
# - model and MSR agree: |model TNAC - MSR TNAC - inherited gap| <= 5 % x
#   max(MSR TNAC, 50 Mt), both without the floor at zero, so a deficit the MSR
#   floor hides still counts; the inherited gap is the one handed on by an
#   earlier unconverged window (zero otherwise)
TNAC_ITERATION_TOL_MT = 0.003 * 1000 * 44 / 12
CONSISTENCY_TOLERANCE = 0.05
TNAC_REF_FLOOR_MT = 50.0
MAX_ITERATIONS = 10
# weight of the MSR supply in the updated guess: undamped (1), halved
# (down to MIN_RELAXATION) when the TNAC change does not shrink - the window then
# oscillates or drifts (e.g. TNAC in the 833-1096 Mt band, where intake = TNAC -
# 833 feeds back one to one); damping cannot fake convergence because the
# consistency test must hold too
SUPPLY_RELAXATION = 1.0
MIN_RELAXATION = 0.25


# --fixed-price-2025: periods with a fixed allowance price instead of the bank
# balance (for history-near years); the bank then starts after them from
# the MSR TNAC of their last year. First guess of their net emissions (real Mt/yr):
FIXED_PRICE: dict[int, float] = {}
FIXED_PRICE_FIRST_GUESS_MT = 1200.0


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


def solve_window(
    cfg: Path,
    results: Path,
    years: tuple[int, int],
    bank_real: float,
    supply_real: dict[int, float],
) -> dict:
    env = d.base_env()
    env["ETS_MSR_ALLOW_PYPSA1_PERFECT"] = "1"
    env["PYPSA_SKIP_IIS"] = "1"  # infeasible window: fail at once, no IIS
    env["GRID_PATH_IDLE_FIX"] = (
        "1"  # no capacity for links not yet active in the window
    )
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
    target = results / f"base_s_{rw.CLUSTERS}___brownfield_all_years.nc"
    d.run_snakemake(str(cfg), env, target)
    w = pypsa.Network(str(target))
    gross = base.measure_ets_emissions_by_period_mt(w)
    total = base.measure_atmosphere_emissions_by_period_mt(w)
    credit = w.meta.get("ets_removal_credit_mt", {})
    net_model = {y: gross[y] - credit.get(f"EtsRemovalCredit-{y}", 0.0) for y in years}
    out = {
        "net_model_mt": net_model,
        "gross_model_mt": {y: gross[y] for y in years},
        # everything outside the ETS (all non-EU emissions included), and its
        # cap's price where NON_ETS_CAP_MT is set
        "non_ets_model_mt": {y: total[y] - net_model[y] for y in years},
        "non_ets_price_eur_per_t": {
            y: w.meta.get("non_ets_price_eur_per_t_by_year", {}).get(str(y))
            for y in years
        },
        "price_eur_per_t": {
            y: w.meta.get("ets_tnac_price_eur_per_t_by_year", {}).get(str(y))
            for y in years
        },
        "bank_model_mt": {
            y: w.meta.get("ets_bank_mt_by_year", {}).get(str(y)) for y in years
        },
    }
    del w
    return out


def patch_sequestration(
    lines: list[str], limits: dict[int, float], start: int = 0, end: int | None = None
) -> None:
    """
    Override co2_sequestration_potential for some years (Mt/yr) in the first
    such mapping in lines[start:end] (YAML text, edited in place).
    """
    key = re.compile(r"^(\s+)co2_sequestration_potential:\s*$")
    for i in range(start, len(lines) if end is None else end):
        m = key.match(lines[i])
        if m:
            indent, j, values = m.group(1) + "  ", i + 1, {}
            while j < len(lines) and re.match(rf"^{indent}\d{{4}}:", lines[j]):
                year, value = lines[j].split(":", 1)
                values[int(year)] = value.strip()
                j += 1
            values.update({y: f"{v:g}" for y, v in limits.items()})
            lines[i + 1 : j] = [
                f"{indent}{y}: {v}\n" for y, v in sorted(values.items())
            ]
            return
    raise ValueError("co2_sequestration_potential not found")


def patch_scenario_sequestration(
    scenarios_file: Path, block: str, limits: dict[int, float]
) -> None:
    """patch_sequestration for one top-level block of the scenarios file."""
    lines = scenarios_file.read_text(encoding="utf-8").splitlines(keepends=True)
    start = next(i for i, line in enumerate(lines) if line.rstrip() == f"{block}:")
    end = next(
        (i for i in range(start + 1, len(lines)) if re.match(r"^\S", lines[i])),
        len(lines),
    )
    patch_sequestration(lines, limits, start, end)
    scenarios_file.write_text("".join(lines), encoding="utf-8")


def set_sequestration_limits(
    run: str, resolution: str, suffix: str, limits: dict[int, float]
) -> None:
    """
    Override co2_sequestration_potential for some years (Mt/yr) in the run's
    scenario block and generated configs (the block overrides the configs).
    """
    patch_scenario_sequestration(rw.SCENARIOS_FILE, run, limits)
    for kind in ("myopic", "perfect"):
        path = rw.config_path(resolution, kind, suffix)
        lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
        patch_sequestration(lines, limits)
        path.write_text("".join(lines), encoding="utf-8")
    print(
        f"[rolling-msr] CO2 sequestration limits overridden: {limits} Mt/yr", flush=True
    )


def resume_from(source_run: str, run: str, n_windows: int) -> None:
    """
    Take over the first n committed windows of another run (networks and
    progress) so this run continues from there with its own settings.
    """
    src, dst = REPO_ROOT / "results" / source_run, REPO_ROOT / "results" / run
    progress = json.loads((src / "rolling_msr_progress.json").read_text())
    keep = progress["committed_windows"][:n_windows]
    windows = [tuple(int(y) for y in w.split("-")) for w in keep]
    (dst / "networks").mkdir(parents=True, exist_ok=True)
    for y1, y2 in windows:
        for name in (f"window_{y1}_{y2}.nc", f"base_s_{rw.CLUSTERS}___{y1}.nc"):
            shutil.copy2(src / "networks" / name, dst / "networks" / name)
    years = {y for y1, _ in windows for y in period_years(y1)}
    summary = {k: v for k, v in progress["summary"].items() if k in keep}
    last_y1 = windows[-1][0]
    bank_real = summary[keep[-1]]["bank_model_mt"][str(last_y1)] / SCOPE_SCALE
    (dst / "rolling_msr_progress.json").write_text(
        json.dumps(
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
            indent=1,
        )
    )
    print(
        f"[rolling-msr] took over windows {keep} from {source_run}; bank {bank_real:.1f} Mt (real)",
        flush=True,
    )


def main() -> None:
    global SUFFIX
    parser = argparse.ArgumentParser()
    parser.add_argument("--resolution", default="730seg")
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
    parser.add_argument(
        "--fresh", action="store_true", help="ignore stored progress and start at 2025"
    )
    parser.add_argument(
        "--tag", default="", help="appended to the run name, e.g. _seq450"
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
        "--fixed-price-2025",
        type=float,
        default=None,
        help="fixed allowance price (EUR/t) for the 2025 period instead of the bank (test _p25)",
    )
    parser.add_argument(
        "--source-tag",
        default=None,
        help="base run variant instead of 2060_tyndp, e.g. 2060_tyndp_eur34 (34 countries; "
        "run with ETS_CLUSTERS=39)",
    )
    parser.add_argument(
        "--non-ets-reduction",
        type=float,
        default=None,
        help="cap on all emissions outside the ETS, falling linearly from the 2025 level "
        "(myopic 2025 optimum of the base run) by this fraction until 2050, then flat",
    )
    parser.add_argument(
        "--grid-path",
        default=None,
        help="transmission path CSV instead of the default (e.g. data/grid_path_tyndp_29_plus10.csv)",
    )
    args = parser.parse_args()
    SUFFIX += args.tag
    if args.fixed_price_2025 is not None:
        FIXED_PRICE[rw.HORIZONS[0]] = args.fixed_price_2025
    if args.grid_path:
        d.GRID_PATH_FILE = args.grid_path
    if args.source_tag:
        rw.SOURCE_TAG = args.source_tag

    os.environ["ETS_SPARSE_EMISSIONS"] = "1"
    os.environ.update(credit_env(rw.HORIZONS))
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")

    run = rw.setup_run(args.resolution, SUFFIX)
    results = REPO_ROOT / "results" / run / "networks"
    resources = REPO_ROOT / "resources" / run / "networks"
    # EU share of the EU-level ETS links (only used when non-EU countries are modelled)
    os.environ["ETS_EU_LEVEL_SHARE"] = json.dumps(
        d.eu_level_shares(resources.parent, rw.HORIZONS)
    )
    if args.non_ets_reduction is not None:
        source = (
            f"pathway_myopia_vs_perfect_eu27_fixed25_{args.resolution}_{rw.SOURCE_TAG}"
        )
        reference = json.loads(
            (REPO_ROOT / "results" / source / "emissions_2025.json").read_text()
        )["non_ets_mt"]
        caps = {
            str(y): reference * (1 - args.non_ets_reduction * min(y - 2025, 25) / 25)
            for y in rw.HORIZONS
            if y > 2025
        }
        os.environ["NON_ETS_CAP_MT"] = json.dumps(caps)
        print(
            f"[rolling-msr] non-ETS cap (Mt/yr, 2025 level {reference:.1f}): "
            f"{ {y: round(c, 1) for y, c in caps.items()} }",
            flush=True,
        )
    myopic_config = str(rw.config_path(args.resolution, "myopic", SUFFIX))
    out_csv = REPO_ROOT / "results" / run / "msr_state.csv"
    summary_path = REPO_ROOT / "results" / run / "rolling_msr_summary.json"
    progress_path = REPO_ROOT / "results" / run / "rolling_msr_progress.json"
    print(f"[rolling-msr] run={run} scope scale={SCOPE_SCALE:.4f}", flush=True)
    if args.seq_limit:
        set_sequestration_limits(
            run,
            args.resolution,
            SUFFIX,
            {int(y): float(v) for y, v in json.loads(args.seq_limit).items()},
        )
    if args.resume_from and not progress_path.exists():
        source = run[: -len(SUFFIX)] + args.resume_from
        resume_from(source, run, args.resume_windows)
    if args.threads is not None:
        perfect_config = rw.config_path(args.resolution, "perfect", SUFFIX)
        # threads only in the solver option set that is actually used
        text = perfect_config.read_text(encoding="utf-8")
        active = re.search(r"\n  solver:\n    name: gurobi\n    options: (\S+)\n", text)
        if active is None:
            raise ValueError(f"active gurobi option set not found in {perfect_config}")
        block = re.search(
            rf"\n    {re.escape(active.group(1))}:\n((?:      .*\n)+)", text
        )
        if block is None:
            raise ValueError(
                f"option set {active.group(1)} not found in {perfect_config}"
            )
        body, count = re.subn(
            r"(      threads: )\d+", rf"\g<1>{args.threads}", block.group(1), count=1
        )
        if count != 1:
            raise ValueError(
                f"solver threads not found in option set {active.group(1)} of {perfect_config}"
            )
        perfect_config.write_text(
            text[: block.start(1)] + body + text[block.end(1) :], encoding="utf-8"
        )

    # the next window starts from the model's own bank at the end of the
    # committed period, and in every iteration the MSR is simulated again from
    # history (end-2025) over all committed years and the window's years
    seed = msr.seed_state_from_published_tnac(LAST_HISTORIC_YEAR)
    bank_real = seed.tnac_mt
    committed_net = {}  # calendar year -> committed net ETS emissions (real Mt/yr)
    rows, summary, committed_windows = [], {}, []
    if progress_path.exists() and not args.fresh:
        progress = json.loads(progress_path.read_text())
        if "committed_net_by_year" not in progress:
            raise ValueError(
                f"{progress_path} comes from the old handover (MSR TNAC); start with --fresh"
            )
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

    for y1, y2 in rw.WINDOWS[: args.max_windows]:
        if f"{y1}-{y2}" in committed_windows:
            continue
        if y1 > rw.HORIZONS[0]:
            d.run_snakemake(
                myopic_config,
                d.base_env(),
                resources / f"base_s_{rw.CLUSTERS}___{y1}_brownfield.nc",
            )
        cfg = rw.window_config(args.resolution, (y1, y2), SUFFIX)
        (resources / f"base_s_{rw.CLUSTERS}___brownfield_all_years.nc").unlink(
            missing_ok=True
        )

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
            f"{rw.HORIZONS[rw.HORIZONS.index(y1) - 1]}-{y1}"
            if y1 > rw.HORIZONS[0]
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
        relaxation, previous_change, previous_msr_tnac = (
            SUPPLY_RELAXATION,
            float("inf"),
            None,
        )
        step = 1.0  # relaxation of the update that produced this iteration's supply

        for iteration in range(1, MAX_ITERATIONS + 1):
            print(
                f"[rolling-msr] window {y1}-{y2} iter {iteration}: bank={bank_real:.1f} "
                f"supply={ {p: round(s, 1) for p, s in supply_real.items()} } (real Mt/yr)",
                flush=True,
            )
            res = solve_window(
                cfg, results, (y1, y2), tnac_guess if priced else bank_real, supply_real
            )
            if priced:
                res["price_eur_per_t"][y1] = FIXED_PRICE[y1]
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
            # with a damped update (step < 1)
            # the TNAC moves only by that fraction, so the change is scaled back
            # up - otherwise a small step would look like convergence
            raw_change = (
                max(abs(msr_tnac[p] - previous_msr_tnac[p]) for p in (y1, y2))
                if previous_msr_tnac is not None
                else float("inf")
            )
            change = raw_change / step
            print(
                f"[rolling-msr] window {y1}-{y2} iter {iteration}: net={ {p: round(v, 1) for p, v in net_real.items()} } "
                f"price={res['price_eur_per_t']} model_tnac={ {p: round(v, 1) for p, v in model_tnac.items()} } "
                f"msr_tnac={ {p: round(v, 1) for p, v in msr_tnac.items()} } "
                f"model-msr={ {p: round(model_tnac[p] - msr_tnac[p], 1) for p in (y1, y2)} } "
                f"unfloored model-msr={ {p: round(model_raw[p] - msr_raw[p], 1) for p in (y1, y2)} } "
                f"inherited={inherited:.1f} msr_tnac_change={raw_change:.1f} Mt (/step {step:g} = {change:.1f})",
                flush=True,
            )
            consistent = all(
                abs(model_raw[p] - msr_raw[p] - inherited)
                <= CONSISTENCY_TOLERANCE * max(abs(msr_raw[p]), TNAC_REF_FLOOR_MT)
                for p in (y1, y2)
            )
            if change <= TNAC_ITERATION_TOL_MT and consistent:
                break
            if (
                previous_msr_tnac is not None and change >= previous_change
            ):  # not settling: smaller step
                relaxation = max(MIN_RELAXATION, relaxation / 2)
            previous_change, previous_msr_tnac = change, msr_tnac
            supply_real = {
                p: (1 - relaxation) * supply_real[p] + relaxation * msr_supply[p]
                for p in (y1, y2)
            }
            if priced:
                tnac_guess = (1 - relaxation) * tnac_guess + relaxation * msr_tnac[y1]
            step = relaxation
        else:
            print(
                f"[rolling-msr] WARNING: window {y1}-{y2} not converged after {MAX_ITERATIONS} iterations",
                flush=True,
            )

        target = results / f"base_s_{rw.CLUSTERS}___brownfield_all_years.nc"
        window_nc = results / f"window_{y1}_{y2}.nc"
        shutil.move(target, window_nc)
        summary[f"{y1}-{y2}"] = {
            "iterations": iteration,
            **{k: {str(p): v for p, v in res[k].items()} for k in res},
            "supply_real_mt": {str(p): v for p, v in supply_real.items()},
            "msr_tnac_real_mt": {str(p): v for p, v in msr_tnac.items()},
            "model_tnac_real_mt": {str(p): v for p, v in model_tnac.items()},
        }
        summary_path.write_text(json.dumps(summary, indent=1))

        # commit P1 (and, in the last window, P2 as well): its net emissions enter
        # every later MSR simulation, its model bank is the next window's start
        committed = (y1, y2) if (y1, y2) == rw.WINDOWS[-1] else (y1,)
        n_commit = sum(len(years[p]) for p in committed)
        for step, year in zip(steps[:n_commit], window_years[:n_commit]):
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
                    "auctioned_real_mt": step.auctioned_mt,
                    "intake_real_mt": step.intake_mt,
                    "outtake_real_mt": step.outtake_mt,
                    "cancellation_real_mt": step.cancellation_mt,
                    "intake_decision_real_mt": step.state.decision_mt,
                    "tnac_real_mt": step.state.tnac_mt,
                    "msr_stock_real_mt": step.state.msr_stock_mt,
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

        rw.fix_first_period(
            window_nc,
            resources / f"base_s_{rw.CLUSTERS}___{y1}_brownfield.nc",
            y1,
            results / f"base_s_{rw.CLUSTERS}___{y1}.nc",
        )
        committed_windows.append(f"{y1}-{y2}")
        progress_path.write_text(
            json.dumps(
                {
                    "committed_windows": committed_windows,
                    "bank_real": bank_real,
                    "committed_net_by_year": {
                        str(y): v for y, v in committed_net.items()
                    },
                    "rows": rows,
                    "summary": summary,
                },
                indent=1,
            )
        )
        print(
            f"[rolling-msr] window {y1}-{y2} committed after {iteration} iterations; end of {years[y1][-1]}: "
            f"model bank {bank_real:.1f} Mt (handed on), MSR TNAC {msr_tnac[y1]:.1f} Mt (real)",
            flush=True,
        )

    print(f"[rolling-msr] done: {out_csv}, {summary_path}", flush=True)


if __name__ == "__main__":
    main()
