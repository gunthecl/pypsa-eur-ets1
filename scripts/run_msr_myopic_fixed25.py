# SPDX-FileCopyrightText: : 2023- The PyPSA-Eur Authors
#
# SPDX-License-Identifier: MIT
"""
Myopic 2025-2060 pathway coupled to the EU ETS Market Stability Reserve,
on the setup of the myopia-vs-perfect comparison
(pathway_myopia_vs_perfect_eu27_fixed25_<resolution>_2060).

Outer loop: per
horizon, guess the allowance supply, solve, run the MSR simulation over the
horizon's span, and correct the guess until the TNAC implied by the solve
matches the MSR simulation's TNAC at the horizon year within 5 %. Differences:

- Scope scaling: msr_simulation.py works with the real EU ETS1 cap, TNAC, MSR
  stock and thresholds (all EU-wide, absolute Mt). The model covers power, CHP
  and industry in the modelled countries, i.e. SCOPE_SCALE (about 76 %) of real ETS1
  emissions (see below). The MSR simulation runs in real units and model
  quantities are converted at the interface: emissions enter the MSR divided
  by SCOPE_SCALE, supply leaves it multiplied by it. This is equivalent to
  scaling cap, TNAC, MSR stock and thresholds by SCOPE_SCALE.
- 2025: fleet fixed at the myopic optimum (as in the comparison runs); solved
  once, the MSR starts from the real published TNAC/MSR stock at end of 2025.
- From 2040 the real cap is 0: carbon removals (DAC/BECCS, sequestered) are
  credited against the cap (ETS_CREDIT_REMOVALS), and surrendered allowances
  are net emissions (gross minus credited removals).

Run from the repo root inside the pixi environment:

    pixi run python scripts/run_msr_myopic_fixed25.py --resolution 730seg
"""

import argparse
import copy
import csv
import os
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

HORIZONS = list(range(2025, 2061, 5))
CLUSTERS = base.CLUSTERS

# Share of real EU ETS1 emissions covered by the model, 2024 verified emissions
# by main activity (EEA, "EU ETS data from EUTL", verified emissions 2005-2025,
# via the datahub.io mirror datasets/eu-emissions-trading-system; read 2026-10-22,
# Norway 2026-10-31):
#   stationary installations (20-99), all ETS countries (EU27, IS, LI, NO): 1033.50 Mt
#   stationary installations in the modelled ETS countries: 1004.02 Mt (EU27
#     without CY, MT) + 20.45 Mt (NO)
#   not represented in the model, modelled ETS countries: refining of mineral
#     oil (21) 102.77 + 1.62 Mt (NO), production of coke (22) 4.90 Mt, and in
#     Norway combustion of fuels (20) 10.94 Mt, almost entirely offshore oil and
#     gas installations and gas terminals
#   aviation (10) 62.24 Mt, maritime (50) 90.41 Mt, all ETS countries
STATIONARY_2024_MT = 1033.50
STATIONARY_MODEL_COUNTRIES_2024_MT = 1004.02 + 20.45
NOT_REPRESENTED_2024_MT = 102.77 + 1.62 + 4.90 + 10.94  # refining, coke, NO petroleum
AVIATION_2024_MT = 62.24
MARITIME_2024_MT = 90.41
SCOPE_SCALE = (STATIONARY_MODEL_COUNTRIES_2024_MT - NOT_REPRESENTED_2024_MT) / (
    STATIONARY_2024_MT + AVIATION_2024_MT + MARITIME_2024_MT
)


def scaled_real_cap_mt(year: int) -> float:
    """Real EU ETS1 cap (LRF trajectory) scaled to the model's coverage."""
    return SCOPE_SCALE * msr.eu_ets_cap_mt(year)


# model bank vs MSR TNAC within 5 % at the horizon year (a consistency test)
CONVERGENCE_TOLERANCE = 0.05
MAX_ITERATIONS = 15
TNAC_GAP_RELAXATION = 0.3  # damping of the guess correction (undamped oscillates)
TNAC_NEAR_ZERO_REF_MT = 50.0  # below this TNAC, compare absolute differences

SCENARIOS_FILE = REPO_ROOT / "config" / "scenarios_pathway_2025.yaml"


def setup_run(resolution: str) -> tuple[str, str]:
    """
    Create (once) the scenario block, generated config and resources of
    the MSR run as copies of the corresponding myopic 2025-2060 run, so the
    MSR runs never overwrite its results. Returns (run name, config path).
    """
    source = f"pathway_myopia_vs_perfect_eu27_fixed25_{resolution}_2060"
    run = f"{source}_msr"
    config = (
        REPO_ROOT
        / "config"
        / f"_myopia_vs_perfect_eu27_fixed25_{resolution}_2060_msr_myopic.generated.yaml"
    )

    scenarios = yaml.safe_load(SCENARIOS_FILE.read_text(encoding="utf-8"))
    if run not in scenarios:
        block = copy.deepcopy(scenarios[source])
        with open(SCENARIOS_FILE, "a", encoding="utf-8") as f:
            f.write(
                f"\n{run}:\n  # MSR-coupled myopic run (scripts/run_msr_myopic_fixed25.py), copy of {source}.\n"
                + "".join(
                    f"  {line}\n"
                    for line in yaml.safe_dump(block, sort_keys=False).splitlines()
                )
            )
    if not config.exists():
        source_config = (
            REPO_ROOT
            / "config"
            / f"_myopia_vs_perfect_eu27_fixed25_{resolution}_2060_myopic.generated.yaml"
        )
        text = source_config.read_text(encoding="utf-8")
        if f"  - {source}\n" not in text:
            raise ValueError(f"run name {source} not found in {source_config}")
        config.write_text(
            text.replace(f"  - {source}\n", f"  - {run}\n", 1), encoding="utf-8"
        )

    resources = REPO_ROOT / "resources" / run
    if not resources.exists():
        shutil.copytree(REPO_ROOT / "resources" / source, resources)
        # brownfield networks of later horizons depend on this run's own solves
        for f in (resources / "networks").glob(
            f"base_s_{CLUSTERS}___20*_brownfield.nc"
        ):
            if not f.name.startswith(f"base_s_{CLUSTERS}___2025_"):
                f.unlink()
    return run, str(config)


def horizon_span(horizon: int, prev_horizon: int | None) -> list[int]:
    start = prev_horizon + 1 if prev_horizon is not None else horizon
    return list(range(start, horizon + 1))


def interpolate(
    years, start_year, start_value, end_year, end_value
) -> dict[int, float]:
    if start_year is None:
        return {y: end_value for y in years}
    span = end_year - start_year
    return {
        y: start_value + (end_value - start_value) * (y - start_year) / span
        for y in years
    }


def solve_horizon(
    config: str, results_dir: Path, horizon: int, supply_model_mt: float
) -> dict:
    """
    Solve one horizon with the given supply (model units, Mt/yr) as ETS cap;
    return gross and net ETS emissions and the ETS price.
    """
    env = d.base_env()
    env["ETS_CAP_MT"] = str(max(supply_model_mt, 0.0))
    # removals count from the first horizon in which the real cap is 0
    first_zero = min(y for y in HORIZONS if msr.eu_ets_cap_mt(y) <= 0.0)
    env["ETS_CREDIT_REMOVALS"] = "1" if horizon >= first_zero else "0"
    target = results_dir / "networks" / f"base_s_{CLUSTERS}___{horizon}.nc"
    print(
        f"[msr] horizon={horizon} solve with supply {supply_model_mt:.2f} Mt/yr (model units)",
        flush=True,
    )
    d.run_snakemake(config, env, target)
    n = pypsa.Network(str(target))
    gross = base.measure_ets_emissions_flat_mt(n)
    credit = sum(n.meta.get("ets_removal_credit_mt", {}).values())
    nyears = n.snapshot_weightings.generators.sum() / 8760
    return {
        "gross_mt": gross,
        "credit_mt": credit / nyears,
        "net_mt": gross - credit / nyears,
        "price": n.meta.get("ets_cap_shadow_price_eur_per_t"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resolution", default="730seg")
    args = parser.parse_args()

    os.environ["ETS_SPARSE_EMISSIONS"] = "1"
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")

    run, config = setup_run(args.resolution)
    d.RUN_NAME = run
    d.RESULTS_DIR = REPO_ROOT / "results" / run
    d.RESOURCES_DIR = REPO_ROOT / "resources" / run
    results_dir = d.RESULTS_DIR
    results_dir.mkdir(parents=True, exist_ok=True)
    out_csv = results_dir / "msr_state.csv"
    print(f"[msr] run={run} scope scale={SCOPE_SCALE:.4f}", flush=True)

    # MSR state in REAL units, seeded with the published end-2025 values
    msr_state = msr.seed_state_from_published_tnac(2025)
    prev_prev_tnac = msr.PUBLISHED_TNAC_MT[2024]
    rows = []

    # 2025: fixed fleet, solved once with the scaled real cap
    supply_2025 = scaled_real_cap_mt(2025)
    res = solve_horizon(config, results_dir, 2025, supply_2025)
    rows.append(
        {
            "year": 2025,
            "horizon": 2025,
            "iterations": 1,
            "real_cap_mt": msr.eu_ets_cap_mt(2025),
            "supply_model_mt": supply_2025,
            **res,
            "tnac_real_mt": msr_state.tnac_mt,
            "msr_stock_real_mt": msr_state.msr_stock_mt,
        }
    )
    print(f"[msr] 2025: {res}", flush=True)
    prev_horizon, prev_net_real, prev_supply_real = (
        2025,
        res["net_mt"] / SCOPE_SCALE,
        supply_2025 / SCOPE_SCALE,
    )

    for horizon in HORIZONS[1:]:
        years = horizon_span(horizon, prev_horizon)
        real_caps = {y: msr.eu_ets_cap_mt(y) for y in years}
        guess_real = real_caps[horizon]  # seed: real cap of the horizon year

        for iteration in range(1, MAX_ITERATIONS + 1):
            res = solve_horizon(config, results_dir, horizon, SCOPE_SCALE * guess_real)
            net_real = res["net_mt"] / SCOPE_SCALE
            emissions_real = interpolate(
                years, prev_horizon, prev_net_real, horizon, net_real
            )

            steps, state, pp_tnac = [], msr_state, prev_prev_tnac
            for year in years:
                result = msr.step(
                    prev_state=state,
                    prev_prev_tnac_mt=pp_tnac,
                    cap_mt=real_caps[year],
                    emissions_mt=emissions_real[year],
                )
                steps.append(result)
                pp_tnac, state = state.tnac_mt, result.state

            msr_tnac = steps[-1].state.tnac_mt
            model_tnac = max(
                msr_state.tnac_mt + len(years) * (guess_real - net_real), 0.0
            )
            gap = model_tnac - msr_tnac
            ref = abs(msr_tnac)
            rel_error = (
                abs(gap) / ref
                if ref > TNAC_NEAR_ZERO_REF_MT
                else (0.0 if abs(gap) < TNAC_NEAR_ZERO_REF_MT else float("inf"))
            )
            print(
                f"[msr] horizon={horizon} iter={iteration} supply_real={guess_real:.1f} "
                f"net_real={net_real:.1f} price={res['price']} model_tnac={model_tnac:.1f} "
                f"msr_tnac={msr_tnac:.1f} rel_error={rel_error:.3f}",
                flush=True,
            )
            if rel_error <= CONVERGENCE_TOLERANCE:
                break
            guess_real = max(guess_real - TNAC_GAP_RELAXATION * gap / len(years), 0.0)
        else:
            print(
                f"[msr] WARNING: horizon {horizon} not converged after {MAX_ITERATIONS} iterations",
                flush=True,
            )

        supply_real = interpolate(
            years, prev_horizon, prev_supply_real, horizon, guess_real
        )
        for year, result in zip(years, steps):
            rows.append(
                {
                    "year": year,
                    "horizon": horizon,
                    "iterations": iteration,
                    "real_cap_mt": real_caps[year],
                    "supply_model_mt": SCOPE_SCALE * supply_real[year],
                    **({k: res[k] for k in res} if year == horizon else {}),
                    "emissions_real_mt": emissions_real[year],
                    "intake_real_mt": result.intake_mt,
                    "outtake_real_mt": result.outtake_mt,
                    "cancellation_real_mt": result.cancellation_mt,
                    "tnac_real_mt": result.state.tnac_mt,
                    "msr_stock_real_mt": result.state.msr_stock_mt,
                }
            )
        prev_prev_tnac = (
            steps[-2].state.tnac_mt if len(steps) > 1 else msr_state.tnac_mt
        )
        msr_state = steps[-1].state
        prev_horizon, prev_net_real, prev_supply_real = horizon, net_real, guess_real

        fields = list(dict.fromkeys(k for r in rows for k in r))
        with open(out_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    print(f"[msr] done, MSR state written to {out_csv}", flush=True)


if __name__ == "__main__":
    main()
