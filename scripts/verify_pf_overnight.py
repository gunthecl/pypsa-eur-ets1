# SPDX-FileCopyrightText: : 2023- The PyPSA-Eur Authors
#
# SPDX-License-Identifier: MIT

"""
Test 1 of the perfect-foresight verification: one prepared sector network
solved (a) as a standard PyPSA-Eur overnight optimisation and (b) through the
perfect-foresight path (prepare_perfect_foresight with one investment period,
multi-period solve) with

    w1: years = 1, objective weight = 1  -> must reproduce (a) exactly
    w5: years = 5, objective weight = sum of the 5 discount factors of the
        period  -> same solution, objective = weight x (a)

Both use the same config (the run's generated config), solver and extra
functionality; noisy costs are switched off so the two problems are the same
up to the formulation. The ETS/MSR constraints are env-driven and stay off.

Usage:
    python scripts/verify_pf_overnight.py --year 2040 --threads 12 \
        --network resources/<run>/networks/base_s_29___2040.nc \
        --config config/<generated>.yaml --out results/verify_pf/test1_2040
"""

import argparse
import copy
import json
import logging
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pypsa
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT))
# the drivers' switch for perfect foresight under PyPSA >= 1.0 (upstream PyPSA-Eur
# refuses it); verifying that path is the point of this test
os.environ["ETS_MSR_ALLOW_PYPSA1_PERFECT"] = "1"

import prepare_perfect_foresight as ppf  # noqa: E402
import solve_network as sn  # noqa: E402

logger = logging.getLogger("verify_pf")

COMPONENTS = {
    "Generator": "p_nom",
    "Link": "p_nom",
    "Store": "e_nom",
    "StorageUnit": "p_nom",
    "Line": "s_nom",
}


def load_config(path: Path, foresight: str, threads: int) -> dict:
    config = yaml.safe_load(path.read_text())
    config["foresight"] = foresight
    opts = config["solving"]["options"]
    opts["noisy_costs"] = False
    opts["custom_extra_functionality"] = None
    options = config["solving"]["solver"]["options"]
    config["solving"]["solver_options"][options]["threads"] = threads
    return config


def solve(n: pypsa.Network, config: dict, planning_horizons: str | None) -> None:
    solving = copy.deepcopy(config["solving"])
    params = SimpleNamespace(custom_extra_functionality=None)
    # as solve_network's __main__ (the perfect path converts the lines in
    # prepare_perfect_foresight already, so this is a no-op there)
    np.random.seed(solving["options"].get("seed", 123))
    if (
        config["electricity"].get("transmission_model", "ac") == "transport"
        and not n.lines.empty
    ):
        sn.convert_lines_to_transport_links(n)
    sn.prepare_network(
        n,
        solving["options"],
        foresight=config["foresight"],
        planning_horizons=planning_horizons,
        co2_sequestration_potential=config["sector"].get(
            "co2_sequestration_potential", 200
        ),
        limit_max_growth=config["sector"].get("limit_max_growth"),
    )
    sn.solve_network(
        n,
        config=config,
        params=params,
        solving=solving,
        planning_horizons=planning_horizons,
    )


def perfect_network(
    path: Path,
    year: int,
    config: dict,
    years_w: float,
    objective_w: float,
    out_dir: Path,
) -> pypsa.Network:
    """The perfect-foresight preparation (prepare_perfect_foresight __main__) for one period."""
    # one period: concat_networks derives the year weighting from the gap to the
    # next period, which does not exist (NaN) -> skip its weighting and set both
    # weights explicitly
    weighting = ppf.get_investment_weighting
    ppf.get_investment_weighting = lambda time_weighting, r: pd.Series(
        1.0, index=time_weighting.index
    )
    try:
        n = ppf.concat_networks(
            [year], [str(path)], config["costs"]["social_discountrate"]
        )
    finally:
        ppf.get_investment_weighting = weighting
    n.investment_period_weightings.loc[year, "years"] = years_w
    n.investment_period_weightings.loc[year, "objective"] = objective_w
    ppf.adjust_lvlimit(n)
    ppf.adjust_CO2_glc(n)
    ppf.adjust_stores(n)
    if config.get("perfect_foresight", {}).get("phase_outs", True):
        ppf.set_all_phase_outs(n, [year])
    if config.get("perfect_foresight", {}).get("retrofit_gas_boilers", True):
        ppf.add_H2_boilers(n)
    ppf.set_carbon_constraints(n, co2_budget=config["co2_budget"], sector_opts="")
    ppf.update_heat_pump_efficiency(n=n, years=[year])
    ppf.reduce_capacities_perfect(n)
    # as in the pipeline (prepare_perfect_foresight writes the network, the solve
    # rule reads it): the round trip turns concat_networks' string timesteps into
    # timestamps matching the time series
    tmp = out_dir / f"_prepared_{year}_{years_w:g}.nc"
    ppf.sanitize_custom_columns(n)
    ppf.sanitize_carriers(n, config)
    n.export_to_netcdf(tmp)
    return pypsa.Network(tmp)


def strip_year(name: str) -> str:
    """Asset name without the build-year suffix the perfect path adds."""
    head, _, tail = name.rpartition("-")
    return head if head and tail.isdigit() and len(tail) == 4 else name


def capacities(n: pypsa.Network) -> pd.Series:
    out = {}
    for c, attr in COMPONENTS.items():
        df = n.static(c)
        if df.empty:
            continue
        col = f"{attr}_opt"
        s = df[col].groupby(df.index.map(strip_year)).sum()
        for k, v in s.items():
            out[(c, k)] = v
    return pd.Series(out)


def bus_prices(n: pypsa.Network) -> pd.DataFrame:
    """Snapshot-weighted mean marginal price per bus, single-index snapshots."""
    mp = n.buses_t.marginal_price
    w = n.snapshot_weightings.objective
    if isinstance(mp.index, pd.MultiIndex):
        mp = mp.droplevel(0)
        w = w.droplevel(0)
    return mp.mul(w, axis=0).sum() / w.sum()


def compare(ref: pypsa.Network, other: pypsa.Network, weight: float) -> dict:
    cap_ref, cap_oth = capacities(ref), capacities(other)
    idx = cap_ref.index.union(cap_oth.index)
    cap_ref, cap_oth = (
        cap_ref.reindex(idx, fill_value=0),
        cap_oth.reindex(idx, fill_value=0),
    )
    # zero-cost assets fixed at 1e7 MW (fix_zero_cost_capacities) and unbounded ones are no result
    finite = (
        np.isfinite(cap_ref) & np.isfinite(cap_oth) & (cap_ref < 1e6) & (cap_oth < 1e6)
    )
    cap_ref, cap_oth = cap_ref[finite], cap_oth[finite]
    diff = (cap_oth - cap_ref).abs()
    scale = cap_ref.abs().clip(lower=1.0)
    worst = (diff / scale).sort_values(ascending=False).head(10)

    # PyPSA reports multi-period marginal prices already per undiscounted year
    # (the dual divided by the period's objective weighting), so no rescaling
    pr_ref, pr_oth = bus_prices(ref), bus_prices(other)
    pr_idx = pr_ref.index.intersection(pr_oth.index)
    pr_diff = (pr_oth[pr_idx] - pr_ref[pr_idx]).abs()
    by_carrier = (
        pd.DataFrame({"ref": pr_ref[pr_idx], "other": pr_oth[pr_idx]})
        .groupby(ref.buses.carrier.reindex(pr_idx))
        .mean()
    )

    return {
        "objective_ref": float(ref.objective),
        "objective_other": float(other.objective),
        "objective_ratio": float(other.objective / ref.objective),
        "expected_ratio": weight,
        "capacity_assets": int(len(idx)),
        "capacity_max_abs_diff_mw": float(diff.max()),
        "capacity_total_ref_gw": float(cap_ref.sum() / 1e3),
        "capacity_total_other_gw": float(cap_oth.sum() / 1e3),
        "capacity_worst_rel": {
            f"{c}|{k}": round(float(v), 6) for (c, k), v in worst.items()
        },
        "capacity_worst_values": {
            f"{c}|{k}": [
                round(float(cap_ref[(c, k)]), 3),
                round(float(cap_oth[(c, k)]), 3),
            ]
            for (c, k) in worst.index
        },
        "price_max_abs_diff": float(pr_diff.max()),
        "price_by_carrier": by_carrier.round(3).to_dict("index"),
        "only_in_ref": [
            f"{c}|{k}" for c, k in cap_ref.index.difference(capacities(other).index)
        ][:20],
        "only_in_other": [
            f"{c}|{k}" for c, k in cap_oth.index.difference(capacities(ref).index)
        ][:20],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--network", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--variants", default="overnight,w1,w5")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s"
    )

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = Path(args.network)
    year = args.year
    variants = args.variants.split(",")
    r = yaml.safe_load(Path(args.config).read_text())["costs"]["social_discountrate"]
    w5 = float(sum((1 + r) ** -t for t in range(5)))

    solved = {}
    for v in variants:
        target = out / f"{v}.nc"
        if target.exists():
            solved[v] = pypsa.Network(target)
            logger.info(f"{v}: reusing {target}")
            continue
        if v == "overnight":
            config = load_config(Path(args.config), "overnight", args.threads)
            n = pypsa.Network(path)
            solve(n, config, str(year))
        else:
            config = load_config(Path(args.config), "perfect", args.threads)
            years_w, objective_w = (1.0, 1.0) if v == "w1" else (5.0, w5)
            n = perfect_network(path, year, config, years_w, objective_w, out)
            solve(n, config, None)
        n.export_to_netcdf(target)
        solved[v] = n
        logger.info(f"{v}: objective {n.objective:.6e}")

    report = {"year": year, "network": str(path), "w5": w5}
    if "overnight" in solved:
        for v, weight in [("w1", 1.0), ("w5", w5)]:
            if v in solved:
                report[f"overnight_vs_{v}"] = compare(
                    solved["overnight"], solved[v], weight
                )
    (out / "report.json").write_text(json.dumps(report, indent=1))
    for k, rep in report.items():
        if isinstance(rep, dict):
            print(
                k,
                {
                    x: rep[x]
                    for x in [
                        "objective_ratio",
                        "expected_ratio",
                        "capacity_max_abs_diff_mw",
                        "price_max_abs_diff",
                    ]
                },
            )


if __name__ == "__main__":
    main()
