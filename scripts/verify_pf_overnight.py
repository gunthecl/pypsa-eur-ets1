# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT

"""
Test 1 of the perfect-foresight verification: one planning horizon solved
(a) as a myopic single-horizon run and (b) as a perfect-foresight run with
this one investment period. Both compose the horizon from the existing
capacities on the shared resources of the base config; (b) adds the
perfect-foresight preparation (prepare_perfect_foresight, multi-period
snapshots, solve). With one period the weightings are 1, so (b) must reproduce
(a): objective, capacities and prices.

Noisy costs are switched off so the two problems are the same up to the
formulation. The ETS/MSR constraints are env-driven and stay off.

Usage:
    python scripts/verify_pf_overnight.py --year 2030 --threads 12 \
        [--configfile config/config.ets_eur28.yaml <overlay>]
"""

import argparse
import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pypsa

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import ets_workflow as w  # noqa: E402
from run_rolling_msr import DEFAULT_CONFIG  # noqa: E402
from verify_pf_dispatch import DRIVER_ENV  # noqa: E402

logger = logging.getLogger("verify_pf")


def strip_year(name: str) -> str:
    """Asset name without the build-year suffix the perfect path adds."""
    head, _, tail = name.rpartition("-")
    return head if head and tail.isdigit() and len(tail) == 4 else name


def capacities(n: pypsa.Network) -> pd.Series:
    out = {}
    for c, attr in w.NOM.items():
        df = n.static(c)
        if df.empty:
            continue
        s = df[f"{attr}_opt"].groupby(df.index.map(strip_year)).sum()
        for k, v in s.items():
            out[(c, k)] = v
    return pd.Series(out)


def bus_prices(n: pypsa.Network) -> pd.Series:
    """Snapshot-weighted mean marginal price per bus, single-index snapshots."""
    mp = n.buses_t.marginal_price
    wt = n.snapshot_weightings.objective
    if isinstance(mp.index, pd.MultiIndex):
        mp = mp.droplevel(0)
        wt = wt.droplevel(0)
    return mp.mul(wt, axis=0).sum() / wt.sum()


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
    parser.add_argument(
        "--configfile",
        nargs="+",
        default=[str(DEFAULT_CONFIG)],
        help="base config files (run.name = shared resources)",
    )
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s"
    )
    configfiles = [Path(f).resolve() for f in args.configfile]
    config = w.load_config(configfiles)
    base = config["run"]["name"]
    options = config["solving"]["solver"]["options"]
    out = REPO_ROOT / "results" / f"{base}_verify_pf_test1_{args.year}"

    env = w.base_env()
    for k in DRIVER_ENV + ["ETS_CAP_MT"]:
        env.pop(k, None)

    solved = {}
    for foresight in ("myopic", "perfect"):
        run = f"{base}_verify_pf_test1_{args.year}_{foresight}"
        overlay = w.write_overlay(
            out / f"{foresight}.yaml",
            {
                "run": {
                    "name": run,
                    "shared_resources": {
                        "policy": base,
                        "exclude": ["networks/composed"],
                    },
                },
                "foresight": foresight,
                "planning_horizons": [args.year],
                "solving": {
                    "options": {"noisy_costs": False},
                    "solver_options": {options: {"threads": args.threads}},
                },
            },
        )
        target = REPO_ROOT / "results" / run / "networks" / f"solved_{args.year}.nc"
        w.run_snakemake(
            [*configfiles, overlay], target, env, cores=args.threads, rebuild=False
        )
        solved[foresight] = pypsa.Network(str(target))
        logger.info(f"{foresight}: objective {solved[foresight].objective:.6e}")

    report = {
        "year": args.year,
        "myopic_vs_perfect": compare(solved["myopic"], solved["perfect"], 1.0),
    }
    w.dump_json(out / "report.json", report)
    rep = report["myopic_vs_perfect"]
    print(
        {
            x: rep[x]
            for x in [
                "objective_ratio",
                "expected_ratio",
                "capacity_max_abs_diff_mw",
                "price_max_abs_diff",
            ]
        },
        flush=True,
    )
    print("worst capacities:", rep["capacity_worst_values"], flush=True)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    main()
