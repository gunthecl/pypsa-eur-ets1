# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT

"""
Test 3 of the perfect-foresight verification: a two-period perfect-foresight
network (e.g. 2030 and 2035), composed by the workflow, with the coupling
between the periods removed:

    - assets newly built in the first period get a lifetime of one period,
      so nothing built in the first period is used in the second;
    - the transmission vintages (prepare_perfect_foresight.add_grid_vintages):
      the first period's vintage lives one period, the second period's
      vintage gets the existing grid back, and the two are no longer capped
      together (add_dc_vintage_expansion_limit);
    - stores that run through both periods start each period from their
      initial level.

The uncoupled network is solved (a) as one perfect-foresight problem and
(b) cut into its periods, each solved as a single-year overnight problem
(scripts/verify_pf_dispatch.period_network without fixing capacities). With
the discount weights W_p, the perfect-foresight objective must equal
W_1 * O_1 + W_2 * O_2 of the single-year objectives, and capacities and
prices must match per period. All solves run through the workflow's solve
rule on the shared resources of the base config.

Usage:
    python scripts/verify_pf_two_periods.py --years 2030,2035 --threads 12 \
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
from verify_pf_dispatch import DRIVER_ENV, period_network  # noqa: E402
from verify_pf_overnight import strip_year  # noqa: E402

logger = logging.getLogger("verify_pf")

SOLVE_ONLY = ["--allowed-rules", "solve_network"]


def uncouple(n: pypsa.Network, years: list[int]) -> None:
    first, last = years
    length = last - first
    for c, nom in w.NOM.items():
        if c == "Line":
            continue
        df = n.static(c)
        new = df[f"{nom}_extendable"] & (df.build_year == first)
        df.loc[new, "lifetime"] = length
        logger.info(
            f"uncouple: {int(new.sum())} {c}s built in {first} live {length} years"
        )
    # transmission vintages: the later one gets the first one's existing grid
    # and a name outside the vintage pattern, so the vintage cap leaves the
    # two alone ("-reversed" stays in the name for the bidirectional tie)
    dc = n.links[n.links.carrier == "DC"]
    later = dc.index[dc.index.str.endswith(f"-{last}")]
    earlier = later.str.replace(rf"-{last}$", f"-{first}", regex=True)
    found = earlier.isin(dc.index)
    for col in ["p_nom", "p_nom_min"]:
        n.links.loc[later[found], col] = dc.loc[earlier[found], col].values
    dc_first = dc.index[dc.index.str.endswith(f"-{first}")]
    n.links.loc[dc_first, "lifetime"] = length
    rename = {k: k.removesuffix(f"-{last}") + f"-uncoupled{last}" for k in later}
    n.links.rename(index=rename, inplace=True)
    for attr, df in n.links_t.items():
        n.links_t[attr] = df.rename(columns=rename)
    logger.info(
        f"uncouple: {int(found.sum())} transmission vintages of {last} get the "
        f"existing grid ({dc.loc[earlier[found], 'p_nom'].sum() / 1e3:.1f} GW)"
    )
    # stores running through both periods restart from their initial level
    through = ~n.stores.e_cyclic & ~n.stores.e_cyclic_per_period.astype(bool)
    n.stores.loc[through, "e_initial_per_period"] = True
    n.meta = dict(n.meta, verify_pf_uncoupled=True)


def total_cost(n: pypsa.Network) -> float:
    """Objective including the constant (capital cost of fixed assets)."""
    return float(n.objective + (getattr(n, "objective_constant", 0.0) or 0.0))


def active_capacities(n: pypsa.Network, period: int | None) -> pd.Series:
    out = {}
    for c, attr in w.NOM.items():
        df = n.static(c)
        if df.empty:
            continue
        if period is not None:
            df = df[w.active(df, period)]
        names = df.index.map(strip_year).str.replace(
            r"-uncoupled\d{4}$", "", regex=True
        )
        s = df[f"{attr}_opt"].groupby(names).sum()
        out.update({(c, k): x for k, x in s.items()})
    return pd.Series(out)


def period_prices(n: pypsa.Network, period: int | None) -> pd.Series:
    mp, wt = n.buses_t.marginal_price, n.snapshot_weightings.objective
    if period is not None:
        mp, wt = mp.loc[period], wt.loc[period]
    return mp.mul(wt, axis=0).sum() / wt.sum()


def compare_period(single: pypsa.Network, pf: pypsa.Network, period: int) -> dict:
    a, b = active_capacities(single, None), active_capacities(pf, period)
    idx = a.index.union(b.index)
    a, b = a.reindex(idx, fill_value=0), b.reindex(idx, fill_value=0)
    ok = np.isfinite(a) & np.isfinite(b) & (a < 1e6) & (b < 1e6)
    a, b = a[ok], b[ok]
    carrier = {
        (c, k): single.static(c).at[k, "carrier"]
        if k in single.static(c).index
        else "?"
        for c, k in a.index
    }
    t = (
        pd.DataFrame({"single": a, "perfect": b})
        .groupby([f"{c}|{carrier[(c, k)]}" for c, k in a.index])
        .sum()
        / 1e3
    )
    t["diff"] = t.perfect - t.single
    worst = t.reindex(t["diff"].abs().sort_values(ascending=False).index).head(12)
    pa, pb = period_prices(single, None), period_prices(pf, period)
    pi = pa.index.intersection(pb.index)
    pc = (
        pd.DataFrame({"single": pa[pi], "perfect": pb[pi]})
        .groupby(single.buses.carrier.reindex(pi))
        .mean()
    )
    return {
        "capacity_total_gw": [float(a.sum() / 1e3), float(b.sum() / 1e3)],
        "capacity_abs_diff_gw": float((b - a).abs().sum() / 1e3),
        "capacity_by_carrier_worst_gw": worst.round(3).to_dict("index"),
        "price_by_bus_carrier": pc.round(3).to_dict("index"),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--years", required=True)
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
    years = [int(y) for y in args.years.split(",")]
    configfiles = [Path(f).resolve() for f in args.configfile]
    config = w.load_config(configfiles)
    base = config["run"]["name"]
    options = config["solving"]["solver"]["options"]
    tag = f"{base}_verify_pf_test3_{years[0]}_{years[1]}"
    out = REPO_ROOT / "results" / tag
    env = w.base_env()
    for k in DRIVER_ENV + ["ETS_CAP_MT"]:
        env.pop(k, None)

    def overlay(run: str, foresight: str, horizons: list[int]) -> Path:
        return w.write_overlay(
            out / f"{run.removeprefix(tag) or 'perfect'}.yaml",
            {
                "run": {
                    "name": run,
                    "shared_resources": {
                        "policy": base,
                        "exclude": ["networks/composed"],
                    },
                },
                "foresight": foresight,
                "planning_horizons": horizons,
                "solving": {
                    "options": {"noisy_costs": False},
                    "solver_options": {options: {"threads": args.threads}},
                },
            },
        )

    # (a) the uncoupled perfect-foresight network
    pf_overlay = overlay(tag, "perfect", years)
    composed = REPO_ROOT / "resources" / tag / "networks" / f"composed_{years[1]}.nc"
    w.run_snakemake(
        [*configfiles, pf_overlay], composed, env, args.threads, rebuild=False
    )
    n = pypsa.Network(str(composed))
    if not n.meta.get("verify_pf_uncoupled"):
        uncouple(n, years)
        n.export_to_netcdf(str(composed))
    pf_target = REPO_ROOT / "results" / tag / "networks" / f"solved_{years[1]}.nc"
    w.run_snakemake(
        [*configfiles, pf_overlay],
        pf_target,
        env,
        args.threads,
        rebuild=False,
        extra_args=SOLVE_ONLY,
    )
    pf = pypsa.Network(str(pf_target))

    # (b) each period as a single-year problem
    single = {}
    for year in years:
        run = f"{tag}_single{year}"
        m = period_network(n, year, fix_capacities=False)
        path = REPO_ROOT / "resources" / run / "networks" / f"composed_{year}.nc"
        target = REPO_ROOT / "results" / run / "networks" / f"solved_{year}.nc"
        if not target.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            m.export_to_netcdf(str(path))
        w.run_snakemake(
            [*configfiles, overlay(run, "overnight", [year])],
            target,
            env,
            args.threads,
            rebuild=False,
            extra_args=SOLVE_ONLY,
        )
        single[year] = pypsa.Network(str(target))
        logger.info(f"single {year}: total cost {total_cost(single[year]):.6e}")

    wt = pf.investment_period_weightings
    expected = sum(float(wt.objective[y]) * total_cost(single[y]) for y in years)
    report = {
        "years": years,
        "weights": {
            str(y): {"years": float(wt.years[y]), "objective": float(wt.objective[y])}
            for y in years
        },
        "objective_single": {str(y): total_cost(single[y]) for y in years},
        "objective_perfect": total_cost(pf),
        "objective_expected": expected,
        "objective_rel_diff": total_cost(pf) / expected - 1,
        "periods": {str(y): compare_period(single[y], pf, y) for y in years},
    }
    w.dump_json(out / "report.json", report)
    print(
        {
            k: report[k]
            for k in [
                "weights",
                "objective_single",
                "objective_perfect",
                "objective_expected",
                "objective_rel_diff",
            ]
        },
        flush=True,
    )
    for y, r in report["periods"].items():
        print(
            y,
            "capacity GW (single, perfect):",
            [round(x, 1) for x in r["capacity_total_gw"]],
            "abs diff",
            round(r["capacity_abs_diff_gw"], 2),
            flush=True,
        )


if __name__ == "__main__":
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    main()
