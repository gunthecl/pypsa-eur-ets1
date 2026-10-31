# SPDX-FileCopyrightText: : 2023- The PyPSA-Eur Authors
#
# SPDX-License-Identifier: MIT

"""
Test 3 of the perfect-foresight verification: two prepared networks (e.g. 2040
and 2045) solved (a) as two standard PyPSA-Eur overnight optimisations and
(b) as one perfect-foresight network over both periods, with the coupling
between the periods removed:

    - assets newly built in the first period get a lifetime of one period
      (5 years), so nothing built in 2040 is used in 2045;
    - the DC links (lifetime 100 in prepare_perfect_foresight, the later
      period's copies zeroed) are split the same way: the first period's copy
      lives one period and the later copy gets that year's existing grid back.

Everything else is the pipeline's perfect-foresight preparation. With
discount weights W_p, the perfect-foresight objective must then equal
W_1 * O_1 + W_2 * O_2 of the overnight objectives, and capacities and prices
must match per period.

Usage:
    python scripts/verify_pf_two_periods.py --years 2040,2045 --threads 12 \
        --networks resources/<run>/networks/base_s_29___2040.nc,resources/<run>/networks/base_s_29___2045.nc \
        --config config/<generated>.yaml --out results/verify_pf/test3_2040_2045 \
        [--reuse-overnight 2040=results/verify_pf/test1_2040/overnight.nc]
"""

import argparse
import json
import logging
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pypsa
import verify_pf_overnight as v  # noqa: E402  (sets the PyPSA>=1.0 perfect-foresight switch)
from verify_pf_overnight import ppf, sn  # noqa: E402

logger = logging.getLogger("verify_pf")

NOM = {"Generator": "p_nom", "Link": "p_nom", "Store": "e_nom", "StorageUnit": "p_nom"}


def uncouple(
    n: pypsa.Network, years: list[int], paths: list[Path], config: dict
) -> None:
    first, last = years
    length = last - first
    for c, nom in NOM.items():
        df = n.static(c)
        new = df[f"{nom}_extendable"] & (df.build_year == first)
        df.loc[new, "lifetime"] = length
        logger.info(
            f"uncouple: {int(new.sum())} {c}s built in {first} live {length} years"
        )
    # DC links: the later period's copies get that year's existing grid back
    later = pypsa.Network(paths[1])
    if (
        config["electricity"].get("transmission_model", "ac") == "transport"
        and not later.lines.empty
    ):
        sn.convert_lines_to_transport_links(later)
    dc_later = later.links[later.links.carrier == "DC"]
    copies = n.links.index[(n.links.carrier == "DC") & (n.links.build_year == last)]
    base = copies.map(v.strip_year)
    found = base.isin(dc_later.index)
    for col in ["p_nom", "p_nom_min"]:
        n.links.loc[copies[found], col] = dc_later.loc[base[found], col].values
    logger.info(
        f"uncouple: {int(found.sum())} DC links of {last} get the existing grid of {last} "
        f"({dc_later.loc[base[found], 'p_nom'].sum() / 1e3:.1f} GW), {int((~found).sum())} without a match"
    )


def perfect_network(
    paths: list[Path], years: list[int], config: dict, out_dir: Path
) -> pypsa.Network:
    """prepare_perfect_foresight __main__ for the given periods, with the periods uncoupled."""
    n = ppf.concat_networks(
        years, [str(p) for p in paths], config["costs"]["social_discountrate"]
    )
    uncouple(n, years, paths, config)
    ppf.adjust_lvlimit(n)
    ppf.adjust_CO2_glc(n)
    ppf.adjust_stores(n)
    if config.get("perfect_foresight", {}).get("phase_outs", True):
        ppf.set_all_phase_outs(n, years)
    if config.get("perfect_foresight", {}).get("retrofit_gas_boilers", True):
        ppf.add_H2_boilers(n)
    ppf.set_carbon_constraints(n, co2_budget=config["co2_budget"], sector_opts="")
    ppf.update_heat_pump_efficiency(n=n, years=years)
    ppf.reduce_capacities_perfect(n)
    tmp = out_dir / "_prepared_perfect.nc"
    ppf.sanitize_custom_columns(n)
    ppf.sanitize_carriers(n, config)
    n.export_to_netcdf(tmp)
    return pypsa.Network(tmp)


def active_capacities(n: pypsa.Network, period: int) -> pd.Series:
    out = {}
    for c, attr in {**NOM, "Line": "s_nom"}.items():
        df = n.static(c)
        if df.empty:
            continue
        if "build_year" in df and not n.investment_periods.empty:
            df = df[(df.build_year <= period) & (period < df.build_year + df.lifetime)]
        s = df[f"{attr}_opt"].groupby(df.index.map(v.strip_year)).sum()
        out.update({(c, k): x for k, x in s.items()})
    return pd.Series(out)


def period_prices(n: pypsa.Network, period: int | None) -> pd.Series:
    mp, w = n.buses_t.marginal_price, n.snapshot_weightings.objective
    if period is not None:
        mp, w = mp.loc[period], w.loc[period]
    return mp.mul(w, axis=0).sum() / w.sum()


def compare_period(over: pypsa.Network, pf: pypsa.Network, period: int) -> dict:
    a, b = active_capacities(over, period), active_capacities(pf, period)
    idx = a.index.union(b.index)
    a, b = a.reindex(idx, fill_value=0), b.reindex(idx, fill_value=0)
    ok = np.isfinite(a) & np.isfinite(b) & (a < 1e6) & (b < 1e6)
    a, b = a[ok], b[ok]
    by_carrier = {}
    for (c, k), x, y in zip(a.index, a.values, b.values):
        df = over.static(c) if k in over.static(c).index else None
        car = df.at[k, "carrier"] if df is not None else "?"
        by_carrier.setdefault(f"{c}|{car}", [0.0, 0.0])
        by_carrier[f"{c}|{car}"][0] += x
        by_carrier[f"{c}|{car}"][1] += y
    t = pd.DataFrame(by_carrier, index=["overnight", "perfect"]).T / 1e3
    t["diff"] = t.perfect - t.overnight
    worst = t.reindex(t["diff"].abs().sort_values(ascending=False).index).head(12)
    pa, pb = period_prices(over, None), period_prices(pf, period)
    pi = pa.index.intersection(pb.index)
    pc = (
        pd.DataFrame({"overnight": pa[pi], "perfect": pb[pi]})
        .groupby(over.buses.carrier.reindex(pi))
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
    parser.add_argument("--networks", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument(
        "--reuse-overnight",
        action="append",
        default=[],
        help="year=path of an overnight result solved with the same config",
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s"
    )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    years = [int(y) for y in args.years.split(",")]
    paths = [Path(p) for p in args.networks.split(",")]
    for spec in args.reuse_overnight:
        y, p = spec.split("=", 1)
        target = out / f"overnight_{y}.nc"
        if not target.exists():
            shutil.copy2(p, target)

    solved = {}
    for year, path in zip(years, paths):
        target = out / f"overnight_{year}.nc"
        if not target.exists():
            n = pypsa.Network(path)
            v.solve(
                n,
                v.load_config(Path(args.config), "overnight", args.threads),
                str(year),
            )
            n.export_to_netcdf(target)
        solved[year] = pypsa.Network(target)
        logger.info(f"overnight {year}: objective {solved[year].objective:.6e}")

    target = out / "perfect.nc"
    if not target.exists():
        config = v.load_config(Path(args.config), "perfect", args.threads)
        n = perfect_network(paths, years, config, out)
        # the DC vintage limit caps the sum of all vintages of a corridor - right
        # when links persist, but it couples the deliberately separate copies here
        dc_limit = sn.add_dc_vintage_expansion_limit
        sn.add_dc_vintage_expansion_limit = lambda n: None
        try:
            v.solve(n, config, None)
        finally:
            sn.add_dc_vintage_expansion_limit = dc_limit
        n.export_to_netcdf(target)
    pf = pypsa.Network(target)

    w = pf.investment_period_weightings
    expected = sum(float(w.objective[y]) * solved[y].objective for y in years)
    report = {
        "years": years,
        "weights": {
            str(y): {"years": float(w.years[y]), "objective": float(w.objective[y])}
            for y in years
        },
        "objective_overnight": {str(y): float(solved[y].objective) for y in years},
        "objective_perfect": float(pf.objective),
        "objective_expected": expected,
        "objective_rel_diff": float(pf.objective / expected - 1),
        "periods": {str(y): compare_period(solved[y], pf, y) for y in years},
    }
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print(
        {
            k: report[k]
            for k in [
                "weights",
                "objective_overnight",
                "objective_perfect",
                "objective_expected",
                "objective_rel_diff",
            ]
        }
    )
    for y, r in report["periods"].items():
        print(
            y,
            "capacity GW (overnight, perfect):",
            [round(x, 1) for x in r["capacity_total_gw"]],
            "abs diff",
            round(r["capacity_abs_diff_gw"], 2),
        )


if __name__ == "__main__":
    main()
