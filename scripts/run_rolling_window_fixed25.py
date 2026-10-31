# SPDX-FileCopyrightText: : 2023- The PyPSA-Eur Authors
#
# SPDX-License-Identifier: MIT
"""
Rolling-window optimisation with two periods per window on the setup of the
myopia-vs-perfect comparison (pathway_myopia_vs_perfect_eu27_fixed25_<res>_2060).

Windows (2025, 2030), (2030, 2035), ..., (2055, 2060): each window is solved
as a two-period perfect-foresight problem. Afterwards the investments of its
first period are fixed and the window moves on by one period, so every period
except 2025 (fixed fleet, as in the comparison runs) is optimised once as the
second and once as the first period of a window.

Mechanics, reusing the existing pipeline:
1. prepare_perfect_foresight / solve_sector_network_perfect solve the window
   from the brownfield network of its first period and the sector network of
   its second (a per-window config sets scenario.planning_horizons).
2. fix_first_period() writes the window's optimal capacities for the first
   period into a myopic-format result network results/<run>/networks/
   base_s_29___<P1>.nc (same component names as a myopic solve).
3. add_brownfield (myopic rules) turns it into the brownfield network of the
   next period, with all investments up to P1 fixed.

ETS: one cap per period (ETS_CAP_MT_BY_YEAR). --cap scaled (default) uses the
real EU ETS1 cap scaled to the model's coverage (run_msr_myopic_fixed25.
scaled_real_cap_mt, ~76 % of the LRF trajectory, 0 from 2040); --cap simple
the stylised path of the comparison runs (cap_for_year, 1000 -> 200 Mt in
2025-2040, 0 from 2045). From the year the cap reaches 0, carbon removals are
credited (ETS_CREDIT_REMOVALS). The TNAC/MSR version builds on this driver.

Run from the repo root inside the pixi environment:

    pixi run python scripts/run_rolling_window_fixed25.py --resolution 730seg
"""

import argparse
import copy
import json
import os
import shutil
import sys
from pathlib import Path

import pypsa
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "data"))

import run_msr_myopic_fixed25 as msr_run  # noqa: E402
import run_myopia_vs_perfect_eu27 as base  # noqa: E402
import run_myopia_vs_perfect_eu27_frozen25 as d  # noqa: E402

HORIZONS = list(range(2025, 2061, 5))
WINDOWS = list(zip(HORIZONS[:-1], HORIZONS[1:]))
CLUSTERS = base.CLUSTERS
SCENARIOS_FILE = REPO_ROOT / "config" / "scenarios_pathway_2025.yaml"
# base run variant: pathway_..._{resolution}_{SOURCE_TAG} (e.g. "2060_tyndp" for
# the TYNDP 2026 commodity price variant); drivers may override it before setup_run
SOURCE_TAG = "2060"


def config_path(resolution: str, kind: str, suffix: str = "rolling") -> Path:
    return (
        REPO_ROOT
        / "config"
        / f"_myopia_vs_perfect_eu27_fixed25_{resolution}_{SOURCE_TAG}_{suffix}_{kind}.generated.yaml"
    )


def setup_run(resolution: str, suffix: str = "rolling") -> str:
    """
    Create (once) scenario block, myopic config (for add_brownfield),
    perfect-foresight base config and resources of the rolling run as copies
    of the myopic 2025-2060 run. Returns the run name.
    """
    source = f"pathway_myopia_vs_perfect_eu27_fixed25_{resolution}_{SOURCE_TAG}"
    run = f"{source}_{suffix}"

    scenarios = yaml.safe_load(SCENARIOS_FILE.read_text(encoding="utf-8"))
    if run not in scenarios:
        block = copy.deepcopy(scenarios[source])
        with open(SCENARIOS_FILE, "a", encoding="utf-8") as f:
            f.write(
                f"\n{run}:\n  # Rolling-window run ({suffix}), copy of {source}.\n"
                + "".join(
                    f"  {line}\n"
                    for line in yaml.safe_dump(block, sort_keys=False).splitlines()
                )
            )

    sources = {
        "myopic": REPO_ROOT
        / "config"
        / f"_myopia_vs_perfect_eu27_fixed25_{resolution}_{SOURCE_TAG}_myopic.generated.yaml",
        "perfect": REPO_ROOT
        / "config"
        / f"_myopia_vs_perfect_eu27_fixed25_{resolution}_{SOURCE_TAG}_perfect.generated.yaml",
    }
    for kind, src in sources.items():
        dst = config_path(resolution, kind, suffix)
        if not dst.exists():
            text = src.read_text(encoding="utf-8")
            if f"  - {source}\n" not in text:
                raise ValueError(f"run name {source} not found in {src}")
            dst.write_text(
                text.replace(f"  - {source}\n", f"  - {run}\n", 1), encoding="utf-8"
            )

    resources = REPO_ROOT / "resources" / run
    if not resources.exists():
        shutil.copytree(REPO_ROOT / "resources" / source, resources)
        for f in (resources / "networks").glob(f"base_s_{CLUSTERS}___*brownfield*.nc"):
            if not f.name.startswith(f"base_s_{CLUSTERS}___2025_brownfield"):
                f.unlink()
    return run


def window_config(
    resolution: str, years: tuple[int, int], suffix: str = "rolling"
) -> Path:
    """Perfect-foresight config for one window: planning horizons = years."""
    text = config_path(resolution, "perfect", suffix).read_text(encoding="utf-8")
    block = (
        "  planning_horizons:\n"
        + "".join(f"  - {y}\n" for y in HORIZONS)
        + "  sector_opts:"
    )
    if block not in text:
        raise ValueError(
            "planning_horizons block not found in the perfect-foresight config"
        )
    new = (
        "  planning_horizons:\n"
        + "".join(f"  - {y}\n" for y in years)
        + "  sector_opts:"
    )
    path = config_path(resolution, f"perfect_{years[0]}_{years[1]}", suffix)
    path.write_text(text.replace(block, new, 1), encoding="utf-8")
    return path


def _period_name(name: str, period: int, index) -> str | None:
    """
    Name of a myopic-format component in the window network: unchanged, or
    with the period suffix that concat_networks adds to unsuffixed assets.
    """
    if name in index:
        return name
    suffixed = f"{name}-{period}"
    return suffixed if suffixed in index else None


def fix_first_period(
    window_nc: Path, brownfield_nc: Path, period: int, out_nc: Path
) -> None:
    """
    Write the window's optimal capacities for `period` into the
    myopic-format brownfield network of that period and save it as the
    period's result network (input of add_brownfield for the next period).
    """
    w = pypsa.Network(str(window_nc))
    n = pypsa.Network(str(brownfield_nc))
    missing = []
    for c, nom in [
        ("Generator", "p_nom"),
        ("Link", "p_nom"),
        ("Store", "e_nom"),
        ("StorageUnit", "p_nom"),
    ]:
        df, wdf = n.static(c), w.static(c)
        df[f"{nom}_opt"] = df[nom]
        for name in df.index:
            wname = _period_name(name, period, wdf.index)
            if wname is not None:
                df.at[name, f"{nom}_opt"] = wdf.at[wname, f"{nom}_opt"]
            elif df.at[name, f"{nom}_extendable"]:
                missing.append(f"{c}:{name}")
    # lines are solved as transport links in the window
    for line in n.lines.index:
        wname = _period_name(line, period, w.links.index)
        if wname is None:
            missing.append(f"Line:{line}")
            n.lines.at[line, "s_nom_opt"] = n.lines.at[line, "s_nom"]
        else:
            n.lines.at[line, "s_nom_opt"] = w.links.at[wname, "p_nom_opt"]
    if missing:
        raise ValueError(
            f"{len(missing)} extendable components of {period} not found in the window: {missing[:10]}"
        )
    n.meta = dict(
        w.meta, rolling_window_source=str(window_nc.name), rolling_window_period=period
    )
    out_nc.parent.mkdir(parents=True, exist_ok=True)
    n.export_to_netcdf(str(out_nc))


def first_zero_cap_year(cap: str) -> int:
    """First horizon in which the cap path reaches 0 (removals credited from then on)."""
    return min(y for y in HORIZONS if caps_for((y, y), cap)[str(y)] <= 0.0)


def caps_for(years: tuple[int, int], cap: str) -> dict[str, float]:
    if cap == "scaled":
        return {str(y): msr_run.scaled_real_cap_mt(y) for y in years}
    if cap == "simple":
        return {str(y): base.cap_for_year(y) for y in years}
    raise ValueError(f"unknown cap mode {cap}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resolution", default="730seg")
    parser.add_argument("--cap", default="scaled", choices=["scaled", "simple"])
    parser.add_argument(
        "--start-window",
        type=int,
        default=2025,
        help="first year of the window to start from",
    )
    parser.add_argument(
        "--max-windows",
        type=int,
        default=None,
        help="stop after this many windows (testing)",
    )
    args = parser.parse_args()

    os.environ["ETS_SPARSE_EMISSIONS"] = "1"
    os.environ["ETS_CREDIT_REMOVALS"] = "1"
    os.environ["ETS_CREDIT_REMOVALS_FROM_YEAR"] = str(first_zero_cap_year(args.cap))
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")

    run = setup_run(args.resolution)
    results = REPO_ROOT / "results" / run / "networks"
    resources = REPO_ROOT / "resources" / run / "networks"
    myopic_config = str(config_path(args.resolution, "myopic"))
    summary = REPO_ROOT / "results" / run / "rolling_summary.json"
    report = json.loads(summary.read_text()) if summary.exists() else {}

    done = 0
    for y1, y2 in WINDOWS:
        if y1 < args.start_window:
            continue
        if args.max_windows is not None and done >= args.max_windows:
            break
        done += 1
        env = d.base_env()
        env["ETS_MSR_ALLOW_PYPSA1_PERFECT"] = "1"
        if y1 > HORIZONS[0]:
            # brownfield network of y1 with all investments up to the previous period fixed
            d.run_snakemake(
                myopic_config,
                env,
                resources / f"base_s_{CLUSTERS}___{y1}_brownfield.nc",
            )
        caps = caps_for((y1, y2), args.cap)
        env["ETS_CAP_MT_BY_YEAR"] = json.dumps(caps)
        cfg = window_config(args.resolution, (y1, y2))
        (resources / f"base_s_{CLUSTERS}___brownfield_all_years.nc").unlink(
            missing_ok=True
        )
        target = results / f"base_s_{CLUSTERS}___brownfield_all_years.nc"
        print(f"[rolling] window {y1}-{y2} caps={caps}", flush=True)
        d.run_snakemake(str(cfg), env, target)

        window_nc = results / f"window_{y1}_{y2}.nc"
        shutil.move(target, window_nc)
        w = pypsa.Network(str(window_nc))
        prices = w.meta.get("ets_cap_shadow_price_eur_per_t_by_year", {})
        emissions = base.measure_ets_emissions_by_period_mt(w)
        report[f"{y1}-{y2}"] = {
            str(y): {
                "cap_mt": caps[str(y)],
                "price_eur_per_t": prices.get(str(y)),
                "ets_emissions_mt": emissions.get(y),
            }
            for y in (y1, y2)
        }
        summary.write_text(json.dumps(report, indent=1))
        print(f"[rolling] window {y1}-{y2} result: {report[f'{y1}-{y2}']}", flush=True)
        del w

        # fix the first period's investments for the next window
        fix_first_period(
            window_nc,
            resources / f"base_s_{CLUSTERS}___{y1}_brownfield.nc",
            y1,
            results / f"base_s_{CLUSTERS}___{y1}.nc",
        )
        print(f"[rolling] fixed {y1} investments", flush=True)

    print(f"[rolling] done, summary in {summary}", flush=True)


if __name__ == "__main__":
    main()
