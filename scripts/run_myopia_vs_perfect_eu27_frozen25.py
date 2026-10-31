# SPDX-FileCopyrightText: : 2023- The PyPSA-Eur Authors
#
# SPDX-License-Identifier: MIT
"""
Variant of run_myopia_vs_perfect_eu27.py that additionally freezes 2025
capacity at its real, existing (add_existing_baseyear) level - no new
investment allowed in 2025 at all, for BOTH myopic and perfect foresight.

Purpose: the baseline comparison (run_myopia_vs_perfect_eu27.py) showed
perfect foresight choosing a DIFFERENT 2025 investment mix than myopic
(more DRI, different capture buildout) because, unlike myopic, perfect
foresight's 2025 isn't fixed before 2030 is considered - it's chosen
jointly. This variant asks: if NEITHER run gets to invest in 2025 at all
(both start from an identical, purely-existing-capacity baseline), does
2030 still differ between myopic and perfect foresight? Any remaining
difference would then be attributable purely to how each mode DISPATCHES
and INVESTS in 2030 given the same starting point, not to 2025's own
investment choice - a stronger, more symmetric isolation than fixing 2025
at myopic's own optimum (which, with only 2 periods and 2030 as the
terminal one, would trivially collapse to reproducing myopic's 2030 result,
since there'd be no future left for perfect foresight to plan around).

Mechanism: right after add_existing_baseyear produces the 2025 seed network
(resources/<run>/networks/base_s_<clusters>___2025_brownfield.nc), before
either the myopic 2030 solve or the perfect-foresight combined solve
consumes it, freeze_2025_capacity() sets p_nom_extendable=False on every
component with build_year==2025 that was extendable - both runs then only
choose OPTIMAL DISPATCH of the exact same fixed 2025 fleet, never new 2025
capacity. Both foresight modes then proceed exactly as in the baseline
comparison from that point on.

Freezing ALL extendable 2025 capacity made the 2025 solve infeasible (the
must-run methanolisation plants need CO2 feedstock that only new capture can
supply), so FROZEN_CARRIERS below freezes only the decarbonisation
technologies (capture, DRI, sequestration), with DAC exempt; ordinary
renewable/storage buildout stays available in 2025.

The module also provides the shared helpers of the later drivers (base_env,
run_snakemake, eu_level_shares, ...); its own base configs (MYOPIC_CONFIG,
PERFECT_CONFIG) are not part of the repository.

Uses a separate run name (pathway_myopia_vs_perfect_eu27_frozen25) so this
never touches the already-validated baseline comparison's resources/results.

Run manually from the repo root, inside the pixi environment:

    pixi run python scripts/run_myopia_vs_perfect_eu27_frozen25.py
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pypsa

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "data"))

import run_myopia_vs_perfect_eu27 as base  # noqa: E402
from custom_extra_functionality import ETS_COUNTRIES  # noqa: E402

RUN_NAME = "pathway_myopia_vs_perfect_eu27_frozen25"
CLUSTERS = base.CLUSTERS
HORIZONS = base.HORIZONS
cap_for_year = base.cap_for_year

# None = freeze every extendable 2025-build component, regardless of carrier
# (the literal, full interpretation - highest infeasibility risk). Set to a
# list of carrier names to freeze only those, leaving ordinary
# renewable/storage buildout free in 2025 - the lower-risk fallback.
#
# CONFIRMED VIA REAL RUN: the full freeze (None) made the 2025 myopic solve
# cleanly INFEASIBLE (Gurobi barrier certified it in 2.6s). Root cause (not "no way to reach the cap through dispatch alone"
# as first assumed): the pre-existing (2020-vintage, always non-extendable,
# NOT touched by this freeze), must-run methanolisation plants in DE0/NL0
# need ~2.92 Mt/yr of CO2 feedstock from the "co2 stored" bus, and the ONLY
# links that can ever put CO2 there are 2025-build capture technologies
# (DAC, industrial CC, CHP CC). Freezing ALL of those to p_nom=0 leaves this
# fixed, non-ETS-driven feedstock demand with no possible CO2 source at all
# - a genuine structural infeasibility, not a policy/investment-choice one.
#
# FIX: exempt DAC from the freeze. DAC is the most flexible/siteless capture
# route and was independently shown in the (unfrozen)
# baseline comparison to be economically immaterial (0.027-0.037% of the
# objective, solver-noise-level) - so letting the model build just enough
# DAC (~2.9 Mt/yr) to satisfy the exogenous feedstock requirement should not
# meaningfully reintroduce the "2025 decarbonization investment choice" this
# experiment is trying to remove, since it's driven by a fixed demand, not
# by the ETS price. Everything else - DRI, industrial/CHP capture, and
# sequestration - stays frozen as originally intended.
FROZEN_CARRIERS: list[str] | None = [
    "DRI",
    "co2 sequestered",
    "process emissions CC",
    "cement process emissions CC",
    "steel process emissions CC",
    "gas for industry CC",
    "solid biomass for industry CC",
    "SMR CC",
    "urban central gas CHP CC",
    "urban central solid biomass CHP CC",
]

# Full freeze: additionally freeze every other 2025 investment (build_year 2025
# with a capital cost) and the grid (AC lines, DC links), so neither foresight
# mode can invest in 2025 at all. Zero-cost conversion links and stores without
# a lifetime (fuel stores, "co2 stored") are modelling devices, not investments,
# and stay extendable; FREEZE_EXEMPT keeps DAC buildable for the methanolisation
# CO2 feedstock (see the FIX note above).
FREEZE_ALL_2025 = False
FREEZE_EXEMPT = ["DAC"]

MYOPIC_CONFIG = str(
    REPO_ROOT / "config" / "_myopia_vs_perfect_eu27_frozen25_myopic.generated.yaml"
)
PERFECT_CONFIG = str(
    REPO_ROOT / "config" / "_myopia_vs_perfect_eu27_frozen25_perfect.generated.yaml"
)
CERT_BUNDLE = os.environ.get("ETS_MSR_CERT_BUNDLE")

RESULTS_DIR = REPO_ROOT / "results" / RUN_NAME
RESOURCES_DIR = REPO_ROOT / "resources" / RUN_NAME


# transmission path per corridor (scripts/build_grid_path.py): existing grid in
# 2025, then TYNDP/NEP projects; None = unlimited expansion (transmission_limit vopt)
GRID_PATH_FILE = f"data/grid_path_tyndp_{CLUSTERS}.csv"


# EU share of the demand served by the EU-level ETS links (one link for every
# country): industrial demand columns per carrier, with weights
# (prepare_sector_network: coal for industry = coal + 1.366 x coke; the process
# emissions bus also takes the naphtha feedstock CO2; the non-sequestered HVC
# comes from the naphtha demand)
EU_LEVEL_SHARE_COLUMNS = {
    "gas for industry": {"methane": 1.0},
    "coal for industry": {"coal": 1.0, "coke": 1.366},
    "process emissions": {
        "process emission": 1.0,
        "process emission from feedstock": 1.0,
    },
    "process emissions CC": {
        "process emission": 1.0,
        "process emission from feedstock": 1.0,
    },
    "HVC to air": {"naphtha": 1.0},
    "solid biomass for industry CC": {"solid biomass": 1.0},
}


def eu_level_shares(resources_dir: Path, horizons) -> dict[str, dict[str, float]]:
    """
    ETS_EU_LEVEL_SHARE: {"year": {carrier: ETS countries' share}} from the
    per-node industrial energy demand of each horizon.
    """
    shares = {}
    for year in horizons:
        demand = pd.read_csv(
            resources_dir / f"industrial_energy_demand_base_s_{CLUSTERS}_{year}.csv",
            index_col=0,
        )
        eu = demand.index.str[:2].isin(ETS_COUNTRIES)
        shares[str(year)] = {}
        for carrier, weights in EU_LEVEL_SHARE_COLUMNS.items():
            total = sum(w * demand[col] for col, w in weights.items())
            shares[str(year)][carrier] = (
                float(total[eu].sum() / total.sum()) if total.sum() > 0 else 1.0
            )
    return shares


def base_env() -> dict:
    env = os.environ.copy()
    if CERT_BUNDLE:
        env["CURL_CA_BUNDLE"] = CERT_BUNDLE
        env["SSL_CERT_FILE"] = CERT_BUNDLE
        env["REQUESTS_CA_BUNDLE"] = CERT_BUNDLE
    env["GDAL_HTTP_UNSAFESSL"] = "YES"
    if GRID_PATH_FILE:
        env["GRID_PATH_FILE"] = GRID_PATH_FILE
    return env


def run_snakemake(
    configfile: str, env: dict, target: Path, delete_first: bool = True
) -> None:
    if delete_first and target.exists():
        target.unlink()
    if not delete_first and target.exists():
        print(f"[frozen25] {target.name} already exists, skipping rebuild", flush=True)
        return
    rel_target = str(target.relative_to(REPO_ROOT))
    cmd = [
        "pixi",
        "run",
        "snakemake",
        "--configfile",
        configfile,
        "-j4",
        "--rerun-triggers",
        "mtime",
        "--storage-cached-http-skip-remote-checks",
        "--",
        rel_target,
    ]
    if os.name == "nt":  # metadata file names exceed MAX_PATH for long run names
        cmd[-2:-2] = ["--drop-metadata"]
    print(f"[frozen25] snakemake -> {rel_target}", flush=True)
    subprocess.run(cmd, cwd=REPO_ROOT, env=env, check=True)


def brownfield_2025_path() -> Path:
    return RESOURCES_DIR / "networks" / f"base_s_{CLUSTERS}___2025_brownfield.nc"


def freeze_2025_capacity() -> None:
    """
    Force every 2025-build extendable component (or just FROZEN_CARRIERS,
    if set) to non-extendable at its existing p_nom/e_nom - no new 2025
    investment. Stores use e_nom/e_nom_extendable rather than p_nom/
    p_nom_extendable - handled per-component-type below (a real bug: the original single p_nom_*
    column check silently skipped every Store, so "co2 sequestered" was
    never actually frozen despite being listed in FROZEN_CARRIERS).
    """
    path = brownfield_2025_path()
    n = pypsa.Network(str(path))
    changed = 0
    for c in n.iterate_components(["Generator", "Link", "Store", "StorageUnit"]):
        nom_col = "e_nom" if c.name == "Store" else "p_nom"
        ext_col = f"{nom_col}_extendable"
        cols = c.static.columns
        if "build_year" not in cols or ext_col not in cols:
            continue
        mask = (c.static.build_year == 2025) & c.static[ext_col]
        if FREEZE_ALL_2025:
            invest = (c.static.capital_cost > 0) & ~c.static.carrier.isin(FREEZE_EXEMPT)
            listed = c.static.carrier.isin(FROZEN_CARRIERS or [])
            mask &= invest | listed
            if c.name == "Link":
                mask |= c.static[ext_col] & (c.static.carrier == "DC")
        elif FROZEN_CARRIERS is not None:
            mask &= c.static.carrier.isin(FROZEN_CARRIERS)
        changed += int(mask.sum())
        c.static.loc[mask, ext_col] = False
    if FREEZE_ALL_2025:
        lines = n.lines.index[n.lines.s_nom_extendable]
        n.lines.loc[lines, "s_nom_extendable"] = False
        changed += len(lines)
    print(f"[frozen25] froze {changed} extendable 2025-build components", flush=True)
    n.export_to_netcdf(str(path))


def fix_2025_at_solution(solved_path: Path, margin: float = 0.0) -> None:
    """
    Fix every 2025 investment in the 2025 seed at its optimum from a solved
    myopic 2025 network: all extendable build_year-2025 assets, all DC links
    (including the "-reversed" halves) and the AC lines. Both foresight modes
    then start 2030 from the identical 2025 fleet, so - 2030 being the last
    period - their 2030 results must coincide; any gap is a model artifact.
    The solved network may come from a transport-model solve, in which case
    line capacities are read from the links named after the lines.

    ``margin`` scales the fixed capacities up (e.g. 0.01 = +1%): a fleet that
    runs at exactly 100% in some snapshot can turn infeasible once fixed,
    because fixed CHPs use a different constraint formulation than
    extendable ones.
    """
    path = brownfield_2025_path()
    n = pypsa.Network(str(path))
    s = pypsa.Network(str(solved_path))
    changed = 0
    for c in n.iterate_components(["Generator", "Link", "Store", "StorageUnit"]):
        nom = "e_nom" if c.name == "Store" else "p_nom"
        df = c.static
        mask = df[f"{nom}_extendable"] & (df.build_year == 2025)
        if c.name == "Link":
            mask |= df[f"{nom}_extendable"] & (df.carrier == "DC")
        names = df.index[mask]
        solved = s.static(c.name)[f"{nom}_opt"]
        missing = names.difference(solved.index)
        if not missing.empty:
            raise ValueError(
                f"{c.name}s missing from solved network: {missing[:5].tolist()}"
            )
        df.loc[names, nom] = solved[names].values * (1 + margin)
        df.loc[names, f"{nom}_extendable"] = False
        changed += len(names)
    lines = n.lines.index[n.lines.s_nom_extendable]
    if s.lines.empty:
        s_nom_opt = s.links.p_nom_opt.reindex(lines)
    else:
        s_nom_opt = s.lines.s_nom_opt.reindex(lines)
    if s_nom_opt.isna().any():
        raise ValueError("Line capacities missing from solved network")
    n.lines.loc[lines, "s_nom"] = s_nom_opt.values
    n.lines.loc[lines, "s_nom_extendable"] = False
    changed += len(lines)
    print(f"[frozen25] fixed {changed} 2025 assets at the solved optimum", flush=True)
    n.export_to_netcdf(str(path))


def ensure_frozen_2025(configfile: str, env: dict) -> None:
    """
    Build just the 2025 brownfield seed (if not already built), then
    freeze it in place - idempotent, safe to call before both myopic and
    perfect-foresight solves since they share this one resource.
    """
    path = brownfield_2025_path()
    already_existed = path.exists()
    run_snakemake(configfile, env, path, delete_first=False)
    if not already_existed:
        freeze_2025_capacity()


def run_myopic() -> dict[int, dict]:
    env = base_env()
    ensure_frozen_2025(MYOPIC_CONFIG, env)
    result = {}
    for horizon in HORIZONS:
        cap = cap_for_year(horizon)
        env["ETS_CAP_MT"] = str(cap)
        print(
            f"[frozen25] MYOPIC horizon={horizon} ETS_CAP_MT={cap:.2f} Mt/yr",
            flush=True,
        )
        target = RESULTS_DIR / "networks" / f"base_s_{CLUSTERS}___{horizon}.nc"
        run_snakemake(MYOPIC_CONFIG, env, target)
        n = pypsa.Network(str(target))
        price = n.meta.get("ets_cap_shadow_price_eur_per_t")
        achieved = base.measure_ets_emissions_flat_mt(n)
        result[horizon] = {
            "cap_mt": cap,
            "price_eur_per_t": price,
            "achieved_mt": achieved,
        }
        print(
            f"[frozen25] MYOPIC horizon={horizon} result: {result[horizon]}", flush=True
        )
    return result


def run_perfect() -> dict[int, dict]:
    env = base_env()
    env["ETS_MSR_ALLOW_PYPSA1_PERFECT"] = "1"
    ensure_frozen_2025(PERFECT_CONFIG, env)
    caps_by_year = {str(y): cap_for_year(y) for y in HORIZONS}
    env["ETS_CAP_MT_BY_YEAR"] = json.dumps(caps_by_year)
    print(f"[frozen25] PERFECT ETS_CAP_MT_BY_YEAR={caps_by_year}", flush=True)
    target = RESULTS_DIR / "networks" / f"base_s_{CLUSTERS}___brownfield_all_years.nc"
    run_snakemake(PERFECT_CONFIG, env, target)
    n = pypsa.Network(str(target))
    prices = n.meta.get("ets_cap_shadow_price_eur_per_t_by_year", {})
    achieved = base.measure_ets_emissions_by_period_mt(n)
    result = {}
    for horizon in HORIZONS:
        result[horizon] = {
            "cap_mt": cap_for_year(horizon),
            "price_eur_per_t": prices.get(str(horizon)),
            "achieved_mt": achieved.get(horizon),
        }
        print(
            f"[frozen25] PERFECT horizon={horizon} result: {result[horizon]}",
            flush=True,
        )
    return result


def run_perfect_banking(initial_tnac_mt: float = 0.0) -> dict[int, dict]:
    """
    Perfect foresight with banking: instead of a separate cap per period
    (ETS_CAP_MT_BY_YEAR), the cap trajectory becomes the yearly allowance
    supply and a cumulative bank (TNAC, starting at initial_tnac_mt) must stay
    >= 0 at the end of every period (ETS_TNAC_WINDOW). Total supply is the
    same; only the timing of emissions becomes flexible.
    """
    env = base_env()
    env["ETS_MSR_ALLOW_PYPSA1_PERFECT"] = "1"
    ensure_frozen_2025(PERFECT_CONFIG, env)
    supply = {str(y): cap_for_year(y) for y in HORIZONS}
    env["ETS_TNAC_WINDOW"] = json.dumps(
        {"initial_tnac_mt": initial_tnac_mt, "supply_by_year": supply}
    )
    print(
        f"[frozen25] PERFECT+BANKING supply={supply} initial_tnac={initial_tnac_mt}",
        flush=True,
    )
    target = RESULTS_DIR / "networks" / f"base_s_{CLUSTERS}___brownfield_all_years.nc"
    run_snakemake(PERFECT_CONFIG, env, target)
    n = pypsa.Network(str(target))
    prices = n.meta.get("ets_tnac_price_eur_per_t_by_year", {})
    achieved = base.measure_ets_emissions_by_period_mt(n)
    years = n.investment_period_weightings.years
    bank, result = initial_tnac_mt, {}
    for horizon in HORIZONS:
        bank += (supply[str(horizon)] - achieved.get(horizon, 0.0)) * years[horizon]
        result[horizon] = {
            "supply_mt": supply[str(horizon)],
            "price_eur_per_t": prices.get(str(horizon)),
            "achieved_mt": achieved.get(horizon),
            "bank_end_mt": bank,
        }
        print(
            f"[frozen25] PERFECT+BANKING horizon={horizon} result: {result[horizon]}",
            flush=True,
        )
    return result


def main() -> None:
    myopic = run_myopic()
    perfect = run_perfect()

    print("\n[frozen25] FINAL COMPARISON", flush=True)
    for horizon in HORIZONS:
        print(
            horizon,
            "myopic:",
            myopic[horizon],
            "perfect:",
            perfect[horizon],
            flush=True,
        )


if __name__ == "__main__":
    main()
