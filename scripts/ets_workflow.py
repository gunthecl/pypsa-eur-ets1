# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""
Workflow helpers of the ETS/MSR drivers for the PyPSA-Eur workflow with
composed_{horizon} / solved_{horizon} networks.

A rolling window (y1, y2) is a perfect-foresight run of the normal workflow
with planning_horizons [y1, y2]. Its first horizon starts from the committed
state of the previous window (ets_window.brownfield_network, see
scripts/compose_network.py) instead of the existing capacities of the base
year. All windows share the resources of the base run (run.shared_resources),
so only the composed networks are rebuilt per window; the composed networks
and their logs stay in the run's own folder (PER_RUN, set as
run.shared_resources.exclude).

Emissions, caps, supply and the bank are in real EU ETS1 units (Mt/yr); the
model covers the ETS scope directly (see the note on coverage below).
"""

import importlib.util
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pypsa
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent

# files of the shared-resources folders each run keeps for itself: the composed
# networks and the compose logs/benchmarks (parallel runs would share them)
PER_RUN = ["networks/composed", "compose_network"]
# run_snakemake: retries of a call that fails within SNAKEMAKE_QUICK_FAILURE_S
SNAKEMAKE_QUICK_RETRIES = 2
SNAKEMAKE_QUICK_FAILURE_S = 60.0

NOM = {
    "Generator": "p_nom",
    "Link": "p_nom",
    "Store": "e_nom",
    "StorageUnit": "p_nom",
    "Line": "s_nom",
}

# The model works in real EU ETS1 units (no scaling of cap, supply, bank or
# credits): it represents the stationary
# installations of the modelled ETS countries including refining and oil and
# gas production (config/config.fuelsupply.yaml), aviation and maritime with
# their coverage shares (ETS_TRANSPORT_COVERAGE) and the linked CH and GB.
# Not represented, about 1 % of verified 2024 emissions (EEA, "EU ETS data
# from EUTL", verified emissions 2005-2025, via the datahub.io mirror
# datasets/eu-emissions-trading-system; read 2026-10-22): coke ovens (activity
# 22, 4.90 Mt) and the ETS countries not modelled (CY, MT, IS, LI, about 9 Mt).


# EU ETS coverage of the model's aviation and shipping CO2 in EU ETS countries
# (ETS_TRANSPORT_COVERAGE): EEA verified 2025 (gap-filled) / model 2025 CO2 of
# the ETS countries' fuel links (calibrated 2025 run ppm091_bf25_y25c):
#   aviation (10, intra-EEA flights): 62.0 / 134.8 Mt
#   maritime (50, intra-EU + 50 % extra-EU voyages + at berth): 87.0 / 125.5 Mt,
#   times the surrender phase-in (40 % for 2024, 70 % for 2025, 100 % from 2026)
AVIATION_ETS_COVERAGE = 62.0 / 134.8
MARITIME_ETS_COVERAGE = 87.0 / 125.5
MARITIME_PHASE_IN = {2024: 0.4, 2025: 0.7}


# UK and Swiss ETS coverage of the model's aviation and shipping CO2 in GB and
# CH (OUTSIDE_ETS_TRANSPORT_COVERAGE), covered emissions / model 2025 CO2
# (ppm091_bf25_y25c: GB aviation 38.9, shipping 9.6, CH aviation 5.1 Mt):
#   GB aviation (domestic + UK->EEA flights): 8.59 Mt UK ETS 2025 (DESNZ report
#     on the UK carbon market 2025)
#   GB maritime (domestic voyages >= 5000 GT and at berth, from 1 July 2026;
#     offshore ships from 2027, not quantified): no emissions figure is
#     published; the cap adjustment for 2027 (2.19 M allowances, first full
#     year) stands in for the covered emissions, half of it in 2026
#   GB maritime with GB linked, from 2028: plus 50 % of the voyages between a
#     UK and a non-UK port (UK-EU linking agreement, draft legal text of
#     26 Nov 2026, UK Parliament deposited paper DEP2026-0718: Art. 3 scope,
#     Directive Art. 3ga applied to the UK, no phase-in), 50 % of the 2024
#     UK international shipping CO2 of 4.956 Mt (bunkers sold at UK ports;
#     DESNZ, Annual statement of emissions for 2024, Table 2)
#   CH aviation (domestic + CH->EEA/UK flights): no verified figure found; the
#     2026 Swiss aviation cap (1.06 Mt, ICAP) stands in for it
OUTSIDE_TRANSPORT_COVERED_MT = {
    "GB": {"aviation emissions": 8.59, "shipping emissions": 2.19},
    "CH": {"aviation emissions": 1.06},
}
UK_LINKED_MARITIME_FROM_YEAR = 2028
UK_INTERNATIONAL_SHIPPING_MT = 4.956
OUTSIDE_TRANSPORT_MODEL_MT = {
    "GB": {"aviation emissions": 38.9, "shipping emissions": 9.6},
    "CH": {"aviation emissions": 5.1},
}
# share of a year covered (UK maritime starts on 1 July 2026)
OUTSIDE_TRANSPORT_START = {("GB", "shipping emissions"): {2025: 0.0, 2026: 0.5}}


# methanol and LNG ships (sector.shipping_endogenous) have their own emissions
# buses, with the coverage of "shipping emissions"
SHIPPING_FUEL_EMISSIONS = ["shipping methanol emissions", "shipping LNG emissions"]


def _with_shipping_fuels(shares: dict[str, float]) -> dict[str, float]:
    if "shipping emissions" in shares:
        shares.update(
            {c: shares["shipping emissions"] for c in SHIPPING_FUEL_EMISSIONS}
        )
    return shares


def _outside_covered_mt(
    country: str, carrier: str, year: int, uk_linked: bool
) -> float:
    covered = OUTSIDE_TRANSPORT_COVERED_MT[country][carrier]
    if (
        uk_linked
        and (country, carrier) == ("GB", "shipping emissions")
        and year >= UK_LINKED_MARITIME_FROM_YEAR
    ):
        covered += 0.5 * UK_INTERNATIONAL_SHIPPING_MT
    return covered


def outside_transport_coverage(
    years, uk_linked: bool = False
) -> dict[str, dict[str, dict[str, float]]]:
    """
    OUTSIDE_ETS_TRANSPORT_COVERAGE for `years` (current law); `uk_linked`:
    GB maritime with the international voyages of the linking agreement.
    """
    return {
        country: {
            str(y): _with_shipping_fuels(
                {
                    carrier: _outside_covered_mt(country, carrier, y, uk_linked)
                    / OUTSIDE_TRANSPORT_MODEL_MT[country][carrier]
                    * OUTSIDE_TRANSPORT_START.get((country, carrier), {}).get(
                        y,
                        0.0
                        if y < 2026 and (country, carrier) in OUTSIDE_TRANSPORT_START
                        else 1.0,
                    )
                    for carrier in carriers
                }
            )
            for y in years
        }
        for country, carriers in OUTSIDE_TRANSPORT_COVERED_MT.items()
    }


def transport_coverage(years) -> dict[str, dict[str, float]]:
    """ETS_TRANSPORT_COVERAGE for `years` (current law: no change after 2026)."""
    return {
        str(y): _with_shipping_fuels(
            {
                "aviation emissions": AVIATION_ETS_COVERAGE,
                "shipping emissions": MARITIME_ETS_COVERAGE
                * MARITIME_PHASE_IN.get(y, 1.0),
            }
        )
        for y in years
    }


# EU share of the demand served by the EU-level ETS links (one link for every
# country): industrial demand columns per carrier, with weights
# (prepare_sector_network: coal for industry = coal + 1.366 x coke; the process
# emissions bus also takes the naphtha feedstock CO2; "HVC to air" is outside
# the ETS, see data/custom_extra_functionality.py)
EU_LEVEL_SHARE_COLUMNS = {
    "gas for industry": {"methane": 1.0},
    "naphtha for industry": {"naphtha": 1.0},
    "coal for industry": {"coal": 1.0, "coke": 1.366},
    "process emissions": {
        "process emission": 1.0,
        "process emission from feedstock": 1.0,
    },
    "process emissions CC": {
        "process emission": 1.0,
        "process emission from feedstock": 1.0,
    },
    "solid biomass for industry CC": {"solid biomass": 1.0},
    # fuel supply (EU-level links): no per-country oil and gas demand in this
    # file, the industrial naphtha and methane demand stand in for it (only
    # used when non-ETS countries are modelled, i.e. without --uk-linked)
    "oil refining": {"naphtha": 1.0},
    "gas upstream": {"methane": 1.0},
}


def base_env() -> dict:
    """
    Environment of the Snakemake calls: the CA bundle in ETS_MSR_CERT_BUNDLE
    (if set) for all downloads.
    """
    env = os.environ.copy()
    bundle = env.get("ETS_MSR_CERT_BUNDLE")
    if bundle:
        for var in ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"):
            env[var] = bundle
    env.setdefault("PYTHONIOENCODING", "utf-8")
    return env


def run_snakemake(
    configfiles: list[Path],
    targets: Path | list[Path],
    env: dict | None = None,
    cores: int = 4,
    rebuild: bool | None = True,
    extra_args: list[str] | None = None,
) -> None:
    """
    Build targets with the given config files (several files go after a
    single --configfile; a second --configfile would replace the first).
    rebuild: True deletes existing targets first (results that depend on the
    environment, e.g. ETS settings, are not tracked by Snakemake); False keeps
    existing targets as they are; None leaves it to Snakemake (rebuilt if an
    input is newer). extra_args: further Snakemake arguments (e.g.
    --allowed-rules solve_network).
    """
    targets = [Path(t) for t in (targets if isinstance(targets, list) else [targets])]
    if rebuild is False:
        targets = [t for t in targets if not t.exists()]
        if not targets:
            return
    if rebuild:
        for t in targets:
            t.unlink(missing_ok=True)
    cmd = [
        "pixi",
        "run",
        "snakemake",
        "--configfile",
        *[str(f) for f in configfiles],
        "--cores",
        str(cores),
        "--rerun-triggers",
        "mtime",
        "--storage-cached-http-skip-remote-checks",
    ]
    if os.name == "nt":  # metadata file names exceed MAX_PATH for long run names
        cmd.append("--drop-metadata")
    cmd += extra_args or []
    rel_targets = [repo_path(t) for t in targets]
    print(f"[ets] snakemake -> {' '.join(rel_targets)}", flush=True)
    # a failure within the first minute is the DAG build (e.g. a dropped
    # connection while Snakemake checks a remote input's date), not a solve:
    # retry it; a later failure is raised at once
    for attempt in range(1, SNAKEMAKE_QUICK_RETRIES + 2):
        start = time.monotonic()
        try:
            subprocess.run(
                [*cmd, "--", *rel_targets],
                cwd=REPO_ROOT,
                env=env or base_env(),
                check=True,
            )
            return
        except subprocess.CalledProcessError:
            quick = time.monotonic() - start < SNAKEMAKE_QUICK_FAILURE_S
            if not quick or attempt > SNAKEMAKE_QUICK_RETRIES:
                raise
            print(
                f"[ets] snakemake failed within {SNAKEMAKE_QUICK_FAILURE_S:g} s "
                f"(attempt {attempt}), retrying in 60 s",
                flush=True,
            )
            time.sleep(60)


def merge(base: dict, overlay: dict) -> dict:
    """Recursive dict update (as Snakemake merges config files)."""
    out = dict(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(configfiles: list[Path]) -> dict:
    """The merged config of config.default.yaml and the given config files."""
    config = {}
    for f in [REPO_ROOT / "config" / "config.default.yaml", *configfiles]:
        config = merge(config, yaml.safe_load(Path(f).read_text(encoding="utf-8")))
    return config


def write_overlay(path: Path, overlay: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(overlay, sort_keys=False), encoding="utf-8")
    return path


def repo_path(path: Path | None) -> str | None:
    """Path relative to the repository root (as Snakemake targets and inputs)."""
    if path is None:
        return None
    # absolute without resolving symlinks: a checkout whose resources/ or
    # results/ link to another checkout keeps its paths inside the repository
    return Path(os.path.abspath(path)).relative_to(REPO_ROOT).as_posix()


def window_config(
    path: Path,
    run: str,
    shared_resources: str,
    years: list[int] | tuple[int, ...],
    brownfield_network: Path | None,
    extra: dict | None = None,
    exclude: list[str] | None = None,
) -> Path:
    """
    Config overlay of one rolling window (or a whole perfect-foresight run):
    perfect foresight over `years`, resources shared with the base run except
    the composed networks and `exclude` (e.g. snapshot_weightings for a run
    at another temporal resolution than the base).
    """
    overlay = {
        "run": {
            "name": run,
            "shared_resources": {
                "policy": shared_resources,
                "exclude": PER_RUN + list(exclude or []),
            },
        },
        "foresight": "perfect",
        "planning_horizons": list(years),
        "ets_window": {"brownfield_network": repo_path(brownfield_network)},
    }
    return write_overlay(path, merge(overlay, extra or {}))


def active(df: pd.DataFrame, period: int) -> pd.Series:
    """PyPSA's activity rule: build_year <= period < build_year + lifetime."""
    return (df.build_year <= period) & (period < df.build_year + df.lifetime)


def committed_network(window_nc: Path, period: int, out_nc: Path) -> None:
    """
    The committed first period of a solved window as a single-period network:
    assets active in `period` with their optimal capacities (*_nom_opt), so
    that add_brownfield can start the next window from it. Assets built in a
    later period of the window are dropped.
    """
    n = pypsa.Network(str(window_nc))
    sns = n.snapshots[n.snapshots.get_level_values("period") == period]
    ts = pd.DatetimeIndex(sns.get_level_values("timestep"))
    m = pypsa.Network()
    m.set_snapshots(ts)
    m.snapshot_weightings = n.snapshot_weightings.loc[sns].set_axis(ts)
    # class names (Generator, ...): n.components.keys() gives list names
    for c in [component.name for component in n.components.values()]:
        df = n.static(c)
        if df.empty:
            continue
        if c in NOM:
            df = df[active(df, period)]
        if df.empty:
            continue
        m.add(c, df.index, **df)
        for attr, ts_df in n.dynamic(c).items():
            cols = ts_df.columns.intersection(df.index)
            if ts_df.empty or cols.empty:
                continue
            sub = ts_df.loc[sns, cols]
            sub.index = ts
            m.dynamic(c)[attr] = sub
    collapse_grid_vintages(m)
    m.meta = dict(
        n.meta, ets_window_source=Path(window_nc).name, ets_window_period=period
    )
    out_nc.parent.mkdir(parents=True, exist_ok=True)
    m.export_to_netcdf(str(out_nc))


def collapse_grid_vintages(n: pypsa.Network) -> None:
    """
    Merge the transmission vintages of a perfect-foresight network
    (``<name>-<period>`` DC links, prepare_perfect_foresight.add_grid_vintages)
    into one link per line or DC link with the summed capacity and flow, without
    lifetime and build year - the form of a myopic transport-model solve,
    from which add_brownfield sets the next horizon's minimum grid.
    """
    dc = n.links[n.links.carrier == "DC"]
    vintage = dc.index.str.fullmatch(r".+-\d{4}")
    if not vintage.any():
        return
    dc = dc[vintage]
    base = pd.Series(dc.index.str.replace(r"-\d{4}$", "", regex=True), index=dc.index)
    capacities = ["p_nom", "p_nom_opt", "p_nom_min"]
    merged = dc.groupby(base).first()
    merged[capacities] = dc[capacities].groupby(base).sum()
    merged["lifetime"] = np.inf
    merged["build_year"] = 0
    flows = {}
    for port in ["p0", "p1"]:
        flow = n.links_t[port]
        flow = flow[flow.columns.intersection(dc.index)]
        flows[port] = flow.T.groupby(base).sum().T
    n.remove("Link", dc.index)
    n.add("Link", merged.index, **merged)
    for port, flow in flows.items():
        n.links_t[port] = n.links_t[port].drop(columns=flow.columns, errors="ignore")
        n.links_t[port] = n.links_t[port].join(flow)


def fix_horizon_at_solution(
    n: pypsa.Network,
    solved: pypsa.Network,
    horizon: int,
    margin: float = 0.0,
    threshold: float = 0.0,
) -> None:
    """
    Fix every investment of `horizon` at its optimum in a solved
    single-horizon network: all extendable assets built in `horizon`, all DC
    links and the AC lines (capacities scaled by 1 + margin, lines unscaled).
    The solved network may come from a transport-model solve, in which case
    line capacities are read from the links named after the lines.

    A margin keeps a fleet feasible that runs at exactly 100 % in some
    snapshot: fixed CHPs use a different constraint formulation than
    extendable ones.

    Capacities below `threshold` are fixed at zero. A barrier solve without
    crossover leaves residuals of 1e-6 to 0.2 MW on unused technologies;
    fixed with their minimum load (SMR, Sabatier, Fischer-Tropsch, ...),
    they force flows that the equally tiny suppliers cannot meet, and the
    horizon becomes infeasible without load shedding.
    """
    changed = 0
    zeroed = 0
    for c, nom in NOM.items():
        if c == "Line":
            continue
        df = n.static(c)
        mask = df[f"{nom}_extendable"] & (df.build_year == horizon)
        if c == "Link":
            mask |= df[f"{nom}_extendable"] & (df.carrier == "DC")
        names = df.index[mask]
        opt = solved.static(c)[f"{nom}_opt"]
        missing = names.difference(opt.index)
        if not missing.empty:
            raise ValueError(
                f"{c}s missing from the solved network: {missing[:5].tolist()}"
            )
        values = opt[names]
        small = values < threshold
        zeroed += int(small.sum())
        df.loc[names, nom] = values.where(~small, 0.0).values * (1 + margin)
        df.loc[names, f"{nom}_extendable"] = False
        changed += len(names)
    lines = n.lines.index[n.lines.s_nom_extendable]
    if solved.lines.empty:
        s_nom_opt = solved.links.p_nom_opt.reindex(lines)
    else:
        s_nom_opt = solved.lines.s_nom_opt.reindex(lines)
    if s_nom_opt.isna().any():
        raise ValueError("line capacities missing from the solved network")
    n.lines.loc[lines, "s_nom"] = s_nom_opt.values
    n.lines.loc[lines, "s_nom_extendable"] = False
    changed += len(lines)
    print(
        f"[ets] fixed {changed} assets of {horizon} at the solved optimum "
        f"({zeroed} below {threshold} at zero)",
        flush=True,
    )


def _ets_definitions():
    """data/custom_extra_functionality.py (the ETS scope), loaded on demand."""
    path = REPO_ROOT / "data" / "custom_extra_functionality.py"
    spec = importlib.util.spec_from_file_location("custom_extra_functionality", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _ets_emissions_t(n: pypsa.Network, snapshots, period: int) -> float:
    """ETS-covered emissions (t) in `snapshots`, with the ETS scope of `period`."""
    ets = _ets_definitions()
    weighting = n.snapshot_weightings.generators.loc[snapshots]
    total = 0.0
    for carrier, (bus_col, eff_col) in ets.ETS_CO2_PORTS.items():
        links = n.links[n.links.carrier == carrier]
        links = links[links[bus_col].map(n.buses.carrier) == "co2"]
        if links.empty:
            continue
        p0 = n.links_t.p0.loc[snapshots, n.links_t.p0.columns.intersection(links.index)]
        eff = ets.port_efficiency(links.loc[p0.columns], eff_col)
        eff = eff * ets.ets_scope(n, links.loc[p0.columns], [period]).loc[period]
        total += p0.mul(weighting, axis=0).mul(eff, axis=1).sum().sum()
    return float(total)


def ets_emissions_mt(n: pypsa.Network, horizon: int) -> float:
    """ETS-covered emissions of a single-horizon network, Mt/yr."""
    nyears = float(n.snapshot_weightings.generators.sum()) / 8760
    return _ets_emissions_t(n, n.snapshots, horizon) / 1e6 / nyears


def ets_emissions_by_period_mt(n: pypsa.Network) -> dict[int, float]:
    """ETS-covered emissions of a multi-period network, Mt/yr per period."""
    w = n.snapshot_weightings.generators
    result = {}
    for period in n.investment_periods:
        sns = w.index[w.index.get_level_values("period") == period]
        nyears = float(w.loc[sns].sum()) / 8760
        result[int(period)] = _ets_emissions_t(n, sns, period) / 1e6 / nyears
    return result


def linked_ets_emissions_by_period_mt(
    n: pypsa.Network, countries, shares: dict
) -> dict[int, float]:
    """
    ETS-covered emissions of the linked countries (`countries`, e.g. GB)
    of a multi-period network, Mt/yr per period: their own links with the ETS
    scope, EU-level links with the countries' share of the demand they serve
    (`shares`: country_shares) instead of the ETS countries' share. Gross: the
    removal credit, e-fuel zero-rating and fossil CCU charge count as EU.
    """
    ets = _ets_definitions()
    w = n.snapshot_weightings.generators
    periods = [int(p) for p in n.investment_periods]
    eu_share = json.loads(os.environ.get("ETS_EU_LEVEL_SHARE", "{}"))
    result = dict.fromkeys(periods, 0.0)
    if not countries:
        return result
    for carrier, (bus_col, eff_col) in ets.ETS_CO2_PORTS.items():
        links = n.links[n.links.carrier == carrier]
        links = links[links[bus_col].map(n.buses.carrier) == "co2"]
        links = links.loc[links.index.intersection(n.links_t.p0.columns)]
        if links.empty:
            continue
        location = ets.link_countries(n, links)
        scope = ets.ets_scope(n, links, periods)
        eff = ets.port_efficiency(links, eff_col)
        eu_level = location.isna()
        for period in periods:
            sns = w.index[w.index.get_level_values("period") == period]
            weight = location.isin(countries).astype(float)
            if eu_level.any():
                own = sum(shares[c][str(period)].get(carrier, 0.0) for c in countries)
                pool = eu_share.get(str(period), {}).get(carrier, 1.0)
                weight[eu_level] = own / pool if pool > 0 else 0.0
            flow = n.links_t.p0.loc[sns, links.index].mul(w.loc[sns], axis=0).sum()
            nyears = float(w.loc[sns].sum()) / 8760
            result[period] += (
                float((flow * eff * scope.loc[period] * weight).sum()) / 1e6 / nyears
            )
    return result


def atmosphere_emissions_mt(n: pypsa.Network) -> float:
    """
    Net emissions to the atmosphere of all modelled countries (inflow of the
    "co2 atmosphere" store) of a single-horizon network, Mt/yr.
    """
    w = n.snapshot_weightings
    flow = -n.stores_t.p["co2 atmosphere"] * w.stores
    return float(flow.sum()) / 1e6 / (float(w.generators.sum()) / 8760)


def atmosphere_emissions_by_period_mt(n: pypsa.Network) -> dict[int, float]:
    """As atmosphere_emissions_mt, for a multi-period network, per period."""
    w = n.snapshot_weightings
    flow = -n.stores_t.p["co2 atmosphere"] * w.stores
    result = {}
    for period in n.investment_periods:
        sel = w.index.get_level_values("period") == period
        result[int(period)] = (
            float(flow[sel].sum()) / 1e6 / (float(w.generators[sel].sum()) / 8760)
        )
    return result


def eu_level_shares(resources_dir: Path, horizons) -> dict[str, dict[str, float]]:
    """
    ETS_EU_LEVEL_SHARE: {"year": {carrier: ETS countries' share}} from the
    per-node industrial energy demand of each horizon.
    """
    ets_countries = _ets_definitions().ETS_COUNTRIES
    shares = {}
    for year in horizons:
        demand = pd.read_csv(
            Path(resources_dir) / f"industrial_energy_demand_{year}.csv", index_col=0
        )
        eu = demand.index.str[:2].isin(ets_countries)
        shares[str(year)] = {}
        for carrier, weights in EU_LEVEL_SHARE_COLUMNS.items():
            total = sum(w * demand[col] for col, w in weights.items())
            shares[str(year)][carrier] = (
                float(total[eu].sum() / total.sum()) if total.sum() > 0 else 1.0
            )
    return shares


def country_shares(
    resources_dir: Path, horizons, countries
) -> dict[str, dict[str, dict[str, float]]]:
    """
    OUTSIDE_ETS_COUNTRY_SHARE: {"<country>": {"year": {carrier: share}}}, each
    country's share of the demand served by the EU-level links, from the
    per-node industrial energy demand of each horizon.
    """
    out = {c: {} for c in countries}
    if not countries:
        return out
    for year in horizons:
        demand = pd.read_csv(
            Path(resources_dir) / f"industrial_energy_demand_{year}.csv", index_col=0
        )
        for country in countries:
            sel = demand.index.str[:2] == country
            out[country][str(year)] = {}
            for carrier, weights in EU_LEVEL_SHARE_COLUMNS.items():
                total = sum(w * demand[col] for col, w in weights.items())
                out[country][str(year)][carrier] = (
                    float(total[sel].sum() / total.sum()) if total.sum() > 0 else 0.0
                )
    return out


def _port_flows_t(n: pypsa.Network, links: pd.DataFrame, port_map: dict) -> pd.Series:
    """Weighted CO2 per link (t) of `links` at the ports of `port_map` {carrier: (bus, eff)}."""
    ets = _ets_definitions()
    w = n.snapshot_weightings.generators
    out = {}
    for carrier, (bus_col, eff_col) in port_map.items():
        sel = links[links.carrier == carrier]
        sel = sel[sel[bus_col].map(n.buses.carrier) == "co2"]
        if sel.empty:
            continue
        p0 = n.links_t.p0[sel.index.intersection(n.links_t.p0.columns)]
        eff = ets.port_efficiency(sel.loc[p0.columns], eff_col)
        out.update(p0.mul(w, axis=0).sum().mul(eff).to_dict())
    return pd.Series(out, dtype=float)


def outside_ets_emissions_mt(
    n: pypsa.Network, horizon: int, countries, shares: dict
) -> dict[str, float]:
    """
    Emissions of the ETS-covered carriers per non-ETS country (Mt/yr) of a
    single-horizon network: own links in full, EU-level links with the
    country's share (country_shares).
    """
    ets = _ets_definitions()
    transport = ets.TRANSPORT_ETS_CARRIERS
    coverage = json.loads(os.environ.get("OUTSIDE_ETS_TRANSPORT_COVERAGE", "{}"))
    links = n.links[n.links.carrier.isin(ets.ETS_CO2_PORTS)]
    flows = _port_flows_t(n, links, ets.ETS_CO2_PORTS)
    location = ets.link_countries(n, links.loc[flows.index])
    nyears = float(n.snapshot_weightings.generators.sum()) / 8760
    result = {}
    for country in countries:
        # aviation and shipping with the country's own coverage share
        cov = coverage.get(country, {}).get(str(horizon), {})
        factor = links.loc[flows.index, "carrier"].map(
            lambda c: float(cov.get(c, 0.0)) if c in transport else 1.0
        )
        own = flows[location == country].mul(factor[location == country]).sum()
        eu = flows[location.isna()]
        share = shares.get(country, {}).get(str(horizon), {})
        eu = sum(v * share.get(links.at[i, "carrier"], 0.0) for i, v in eu.items())
        result[country] = float(own + eu) / 1e6 / nyears
    return result


def esr_emissions_mt(n: pypsa.Network) -> float:
    """
    Emissions in the Effort Sharing-like scope of EsrCap (Mt/yr) of a
    single-horizon network: net atmosphere inflow minus all emissions of the
    ETS-covered carriers and of ESR_EXCLUDED_CARRIERS.
    """
    ets = _ets_definitions()
    w = n.snapshot_weightings.generators
    nyears = float(w.sum()) / 8760
    links = n.links[n.links.carrier.isin(ets.ETS_CO2_PORTS)]
    excluded_t = _port_flows_t(n, links, ets.ETS_CO2_PORTS).sum()
    other = n.links[n.links.carrier.isin(ets.ESR_EXCLUDED_CARRIERS)]
    for col in [c for c in other.columns if c.startswith("bus") and c != "bus0"]:
        k = col[3:]
        eff_col = f"efficiency{k}" if k != "1" else "efficiency"
        if eff_col not in other:
            continue
        sel = other[(other[col].map(n.buses.carrier) == "co2") & (other[eff_col] > 0)]
        if sel.empty:
            continue
        p0 = n.links_t.p0[sel.index.intersection(n.links_t.p0.columns)]
        excluded_t += float(
            p0.mul(w, axis=0).sum().mul(sel.loc[p0.columns, eff_col]).sum()
        )
    return atmosphere_emissions_mt(n) - excluded_t / 1e6 / nyears


def dump_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1), encoding="utf-8")
