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

Emissions are measured in model units (Mt/yr of the modelled ETS coverage);
SCOPE_SCALE converts them to real EU ETS1 units.
"""

import importlib.util
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pypsa
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent

# files of the shared-resources folders each run keeps for itself: the composed
# networks and the compose logs/benchmarks (parallel runs would share them)
PER_RUN = ["networks/composed", "compose_network"]

NOM = {
    "Generator": "p_nom",
    "Link": "p_nom",
    "Store": "e_nom",
    "StorageUnit": "p_nom",
    "Line": "s_nom",
}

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
    subprocess.run(
        [*cmd, "--", *rel_targets], cwd=REPO_ROOT, env=env or base_env(), check=True
    )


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
    return Path(path).resolve().relative_to(REPO_ROOT).as_posix()


def window_config(
    path: Path,
    run: str,
    shared_resources: str,
    years: list[int] | tuple[int, ...],
    brownfield_network: Path | None,
    extra: dict | None = None,
) -> Path:
    """
    Config overlay of one rolling window (or a whole perfect-foresight run):
    perfect foresight over `years`, resources shared with the base run except
    the composed networks.
    """
    overlay = {
        "run": {
            "name": run,
            "shared_resources": {
                "policy": shared_resources,
                "exclude": PER_RUN,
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
    into one link per line or DC link with the summed capacity, without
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
    n.remove("Link", dc.index)
    n.add("Link", merged.index, **merged)


def fix_horizon_at_solution(
    n: pypsa.Network, solved: pypsa.Network, horizon: int, margin: float = 0.0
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
    """
    changed = 0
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
        df.loc[names, nom] = opt[names].values * (1 + margin)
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
        f"[ets] fixed {changed} assets of {horizon} at the solved optimum", flush=True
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


def dump_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1), encoding="utf-8")
