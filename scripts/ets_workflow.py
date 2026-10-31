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
so only the composed networks are rebuilt per window.
"""

import os
import subprocess
from pathlib import Path

import pandas as pd
import pypsa
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent

NOM = {
    "Generator": "p_nom",
    "Link": "p_nom",
    "Store": "e_nom",
    "StorageUnit": "p_nom",
    "Line": "s_nom",
}


def run_snakemake(
    configfiles: list[Path], target: Path, env: dict | None = None, cores: int = 1
) -> None:
    """
    Build one target with the given config files (several files go after a
    single --configfile; a second --configfile would replace the first).
    """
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
        str(Path(target).relative_to(REPO_ROOT)),
    ]
    subprocess.run(cmd, cwd=REPO_ROOT, env=env or os.environ.copy(), check=True)


def window_config(
    path: Path,
    run: str,
    shared_resources: str,
    years: tuple[int, int],
    brownfield_network: Path | None,
) -> Path:
    """Config overlay of one rolling window."""
    overlay = {
        "run": {"name": run, "shared_resources": {"policy": shared_resources}},
        "foresight": "perfect",
        "planning_horizons": list(years),
        "ets_window": {
            "brownfield_network": (
                Path(brownfield_network).relative_to(REPO_ROOT).as_posix()
                if brownfield_network is not None
                else None
            )
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(overlay, sort_keys=False), encoding="utf-8")
    return path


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
    m.meta = dict(
        n.meta, ets_window_source=Path(window_nc).name, ets_window_period=period
    )
    out_nc.parent.mkdir(parents=True, exist_ok=True)
    m.export_to_netcdf(str(out_nc))
