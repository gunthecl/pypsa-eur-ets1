# SPDX-FileCopyrightText: : 2023- The PyPSA-Eur Authors
#
# SPDX-License-Identifier: MIT
"""
Transmission path per corridor of the clustered network: the existing grid
in 2025, then the TYNDP/NEP projects by commissioning year (upper bound for
the model's grid expansion, enforced by GridPath constraints in
data/custom_extra_functionality.py via env GRID_PATH_FILE).

- Existing grid: the OSM grid of networks/base.nc (AC lines, thermal s_nom)
  and the existing DC links of networks/base_s_<clusters>.nc, aggregated to
  corridors (sorted pair of cluster buses) with the busmaps.
- Projects: transmission_projects/new_lines.csv (s_nom) and new_links.csv
  (p_nom from data/transmission_projects/<source>/new_links.csv, since the
  pipeline sets new link capacities to zero), already filtered by status.
  Projects whose commissioning year has passed but which are not in the OSM
  grid count from the first period after 2025.
- Period p allows all projects commissioned by year p. The project lists end
  around 2040, so the grid stays at that level afterwards.

PyPSA-Eur's clustering puts every project line into the clustered network
regardless of its commissioning year; scale_lines_to_existing() scales the
lines of each corridor back to the existing capacity.

    pixi run python scripts/build_grid_path.py <resources dir> <out.csv>
"""

import sys
from pathlib import Path

import pandas as pd
import pypsa

REPO_ROOT = Path(__file__).resolve().parent.parent
PERIODS = list(range(2025, 2061, 5))
FIRST_PERIOD = PERIODS[0]
PROJECT_SOURCES = ["tyndp2020", "nep", "manual"]


def corridor(bus0: pd.Series, bus1: pd.Series) -> pd.Series:
    return pd.Series([" | ".join(sorted(p)) for p in zip(bus0, bus1)], index=bus0.index)


def cluster_map(resources: Path, clusters: int):
    bm1 = (
        pd.read_csv(resources / "busmap_base_s.csv", index_col=0).squeeze().astype(str)
    )
    bm2 = (
        pd.read_csv(resources / f"busmap_base_s_{clusters}.csv", index_col=0)
        .squeeze()
        .astype(str)
    )
    return lambda buses: buses.astype(str).map(lambda b: bm2.get(bm1.get(b, b)))


def cross_cluster(df: pd.DataFrame, to_cluster, cap: pd.Series) -> pd.DataFrame:
    out = pd.DataFrame(
        {"bus0": to_cluster(df.bus0), "bus1": to_cluster(df.bus1), "mw": cap}
    ).dropna()
    out = out[out.bus0 != out.bus1]
    out["corridor"] = corridor(out.bus0, out.bus1)
    return out


def build(resources: Path, clusters: int = 29) -> pd.DataFrame:
    to_cluster = cluster_map(resources, clusters)
    base = pypsa.Network(resources / "networks" / "base.nc")
    clustered = pypsa.Network(resources / "networks" / f"base_s_{clusters}.nc")

    ac_existing = (
        cross_cluster(base.lines, to_cluster, base.lines.s_nom)
        .groupby("corridor")
        .mw.sum()
    )
    dc = clustered.links[clustered.links.carrier == "DC"]
    dc = dc.assign(corridor=corridor(dc.bus0, dc.bus1))
    dc_existing = dc.groupby("corridor").p_nom.sum()

    tp = resources / "transmission_projects"
    new_lines = pd.read_csv(
        tp / "new_lines.csv", index_col=0, dtype={"bus0": str, "bus1": str}
    )
    new_links = pd.read_csv(
        tp / "new_links.csv", index_col=0, dtype={"bus0": str, "bus1": str}
    )
    raw = pd.concat(
        [
            pd.read_csv(
                REPO_ROOT / "data" / "transmission_projects" / s / "new_links.csv",
                index_col=0,
            )
            for s in PROJECT_SOURCES
        ]
    )
    raw = raw[~raw.index.duplicated()]
    new_links["p_nom"] = raw.p_nom.reindex(new_links.index).fillna(0)
    projects = pd.concat(
        [
            cross_cluster(new_lines, to_cluster, new_lines.s_nom).assign(
                build_year=new_lines.build_year, kind="AC"
            ),
            cross_cluster(new_links, to_cluster, new_links.p_nom).assign(
                build_year=new_links.build_year, kind="DC"
            ),
        ]
    )
    projects["year"] = projects.build_year.clip(lower=FIRST_PERIOD + 1)

    corridors = sorted(
        set(ac_existing.index)
        | set(dc_existing.index)
        | set(projects.corridor)
        | set(corridor(clustered.lines.bus0, clustered.lines.bus1))
    )
    rows = []
    for c in corridors:
        ac0, dc0 = float(ac_existing.get(c, 0.0)), float(dc_existing.get(c, 0.0))
        pc = projects[projects.corridor == c]
        for p in PERIODS:
            built = pc[pc.year <= p]
            ac = ac0 + built[built.kind == "AC"].mw.sum()
            dcp = dc0 + built[built.kind == "DC"].mw.sum()
            rows.append(
                {
                    "corridor": c,
                    "period": p,
                    "ac_existing_mw": round(ac0, 1),
                    "ac_mw": round(ac, 1),
                    "dc_mw": round(dcp, 1),
                    "cap_mw": round(ac + dcp, 1),
                }
            )
    return pd.DataFrame(rows)


def scale_lines_to_existing(n: pypsa.Network, path: pd.DataFrame) -> float:
    """
    Scale the lines of each corridor to its existing AC capacity (2025):
    s_nom and s_nom_min. Returns the removed capacity (MW).
    """
    if n.lines.empty:
        return 0.0
    existing = path[path.period == FIRST_PERIOD].set_index("corridor").ac_existing_mw
    c = corridor(n.lines.bus0, n.lines.bus1)
    total = n.lines.s_nom.groupby(c).sum()
    factor = (
        (existing.reindex(total.index).fillna(0) / total.where(total > 0))
        .fillna(1)
        .clip(upper=1)
    )
    f = c.map(factor)
    removed = float((n.lines.s_nom * (1 - f)).sum())
    n.lines["s_nom"] *= f
    n.lines["s_nom_min"] = n.lines.s_nom_min.clip(upper=n.lines.s_nom)
    return removed


if __name__ == "__main__":
    resources, out = Path(sys.argv[1]), Path(sys.argv[2])
    df = build(resources)
    df.to_csv(out, index=False)
    tot = df.groupby("period")[["ac_mw", "dc_mw", "cap_mw"]].sum() / 1e3
    print(f"wrote {out}: {df.corridor.nunique()} corridors\n{tot.round(1)}")
