# SPDX-FileCopyrightText: : 2023- The PyPSA-Eur Authors
#
# SPDX-License-Identifier: MIT
"""
Clean myopia-vs-perfect-foresight comparison, isolating foresight mode as the
ONLY variable that differs between the two solves.

Fixed, identical parameters (both solves): EU27 (25 countries, 29-cluster
minimum), 6h temporal resolution, no MSR (no outer convergence loop - the ETS
cap is a plain exogenous linear trajectory, not derived from an iterative
bank/allowance simulation), whole-economy CO2Limit disabled (flat 1000% of
reference for every horizon) so it can never compete with or mask
the ETS-specific cap. Both runs use the SAME run.name
(pathway_myopia_vs_perfect_eu27) so they consume byte-identical upstream
resources - prepare_sector_network's output does not depend on foresight
mode for myopic/perfect (prepare_sector_network.py branches identically on
`foresight in ["myopic", "perfect"]`).

ETS cap: linear decline from 1000 Mt/yr (2025) to 200 Mt/yr (2040), applied
to ETS_CO2_PORTS (power, CHP, industry - see data/custom_extra_functionality.py)
via the existing, already-validated EtsCap / EtsCap-{period} mechanisms:
- Myopic: ETS_CAP_MT (one flat scalar), set fresh before EACH horizon's own
  separate snakemake invocation - four sequential solves, each chained from
  the previous via the standard add_brownfield mechanism.
- Perfect: ETS_CAP_MT_BY_YEAR (one JSON {year: Mt/yr} dict), set once for a
  single combined multi-period solve (bypassing the PyPSA >=1.0
  "perfect foresight not supported" guard via ETS_MSR_ALLOW_PYPSA1_PERFECT,
  same as the other perfect-foresight runs).

No outer convergence loop is needed in either case, since there is no MSR
feedback - the cap values are fixed in advance, not refined from a solved
network's own emissions.

Run manually from the repo root, inside the pixi environment:

    pixi run python scripts/run_myopia_vs_perfect_eu27.py

This first comparison is kept for its helpers, used by the later drivers; its
base configs (MYOPIC_CONFIG, PERFECT_CONFIG) are not part of the repository.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pypsa

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "data"))

from custom_extra_functionality import (  # noqa: E402
    ETS_CO2_PORTS,
    ets_scope,
    port_efficiency,
)

RUN_NAME = "pathway_myopia_vs_perfect_eu27"
# 29 for the EU27 runs; ETS_CLUSTERS=39 for the 34-country variant (_eur34)
CLUSTERS = int(os.environ.get("ETS_CLUSTERS", "29"))
# Reduced from [2025, 2030, 2035, 2040] after the 4-period perfect-foresight
# solve hit a genuine Gurobi "Out of memory" OOM during barrier factorization
# (59.76M rows / 28.81M cols pre-presolve - too large for this machine under
# the barrier method). Down to just the first 2 points on the SAME cap
# trajectory (see CAP_ANCHOR_* below) - matches the scale of the EU27
# 2-period solves already validated to work reliably.
HORIZONS = [2025, 2030]

# Fixed reference anchors for "cap declining linearly from 1000 in 2025 to
# 200 in 2040" - kept independent of HORIZONS so reducing the solved window
# doesn't change the underlying trajectory definition, only how much of it
# gets solved.
CAP_ANCHOR_START_YEAR = 2025
CAP_ANCHOR_END_YEAR = 2040
CAP_START_MT = 1000.0
CAP_END_MT = 200.0

MYOPIC_CONFIG = str(
    REPO_ROOT / "config" / "_myopia_vs_perfect_eu27_myopic.generated.yaml"
)
PERFECT_CONFIG = str(
    REPO_ROOT / "config" / "_myopia_vs_perfect_eu27_perfect.generated.yaml"
)
CERT_BUNDLE = os.environ.get("ETS_MSR_CERT_BUNDLE")

RESULTS_DIR = REPO_ROOT / "results" / RUN_NAME


def cap_for_year(year: int) -> float:
    # linear path through the two anchors, held at 0 once it reaches 0
    span = CAP_ANCHOR_END_YEAR - CAP_ANCHOR_START_YEAR
    return max(
        0.0,
        CAP_START_MT
        + (CAP_END_MT - CAP_START_MT) * (year - CAP_ANCHOR_START_YEAR) / span,
    )


def base_env() -> dict:
    env = os.environ.copy()
    if CERT_BUNDLE:
        env["CURL_CA_BUNDLE"] = CERT_BUNDLE
        env["SSL_CERT_FILE"] = CERT_BUNDLE
        env["REQUESTS_CA_BUNDLE"] = CERT_BUNDLE
    env["GDAL_HTTP_UNSAFESSL"] = "YES"
    return env


def run_snakemake(configfile: str, env: dict, target: Path) -> None:
    if target.exists():
        target.unlink()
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
    print(f"[run_myopia_vs_perfect_eu27] snakemake -> {rel_target}", flush=True)
    subprocess.run(cmd, cwd=REPO_ROOT, env=env, check=True)


def myopic_target(horizon: int) -> Path:
    return RESULTS_DIR / "networks" / f"base_s_{CLUSTERS}___{horizon}.nc"


def perfect_target() -> Path:
    return RESULTS_DIR / "networks" / f"base_s_{CLUSTERS}___brownfield_all_years.nc"


def measure_ets_emissions_flat_mt(
    n: "pypsa.Network", horizon: int | None = None
) -> float:
    """
    Single-horizon (flat snapshot index) ETS-covered emissions, Mt/yr
    (horizon: needed for the ETS scope of EU-level links when non-EU countries
    are modelled).
    """
    weighting = n.snapshot_weightings.generators
    nyears = weighting.sum() / 8760
    total_t = 0.0
    for carrier, (bus_col, eff_col) in ETS_CO2_PORTS.items():
        links = n.links[n.links.carrier == carrier]
        links = links[links[bus_col].map(n.buses.carrier) == "co2"]
        if links.empty:
            continue
        p0 = n.links_t.p0[n.links_t.p0.columns.intersection(links.index)]
        eff = port_efficiency(links.loc[p0.columns], eff_col)
        eff = eff * ets_scope(n, links.loc[p0.columns], [horizon]).loc[horizon]
        total_t += p0.mul(weighting, axis=0).mul(eff, axis=1).sum().sum()
    return total_t / 1e6 / nyears


def measure_ets_emissions_by_period_mt(n: "pypsa.Network") -> dict[int, float]:
    """Multi-period (MultiIndex snapshot) ETS-covered emissions, Mt/yr per period."""
    weighting = n.snapshot_weightings.generators
    result = {}
    for period in n.investment_periods:
        period_snapshots = weighting.index[
            weighting.index.get_level_values("period") == period
        ]
        nyears = weighting.loc[period_snapshots].sum() / 8760
        total_t = 0.0
        for carrier, (bus_col, eff_col) in ETS_CO2_PORTS.items():
            links = n.links[n.links.carrier == carrier]
            links = links[links[bus_col].map(n.buses.carrier) == "co2"]
            if links.empty:
                continue
            p0 = n.links_t.p0.loc[
                period_snapshots, n.links_t.p0.columns.intersection(links.index)
            ]
            eff = port_efficiency(links.loc[p0.columns], eff_col)
            eff = eff * ets_scope(n, links.loc[p0.columns], [period]).loc[period]
            total_t += (
                p0.mul(weighting.loc[period_snapshots], axis=0)
                .mul(eff, axis=1)
                .sum()
                .sum()
            )
        result[int(period)] = total_t / 1e6 / nyears
    return result


def measure_atmosphere_emissions_by_period_mt(n: "pypsa.Network") -> dict[int, float]:
    """
    Net emissions to the atmosphere of all modelled countries, Mt/yr per
    period (inflow of the "co2 atmosphere" store).
    """
    w = n.snapshot_weightings
    flow = -n.stores_t.p["co2 atmosphere"] * w.stores
    result = {}
    for period in n.investment_periods:
        sel = w.index.get_level_values("period") == period
        result[int(period)] = flow[sel].sum() / 1e6 / (w.generators[sel].sum() / 8760)
    return result


def run_myopic() -> dict[int, dict]:
    env = base_env()
    result = {}
    for horizon in HORIZONS:
        cap = cap_for_year(horizon)
        env["ETS_CAP_MT"] = str(cap)
        print(
            f"[run_myopia_vs_perfect_eu27] MYOPIC horizon={horizon} "
            f"ETS_CAP_MT={cap:.2f} Mt/yr",
            flush=True,
        )
        run_snakemake(MYOPIC_CONFIG, env, myopic_target(horizon))
        n = pypsa.Network(str(myopic_target(horizon)))
        price = n.meta.get("ets_cap_shadow_price_eur_per_t")
        achieved = measure_ets_emissions_flat_mt(n)
        result[horizon] = {
            "cap_mt": cap,
            "price_eur_per_t": price,
            "achieved_mt": achieved,
        }
        print(
            f"[run_myopia_vs_perfect_eu27] MYOPIC horizon={horizon} result: "
            f"{result[horizon]}",
            flush=True,
        )
    return result


def run_perfect() -> dict[int, dict]:
    env = base_env()
    env["ETS_MSR_ALLOW_PYPSA1_PERFECT"] = "1"
    caps_by_year = {str(y): cap_for_year(y) for y in HORIZONS}
    env["ETS_CAP_MT_BY_YEAR"] = json.dumps(caps_by_year)
    print(
        f"[run_myopia_vs_perfect_eu27] PERFECT ETS_CAP_MT_BY_YEAR={caps_by_year}",
        flush=True,
    )
    run_snakemake(PERFECT_CONFIG, env, perfect_target())
    n = pypsa.Network(str(perfect_target()))
    prices = n.meta.get("ets_cap_shadow_price_eur_per_t_by_year", {})
    achieved = measure_ets_emissions_by_period_mt(n)
    result = {}
    for horizon in HORIZONS:
        result[horizon] = {
            "cap_mt": cap_for_year(horizon),
            "price_eur_per_t": prices.get(str(horizon)),
            "achieved_mt": achieved.get(horizon),
        }
        print(
            f"[run_myopia_vs_perfect_eu27] PERFECT horizon={horizon} result: "
            f"{result[horizon]}",
            flush=True,
        )
    return result


def main() -> None:
    myopic = run_myopic()
    perfect = run_perfect()

    print("\n[run_myopia_vs_perfect_eu27] FINAL COMPARISON", flush=True)
    print(
        f"{'year':>6} {'cap_mt':>10} {'myopic_€/t':>12} {'perfect_€/t':>12} "
        f"{'myopic_achieved':>16} {'perfect_achieved':>17}",
        flush=True,
    )
    for horizon in HORIZONS:
        m = myopic[horizon]
        p = perfect[horizon]
        print(
            f"{horizon:>6} {m['cap_mt']:>10.2f} "
            f"{m['price_eur_per_t']:>12.4f} {p['price_eur_per_t']:>12.4f} "
            f"{m['achieved_mt']:>16.2f} {p['achieved_mt']:>17.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
