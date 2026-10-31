# SPDX-FileCopyrightText: : 2023- The PyPSA-Eur Authors
#
# SPDX-License-Identifier: MIT
"""
Build the base run variant with TYNDP 2026 commodity prices
(pathway_myopia_vs_perfect_eu27_fixed25_730seg_2060_tyndp) from the existing
730seg 2025-2060 base run, without touching that run:

1. data/custom_costs_tyndp.csv = data/custom_costs.csv + fuel prices per
   planning horizon (FUEL_PRICES below): TYNDP 2026 Scenarios, National Trends
   (TYNDP2026Scenarios_Fuel_CO2_Prices.xlsx, sheet NT, EUR/GJ x 3.6) for
   2030-2050 (2045 interpolated, 2055/2060 held at 2050); 2025: gas 36 EUR/MWh
   (European Commission DG ENER market analysis), the other
   fuels held at their 2030 value. Gas = TYNDP "Natural Gas" (fossil; biogas is
   a separate carrier in the model), lignite = group G2 (DE, PL, SK, ...),
   oil = crude oil, uranium/nuclear = "Nuclear". The TYNDP CO2 price is not
   used (the ETS price is endogenous).
2. Scenario block, myopic and perfect-foresight configs (pointing to the new
   cost file) and a copy of the base run's resources.
3. Snakemake rebuilds everything that depends on the costs (processed costs,
   sector networks 2025-2060, the 2025 brownfield seed).
4. Myopic 2025 solve with the stylised 2025 cap, then the 2025 seed is fixed at
   that optimum (+1 %), as for the original fixed25 runs.

    pixi run python scripts/build_price_variant.py
"""

import copy
import json
import os
import shutil
import sys
from pathlib import Path

import pandas as pd
import pypsa
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "data"))

import build_grid_path  # noqa: E402
import run_myopia_vs_perfect_eu27_frozen25 as d  # noqa: E402

# --cdr: additionally DAC costs from Sievert, Schmidt & Steffen (2024), Joule 8,
# 979 (doi:10.1016/j.joule.2024.02.005): solid sorbent DACCS at 1 Gt/yr
# cumulative capacity, $374/tCO2 incl. transport and storage, taken as the 2050
# level; the technology-data path before 2050 is scaled by the same factor.
# BECCS costs: pending (source to be added).
CDR = "--cdr" in sys.argv
COST_TAG = "tyndp_cdr" if CDR else "tyndp"
# --eur34: all 34 countries of the default PyPSA-Eur list (EU27 without CY/MT,
# plus AL, BA, CH, GB, ME, MK, NO, RS, XK) on 39 clusters, built from scratch;
# run with ETS_CLUSTERS=39. Only EU countries count in the ETS
# (custom_extra_functionality.ets_scope).
EUR34_COUNTRIES = [
    "AL",
    "AT",
    "BA",
    "BE",
    "BG",
    "CH",
    "CZ",
    "DE",
    "DK",
    "EE",
    "ES",
    "FI",
    "FR",
    "GB",
    "GR",
    "HR",
    "HU",
    "IE",
    "IT",
    "LT",
    "LU",
    "LV",
    "ME",
    "MK",
    "NL",
    "NO",
    "PL",
    "PT",
    "RO",
    "RS",
    "SE",
    "SI",
    "SK",
    "XK",
]
# --eur26: the 24 countries of the EU27 runs plus GB and IE (IE is listed in the
# EU27 config but isolated without GB, so it never entered those runs); run
# with ETS_CLUSTERS=32 (GB 2 clusters, IE 1, as in eur34).
EUR26_COUNTRIES = sorted(
    set(EUR34_COUNTRIES) - {"AL", "BA", "CH", "ME", "MK", "NO", "RS", "XK"}
)
# --eur28: eur34 without the Western Balkans (AL, BA, ME, MK, RS, XK), i.e. eur26
# plus CH and NO; meant for --adm with ETS_CLUSTERS=28
EUR28_COUNTRIES = sorted(set(EUR34_COUNTRIES) - {"AL", "BA", "ME", "MK", "RS", "XK"})
VARIANTS = {
    "--eur34": ("_eur34", EUR34_COUNTRIES),
    "--eur26": ("_eur26", EUR26_COUNTRIES),
    "--eur28": ("_eur28", EUR28_COUNTRIES),
}
VARIANT = next((v for k, v in VARIANTS.items() if k in sys.argv), None)
COUNTRIES = VARIANT[1] if VARIANT else None
# --adm: one node per country (clustering mode administrative, level 0) instead
# of the per-country k-means clusters; run with ETS_CLUSTERS=<number of countries>
# (the wildcard is only a label in this mode)
ADM = "--adm" in sys.argv
# --suffix <s>: appended to the run name, for a rebuild with changed code or
# configs that must not reuse the networks of an earlier build
SUFFIX = sys.argv[sys.argv.index("--suffix") + 1] if "--suffix" in sys.argv else ""
TAG = COST_TAG + (VARIANT[0] if VARIANT else "") + ("_adm" if ADM else "") + SUFFIX
# --resolution <n>seg: time segments of the sector networks (default 730seg)
RES = (
    sys.argv[sys.argv.index("--resolution") + 1]
    if "--resolution" in sys.argv
    else "730seg"
)
DAC_TARGET_USD_PER_T = 374.0
USD_TO_EUR = 0.92  # assumption: price year of the paper not verified
MODEL_STORAGE_EUR_PER_T = 10.0  # co2_sequestration_cost, added by the model itself
DAC_ENERGY_2050_EUR_PER_T = (
    64.0  # 0.55 MWh_el x ~60 + 1.4 MWh_heat x ~22 EUR/MWh (model 2050)
)
FULL_LOAD_H = 8760.0
SRC = "pathway_myopia_vs_perfect_eu27_fixed25_730seg_2060"
NEW = f"pathway_myopia_vs_perfect_eu27_fixed25_{RES}_2060_{TAG}"
COSTS = REPO_ROOT / "data" / "custom_costs.csv"
COSTS_NEW = REPO_ROOT / "data" / f"custom_costs_{COST_TAG}.csv"
SCENARIOS = REPO_ROOT / "config" / "scenarios_pathway_2025.yaml"
HORIZONS = list(range(2025, 2061, 5))
GJ = 3.6  # EUR/GJ -> EUR/MWh
TYNDP_GJ = {  # TYNDP 2026 National Trends, EUR/net GJ: 2030, 2035, 2040, 2050
    "gas": (9.234024, 8.413222, 10.362627, 9.849626),
    "coal": (4.104011, 4.001410, 3.898810, 4.104011),
    "lignite": (2.390149, 2.390149, 2.390149, 2.390149),
    "oil": (14.261437, 15.236140, 16.210842, 20.212253),
    "uranium": (0.607745, 0.607745, 0.607745, 0.607745),
}
GAS_2025 = 36.0  # EUR/MWh, EC DG ENER market analysis


def price_path(
    v2030: float, v2035: float, v2040: float, v2050: float, v2025: float | None = None
) -> dict[int, float]:
    path = {
        2025: v2030 if v2025 is None else v2025,
        2030: v2030,
        2035: v2035,
        2040: v2040,
        2045: (v2040 + v2050) / 2,
        2050: v2050,
        2055: v2050,
        2060: v2050,
    }
    return path


FUEL_PRICES = {
    fuel: price_path(*(GJ * x for x in vals), v2025=GAS_2025 if fuel == "gas" else None)
    for fuel, vals in TYNDP_GJ.items()
}
FUEL_PRICES["nuclear"] = FUEL_PRICES["uranium"]  # nuclear plants burn uranium


def config(kind: str) -> Path:
    return (
        REPO_ROOT
        / "config"
        / f"_myopia_vs_perfect_eu27_fixed25_{RES}_2060_{TAG}_{kind}.generated.yaml"
    )


def dac_investment_rows() -> str:
    """
    Scaled DAC investment per horizon (EUR/(tCO2/h)) so that the 2050
    capital + fixed cost per tonne at full load equals the Sievert et al. value
    minus the model's own storage and energy costs.
    """
    raw = {
        y: float(
            pd.read_csv(
                REPO_ROOT / "data" / "costs" / "primary" / "v0.13.3" / f"costs_{y}.csv",
                index_col=[0, 1],
            ).loc[("direct air capture", "investment"), "value"]
        )
        for y in HORIZONS
    }
    capital_2050 = float(
        pd.read_csv(
            REPO_ROOT / "resources" / SRC / "costs_2050_processed.csv", index_col=0
        ).at["direct air capture", "capital_cost"]
    )
    target = (
        DAC_TARGET_USD_PER_T * USD_TO_EUR
        - MODEL_STORAGE_EUR_PER_T
        - DAC_ENERGY_2050_EUR_PER_T
    )
    factor = target / (capital_2050 / FULL_LOAD_H)
    print(
        f"[{TAG}] DAC: 2050 capital share {capital_2050 / FULL_LOAD_H:.1f} -> {target:.1f} EUR/t, "
        f"investment factor {factor:.3f}",
        flush=True,
    )
    source = "Sievert Schmidt & Steffen 2024 Joule (solid sorbent at 1 Gt) calibrated"
    return "".join(
        f"{y},direct air capture,investment,{raw[y] * factor:.1f},EUR/(tCO2/h),{source},"
        "scripts/build_price_variant.py\n"
        for y in HORIZONS
    )


def write_costs() -> None:
    text = COSTS.read_text(encoding="utf-8").rstrip("\n") + "\n"
    if CDR:
        text += dac_investment_rows()
    for fuel, path in FUEL_PRICES.items():
        for year, price in path.items():
            source = (
                "European Commission DG ENER market analysis"
                if (fuel, year) == ("gas", 2025)
                else "TYNDP 2026 Scenarios National Trends (Fuel_CO2_Prices.xlsx)"
            )
            text += f"{year},{fuel},fuel,{price:.4f},EUR/MWh,{source},scripts/build_price_variant.py\n"
    COSTS_NEW.write_text(text, encoding="utf-8")


def setup() -> None:
    if not VARIANT:  # country variants use the existing price variant's cost file
        write_costs()
    # country variants start from the price variant itself (its scenario block
    # and configs carry later changes, e.g. the sequestration path)
    src_run = f"{SRC}_{COST_TAG}" if VARIANT else SRC
    scenarios = yaml.safe_load(SCENARIOS.read_text(encoding="utf-8"))
    if NEW not in scenarios:
        block = copy.deepcopy(scenarios[src_run])
        # the scenario block overrides the configs' resolution_sector
        block["clustering"]["temporal"]["resolution_sector"] = RES
        if ADM:
            block["clustering"]["mode"] = "administrative"
            block["clustering"]["administrative"] = {"level": 0}
        nodes = "one node per country" if ADM else f"{d.CLUSTERS} clusters"
        what = (
            f"{len(COUNTRIES)} countries on {nodes}, {RES}"
            if VARIANT
            else "TYNDP 2026 commodity prices"
        )
        with open(SCENARIOS, "a", encoding="utf-8") as f:
            f.write(
                f"\n{NEW}:\n  # Copy of {src_run} with {what} (scripts/build_price_variant.py).\n"
                + "".join(
                    f"  {line}\n"
                    for line in yaml.safe_dump(block, sort_keys=False).splitlines()
                )
            )
    for kind in ("myopic", "perfect"):
        src = (
            REPO_ROOT
            / "config"
            / f"_myopia_vs_perfect_eu27_fixed25_730seg_2060{src_run[len(SRC) :]}_{kind}.generated.yaml"
        )
        text = src.read_text(encoding="utf-8")
        replacements = [(f"  - {src_run}\n", f"  - {NEW}\n")]
        if VARIANT:
            replacements += [
                (
                    countries_block(text),
                    "countries:\n" + "".join(f"- '{c}'\n" for c in COUNTRIES),
                ),
                (
                    "scenario:\n  clusters:\n  - 29\n",
                    f"scenario:\n  clusters:\n  - {d.CLUSTERS}\n",
                ),
            ]
            if RES != "730seg":
                replacements.append(
                    (
                        "    resolution_sector: 730seg\n",
                        f"    resolution_sector: {RES}\n",
                    )
                )
        else:
            replacements.append(
                (
                    "  custom_cost_fn: data/custom_costs.csv\n",
                    f"  custom_cost_fn: data/custom_costs_{COST_TAG}.csv\n",
                )
            )
        for old, new in replacements:
            if text.count(old) != 1:
                raise ValueError(f"'{old.strip()}' not found once in {src}")
            text = text.replace(old, new)
        config(kind).write_text(text, encoding="utf-8")
    resources = REPO_ROOT / "resources" / NEW
    if (
        not resources.exists() and not VARIANT
    ):  # other countries: resources are built from scratch
        shutil.copytree(REPO_ROOT / "resources" / SRC, resources)


def countries_block(text: str) -> str:
    """The top-level 'countries:' list of a config file, as text."""
    lines = text.splitlines(keepends=True)
    start = lines.index("countries:\n")
    end = start + 1
    while lines[end].startswith("- "):
        end += 1
    return "".join(lines[start:end])


def rebuild_sector_networks() -> None:
    """
    Rebuild the sector networks 2030-2060 only (the 2025 seed is already
    fixed): used when the first build skipped them.
    """
    d.RUN_NAME, d.RESULTS_DIR, d.RESOURCES_DIR = (
        NEW,
        REPO_ROOT / "results" / NEW,
        REPO_ROOT / "resources" / NEW,
    )
    env = d.base_env()
    env["PYTHONIOENCODING"] = "utf-8"
    for y in HORIZONS[1:]:
        d.run_snakemake(
            str(config("myopic")),
            env,
            d.RESOURCES_DIR / "networks" / f"base_s_{d.CLUSTERS}___{y}.nc",
        )


def main() -> None:
    if "--sector-networks-only" in sys.argv:
        rebuild_sector_networks()
        return
    setup()
    d.RUN_NAME, d.RESULTS_DIR, d.RESOURCES_DIR = (
        NEW,
        REPO_ROOT / "results" / NEW,
        REPO_ROOT / "resources" / NEW,
    )
    env = d.base_env()
    env["PYTHONIOENCODING"] = "utf-8"
    env["ETS_SPARSE_EMISSIONS"] = "1"
    nets = d.RESOURCES_DIR / "networks"
    # costs changed -> rebuild sector networks and the (unfixed) 2025 seed
    # (deleted first: run_snakemake skips existing targets otherwise, and the
    # copied files carry the old prices)
    for y in HORIZONS:
        d.run_snakemake(
            str(config("myopic")), env, nets / f"base_s_{d.CLUSTERS}___{y}.nc"
        )
    if d.GRID_PATH_FILE:
        # the clustered grid holds every TYNDP/NEP project line whatever its
        # commissioning year: scale it back to the existing grid; expansion
        # then follows the path (GridPath constraints, env GRID_PATH_FILE)
        path = build_grid_path.build(d.RESOURCES_DIR, d.CLUSTERS)
        path.to_csv(REPO_ROOT / d.GRID_PATH_FILE, index=False)
        for y in HORIZONS:
            f = nets / f"base_s_{d.CLUSTERS}___{y}.nc"
            n = pypsa.Network(str(f))
            removed = build_grid_path.scale_lines_to_existing(n, path)
            n.export_to_netcdf(str(f))
            print(
                f"[{TAG}] {f.name}: lines scaled to the existing grid (-{removed / 1e3:.1f} GW)",
                flush=True,
            )
    d.run_snakemake(
        str(config("myopic")), env, nets / f"base_s_{d.CLUSTERS}___2025_brownfield.nc"
    )
    # myopic 2025 optimum with the stylised 2025 cap, then fix the seed at it
    env["ETS_CAP_MT"] = str(d.cap_for_year(2025))
    env["ETS_EU_LEVEL_SHARE"] = json.dumps(d.eu_level_shares(d.RESOURCES_DIR, HORIZONS))
    solved = d.RESULTS_DIR / "networks" / f"base_s_{d.CLUSTERS}___2025.nc"
    d.run_snakemake(str(config("myopic")), env, solved)
    n = pypsa.Network(str(solved))
    print(
        f"[{TAG}] myopic 2025: ETS price {n.meta.get('ets_cap_shadow_price_eur_per_t')} EUR/t, "
        f"gas marginal cost {n.generators.marginal_cost.get('EU gas')}",
        flush=True,
    )
    # emissions of the 2025 optimum: the reference of the non-ETS cap path
    # (run_rolling_msr_fixed25.py --non-ets-reduction)
    os.environ["ETS_EU_LEVEL_SHARE"] = env["ETS_EU_LEVEL_SHARE"]
    nyears = n.snapshot_weightings.generators.sum() / 8760
    total = (
        float((-n.stores_t.p["co2 atmosphere"] * n.snapshot_weightings.stores).sum())
        / 1e6
        / nyears
    )
    ets = d.base.measure_ets_emissions_flat_mt(n, 2025)
    emissions = {"total_mt": total, "ets_mt": ets, "non_ets_mt": total - ets}
    (d.RESULTS_DIR / "emissions_2025.json").write_text(json.dumps(emissions, indent=1))
    print(f"[{TAG}] myopic 2025 emissions (Mt/yr): {emissions}", flush=True)
    del n
    d.fix_2025_at_solution(solved, margin=0.01)
    seed = pypsa.Network(str(nets / f"base_s_{d.CLUSTERS}___2025_brownfield.nc"))
    ext = sum(
        int(
            seed.static(c)[f"{nom}_extendable"][seed.static(c).build_year == 2025].sum()
        )
        for c, nom in [
            ("Generator", "p_nom"),
            ("Link", "p_nom"),
            ("Store", "e_nom"),
            ("StorageUnit", "p_nom"),
        ]
    )
    print(
        f"[{TAG}] 2025 seed fixed; extendable 2025 assets left: {ext}; gas price "
        f"{seed.generators.marginal_cost.get('EU gas')} EUR/MWh",
        flush=True,
    )


if __name__ == "__main__":
    main()
