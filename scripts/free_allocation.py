# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""
Free allocation per industry sector for a finished ETS run (post-processing;
the optimisation does not see it).

    allocation(sector, year) = real allocation 2025
        x benchmark 2026-30 / benchmark 2021-25
        x activity of the run (year / 2025)
        x scale to the Commission's total for 2026-2030, at most the legal
          share of the cap after 2030 (msr_simulation)
        x CBAM factor (CBAM goods only)

Real allocation 2025: Commission, verified emissions 2025, by activity code
(EU27, IS, LI, NO; stationary). Benchmarks: Regulations (EU) 2021/447 and
2026/1412. The benchmarks stay at their 2026-30 values after 2030 (assumption).
Activity codes without a product in the model keep their 2025 activity
(also scrap steel, whose electric arc furnaces stay exogenous).
Direct reduced iron gets the hot metal benchmark (Regulation (EU) 2019/331,
Annex I), so iron counts as blast furnace plus direct reduction.

Sources:
- total 2025-2030, share of CBAM goods: COM(2026) 596, Table 4 and Section 3.3,
  https://data.consilium.europa.eu/doc/document/ST-15651-2026-INIT/en/pdf
- allocation 2025 by activity: https://climate.ec.europa.eu/document/download/53018483-62b3-499e-9ab9-b4a831cc44f4_en?filename=verified_emissions_2025_en.xlsx
- auction share, CBAM factor: Directive 2003/87/EC, Art. 10(1), 10a(1a),
  https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX:02003L0087-20240301
- review rules: https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:52026PC0616
- benchmarks: https://eur-lex.europa.eu/eli/reg_impl/2026/1412/oj/eng,
  https://eur-lex.europa.eu/eli/reg_impl/2021/447/oj/eng
- hot metal definition: https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX:02019R0331-20240101

Input: the two report data files (period data and CO2 by carrier).
    python scripts/free_allocation.py reports/heat_report_data.json \
        reports/heat_report_data2.json --run <run id> [--out table.csv]
"""

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import msr_simulation as msr  # noqa: E402

PERIODS = [2025, 2030, 2035, 2040]
# scrap steel in the EU27 2025 x benchmark 2021-25
EAF_2025_MT = 57.0 * 0.215

# sector, allocation 2025 (Mt), benchmark ratio, CBAM good, activity driver.
# Ratio for groups with several benchmarks: the main products; heat and fuel
# benchmark (31.2 / 47.3, 28.1 / 42.6) where no product benchmark dominates.
ALLOCATION = [
    ("Iron and steel", 106.15 + 4.19 - EAF_2025_MT, 1.248 / 1.288, True, "iron"),
    ("Iron and steel", EAF_2025_MT, 0.142 / 0.215, True, None),  # scrap steel
    ("Iron and steel", 3.20, 0.143 / 0.217, True, "iron"),  # coke
    ("Iron and steel", 1.67, 0.086 / 0.157, True, "iron"),  # ore agglomeration
    ("Iron and steel", 7.06, 28.1 / 42.6, True, None),  # processing
    ("Cement and lime", 87.38 + 2.60, 0.656 / 0.693, True, "cement"),
    ("Cement and lime", 15.78, 0.693 / 0.725, False, None),  # lime
    ("Aluminium", 5.33 + 0.86, 1.423 / 1.464, True, None),
    ("Ammonia, nitric acid, hydrogen", 11.75, 1.522 / 1.570, True, "ammonia"),
    ("Ammonia, nitric acid, hydrogen", 2.81, 0.151 / 0.230, True, "ammonia"),
    # hydrogen: product definition changed, so no ratio of the two values
    ("Ammonia, nitric acid, hydrogen", 5.39, 1.0, True, None),
    ("Steam cracking and organic chemicals", 29.69, 0.638 / 0.681, False, "HVC"),
    ("Refining", 66.69 + 6.22, 0.0232 / 0.0228, False, "refining"),
    ("Glass, ceramics, mineral wool", 11.11 + 0.22, 0.242 / 0.290, False, None),
    ("Glass, ceramics, mineral wool", 6.93 + 0.31, 0.083 / 0.106, False, None),
    ("Glass, ceramics, mineral wool", 1.19 + 0.29, 0.341 / 0.536, False, None),
    ("Pulp and paper", 4.73, 0.040 / 0.046, False, None),
    ("Pulp and paper", 14.41 + 1.32, 0.159 / 0.242, False, None),
    ("Other chemicals and metals", 6.16 + 0.55 + 0.67, 28.1 / 42.6, False, None),
    ("Other chemicals and metals", 1.12, 1.048 / 1.485, False, None),  # carbon black
    ("Other chemicals and metals", 3.76, 1.122 / 0.753, False, None),  # soda ash
    (
        "Heat and boilers (food, chemicals, district heat, ...)",
        70.20 + 1.83,
        31.2 / 47.3,
        False,
        None,
    ),
]
OTHER = "Other industry"
# sectors whose fuel use the model only has as industry heat in total
OTHER_SECTORS = {
    "Aluminium",
    "Glass, ceramics, mineral wool",
    "Pulp and paper",
    "Other chemicals and metals",
    "Heat and boilers (food, chemicals, district heat, ...)",
}


def activities(prod: dict, co2: dict) -> dict[str, float]:
    """Activity of a period: production (Mt) and refining CO2 (EU27, Mt)."""
    return {
        "iron": prod.get("BOF|steel", 0.0) + prod.get("DRI|hbi", 0.0),
        "cement": prod.get("cement kiln|cement", 0.0),
        "ammonia": prod.get("Haber-Bosch|NH3", 0.0),
        "HVC": sum(v for k, v in prod.items() if k.endswith("|HVC")),
        "refining": co2.get("oil refining", 0.0),
    }


def emission_sector(carrier: str) -> str | None:
    """Sector of an industry CO2 carrier of the model, None outside industry."""
    if carrier.startswith("steel emission"):
        return "Iron and steel"
    if carrier.startswith("cement biogenic"):
        return None  # outside the ETS
    if carrier.startswith(("cement", "lime process")):
        return "Cement and lime"
    if carrier.startswith("HVC process"):
        return "Steam cracking and organic chemicals"
    if carrier.startswith("SMR"):
        return "Ammonia, nitric acid, hydrogen"
    if carrier == "oil refining":
        return "Refining"
    if carrier.startswith(
        ("process emissions", "chemicals process", "ferroalloys process")
    ):
        return OTHER
    if re.match(
        r"((gas|coal) for industry|heat\d+(-\d+|\+) industry (gas|coal|oil))( CC)?$",
        carrier,
    ):
        return OTHER
    return None


def allocation(act: dict, review: bool) -> pd.DataFrame:
    """Free allocation (Mt/yr) by sector and period."""
    rows = pd.DataFrame(ALLOCATION, columns=["sector", "mt", "ratio", "cbam", "driver"])
    # 2026-2030 total at the activity of 2025
    scale = msr.FREE_ALLOCATION_MT[2030] / (rows["mt"] * rows["ratio"]).sum()
    out = {2025: rows["mt"].groupby(rows["sector"], sort=False).sum()}
    for year in PERIODS[1:]:
        index = [act[year][r[4]] / act[2025][r[4]] if r[4] else 1.0 for r in ALLOCATION]
        mt = rows["mt"] * rows["ratio"] * index * scale
        limit = msr.free_allocation_before_cbam_mt(year, review)
        mt *= min(1.0, limit / mt.sum())
        mt *= rows["cbam"].map({True: msr.cbam_factor(year, review), False: 1.0})
        out[year] = mt.groupby(rows["sector"], sort=False).sum()
    return pd.DataFrame(out)


def sector_table(run: dict, co2: dict, review: bool) -> pd.DataFrame:
    """
    Free allocation, model emissions (EU27, Mt/yr), value of the allocation and
    CO2 cost it leaves (bn EUR/yr) by sector and period.
    """
    price = {int(p["period"]): p["price"] for p in run["periods"]}
    act = {
        y: activities(run["system"][str(y)]["prod_mt"], co2[str(y)]["atm_eu27"])
        for y in PERIODS
    }
    free = allocation(act, review)
    free = free.groupby(lambda s: OTHER if s in OTHER_SECTORS else s, sort=False).sum()
    emissions = pd.DataFrame(
        {
            y: pd.Series(co2[str(y)]["atm_eu27"]).groupby(emission_sector).sum()
            for y in PERIODS
        }
    ).fillna(0.0)
    table = pd.concat(
        {"free_mt": free.stack(), "emissions_mt": emissions.stack()}, axis=1
    )
    table = table.rename_axis(["sector", "year"])
    table["price"] = table.index.get_level_values("year").map(price)
    table["free_value_bn"] = table["free_mt"] * table["price"] / 1e3
    table["net_cost_bn"] = (
        (table["emissions_mt"] - table["free_mt"]) * table["price"] / 1e3
    )
    table["covered_pct"] = 100 * table["free_mt"] / table["emissions_mt"]
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("data")
    parser.add_argument("data2")
    parser.add_argument("--run", required=True)
    parser.add_argument("--out")
    args = parser.parse_args()
    run = json.loads(Path(args.data).read_text(encoding="utf-8"))[args.run]
    co2 = json.loads(Path(args.data2).read_text(encoding="utf-8"))[args.run]["sys2"]
    review = "_rv" in run["dir"]
    table = sector_table(run, co2, review)
    print(
        f"{args.run}: {'review rules' if review else 'current law'}\n{table.round(1).to_string()}"
    )
    if args.out:
        table.round(3).to_csv(args.out)


if __name__ == "__main__":
    main()
