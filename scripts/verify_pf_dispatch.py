# SPDX-FileCopyrightText: : 2023- The PyPSA-Eur Authors
#
# SPDX-License-Identifier: MIT

"""
Test 2 of the perfect-foresight verification: each investment period of a
solved perfect-foresight network, cut out as a single-year overnight network
with the capacities fixed at the PF result, dispatched with a plain annual ETS
cap (the myopic EtsCap, ETS_CAP_MT) set to the PF run's net ETS emissions of
that period. The cap's shadow price must equal the PF allowance price of the
period (the TnacBalance dual converted with -mu*Y/W in solve_network), and the
dispatch must reproduce the PF period (ETS emissions, credited removals,
electricity prices up to the period's objective weighting).

Inter-period links of the PF network are cut as follows: assets active in the
period only, capacities fixed at p_nom_opt; per-period cyclic stores and
storage units become cyclic; non-cyclic stores that run through all periods
start from the PF level at the end of the previous period; per-period global
constraints are kept for this period (the sequestration limit is added again
by prepare_network for the single year).

Usage:
    python scripts/verify_pf_dispatch.py --network results/<pf run>/networks/final.nc \
        --config config/<generated>.yaml --out results/verify_pf/test2 --periods 2030,2040
"""

import argparse
import copy
import json
import logging
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pypsa
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "data"))
sys.path.insert(0, str(REPO_ROOT))

import solve_network as sn  # noqa: E402
from custom_extra_functionality import ETS_CO2_PORTS, port_efficiency  # noqa: E402
from run_msr_myopic_fixed25 import SCOPE_SCALE  # noqa: E402
from run_rolling_msr_fixed25 import credit_max_real_mt  # noqa: E402

logger = logging.getLogger("verify_pf")

NOM = {
    "Generator": "p_nom",
    "Link": "p_nom",
    "Store": "e_nom",
    "StorageUnit": "p_nom",
    "Line": "s_nom",
}
STATIC = ["Carrier", "Bus", "Load", "Generator", "Link", "Store", "StorageUnit", "Line"]


def credit_max_model_mt(period: int) -> float:
    """Credit cap of a period in model units, as in the rolling run."""
    return SCOPE_SCALE * credit_max_real_mt(period)


def active(df: pd.DataFrame, period: int) -> pd.Series:
    """PyPSA's activity rule: build_year <= period < build_year + lifetime."""
    return (df.build_year <= period) & (period < df.build_year + df.lifetime)


def period_network(n: pypsa.Network, period: int) -> pypsa.Network:
    sns = n.snapshots[n.snapshots.get_level_values("period") == period]
    ts = pd.DatetimeIndex(sns.get_level_values("timestep"))
    m = pypsa.Network()
    m.set_snapshots(ts)
    m.snapshot_weightings = n.snapshot_weightings.loc[sns].set_axis(ts)

    periods = list(n.investment_periods)
    previous = periods[periods.index(period) - 1] if periods.index(period) > 0 else None

    for c in STATIC:
        df = n.static(c).copy()
        if df.empty:
            continue
        if c in NOM:
            nom = NOM[c]
            df = df[active(df, period)]
            df[nom] = df[f"{nom}_opt"]
            df[f"{nom}_min"] = 0.0
            df[f"{nom}_extendable"] = False
        if c == "Store":
            per = df.e_cyclic_per_period.astype(bool)
            df.loc[per, "e_cyclic"] = True
            through = ~df.e_cyclic & ~per & ~df.e_initial_per_period.astype(bool)
            if previous is not None:
                # only stores that also ran in the previous period carry its end
                # level; period-specific copies (e.g. a year's HVC waste stock,
                # see get_period_specific_assets) keep their own e_initial
                through &= active(df, previous)
            if previous is not None and through.any():
                last = n.snapshots[n.snapshots.get_level_values("period") == previous][
                    -1
                ]
                df.loc[through, "e_initial"] = (
                    n.stores_t.e.loc[last].reindex(df.index[through]).fillna(0).values
                )
            df["e_cyclic_per_period"] = False
            df["e_initial_per_period"] = False
        if c == "StorageUnit":
            per = df.cyclic_state_of_charge_per_period.astype(bool)
            df.loc[per, "cyclic_state_of_charge"] = True
            df["cyclic_state_of_charge_per_period"] = False
            df["state_of_charge_initial_per_period"] = False
        out_cols = [
            col
            for col in df.columns
            if col.endswith("_opt") or col in ("mu_upper", "mu_lower")
        ]
        m.add(c, df.index, **df.drop(columns=out_cols, errors="ignore"))

        inputs = n.components[c].attrs
        varying = inputs.index[inputs.varying & inputs.status.str.startswith("Input")]
        for k, ts_df in n.dynamic(c).items():
            if k not in varying or ts_df.empty:
                continue
            cols = ts_df.columns.intersection(df.index)
            if cols.empty:
                continue
            sub = ts_df.loc[sns, cols]
            sub.index = ts
            m.dynamic(c)[k] = sub

    gc = n.global_constraints
    keep = gc[(gc.investment_period == period) | gc.investment_period.isna()]
    keep = keep[~keep.index.str.startswith("co2_sequestration_limit")]
    keep = keep.drop(columns=["investment_period", "mu"], errors="ignore")
    if not keep.empty:
        m.add("GlobalConstraint", keep.index, **keep)
    return m


def ets_emissions_mt(n: pypsa.Network, snapshots) -> float:
    """ETS-covered emissions (Mt/yr) from link flows, as the constraint counts them."""
    w = n.snapshot_weightings.generators.loc[snapshots]
    total = 0.0
    for carrier, (bus_col, eff_col) in ETS_CO2_PORTS.items():
        links = n.links[
            (n.links.carrier == carrier)
            & (n.links[bus_col].map(n.buses.carrier) == "co2")
        ]
        cols = n.links_t.p0.columns.intersection(links.index)
        if cols.empty:
            continue
        eff = port_efficiency(links.loc[cols], eff_col)
        total += float(
            n.links_t.p0.loc[snapshots, cols]
            .mul(w, axis=0)
            .mul(eff.values, axis=1)
            .sum()
            .sum()
        )
    return total / 1e6 / (w.sum() / 8760)


def mean_prices(n: pypsa.Network, snapshots) -> pd.Series:
    mp = n.buses_t.marginal_price.loc[snapshots]
    w = n.snapshot_weightings.objective.loc[snapshots]
    return mp.mul(w.values, axis=0).sum() / w.sum()


STEP = 0.005  # cap shift for the price bracket, share of gross ETS emissions
SLACK_EUR_PER_MWH = 1e5


def dispatch(n: pypsa.Network, period: int, config: dict, params) -> tuple:
    """
    Cut out and dispatch one period. Every bus gets a shedding and a sink
    generator at SLACK_EUR_PER_MWH (solving option load_shedding[_sinks]): they
    keep the solver away from numerically infeasible corners of the fixed-
    capacity problem and must stay at ~0 - their energy is reported.
    """
    m = period_network(n, period)
    solving = copy.deepcopy(config["solving"])
    solving["options"]["load_shedding"] = SLACK_EUR_PER_MWH
    solving["options"]["load_shedding_sinks"] = True
    sn.prepare_network(
        m,
        solving["options"],
        foresight="overnight",
        planning_horizons=str(period),
        co2_sequestration_potential=config["sector"].get(
            "co2_sequestration_potential", 200
        ),
    )
    cfg = copy.deepcopy(config)
    sn.solve_network(
        m, config=cfg, params=params, solving=solving, planning_horizons=str(period)
    )
    price = cfg.get("ets_cap_shadow_price_eur_per_t")
    credit = (
        float(m.model.solution["EtsRemovalCredit"].values) / 1e6
        if "EtsRemovalCredit" in m.model.variables
        else 0.0
    )
    slack = m.generators.index[m.generators.carrier == "load"]
    slack_mwh = float(
        m.generators_t.p[slack]
        .abs()
        .mul(m.snapshot_weightings.generators, axis=0)
        .sum()
        .sum()
    )
    return m, price, credit, slack_mwh


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--network", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--periods", default=None)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s"
    )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    n = pypsa.Network(args.network)
    meta = n.meta
    pf_price = {
        int(k): float(v) for k, v in meta["ets_tnac_price_eur_per_t_by_year"].items()
    }
    credit_pf = {
        int(k.rsplit("-", 1)[1]): float(v)
        for k, v in meta.get("ets_removal_credit_mt", {}).items()
    }
    periods = (
        [int(p) for p in args.periods.split(",")]
        if args.periods
        else list(n.investment_periods)
    )

    config = yaml.safe_load(Path(args.config).read_text())
    config["foresight"] = "overnight"
    config["solving"]["options"]["noisy_costs"] = False
    options = config["solving"]["solver"]["options"]
    config["solving"]["solver_options"][options]["threads"] = args.threads
    custom = str(REPO_ROOT / "data" / "custom_extra_functionality.py")
    params = SimpleNamespace(custom_extra_functionality=custom)
    # custom_extra_functionality(n, snapshots, snakemake) reads the module-level name
    sn.snakemake = SimpleNamespace(
        config=config,
        params=params,
        input=SimpleNamespace(),
        wildcards=SimpleNamespace(),
    )
    for k in [
        "ETS_TNAC_WINDOW",
        "ETS_CAP_MT_BY_YEAR",
        "ETS_FIXED_PRICE",
        "GRID_PATH_FILE",
        "PF_PERIOD_YEARS",
    ]:
        os.environ.pop(k, None)
    os.environ["ETS_SPARSE_EMISSIONS"] = "1"

    report_path = out / "report.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    for period in periods:
        if str(period) in report:
            continue
        sns = n.snapshots[n.snapshots.get_level_values("period") == period]
        gross_pf = ets_emissions_mt(n, sns)
        credit = credit_pf.get(period, 0.0)
        net_pf = gross_pf - credit
        os.environ["ETS_CAP_MT"] = repr(net_pf)
        if credit > 0 or period >= 2040:
            os.environ["ETS_CREDIT_REMOVALS"] = "1"
            os.environ["ETS_CREDIT_MAX_MT"] = repr(credit_max_model_mt(period))
        else:
            os.environ.pop("ETS_CREDIT_REMOVALS", None)
            os.environ.pop("ETS_CREDIT_MAX_MT", None)

        m, price, credit_on, slack_mwh = dispatch(n, period, config, params)
        # the cap price is unique only if the abatement curve has no step at the
        # cap: a gap above 1 % is checked by moving the cap by -/+ STEP (the
        # prices there bracket the range of valid shadow prices at the cap)
        bracket = None
        if (
            price is not None
            and pf_price.get(period)
            and abs(price / pf_price[period] - 1) > 0.01
        ):
            bracket = []
            # shift relative to gross emissions: the net cap is ~0 once removals offset them
            for sign in (-1, 1):
                os.environ["ETS_CAP_MT"] = repr(net_pf + sign * STEP * gross_pf)
                bracket.append(dispatch(n, period, config, params)[1])
            os.environ["ETS_CAP_MT"] = repr(net_pf)

        pr_pf, pr_on = mean_prices(n, sns), mean_prices(m, m.snapshots)
        ac = m.buses.index[m.buses.carrier == "AC"]
        ratio = (pr_pf[ac] / pr_on[ac]).replace([np.inf, -np.inf], np.nan).dropna()
        w = float(n.investment_period_weightings.objective[period])
        y = float(n.investment_period_weightings.years[period])
        report[str(period)] = {
            "pf_price_eur_t": pf_price.get(period),
            "dispatch_price_eur_t": price,
            "price_rel_diff": (price - pf_price[period]) / pf_price[period]
            if price is not None and pf_price.get(period)
            else None,
            "pf_gross_mt": gross_pf,
            "pf_credit_mt": credit,
            "pf_net_mt": net_pf,
            "dispatch_gross_mt": ets_emissions_mt(m, m.snapshots),
            "dispatch_credit_mt": credit_on,
            "objective_weight": w,
            "years_weight": y,
            "ac_price_ratio_pf_over_dispatch_median": float(ratio.median())
            if len(ratio)
            else None,
            "ac_price_ratio_min_max": [float(ratio.min()), float(ratio.max())]
            if len(ratio)
            else None,
            "ac_price_mean_pf_raw": float(pr_pf[ac].mean()),
            "ac_price_mean_dispatch": float(pr_on[ac].mean()),
            "dispatch_objective": float(m.objective),
            "slack_mwh": slack_mwh,
            "price_at_cap_minus_plus_step": bracket,
        }
        report_path.write_text(json.dumps(report, indent=1))
        logger.info(f"period {period}: {report[str(period)]}")
        del m

    for p, r in report.items():
        print(
            p,
            {
                k: (round(v, 4) if isinstance(v, float) else v)
                for k, v in r.items()
                if k
                in [
                    "pf_price_eur_t",
                    "dispatch_price_eur_t",
                    "price_rel_diff",
                    "pf_net_mt",
                    "dispatch_gross_mt",
                    "dispatch_credit_mt",
                    "ac_price_ratio_pf_over_dispatch_median",
                    "objective_weight",
                    "years_weight",
                    "slack_mwh",
                    "price_at_cap_minus_plus_step",
                ]
            },
        )


if __name__ == "__main__":
    main()
