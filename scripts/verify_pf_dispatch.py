# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT

"""
Test 2 of the perfect-foresight verification: each investment period of a
solved perfect-foresight network (a rolling window or a PF MSR run), cut out
as a single-year overnight network with the capacities fixed at the PF result,
dispatched with a plain annual ETS cap (the myopic EtsCap, ETS_CAP_MT) set to
the PF run's net ETS emissions of that period. The cap's shadow price must
equal the PF allowance price of the period (the TnacBalance dual converted
with -mu*Y/W in solve_network), and the dispatch must reproduce the PF period
(ETS emissions, credited removals, electricity prices up to the period's
objective weighting).

Inter-period links of the PF network are cut as follows: assets active in the
period only, capacities fixed at p_nom_opt; per-period cyclic stores and
storage units become cyclic; non-cyclic stores that run through all periods
start from the PF level at the end of the previous period; per-period global
constraints are kept for this period (the sequestration limit is added again
by prepare_network for the single year).

The cut network is solved by the workflow's solve rule as the composed
network of a test run (resources/<run>/networks/composed_<period>.nc, only
the solve rule is allowed to run) on the shared resources of the base config.

Usage:
    python scripts/verify_pf_dispatch.py --network results/<run>/windows/window_2030_2035.nc \
        --periods 2030,2035 --threads 12
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pypsa

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import ets_workflow as w  # noqa: E402
from run_rolling_msr import DEFAULT_CONFIG, credit_max_real_mt  # noqa: E402

logger = logging.getLogger("verify_pf")

STATIC = ["Carrier", "Bus", "Load", "Generator", "Link", "Store", "StorageUnit", "Line"]
STEP = 0.005  # cap shift for the price bracket, share of gross ETS emissions
SLACK_EUR_PER_MWH = 1e5
# environment of the drivers that must not reach the dispatch solves
DRIVER_ENV = [
    "ETS_TNAC_WINDOW",
    "ETS_CAP_MT_BY_YEAR",
    "GRID_PATH_FILE",
    "GRID_PATH_IDLE_FIX",
    "PF_PERIOD_YEARS",
    "NON_ETS_CAP_MT",
    "ETS_CREDIT_REMOVALS",
    "ETS_CREDIT_REMOVALS_FROM_YEAR",
    "ETS_CREDIT_MAX_MT",
]


def period_network(
    n: pypsa.Network, period: int, fix_capacities: bool = True
) -> pypsa.Network:
    """
    One period of a perfect-foresight network as a single-year network:
    assets active in the period, capacities fixed at the optimum
    (fix_capacities, for a solved network) or as they are (for a composed
    one), stores and storage units cyclic per period, non-cyclic stores that
    run through all periods starting from the end level of the previous
    period (solved networks only), the period's global constraints.
    """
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
        if c in w.NOM:
            df = df[w.active(df, period)]
        if c in w.NOM and fix_capacities:
            nom = w.NOM[c]
            df[nom] = df[f"{nom}_opt"]
            df[f"{nom}_min"] = 0.0
            df[f"{nom}_extendable"] = False
        if c == "Store":
            per = df.e_cyclic_per_period.astype(bool)
            df.loc[per, "e_cyclic"] = True
            through = ~df.e_cyclic & ~per & ~df.e_initial_per_period.astype(bool)
            if previous is not None:
                # only stores that also ran in the previous period carry its end
                # level; period-specific copies (e.g. a year's budget) keep their
                # own e_initial
                through &= w.active(df, previous)
            if fix_capacities and previous is not None and through.any():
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
            # export_to_netcdf drops series equal to the default (e.g. loads
            # that ended in this period, all 0), which would bring back the
            # static value on reload: constant series also set the static value
            const = sub.columns[(sub.nunique() <= 1) & sub.notna().all()]
            if len(const):
                m.components[c].static.loc[const, k] = sub[const].iloc[0].values

    gc = n.global_constraints
    keep = gc[(gc.investment_period == period) | gc.investment_period.isna()]
    keep = keep[~keep.index.astype(str).str.startswith("co2_sequestration_limit")]
    keep = keep.drop(columns=["investment_period", "mu"], errors="ignore")
    if not keep.empty:
        m.add("GlobalConstraint", keep.index, **keep)
    return m


def mean_prices(n: pypsa.Network, snapshots) -> pd.Series:
    mp = n.buses_t.marginal_price.loc[snapshots]
    wt = n.snapshot_weightings.objective.loc[snapshots]
    return mp.mul(wt.values, axis=0).sum() / wt.sum()


class DispatchRun:
    """Single-year solves of cut-out periods through the workflow's solve rule."""

    def __init__(self, args):
        self.configfiles = [Path(f).resolve() for f in args.configfile]
        config = w.load_config(self.configfiles)
        self.base = config["run"]["name"]
        self.run = args.run or f"{self.base}_verify_dispatch"
        self.threads = args.threads
        self.solver_options = config["solving"]["solver"]["options"]
        self.resources = REPO_ROOT / "resources" / self.run / "networks"
        self.results = REPO_ROOT / "results" / self.run

    def overlay(self, period: int) -> Path:
        slack = {
            "enable": True,
            "default_cost": SLACK_EUR_PER_MWH,
            "all_carriers": True,
        }
        return w.write_overlay(
            self.results / "config" / f"dispatch_{period}.yaml",
            {
                "run": {
                    "name": self.run,
                    "shared_resources": {
                        "policy": self.base,
                        "exclude": w.PER_RUN,
                    },
                },
                "foresight": "overnight",
                "planning_horizons": [period],
                "solving": {
                    "options": {
                        "noisy_costs": False,
                        "load_shedding": slack,
                        "load_sinks": slack,
                    },
                    "solver_options": {self.solver_options: {"threads": self.threads}},
                },
            },
        )

    def dispatch(self, m: pypsa.Network, period: int, env: dict) -> tuple:
        """
        Solve the cut-out period. Every bus gets a shedding and a sink
        generator at SLACK_EUR_PER_MWH: they keep the solver away from
        numerically infeasible corners of the fixed-capacity problem and must
        stay at ~0 - their energy is reported.
        """
        composed = self.resources / f"composed_{period}.nc"
        composed.parent.mkdir(parents=True, exist_ok=True)
        m.export_to_netcdf(str(composed))
        target = self.results / "networks" / f"solved_{period}.nc"
        w.run_snakemake(
            [*self.configfiles, self.overlay(period)],
            target,
            env,
            cores=self.threads,
            extra_args=["--allowed-rules", "solve_network"],
        )
        s = pypsa.Network(str(target))
        price = s.meta.get("ets_cap_shadow_price_eur_per_t")
        credit = s.meta.get("ets_removal_credit_mt", {}).get("EtsRemovalCredit", 0.0)
        slack = s.generators.index[s.generators.carrier == "load"]
        slack_mwh = float(
            s.generators_t.p[slack.intersection(s.generators_t.p.columns)]
            .abs()
            .mul(s.snapshot_weightings.generators, axis=0)
            .sum()
            .sum()
        )
        return s, price, credit, slack_mwh


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--network", required=True, help="solved PF network")
    parser.add_argument(
        "--configfile",
        nargs="+",
        default=[str(DEFAULT_CONFIG)],
        help="base config files of the PF run (run.name = shared resources)",
    )
    parser.add_argument("--run", default=None, help="run name of the test solves")
    parser.add_argument("--periods", default=None)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s"
    )
    dr = DispatchRun(args)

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
    shared = REPO_ROOT / "resources" / dr.base
    os.environ["ETS_EU_LEVEL_SHARE"] = json.dumps(
        w.eu_level_shares(shared, n.investment_periods)
    )
    gross_by_period = w.ets_emissions_by_period_mt(n)

    report_path = dr.results / "report.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    for period in periods:
        if str(period) in report:
            continue
        env = w.base_env()
        for k in DRIVER_ENV:
            env.pop(k, None)
        env["ETS_SPARSE_EMISSIONS"] = "1"
        env["ETS_EU_LEVEL_SHARE"] = json.dumps(w.eu_level_shares(shared, [period]))
        gross_pf = gross_by_period[period]
        credit = credit_pf.get(period, 0.0)
        net_pf = gross_pf - credit
        env["ETS_CAP_MT"] = repr(net_pf)
        if credit > 0 or period >= 2040:
            env["ETS_CREDIT_REMOVALS"] = "1"
            env["ETS_CREDIT_MAX_MT"] = repr(credit_max_real_mt(period))

        m = period_network(n, period)
        s, price, credit_on, slack_mwh = dr.dispatch(m, period, env)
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
                env["ETS_CAP_MT"] = repr(net_pf + sign * STEP * gross_pf)
                bracket.append(dr.dispatch(m, period, env)[1])

        sns = n.snapshots[n.snapshots.get_level_values("period") == period]
        pr_pf, pr_on = mean_prices(n, sns), mean_prices(s, s.snapshots)
        ac = s.buses.index[s.buses.carrier == "AC"]
        ratio = (pr_pf[ac] / pr_on[ac]).replace([np.inf, -np.inf], np.nan).dropna()
        wo = float(n.investment_period_weightings.objective[period])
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
            "dispatch_gross_mt": w.ets_emissions_mt(s, period),
            "dispatch_credit_mt": credit_on,
            "objective_weight": wo,
            "years_weight": y,
            "ac_price_ratio_pf_over_dispatch_median": float(ratio.median())
            if len(ratio)
            else None,
            "ac_price_ratio_min_max": [float(ratio.min()), float(ratio.max())]
            if len(ratio)
            else None,
            "ac_price_mean_pf_raw": float(pr_pf[ac].mean()),
            "ac_price_mean_dispatch": float(pr_on[ac].mean()),
            "dispatch_objective": float(s.objective),
            "slack_mwh": slack_mwh,
            "price_at_cap_minus_plus_step": bracket,
        }
        w.dump_json(report_path, report)
        logger.info(f"period {period}: {report[str(period)]}")
        del s, m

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
            flush=True,
        )


if __name__ == "__main__":
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    main()
