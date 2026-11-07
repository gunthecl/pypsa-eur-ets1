# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT

"""
Compose network by combining all electricity and sector components.
"""

import logging

import pandas as pd
import pypsa

from scripts._helpers import (
    configure_logging,
    load_costs,
    sanitize_custom_columns,
    set_scenario_config,
)
from scripts.add_brownfield import (
    adjust_renewable_capacity_limits,
    adjust_window_capacity_limits,
)
from scripts.add_brownfield import main as apply_brownfield
from scripts.add_electricity import main as add_electricity_components
from scripts.add_electricity import (
    sanitize_carriers,
    sanitize_locations,
)
from scripts.add_existing_baseyear import main as add_existing_capacities
from scripts.build_grid_path import scale_lines_to_existing
from scripts.ets_workflow import fix_horizon_at_solution
from scripts.prepare_network import (
    apply_co2_budget_constraints,
    apply_temporal_aggregation,
    maybe_adjust_costs_and_potentials,
)
from scripts.prepare_network import main as prepare_network_for_solving
from scripts.prepare_perfect_foresight import apply_phase_outs
from scripts.prepare_perfect_foresight import main as prepare_perfect_foresight
from scripts.prepare_sector_network import cluster_heat_buses
from scripts.prepare_sector_network import (
    main as add_sector_components,
)

logger = logging.getLogger(__name__)

SECTOR_RENEWABLE_CARRIERS = {"solar rooftop"}


if __name__ == "__main__":
    if "snakemake" not in globals():
        from scripts._helpers import mock_snakemake

        snakemake = mock_snakemake(
            "compose_network",
            run="test-run",
            horizon="2050",
        )
    configure_logging(snakemake)
    set_scenario_config(snakemake)

    # Extract configuration and parameters
    config = snakemake.config
    params = snakemake.params
    inputs = snakemake.input

    current_horizon = int(snakemake.wildcards.horizon)
    horizons = params.horizons
    foresight = params.foresight
    sector_mode = params.sector["enabled"]

    is_first_horizon = current_horizon == horizons[0]

    phase_outs = params.existing_capacities["phase_outs"]
    if phase_outs and foresight != "perfect":
        logger.warning(
            "existing_capacities.phase_outs is only applied under perfect foresight; "
            f"the {len(phase_outs)} configured rule(s) are ignored for foresight "
            f"'{foresight}', where phase-outs follow the powerplant lifetimes instead."
        )

    n = pypsa.Network(snakemake.input.network)
    n_previous = None if is_first_horizon else pypsa.Network(inputs.network_previous)
    nyears = n.snapshot_weightings.objective.sum() / 8760.0
    costs = load_costs(snakemake.input.tech_costs)

    add_electricity_components(n, inputs, params, costs)

    if sector_mode:
        add_sector_components(n, inputs, params, costs, nyears, current_horizon)

    apply_temporal_aggregation(n, inputs, params)

    renewable_carriers = sorted(
        set(params.renewable_carriers)
        | (SECTOR_RENEWABLE_CARRIERS & set(n.generators.carrier))
    )

    # ETS rolling window (ets_window.brownfield_network): the window's first
    # horizon starts from the committed state of the previous window instead
    # of the existing capacities of the base year
    window_brownfield = inputs.get("window_brownfield") if is_first_horizon else None

    if foresight != "overnight" and is_first_horizon and not window_brownfield:
        add_existing_capacities(n, inputs, params, costs)
        if foresight == "myopic":
            adjust_renewable_capacity_limits(
                n, str(current_horizon), renewable_carriers
            )
    elif window_brownfield and sector_mode and params.sector["cluster_heat_buses"]:
        # add_sector_components leaves this to add_existing_capacities, skipped here
        cluster_heat_buses(n)

    prepare_network_for_solving(n, inputs, params, costs, nyears)

    # ETS/MSR drivers (ets_window): lines scaled back to the existing grid of
    # each corridor (expansion follows the grid path), and the first horizon's
    # investments fixed at a solved optimum
    if inputs.get("grid_path_file"):
        removed = scale_lines_to_existing(n, pd.read_csv(inputs.grid_path_file))
        logger.info(f"Lines scaled to the existing grid (-{removed / 1e3:.1f} GW)")
    if inputs.get("fixed_first_horizon"):
        fix_horizon_at_solution(
            n,
            pypsa.Network(inputs.fixed_first_horizon),
            current_horizon,
            config["ets_window"]["fixed_first_horizon_margin"],
        )

    if foresight == "myopic" and not is_first_horizon:
        apply_brownfield(
            n, n_previous, inputs, params, current_horizon, renewable_carriers
        )
    elif window_brownfield:
        apply_brownfield(
            n,
            pypsa.Network(window_brownfield),
            inputs,
            params,
            current_horizon,
            renewable_carriers,
        )

    if foresight == "perfect":
        n = prepare_perfect_foresight(n, n_previous, params, current_horizon)
        apply_phase_outs(n, phase_outs, horizons)
        if not is_first_horizon and config.get("ets_window", {}).get(
            "brownfield_network"
        ):
            adjust_window_capacity_limits(n, current_horizon, renewable_carriers)

    apply_co2_budget_constraints(
        n, inputs=inputs, params=params, nyears=nyears, current_horizon=current_horizon
    )

    adjustments = params.adjustments
    maybe_adjust_costs_and_potentials(n, adjustments["electricity"], current_horizon)
    maybe_adjust_costs_and_potentials(n, adjustments["sector"], current_horizon)

    sanitize_custom_columns(n)
    sanitize_carriers(n, config)
    sanitize_locations(n)
    n.meta = dict(config, **dict(wildcards=dict(snakemake.wildcards)))
    if n.investment_periods.empty:
        n.consistency_check()
    else:
        logger.warning(
            "Skipping consistency check for multi-period (perfect foresight) network: "
            "known pandas/PyPSA MultiIndex limitation."
        )

    logger.info(f"Exporting composed network for horizon {current_horizon}")
    n.export_to_netcdf(snakemake.output[0])
