# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""
Config schema extension for the endogenous HVC crackers and the EU ETS /
MSR implementation (registered in scripts/lib/validation/config_updates.py).

The defaults leave PyPSA-Eur unchanged: endogenous HVC is disabled, lines are
solved with the linearised power flow and no capacity is fixed.
"""

from typing import Literal

from pydantic import BaseModel, Field

from scripts.lib.validation.config._base import ConfigUpdater
from scripts.lib.validation.config._schema import ConfigSchema


class EndoIndustryConfig(BaseModel):
    """Endogenous HVC production with steam crackers (ETS industry version)."""

    endo_hvc: bool = Field(
        False,
        description="Primary HVC from naphtha steam crackers (per node, existing "
        "plants from the ethylene production of the Neuwirth et al. 2024 "
        "database) instead of the exogenous naphtha demand of the HVC "
        "subsector; the carbon of the products leaves as plastic waste.",
    )
    regional_hvc: bool = Field(
        True,
        description="One HVC bus per node instead of one EU HVC bus.",
    )
    electric_steam_cracker: bool = Field(
        False,
        description="New naphtha steam crackers with an electric furnace "
        "(cost and lifetime of the naphtha steam cracker, electricity input "
        "from technology-data 'electric steam cracker'; naphtha input and "
        "yields as the naphtha steam cracker, the furnace fuel gas goes to "
        "the gas bus).",
    )


class PerfectForesightConfig(BaseModel):
    """Switches of the perfect-foresight network preparation."""

    retrofit_gas_boilers: bool = Field(
        True,
        description="Add retrofittable H2 boilers and force the fixed gas boiler "
        "fleet to follow heat demand.",
    )


class EtsWindowConfig(BaseModel):
    """Rolling-window solves of the ETS/MSR drivers."""

    brownfield_network: str | None = Field(
        None,
        description="Network with the committed capacities of the previous "
        "window; the first planning horizon starts from it (brownfield) instead "
        "of the existing capacities of the base year.",
    )
    fixed_first_horizon: str | None = Field(
        None,
        description="Solved single-horizon network of the first planning "
        "horizon; the horizon's investments and grid are fixed at its optimum "
        "(no new investment in that horizon).",
    )
    fixed_first_horizon_margin: float = Field(
        0.0,
        description="Relative margin on the fixed capacities of "
        "fixed_first_horizon (e.g. 0.01 = +1 %).",
    )
    fixed_first_horizon_threshold: float = Field(
        0.5,
        description="Capacities of fixed_first_horizon below this value (MW, "
        "MWh or t/h) are fixed at zero: solver residuals that would otherwise "
        "carry their minimum load into the fixed horizon.",
    )
    grid_path_file: str | None = Field(
        None,
        description="Transmission path per corridor (scripts/build_grid_path.py): "
        "lines are scaled back to the existing grid of each corridor; expansion "
        "is then bounded by the path (GridPath constraints, env GRID_PATH_FILE).",
    )


class EtsIndustryConfigUpdater(ConfigUpdater):
    name: str = ""
    docs_url: str | None = None

    def update(self) -> type[ConfigSchema]:
        base = self.base_config()

        sector_config = base.sector.__class__
        sector_schema = self._apply_updates(
            __base__=sector_config,
            endo_industry=(
                EndoIndustryConfig,
                Field(default_factory=EndoIndustryConfig),
            ),
            min_part_load_hvc=(
                float,
                Field(0.3, description="Minimum part load of steam crackers."),
            ),
        )

        electricity_config = base.electricity.__class__
        electricity_schema = self._apply_updates(
            __base__=electricity_config,
            transmission_model=(
                Literal["ac", "transport"],
                Field(
                    "ac",
                    description="'ac': linearised power flow on lines; "
                    "'transport': lines solved as lossy link pairs.",
                ),
            ),
        )

        solving_config = base.solving.__class__
        options_config = base.solving.options.__class__
        options_schema = self._apply_updates(
            __base__=options_config,
            fix_zero_cost_capacities=(
                float | None,
                Field(
                    None,
                    description="Fix the capacity of extendable components "
                    "without capital cost to this value.",
                ),
            ),
        )
        solving_schema = self._apply_updates(
            __base__=solving_config,
            options=(options_schema, Field(default_factory=options_schema)),
        )

        return self._apply_updates(
            sector=(sector_schema, Field(default_factory=sector_schema)),
            electricity=(electricity_schema, Field(default_factory=electricity_schema)),
            solving=(solving_schema, Field(default_factory=solving_schema)),
            perfect_foresight=(
                PerfectForesightConfig,
                Field(default_factory=PerfectForesightConfig),
            ),
            ets_window=(EtsWindowConfig, Field(default_factory=EtsWindowConfig)),
        )
