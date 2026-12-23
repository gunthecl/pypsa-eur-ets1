# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""
Config schema extension for the endogenous industry model and the EU ETS /
MSR implementation (registered in scripts/lib/validation/config_updates.py).

The defaults leave PyPSA-Eur unchanged: endogenous industry is disabled, lines
are solved with the linearised power flow and no capacity is fixed.
"""

from typing import Literal

from pydantic import BaseModel, Field

from scripts.lib.validation.config._base import ConfigUpdater
from scripts.lib.validation.config._schema import ConfigSchema


class EndoIndustryConfig(BaseModel):
    """Endogenous industry: steel, cement and basic chemicals as process routes."""

    enable: bool = Field(
        False, description="Model steel and cement production endogenously."
    )
    policy_scenario: str = Field(
        "regain",
        description="Industry production scenario (column of the production "
        "scenarios), e.g. 'regain', 'maintain', 'deindustrial'.",
    )
    regional_steel_demand: bool = Field(
        True, description="Steel demand per node instead of one EU bus."
    )
    regional_cement_demand: bool = Field(
        True, description="Cement demand per node instead of one EU bus."
    )
    regional_hvc: bool = Field(
        True, description="HVC demand per node instead of one EU bus."
    )
    dri_import: bool = Field(
        False, description="Allow hot briquetted iron imports from 2040."
    )
    empirical_demand_growth: bool = Field(
        False, description="Use empirical instead of scenario demand growth."
    )
    endo_chemicals: bool = Field(
        True, description="Add existing chemical plants (ammonia, methanol, HVC)."
    )
    endo_ammonia: bool = Field(True, description="Endogenous ammonia demand.")
    endo_methanol: bool = Field(True, description="Endogenous methanol demand.")
    endo_hvc: bool = Field(True, description="Endogenous HVC demand.")
    electric_steam_cracker: bool = Field(
        False,
        description="New naphtha steam crackers with an electric furnace "
        "(cost and lifetime of the naphtha steam cracker, electricity input "
        "from technology-data 'electric steam cracker'; naphtha input and "
        "yields as the naphtha steam cracker, the furnace fuel gas goes to "
        "the gas bus).",
    )


class IndustryHeatConfig(BaseModel):
    """Endogenous supply of industrial process heat."""

    enable: bool = Field(
        False,
        description="Model the supply of industrial process heat of the bands in "
        "technologies endogenously "
        "(data/industry/heat_temperature_shares.csv) instead of "
        "the assumed fuel switch; needs endo_industry.",
    )
    exclude_sectors: list[str] = Field(
        ["Pulp production"],
        description="Sectors that keep the assumed fuel switch (pulp mills burn "
        "their own by-products).",
    )
    technologies: dict[
        Literal["heat0-100", "heat100-200", "heat200-500", "heat500+"],
        list[
            Literal[
                "gas",
                "solid biomass",
                "hydrogen",
                "heat pump",
                "electric boiler",
                "electric furnace",
            ]
        ],
    ] = Field(
        default_factory=lambda: {
            "heat0-100": ["gas", "solid biomass", "heat pump", "electric boiler"],
            "heat100-200": ["gas", "solid biomass", "heat pump", "electric boiler"],
            "heat200-500": ["gas", "solid biomass", "electric boiler"],
        },
        description="New plants per temperature band (°C); gas and solid "
        "biomass also with carbon capture. Bands not listed keep the assumed "
        "fuel switch (heat500+: gas, solid biomass, hydrogen, electric furnace, "
        "see config/config.industry_heat500.yaml). Above 200 °C direct firing; "
        "hydrogen firing takes the cost data of direct gas firing (no own entry "
        "in technology-data). Electric plants and their grid connection need "
        "the entries of data/custom_costs_tyndp_eur2025.csv.",
    )
    min_part_load: float = Field(
        0.8,
        description="Minimum part load of new heat plants in the period they "
        "are built in (later 0, so that they can retire early); for heat pumps "
        "below 100 °C with a COP profile times the lowest / highest COP.",
    )
    heat_pump_cop: float = Field(
        2.0,
        description="COP of heat pumps at 100-200 °C (Fraunhofer ISI 2024, "
        "Direct electrification of industrial process heat: 1.9-2.2 from 60 "
        "to 180 °C). Below 100 °C heat pumps use the COP profile of the "
        "district-heating air heat pumps (sector.time_dep_hp_cop).",
    )
    heat_pump_max_share: float = Field(
        0.5,
        description="Maximum share of heat pumps in the heat at 100-200 °C per "
        "node. Own estimate, lower end derived from Marina et al. 2021 (57 % of "
        "the process heat below 200 °C; four sectors, EU28).",
    )
    heat_pump_max_share_below_100: float = Field(
        1.0,
        description="Maximum share of heat pumps in the heat below 100 °C per "
        "node and snapshot (1: no limit).",
    )
    existing_efficiency: dict[str, float] = Field(
        default_factory=lambda: {
            "biomass": 0.89,
            "coke": 0.93,
            "methane": 0.93,
            "naphtha": 0.93,
        },
        description="Efficiency of today's boilers per fuel.",
    )
    existing_lifetime: int = Field(
        25,
        description="Lifetime (years) of existing heat plants; their age is "
        "spread evenly.",
    )


class WeatherYearsConfig(BaseModel):
    """Synthetic weather years from regional climate model time series."""

    enable: bool = Field(False, description="Use climate model time series.")
    rcp: str = Field("4-5", description="Representative concentration pathway.")
    global_regional_models: str = Field(
        "CNRM-CERFACS-CM5--CNRM-ALADIN63",
        description="Global and regional climate model combination.",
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
            industry_heat=(
                IndustryHeatConfig,
                Field(default_factory=IndustryHeatConfig),
            ),
            industrial_flexibility=(
                bool,
                Field(
                    False,
                    description="Industrial flexibility: steel store and no "
                    "minimum part loads of industry processes.",
                ),
            ),
            min_part_load_steel=(
                float,
                Field(0.3, description="Minimum part load of BF-BOF plants."),
            ),
            min_part_load_cement=(
                float,
                Field(0.5, description="Minimum part load of cement plants."),
            ),
            min_part_load_hvc=(
                float,
                Field(0.3, description="Minimum part load of steam crackers."),
            ),
            min_part_load_hb=(
                float,
                Field(0.3, description="Minimum part load of Haber-Bosch plants."),
            ),
        )

        existing_config = base.existing_capacities.__class__
        existing_schema = self._apply_updates(
            __base__=existing_config,
            threshold_capacity_industry=(
                float,
                Field(
                    0.001,
                    description="Industry plants with a smaller optimised "
                    "capacity are dropped from the brownfield network.",
                ),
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
            existing_capacities=(
                existing_schema,
                Field(default_factory=existing_schema),
            ),
            electricity=(electricity_schema, Field(default_factory=electricity_schema)),
            solving=(solving_schema, Field(default_factory=solving_schema)),
            weather_years=(
                WeatherYearsConfig,
                Field(default_factory=WeatherYearsConfig),
            ),
            perfect_foresight=(
                PerfectForesightConfig,
                Field(default_factory=PerfectForesightConfig),
            ),
            ets_window=(EtsWindowConfig, Field(default_factory=EtsWindowConfig)),
        )
