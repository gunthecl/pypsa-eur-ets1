# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT

"""
Existing capacities configuration.

See docs in https://pypsa-eur.readthedocs.io/en/latest/configuration/#existing_capacities_cf
"""

from pydantic import Field

from scripts.lib.validation.config._base import ConfigModel


class _PhaseOutConfig(ConfigModel):
    """A single national policy phase-out for conventional assets."""

    carriers: list[str] = Field(
        description="Carriers (e.g. nuclear, coal, lignite) subject to the phase-out.",
    )
    countries: list[str] = Field(
        description="Two-letter country codes to which the phase-out applies.",
    )
    year: int = Field(
        description="Year by which the listed carriers are fully phased out.",
    )


class ExistingCapacitiesConfig(ConfigModel):
    """Configuration for `existing_capacities` settings."""

    grouping_years_power: list[int] = Field(
        default_factory=lambda: [
            1900,
            1950,
            1955,
            1960,
            1965,
            1970,
            1975,
            1980,
            1985,
            1990,
            1995,
            2000,
            2005,
            2010,
            2015,
            2020,
            2025,
            2030,
        ],
        description="Intervals to group existing capacities for power.",
    )
    grouping_years_heat: list[int] = Field(
        default_factory=lambda: [
            1980,
            1985,
            1990,
            1995,
            2000,
            2005,
            2010,
            2015,
            2019,
        ],
        description="Intervals to group existing capacities for heat.",
    )
    industry_plants: bool = Field(
        False,
        description="Add existing ammonia and methanol plants, and existing steel and cement plants for `sector: endogenous_sectors`, in the first horizon of myopic and perfect foresight runs.",
    )
    blast_furnace_announced_retirement: bool = Field(
        True,
        description="Retire existing blast furnaces in their announced retirement year. Otherwise, they retire at the end of their technical lifetime.",
    )
    grouping_years_industry: list[int] = Field(
        default_factory=lambda: [
            1995,
            2000,
            2005,
            2010,
            2015,
            2020,
            2025,
        ],
        description="Intervals to group existing capacities for industry plants.",
    )
    threshold_capacity: float = Field(
        10,
        description="Capacities (MW) of generators and links below threshold are removed during add_existing_capacities.",
    )
    default_heating_lifetime: int = Field(
        20,
        description="Default lifetime for heating technologies (years).",
    )
    solar_rooftop_ratio: float = Field(
        0.5,
        description="Ratio of existing solar capacity to assign to rooftop vs utility-scale (between 0 and 1).",
    )
    conventional_carriers: list[str] = Field(
        default_factory=lambda: ["lignite", "coal", "oil", "uranium"],
        description="Fuels for which buses are added to the sector-coupled network with myopic or perfect foresight, so that existing power plants can connect to them. Does not select which existing power plants are added.",
    )
    phase_outs: list[_PhaseOutConfig] = Field(
        default_factory=lambda: [
            _PhaseOutConfig(carriers=["nuclear"], countries=["DE"], year=2022),
            _PhaseOutConfig(carriers=["nuclear"], countries=["BE"], year=2025),
            _PhaseOutConfig(carriers=["nuclear"], countries=["ES"], year=2027),
            _PhaseOutConfig(
                carriers=["coal", "lignite"],
                countries=["DE", "DK", "FI", "HU", "SK", "GR", "IE", "NL", "RS"],
                year=2030,
            ),
            _PhaseOutConfig(carriers=["coal", "lignite"], countries=["ES"], year=2027),
            _PhaseOutConfig(carriers=["coal", "lignite"], countries=["FR"], year=2022),
            _PhaseOutConfig(carriers=["coal", "lignite"], countries=["GB"], year=2024),
            _PhaseOutConfig(carriers=["coal", "lignite"], countries=["IT"], year=2025),
        ],
        description="National policy phase-outs capping conventional asset lifetimes by carrier and country (applied in perfect foresight).",
    )
    gas_calibration: str | None = Field(
        None,
        description="CSV (columns country, gas_mw) of the gas capacity installed in the base year per country. Existing CCGT/OCGT are matched to it: a shortfall is added as residual plants with half the CCGT lifetime of the cost data remaining (mean age of an evenly aged fleet), a surplus is removed oldest first. Countries not in the file are left as they are.",
    )
    plant_efficiencies: bool = Field(
        False,
        description="Existing gas, coal, lignite and oil plants get the electric efficiency of the power plant list (capacity-weighted per group; missing or implausible values filled with the mean of the same fuel and vintage (before / from 2000)) instead of the cost data, which stays for new plants.",
    )
    existing_chp: bool = Field(
        False,
        description="Fossil CHPs of the power plant list (Set CHP: gas, coal, lignite, oil) supply district heat as urban central CHPs, per node at most the peak district-heat demand minus the existing biomass CHP heat; the rest of their capacity stays power-only.",
    )
    district_heat_statistics: str | None = Field(
        None,
        description="CSV (columns country, item, fuel, year, twh) of district heating statistics (Eurostat, scripts/retrieve_eurostat_district_heat.py). With existing_chp, its CHP heat caps the district-heating CHPs per country and fuel (latest year / chp_full_load_hours), biomass CHPs included (countries without data: peak demand); its heat-only production by fuel becomes existing heat-only plants (latest year / heat_only_full_load_hours).",
    )
    chp_full_load_hours: float = Field(
        4000,
        description="Full-load hours converting the CHP heat of district_heat_statistics into heat capacity.",
    )
    existing_heat_only: bool = Field(
        False,
        description="Add the existing heat-only plants of district heating (gas, oil, coal, lignite, biomass boilers, air heat pumps) from the heat-only production of district_heat_statistics.",
    )
    heat_only_full_load_hours: float = Field(
        2500,
        description="Full-load hours converting the heat-only production of district_heat_statistics into heat capacity.",
    )
    existing_biomass_power: bool = Field(
        False,
        description="Existing solid-biomass power-only plants (carrier 'solid biomass power', not extendable) for the Eurostat solid-biomass electricity (gross electricity of primary solid biofuels, latest year) minus the electricity of the existing district-heating biomass CHPs at chp_full_load_hours; incl. industrial autoproducer CHPs (process heat not modelled). No CO2 (biogenic).",
    )
    biomass_power_full_load_hours: float = Field(
        6000,
        description="Full-load hours converting that electricity into the electric capacity of the existing solid-biomass power plants.",
    )
    biomass_power_efficiency: float = Field(
        0.38,
        description="Electric efficiency of the existing solid-biomass power plants (Eurostat 2024: electricity / input of electricity-only plants, model countries).",
    )
    renewable_flh_calibration: bool = Field(
        False,
        description="Scale the wind and solar availability profiles per country to the observed full-load hours: Eurostat gross electricity production (solar PV, wind) / average IRENA capacity of the year, averaged over the last renewable_flh_calibration_years years with data, divided by the model's capacity-weighted full-load hours (one factor per country for wind, as Eurostat does not split onshore and offshore; factors bounded to 0.5-2.0, availability clipped at 1). Applied when building each horizon to the generators added in it (scripts/calibrate_renewables.py).",
    )
    offshore_potential_gw: dict[str, float] = Field(
        default_factory=lambda: {"DE": 70.0},
        description="Offshore wind potential per country in GW, existing plants included: p_nom_max of all offwind carriers of the country scaled to this total. Default DE: 70, the 2045 target of the German Offshore Wind Act (WindSeeG) on the areas of the BSH site development plan 2023; countries not listed keep PyPSA-Eur's potential. Overlays merge into this default, so an empty dict keeps DE: 70.",
    )
    renewable_flh_calibration_years: int = Field(
        4,
        description="Number of most recent years with data averaged for the observed full-load hours (renewable_flh_calibration).",
    )
    renewable_baseyear_additions_share: float = Field(
        1.0,
        description="Share of the wind and solar capacity added in the base year (IRENA) that is kept as existing; 0.5 dispatches the base year with its mid-year fleet, the rest is left to later horizons.",
    )
    nuclear_availability_calibration: bool = Field(
        False,
        description="Set the availability (p_max_pu) of all nuclear generators per country to the observed full-load hours / 8760: Eurostat gross nuclear production / average IRENA nuclear capacity of the year, mean of the last nuclear_availability_years years with data (capped at 0.95). Replaces the weather-year column of conventional.nuclear.p_max_pu.",
    )
    nuclear_availability_years: int = Field(
        1,
        description="Number of most recent years with data averaged for the nuclear availability (nuclear_availability_calibration).",
    )
    observed_generation: str | None = Field(
        None,
        description="CSV of observed electricity generation (country, year, siec, twh) that replaces the Eurostat production of the same country, year and siec in nuclear_availability_calibration and renewable_flh_calibration.",
    )
    baseyear_renewables_fixed: bool = Field(
        False,
        description="No endogenous wind and solar builds in the base year: the base year's extendable wind and solar generators are limited to their installed capacity (p_nom_max = p_nom_min).",
    )
    industry_heat: bool = Field(
        False,
        description="Existing industry process heat plants (with `sector: industry_heat: enable`): the base year's heat per temperature band above 100 °C with today's fuel mix of the covered subsectors (gas, solid biomass, coal, oil; bought-in heat, waste and other fuels spread over them in proportion), 1 % spare capacity, five equal vintages over 25 years, efficiencies of the new plants of the band. New process heat plants are not built in the base year.",
    )
    existing_smr: bool = Field(
        False,
        description="Existing steam methane reformers for the existing ammonia (Haber-Bosch) plants (the existing methanol plants are gas based, carrier 'grey methanol'): per H2 bus, hydrogen capacity = their hydrogen input, no minimum part load, built base year - lifetime / 2, one per bus and end of life of its plants, retiring with them.",
    )
    existing_biogas: bool = Field(
        False,
        description="Existing biogas plants for the base-year unsustainable biogas, split per country by its use in the Eurostat energy balance: biogas CHPs (electricity and sold heat to urban central heat, efficiencies from the balance) for the input of power and CHP plants, existing biogas upgrading for the rest. Biogas heat of district_heat_statistics then no longer counts as biomass.",
    )
    biogas_full_load_hours: float = Field(
        7500,
        description="Full-load hours converting the base-year biogas use into the input capacity of the existing biogas plants.",
    )
    nuclear_fleet: str | None = Field(
        None,
        description="CSV of nuclear reactors (country, name, capacity_mw, start_year, end_year: first and last full year of operation). Replaces the nuclear generators of add_electricity (no build year, unlimited lifetime) and the nuclear links of add_existing_baseyear by vintages active in the periods from start_year to end_year.",
    )
