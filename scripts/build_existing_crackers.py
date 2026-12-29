# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""
Build the existing naphtha steam crackers per model region.

Ethylene production of the crackers from Neuwirth et al. (2024), Supplementary
Data 2, https://doi.org/10.1016/j.enconman.2024.119117, per unit with its model
region and the year of its last modernisation as build year (empty where
unknown). Output: bus, ethylene in t/a and build_year per unit; the units are
grouped by build year in add_existing_baseyear.add_existing_crackers.
"""

import logging

import geopandas as gpd
import pandas as pd

from scripts._helpers import configure_logging, set_scenario_config

logger = logging.getLogger(__name__)


def build_existing_crackers(
    chemicals_fn: str, regions: gpd.GeoDataFrame, countries: list[str]
) -> pd.DataFrame:
    df = pd.read_excel(chemicals_fn, sheet_name="Database", header=0)
    # the database writes UK and EL for GB and GR
    df["Country"] = df["Country"].replace({"UK": "GB", "EL": "GR"})
    df = df[(df.Product == "Ethylene") & df.Country.isin(countries)]
    df = df.rename(
        columns={
            "Production in tons (calibrated)": "ethylene",
            "Year of last modernisation": "year",
        }
    )
    df = df[df.ethylene > 0]
    gdf = gpd.GeoDataFrame(
        df,
        geometry=gpd.points_from_xy(df.Longitude, df.Latitude),
        crs="EPSG:4326",
    )
    gdf = gpd.sjoin(gdf, regions, how="inner", predicate="within")
    year = pd.to_numeric(gdf.year, errors="coerce")
    gdf["build_year"] = year.where(year >= 1000)
    return gdf[["bus", "ethylene", "build_year"]].reset_index(drop=True)


if __name__ == "__main__":
    if "snakemake" not in globals():
        from scripts._helpers import mock_snakemake

        snakemake = mock_snakemake("build_existing_crackers")
    configure_logging(snakemake)
    set_scenario_config(snakemake)

    regions = gpd.read_file(snakemake.input.regions_onshore)
    regions = regions.rename(columns={"name": "bus"})[["bus", "geometry"]]
    crackers = build_existing_crackers(
        snakemake.input.chemicals_ecm, regions, snakemake.params.countries
    )
    logger.info(
        f"Existing crackers: {crackers.ethylene.sum() / 1e6:.1f} Mt ethylene/a "
        f"in {crackers.bus.nunique()} regions"
    )
    crackers.to_csv(snakemake.output.existing_crackers, index=False)
