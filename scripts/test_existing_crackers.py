# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""Existing crackers grouped by build year like the other industry plants."""

import pandas as pd

from scripts.add_existing_baseyear import group_existing_crackers


def test_units_grouped_by_build_year():
    units = pd.DataFrame(
        {
            "bus": ["A", "A", "A", "B"],
            "ethylene": [1.0, 2.0, 4.0, 8.0],
            # 1990: reinvested after 30 years, age 5; unknown: half the lifetime
            "build_year": [1990, 2012, None, 2003],
        }
    )
    groups = group_existing_crackers(
        units, [1995, 2000, 2005, 2010, 2015, 2020], 30.0, 2025
    )
    got = groups.set_index(["bus", "grouping_year"]).ethylene.to_dict()
    assert got == {("A", 2015): 6.0, ("A", 2020): 1.0, ("B", 2005): 8.0}
