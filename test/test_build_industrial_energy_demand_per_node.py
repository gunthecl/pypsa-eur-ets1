# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""Tests for build_industrial_energy_demand_per_node.py."""

import pandas as pd
import pytest

from scripts.build_industrial_energy_demand_per_node import separate_crackers
from scripts.prepare_sector_network import ELEC_PER_HVC


def test_basic_chemicals_do_not_fall_with_recycling():
    """The energy of the other basic chemicals follows the total HVC output."""
    carriers = ["elec", "methane", "naphtha", "process emission"]
    carriers += ["process emission from feedstock"]
    ratios = pd.DataFrame(
        2.0,
        index=carriers,
        columns=pd.MultiIndex.from_product([["BE"], ["HVC", "Cement"]]),
    )
    production = pd.DataFrame(
        {
            "HVC": [10.0, 5.0],
            "HVC (mechanical recycling)": [0.0, 3.0],
            "HVC (chemical recycling)": [0.0, 2.0],
            "Cement": [4.0, 4.0],
        },
        index=["BE0 0", "BE0 1"],
    )
    new_ratios, new_production = separate_crackers(ratios, production)

    assert new_production["HVC"].tolist() == [10.0, 10.0]
    others = production.columns.drop("HVC")
    pd.testing.assert_frame_equal(new_production[others], production[others])
    hvc = new_ratios["BE"]["HVC"]
    assert hvc["elec"] == pytest.approx(2.0 - ELEC_PER_HVC)
    assert hvc["methane"] == 2.0
    assert (hvc[carriers[2:]] == 0).all()
    assert (new_ratios["BE"]["Cement"] == 2.0).all()
    # the tables passed in stay as they are
    assert (ratios == 2.0).all(axis=None)
    assert production["HVC"].tolist() == [10.0, 5.0]
