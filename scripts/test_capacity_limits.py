# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""Potential limits of later periods in multi-period networks."""

import pandas as pd
import pypsa
import pytest

from scripts.add_brownfield import adjust_window_capacity_limits
from scripts.solve_network import add_land_use_constraint


def two_period_network() -> pypsa.Network:
    """One node, potential 10 MW of wind, 8 MW of it already built (fixed)."""
    n = pypsa.Network()
    n.set_snapshots(pd.RangeIndex(2))
    n.set_investment_periods([2025, 2030])
    n.add("Bus", "b")
    n.add("Carrier", ["wind", "gas"])
    n.add("Load", "L", bus="b", p_set=30)
    n.add("Generator", "gas", bus="b", carrier="gas", p_nom=100, marginal_cost=100)
    n.add(
        "Generator",
        "wind-2015",
        bus="b",
        carrier="wind",
        p_nom=8,
        build_year=2015,
        lifetime=30,
    )
    n.add(
        "Generator",
        "wind-2030",
        bus="b",
        carrier="wind",
        p_nom_extendable=True,
        p_nom_max=10,
        capital_cost=0.1,
        build_year=2030,
        lifetime=30,
    )
    return n


@pytest.mark.parametrize("adjust, built", [(True, 2.0), (False, 10.0)])
def test_fixed_fleet_counts_against_later_potential(adjust, built):
    n = two_period_network()
    if adjust:
        adjust_window_capacity_limits(n, 2030, ["wind"])
    add_land_use_constraint(n)
    n.optimize(solver_name="highs", multi_investment_periods=True)
    assert n.generators.at["wind-2030", "p_nom_opt"] == pytest.approx(built)
