# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""Loads that end or start between the horizons of a perfect-foresight network."""

import pandas as pd
import pypsa

from scripts.prepare_perfect_foresight import concatenate_network_with_previous


def horizon(year: int, loads: dict) -> pypsa.Network:
    n = pypsa.Network()
    n.set_snapshots(pd.date_range(f"{year}-01-01", periods=2, freq="h"))
    n.investment_periods = [year]
    n.add("Bus", "b")
    for name, p_set in loads.items():
        n.add("Load", name, bus="b", p_set=p_set)
    return n


def test_loads_exist_only_in_their_horizons():
    n = concatenate_network_with_previous(
        horizon(2030, {"kept": 3.0, "ended": 5.0}),
        horizon(2040, {"kept": 4.0, "new": 7.0, "new_varying": [6.0, 8.0]}),
        2040,
    )
    p_set = n.loads_t.p_set
    expected = {"kept": (3.0, 4.0), "ended": (5.0, 0.0), "new": (0.0, 7.0)}
    for load, (first, second) in expected.items():
        series = (
            p_set[load]
            if load in p_set
            else pd.Series(n.loads.at[load, "p_set"], n.snapshots)
        )
        assert (series.loc[2030] == first).all(), load
        assert (series.loc[2040] == second).all(), load
    varying = p_set["new_varying"]
    assert (varying.loc[2030] == 0.0).all()
    assert list(varying.loc[2040]) == [6.0, 8.0]
