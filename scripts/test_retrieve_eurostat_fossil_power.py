# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""Test of the coal split in retrieve_eurostat_fossil_power.py."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from retrieve_eurostat_fossil_power import (  # noqa: E402
    LIGNITE,
    MANUFACTURED,
    SOLID,
    split_coal,
)


def test_net_coal_generation_is_split_by_gross_production():
    gross = pd.DataFrame(
        {
            SOLID: [80.0, 2.0, 0.0],
            LIGNITE: [50.0, 0.0, 0.0],
            MANUFACTURED: [20.0, 1, 0],
        },
        index=["DE", "FR", "LU"],
    )
    out = split_coal(pd.Series({"DE": 90.0, "LU": 0.0}), gross)
    assert out.loc["DE"].to_list() == pytest.approx([27.0, 45.0])
    assert out.loc["FR"].to_list() == pytest.approx([2.0, 0.0])  # net is missing
    assert out.loc["LU"].to_list() == [0.0, 0.0]
