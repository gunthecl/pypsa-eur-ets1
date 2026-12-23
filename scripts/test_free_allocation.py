# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""Free allocation per sector (scripts/free_allocation.py)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import free_allocation as fa  # noqa: E402
import msr_simulation as msr  # noqa: E402

BASE = {"iron": 65.0, "scrap steel": 70.0, "cement": 166.0, "ammonia": 62.0, "HVC": 36.0, "refining": 99.0}
FLAT = {y: dict(BASE) for y in fa.PERIODS}


def test_totals_match_the_commission():
    free = fa.allocation(FLAT, review=False)
    assert free[2025].sum() == pytest.approx(msr.FREE_ALLOCATION_MT[2025], rel=0.01)
    assert free[2030].sum() == pytest.approx(350.94, rel=0.01)
    assert free[2035].sum() <= msr.free_allocation_before_cbam_mt(2035, review=False)


def test_cbam_goods_lose_their_allocation():
    current = fa.allocation(FLAT, review=False)
    review = fa.allocation(FLAT, review=True)
    assert current.loc["Iron and steel", 2035] == 0.0
    assert review.loc["Iron and steel", 2035] > 0.0
    assert review.loc["Iron and steel", 2040] == 0.0
    assert current.loc["Refining", 2035] > 0.0


def test_direct_reduced_iron_counts_as_hot_metal():
    prod = {"BF-BOF|steel": 40.0, "DRI|HBI": 10.0, "steel scrap to HBI|HBI": 30.0, "EAF|steel": 40.0}
    act = fa.activities(prod, {})
    assert act["iron"] == pytest.approx(50.0)
    assert act["scrap steel"] == pytest.approx(30.0)
