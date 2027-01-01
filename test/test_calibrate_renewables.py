# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""Tests for calibrate_renewables.py."""

import pandas as pd
import pytest

from scripts.calibrate_renewables import observed_full_load_hours, read_balances


def test_observed_generation_replaces_repeated_balance_values(tmp_path):
    """GB's repeated 2019 value gives way to the observed one; DE keeps Eurostat's."""
    balances = tmp_path / "balances.csv"
    pd.DataFrame(
        [
            ("GEP", "RA300", "GB", 2023, 64.0),
            ("GEP", "RA300", "GB", 2024, 64.0),
            ("GEP", "RA300", "DE", 2024, 100.0),
            ("GHP", "RA300", "GB", 2024, 1.0),
        ],
        columns=["nrg_bal", "siec", "country", "year", "value"],
    ).to_csv(balances, index=False)
    observed = tmp_path / "observed.csv"
    observed.write_text("# source\ncountry,year,siec,twh\nGB,2024,RA300,80.0\n")

    bal = read_balances(balances, observed)
    value = bal.set_index(["country", "year"]).value
    assert value.to_dict() == {
        ("GB", 2023): 64.0,
        ("GB", 2024): 80.0,
        ("DE", 2024): 100.0,
    }

    observed.write_text("country,year,siec,twh\nGB,2023,RA300,80.0\n")
    with pytest.raises(ValueError, match="GB RA300"):
        read_balances(balances, observed)

    capacity = pd.DataFrame(
        {2023: [20e3, 40e3], 2024: [20e3, 40e3]},
        index=pd.MultiIndex.from_tuples(
            [("Onshore", "GB"), ("Onshore", "DE")], names=["Technology", "Country"]
        ),
    )
    hours = observed_full_load_hours(bal, capacity, years=1).wind
    assert hours["GB"] == pytest.approx(4000)
    assert hours["DE"] == pytest.approx(2500)
