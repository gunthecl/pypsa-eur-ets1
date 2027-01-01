# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""Tests for limit_biomass_boilers_to_demand_profile."""

import pypsa

from scripts.prepare_sector_network import limit_biomass_boilers_to_demand_profile


def test_biomass_boilers_follow_the_heat_demand():
    """Decentral biomass boilers get the demand profile, other boilers do not."""
    n = pypsa.Network(snapshots=range(3))
    n.add("Bus", ["DE rural heat", "DE urban central heat", "biomass"])
    n.add("Load", "DE rural heat", bus="DE rural heat", p_set=[10.0, 30.0, 0.0])
    n.add("Load", "DE rural agriculture heat", bus="DE rural heat", p_set=10.0)
    n.add("Load", "DE urban central heat", bus="DE urban central heat", p_set=5.0)
    for name, carrier, bus in [
        ("new", "rural biomass boiler", "DE rural heat"),
        ("old", "rural biomass boiler", "DE rural heat"),
        ("gas", "rural gas boiler", "DE rural heat"),
        ("central", "urban central solid biomass boiler", "DE urban central heat"),
    ]:
        n.add("Link", name, bus0="biomass", bus1=bus, carrier=carrier, p_nom=1.0)

    limit_biomass_boilers_to_demand_profile(n)
    # a second call (existing boilers of a previous horizon) changes nothing
    limit_biomass_boilers_to_demand_profile(n)

    assert set(n.links_t.p_max_pu.columns) == {"new", "old"}
    assert n.links_t.p_max_pu["old"].tolist() == [0.5, 1.0, 0.25]
