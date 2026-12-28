"""Existing SMR follows the ammonia plants it supplies (add_existing_smr)."""

import pandas as pd
import pypsa

from scripts.add_existing_baseyear import add_existing_smr


def test_one_smr_per_end_of_life_of_its_plants():
    n = pypsa.Network()
    n.add("Bus", ["DE0 0", "DE0 0 gas", "DE0 0 NH3"])
    n.add("Bus", "DE0 0 H2", carrier="H2")
    n.add(
        "Link",
        "DE0 0 SMR",
        bus0="DE0 0 gas",
        bus1="DE0 0 H2",
        carrier="SMR",
        efficiency=0.8,
        p_nom_extendable=True,
    )
    # two plants with 100 and 50 MW H2 input, retiring 2035 and 2045
    n.add(
        "Link",
        ["DE0 0 Haber-Bosch-2000", "DE0 0 Haber-Bosch-2010"],
        bus0="DE0 0",
        bus1="DE0 0 NH3",
        bus2="DE0 0 H2",
        carrier="Haber-Bosch",
        p_nom=[10.0, 5.0],
        efficiency=4.0,
        efficiency2=-10.0,
        build_year=[2000, 2010],
        lifetime=35,
    )
    costs = pd.DataFrame({"lifetime": [30.0]}, index=["SMR"])

    add_existing_smr(n, costs, 2025)

    smr = n.links[(n.links.carrier == "SMR") & ~n.links.p_nom_extendable]
    assert (smr.build_year == 2010).all()
    h2 = (smr.p_nom * smr.efficiency).groupby(smr.build_year + smr.lifetime).sum()
    # the second group ends with the SMR's own lifetime (2010 + 30)
    assert h2.to_dict() == {2035: 100.0, 2040: 50.0}
