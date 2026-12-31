# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""Product groups of the Industrial Decarbonisation Bank (scripts/industrial_bank.py)."""


def product_group(route: str) -> str:
    """Product whose supported routes (link carriers) replace each other."""
    if route in ("EAF", "DRI", "gas DRI", "H2 DRI", "steel emission CC", "shared"):
        return "steel"  # shared: gas and hydrogen for DRI
    if route in ("SMR CC", "H2 Electrolysis"):
        return "hydrogen"
    if route in ("electric steam cracker", "HVC process emissions CC"):
        return "HVC"
    if route.startswith("heat") and " industry " in route:  # per temperature band
        return route.split(" industry ")[0]
    return route
