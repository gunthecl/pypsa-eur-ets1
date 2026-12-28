# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""Names shared by the scripts that handle industrial process heat (sector.industry_heat)."""

# carriers of the heat plants, e.g. "heat100-200 industry gas CC" (regular expression)
INDUSTRY_HEAT_CARRIERS = "heat.+ industry .+"
INDUSTRY_HEAT_BANDS = ["heat100-200", "heat200-500", "heat500+"]  # °C
