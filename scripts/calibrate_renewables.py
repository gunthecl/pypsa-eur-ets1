# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""
Calibrate wind and solar availability to observed full-load hours.

The weather-year profiles (one node per country) do not reproduce the output
of the real fleets. Per country and technology group, the profiles are scaled by

    factor = observed full-load hours / model full-load hours

- observed: Eurostat gross electricity production (nrg_bal GEP; solar PV
  RA420, wind RA300) divided by the average IRENA capacity of the same year
  (mean of the end of the previous and of the current year), averaged over the
  last ``years`` years with data; ``observed_generation`` replaces the
  production where given (GB: Eurostat has none after 2019, and the energy
  balances repeat the 2019 value in later years);
- model: capacity-weighted mean availability of the network's generators of
  the group, weighted like the existing fleet (p_nom_max within a carrier, the
  IRENA onshore/offshore split between wind carriers).

Eurostat does not split onshore and offshore wind, so wind gets one factor per
country. Availabilities are clipped at 1 after scaling; factors are bounded
to ``bounds``; countries without data keep factor 1.
"""

import logging

import numpy as np
import pandas as pd
import powerplantmatching as pm
import pypsa

logger = logging.getLogger(__name__)

# technology group -> (Eurostat siec, {carrier: IRENA technology substring})
GROUPS = {
    "solar": ("RA420", {"solar": "PV", "solar rooftop": "PV", "solar-hsat": "PV"}),
    "wind": (
        "RA300",
        {
            "onwind": "Onshore",
            "offwind-ac": "Offshore",
            "offwind-dc": "Offshore",
            "offwind-float": "Offshore",
        },
    ),
}


def read_balances(path: str, observed_generation: str | None = None) -> pd.DataFrame:
    """
    Eurostat gross electricity production (nrg_bal GEP, TWh), with the values
    of ``observed_generation`` (CSV: country, year, siec, twh) in place of
    those of the same country, year and siec. The CSV must reach the last year
    of the balances, else the average would mix both sources.
    """
    bal = pd.read_csv(path)
    bal = bal[bal.nrg_bal == "GEP"]
    bal["country"] = bal.country.replace({"EL": "GR", "UK": "GB"})
    if observed_generation is None:
        return bal
    observed = pd.read_csv(observed_generation, comment="#")
    observed = observed.rename(columns={"twh": "value"}).assign(nrg_bal="GEP")
    key = ["country", "year", "siec"]
    last = observed.groupby(["country", "siec"]).year.max()
    old = last[last < bal.year.max()]
    if not old.empty:
        raise ValueError(
            f"{observed_generation} ends before the balances ({bal.year.max()}): "
            f"add the later years of {', '.join(map(' '.join, old.index))}"
        )
    return pd.concat([bal, observed]).drop_duplicates(key, keep="last")


def irena_capacity(countries) -> pd.DataFrame:
    """IRENA capacity (MW, end of year) per (technology, country) x year."""
    irena = pm.data.IRENASTAT().powerplant.convert_country_to_alpha2()
    irena = irena.query("Country in @countries")
    cap = irena.groupby(["Technology", "Country", "Year"]).Capacity.sum().unstack()
    cap.columns = cap.columns.astype(int)
    return cap.fillna(0.0)


def observed_full_load_hours(
    balances: pd.DataFrame, capacity: pd.DataFrame, years: int
) -> pd.DataFrame:
    """Observed full-load hours per country x group (h/a)."""
    out = {}
    for group, (siec, techs) in GROUPS.items():
        gen = balances[balances.siec == siec].pivot_table(
            index="country", columns="year", values="value", aggfunc="sum"
        )  # TWh
        tech = "|".join(sorted(set(techs.values())))
        cap = capacity[capacity.index.get_level_values(0).str.contains(tech)]
        cap = cap.groupby(level="Country").sum()  # MW, end of year
        avg = (cap + cap.shift(1, axis=1)) / 2
        flh = {}
        for country in gen.index.intersection(avg.index):
            yrs = [
                y
                for y in gen.columns
                if y in avg.columns
                and gen.at[country, y] > 0
                and avg.at[country, y] > 0
            ]
            yrs = sorted(yrs)[-years:]
            if yrs:
                flh[country] = np.mean(
                    [gen.at[country, y] * 1e6 / avg.at[country, y] for y in yrs]
                )
        out[group] = pd.Series(flh)
    return pd.DataFrame(out)


def model_full_load_hours(
    n: pypsa.Network, capacity: pd.DataFrame, generators: pd.Index
) -> pd.DataFrame:
    """Model full-load hours per country x group from the profiles of ``generators``."""
    w = n.snapshot_weightings.generators
    gens = n.generators.loc[generators]
    country = gens.bus.map(n.buses.country)
    pmax = n.get_switchable_as_dense("Generator", "p_max_pu")[generators]
    flh_gen = pmax.mul(w, axis=0).sum() / w.sum() * 8760
    latest = capacity.columns.max()
    out = {}
    for group, (_, techs) in GROUPS.items():
        rows = {}
        for ctry in country.unique():
            num = den = 0.0
            for carrier, tech in techs.items():
                sel = gens.index[(gens.carrier == carrier) & (country == ctry)]
                if sel.empty:
                    continue
                weight = gens.loc[sel, "p_nom_max"].replace(np.inf, np.nan)
                weight = weight.fillna(1.0)
                if weight.sum() <= 0:
                    continue
                flh = (flh_gen[sel] * weight).sum() / weight.sum()
                # carriers of one IRENA technology share its capacity
                same = [c for c, t in techs.items() if t == tech]
                key = capacity.index.get_level_values(0).str.contains(tech) & (
                    capacity.index.get_level_values(1) == ctry
                )
                cap = capacity.loc[key, latest].sum() / max(
                    1,
                    sum(
                        1
                        for c in same
                        if ((gens.carrier == c) & (country == ctry)).any()
                    ),
                )
                if cap <= 0:
                    continue
                num += cap * flh
                den += cap
            if den > 0:
                rows[ctry] = num / den
        out[group] = pd.Series(rows)
    return pd.DataFrame(out)


def calibrate_renewable_profiles(
    n: pypsa.Network,
    balances_path: str,
    countries: list[str],
    generators: pd.Index,
    years: int = 4,
    bounds: tuple[float, float] = (0.5, 2.0),
    observed_generation: str | None = None,
) -> pd.DataFrame:
    """
    Scale p_max_pu of ``generators`` (wind and solar carriers) per country and
    group to the observed full-load hours. The factors come from the unscaled
    profiles of the generators passed, so call this once per generator.
    """
    carriers = {c for _, techs in GROUPS.values() for c in techs}
    generators = n.generators.index[
        n.generators.index.isin(generators) & n.generators.carrier.isin(carriers)
    ]
    if generators.empty:
        return pd.DataFrame()
    balances = read_balances(balances_path, observed_generation)
    capacity = irena_capacity(countries)
    observed = observed_full_load_hours(balances, capacity, years)
    model = model_full_load_hours(n, capacity, generators)
    factors = (observed / model).reindex(model.index)
    unbounded = factors.copy()
    factors = factors.clip(*bounds).fillna(1.0)

    country = n.generators.loc[generators, "bus"].map(n.buses.country)
    for group, (_, techs) in GROUPS.items():
        sel = generators[n.generators.loc[generators, "carrier"].isin(techs)]
        f = country[sel].map(factors[group]).fillna(1.0)
        varying = sel.intersection(n.generators_t.p_max_pu.columns)
        n.generators_t.p_max_pu[varying] = (
            n.generators_t.p_max_pu[varying] * f[varying]
        ).clip(upper=1.0)
        static = sel.difference(varying)
        n.generators.loc[static, "p_max_pu"] = (
            n.generators.loc[static, "p_max_pu"] * f[static]
        ).clip(upper=1.0)

    # full-load hours after scaling: differ from the observed ones where a
    # bound or the clipping at 1 binds
    scaled = model_full_load_hours(n, capacity, generators)
    table = pd.concat(
        {"observed": observed, "model": model, "scaled": scaled, "factor": unbounded},
        axis=1,
    ).round(3)
    logger.info(
        "Renewable full-load-hour calibration (h/a; factor before bounds "
        f"{bounds}):\n{table.to_string()}"
    )
    return factors


def set_offshore_potential(n: pypsa.Network, targets_gw: dict[str, float]) -> None:
    """
    Scale the offshore wind potential (p_nom_max of all offwind carriers) of
    each country in ``targets_gw`` to that total, existing plants included
    (call before the existing capacities are subtracted from the potential).
    """
    offwind = n.generators.index[n.generators.carrier.str.startswith("offwind")]
    country = n.generators.loc[offwind, "bus"].map(n.buses.country)
    for ctry, gw in targets_gw.items():
        sel = offwind[country == ctry]
        total = n.generators.loc[sel, "p_nom_max"].sum()
        if total <= 0:
            logger.warning(
                f"No offshore wind potential in {ctry}, limit {gw} GW ignored"
            )
            continue
        n.generators.loc[sel, "p_nom_max"] *= gw * 1e3 / total
        logger.info(
            f"Offshore wind potential {ctry}: {total / 1e3:.1f} GW scaled to {gw} GW"
        )


def calibrate_nuclear_availability(
    n: pypsa.Network,
    balances_path: str,
    countries: list[str],
    years: int = 1,
    upper: float = 0.95,
    fleet_file: str | None = None,
    observed_generation: str | None = None,
) -> pd.Series:
    """
    Set the availability (static p_max_pu) of all nuclear generators per country
    to the observed full-load hours / 8760: nuclear electricity production
    (N900H; Eurostat gross production, or ``observed_generation``: net, as the
    capacities) divided by the capacity of the year, mean of the last
    ``years`` years with data. Replaces the availability of the weather year
    (conventional.nuclear.p_max_pu, e.g. FR 2013: 0.76 against 0.66 in 2024).
    Capacity: that of the model's fleet table (``fleet_file``, the capacity the
    availability is applied to) where it covers the year, i.e. is at least 95 %
    of IRENA's; otherwise (reactors closed before the table's first year, e.g.
    BE) the average IRENA capacity of the year (net). Countries without data
    keep theirs.
    """
    gens = n.generators.index[n.generators.carrier == "nuclear"]
    if gens.empty:
        return pd.Series(dtype=float)
    bal = read_balances(balances_path, observed_generation)
    gen = bal[bal.siec == "N900H"].pivot_table(
        index="country", columns="year", values="value", aggfunc="sum"
    )
    cap = irena_capacity(countries)
    cap = cap[cap.index.get_level_values(0).str.contains("Nuclear")]
    cap = cap.groupby(level="Country").sum()
    avg = (cap + cap.shift(1, axis=1)) / 2
    if fleet_file is not None:
        fleet = pd.read_csv(fleet_file, comment="#")
        for y in avg.columns:
            in_year = fleet[(fleet.start_year <= y) & (fleet.end_year >= y)]
            table = in_year.groupby("country").capacity_mw.sum()
            for country, mw in table.items():
                if country in avg.index and mw >= 0.95 * avg.at[country, y]:
                    avg.at[country, y] = mw
    avail = {}
    for country in gen.index.intersection(avg.index):
        yrs = sorted(
            y
            for y in gen.columns
            if y in avg.columns and gen.at[country, y] > 0 and avg.at[country, y] > 0
        )[-years:]
        if yrs:
            avail[country] = np.mean(
                [gen.at[country, y] * 1e6 / avg.at[country, y] / 8760 for y in yrs]
            )
    avail = pd.Series(avail).clip(upper=upper)

    country = n.generators.loc[gens, "bus"].map(n.buses.country)
    old = n.get_switchable_as_dense("Generator", "p_max_pu")[gens]
    w = n.snapshot_weightings.generators
    old = old.mul(w, axis=0).sum() / w.sum()
    new = country.map(avail)
    set_ = new.dropna().index
    n.generators_t.p_max_pu = n.generators_t.p_max_pu.drop(
        columns=set_.intersection(n.generators_t.p_max_pu.columns)
    )
    n.generators.loc[set_, "p_max_pu"] = new[set_]
    table = pd.DataFrame(
        {
            "before": old.groupby(country).mean(),
            "after": n.generators.loc[gens, "p_max_pu"].groupby(country).mean(),
        }
    ).round(3)
    logger.info(
        f"Nuclear availability calibrated to Eurostat/IRENA:\n{table.to_string()}"
    )
    return avail
