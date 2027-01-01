"""
Build the documentation "EU ETS and MSR in PyPSA-Eur (ETS industry version)".

    python doc/ets/build_ets_doc.py          # README.md, HTML and (with Edge/Chrome) PDF
    python doc/ets/build_ets_doc.py --no-pdf

One content, two outputs, both in doc/ets/:
- README.md: for GitHub. Approach, equations, symbols, parameters, assumptions;
  each equation links to the code lines that implement it (relative links).
  Figures are written as SVG files next to it.
- ets_msr_documentation.html -> ets_msr_documentation.pdf: the same text plus
  the code excerpts that implement each equation; links go to REPO_URL.

Code references are anchored to the TEXT of a line, never to a line number:
    ("cef", "def _ets_deductions(n, snapshots, period=None, horizon=None):", "label")
- the anchor is the stripped text of the line and must occur exactly once;
- "A >> B" is the first line B after the unique line A (for lines that occur
  more than once in the file);
- RANGES gives the excerpt (first line, last line) where one statement is not
  enough, keyed by (file key, anchor).
A missing or ambiguous anchor stops the build and names the reference, so a
code change cannot leave a stale link: fix the anchor, then build again.

The content (sections, equations, tables) follows below the engine; see
.claude/agents/ets-documentation.md for the rules of writing it.
"""

import argparse
import base64
import html as _html
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

DOC = Path(__file__).resolve().parent
REPO = DOC.parents[1]
# where the PDF links point (the branch must be pushed for them to resolve)
REPO_URL = "https://github.com/gunthecl/pypsa-eur-ets1/blob/ets_upstream"
FILES = {
    "cef": "data/custom_extra_functionality.py",
    "msr": "scripts/msr_simulation.py",
    "rrm": "scripts/run_rolling_msr.py",
    "ewf": "scripts/ets_workflow.py",
    "sn": "scripts/solve_network.py",
    "pf": "cluster/run_perfect_msr_2060.py",
    "ppe": "scripts/prepare_perfect_foresight.py",
    "psn": "scripts/prepare_sector_network.py",
    "aeb": "scripts/add_existing_baseyear.py",
}


def _pypsa():
    """PyPSA's optimize.py and version from the pixi environment."""
    hits = sorted((REPO / ".pixi" / "envs" / "default").rglob("site-packages/pypsa/optimization/optimize.py"))
    if not hits:
        raise SystemExit("PyPSA not found in .pixi/envs/default: run `pixi install` first")
    site = hits[0].parents[2]
    dist = sorted(site.glob("pypsa-*.dist-info"))
    version = dist[0].name.removeprefix("pypsa-").removesuffix(".dist-info") if dist else None
    return hits[0], version


PYPSA_FILE, PYPSA_VERSION = _pypsa()
SRC = {k: (REPO / p).read_text(encoding="utf-8").splitlines() for k, p in FILES.items()}
SRC["pypsa"] = PYPSA_FILE.read_text(encoding="utf-8").splitlines()
MAX_SNIPPET = 90
ERRORS: list[str] = []


def resolve(key: str, anchor: str) -> int:
    """1-based line of a text anchor (see module docstring); records errors."""
    lines = SRC[key]
    start, line = 0, None
    for i, part in enumerate(anchor.split(" >> ")):
        part = part.strip()
        hits = [j for j in range(start, len(lines)) if lines[j].strip() == part]
        if not hits or (i == 0 and len(hits) > 1):
            what = "not found" if not hits else f"{len(hits)} matches (make it unique with 'A >> B')"
            ERRORS.append(f"{key} ({FILES.get(key, 'pypsa')}): anchor {anchor!r}: {what}")
            return 1
        line = hits[0]
        start = line + 1
    return line + 1


def display_name(key):
    return "optimize.py (PyPSA)" if key == "pypsa" else FILES[key].rsplit("/", 1)[1]


def url(key, line, mode):
    if key == "pypsa":
        tag = f"v{PYPSA_VERSION}" if PYPSA_VERSION else "master"
        return f"https://github.com/PyPSA/PyPSA/blob/{tag}/pypsa/optimization/optimize.py#L{line}"
    if mode == "md":
        return f"../../{FILES[key]}#L{line}"
    return f"{REPO_URL}/{FILES[key]}#L{line}"


def link(ref, mode):
    key, anchor, label = ref[:3]
    line = resolve(key, anchor)
    name = display_name(key).replace(" (PyPSA)", "")
    return f'<a href="{url(key, line, mode)}">{name}:{line}</a> {label}'.rstrip()


def _depth(line):
    t = re.sub(r"(\"[^\"]*\"|'[^']*')", "", line.split("#", 1)[0] if not line.lstrip().startswith("#") else "")
    return sum(t.count(c) for c in "([{") - sum(t.count(c) for c in ")]}")


def _indent(line):
    return len(line) - len(line.lstrip())


def snippet_lines(key, anchor):
    L = SRC[key]
    if (key, anchor) in RANGES:
        a, b = (resolve(key, x) for x in RANGES[(key, anchor)])
        return [(j, L[j - 1]) for j in range(a, max(a, b) + 1)]
    i = resolve(key, anchor) - 1
    out = []
    while L[i].lstrip().startswith("#"):  # leading comments, then the statement
        out.append((i + 1, L[i]))
        i += 1
    depth, start = 0, i
    while True:  # the statement until its brackets close
        out.append((i + 1, L[i]))
        depth += _depth(L[i])
        i += 1
        if depth <= 0 or i >= len(L):
            break
    if out[-1][1].rstrip().endswith(":"):  # a block: its body
        body = []
        while i < len(L) and (not L[i].strip() or _indent(L[i]) > _indent(L[start])):
            body.append((i + 1, L[i]))
            i += 1
        while body and not body[-1][1].strip():
            body.pop()
        # drop the docstring of a def/class (line numbers kept)
        if L[start].lstrip().startswith(("def ", "class ")) and body and body[0][1].strip().startswith(('"""', 'r"""')):
            j = 0
            first = body[0][1].strip()
            if not (first.count('"""') >= 2 and len(first) > 3):
                j = 1
                while '"""' not in body[j][1]:
                    j += 1
            body = [(None, " " * _indent(body[0][1]) + '"""(docstring omitted)"""')] + body[j + 1 :]
        out += body
    return out


def snippet(key, pairs):
    last = max(j for j, _ in pairs if j)
    more = len(pairs) - MAX_SNIPPET
    if more > 0:
        pairs = pairs[:MAX_SNIPPET]
    strip = min((_indent(l) for _, l in pairs if l.strip()), default=0)
    width = len(str(last))
    body = "\n".join((f"{j:>{width}}" if j else " " * width) + "  " + l[strip:] for j, l in pairs)
    if more > 0:
        body += f"\n{'':>{width}}  ... {more} more lines: see the link"
    return f'<div class="sniphead">{display_name(key)}, lines {pairs[0][0]}–{last}</div><pre class="snip">{_html.escape(body)}</pre>'


def render_code(refs, mode):
    links = " · ".join(link(r, mode) for r in refs)
    if mode == "md":
        # blank lines around: Markdown after an HTML line needs one
        return f"\n\n**Code:** {links}\n\n"
    out = f'<div class="code">Code: {links}</div>'
    spans = []
    for r in refs:
        pairs = snippet_lines(r[0], r[1])
        nums = [j for j, _ in pairs if j]
        spans.append((r, pairs, nums[0], nums[-1]))
    shown = []
    for r, pairs, a, b in spans:
        # skip an excerpt that lies inside another excerpt of the same block
        if any(o is not r and o[0] == r[0] and oa <= a and b <= ob and (oa, ob) != (a, b) for o, _, oa, ob in spans):
            continue
        if (r[0], a, b) in shown:
            continue
        shown.append((r[0], a, b))
        out += snippet(r[0], pairs)
    return out


# ---- content helpers: they return markers, rendered per output at the end


def _marker(kind, data):
    return f"\x00{kind}:{base64.b64encode(json.dumps(data).encode()).decode()}\x00"


def code(refs):
    return _marker("code", [list(r) for r in refs])


def abbr_list(items):
    return "; ".join(f"{k} – {v}" for k, v in items)


N = [0]


def eq(title, formula, what, abbr, refs, label=None):
    """One numbered equation: formula lines, explanation, symbols, code."""
    N[0] += 1
    return _marker("eq", {"num": f"A.{N[0]}", "title": title, "formula": formula,
                          "what": what, "abbr": abbr, "refs": [list(r) for r in refs]})


def render_eq(d, mode):
    num, abbr = d["num"], abbr_list(d["abbr"])
    if mode == "md":
        out = f"#### ({num}) {d['title']}\n\n> " + "<br>\n> ".join(d["formula"])
        out += f"\n\n**What it does.** {d['what']}"
        if abbr:
            out += f"\n\n**Symbols.** {abbr}."
        if d["refs"]:
            out += "\n\n" + render_code(d["refs"], mode)
        return out
    lines = "".join(f"<div>{f}</div>" for f in d["formula"])
    out = (
        f'<div class="eqtitle">Equation ({num}): {d["title"]}</div>'
        f'<div class="eq"><span class="lbl">({num})</span>{lines}</div>'
        f'<div class="desc"><p><b>What it does.</b> {d["what"]}</p>'
        + (f"<p><b>Symbols.</b> {abbr}.</p>" if abbr else "")
        + "</div>"
    )
    if d["refs"]:
        out += render_code(d["refs"], mode)
    return out


def table(caption, head, rows, widths=None):
    th = "".join(
        f'<th style="width:{w}">{h}</th>' if widths else f"<th>{h}</th>"
        for h, w in zip(head, widths or [None] * len(head))
    )
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<div class="tcap">{caption}</div>\n\n<table><tr>{th}</tr>{body}</table>'


def v(s):
    return f"<i>{s}</i>"


H = []
add = H.append

# ======================================================================
# content
# ======================================================================

# excerpt ranges (first line, last line) where one statement is not enough
RANGES = {('msr', 'prelim_auction_mt = cap_mt - free_allocated_mt'): ('eu_cap_mt = cap_mt - linked_cap_mt', 'prelim_auction_mt = cap_mt - free_allocated_mt'), ('msr', 'tnac_prev = prev_state.tnac_mt'): ("# --- Intake: 1/3 of this year's decision (Sept-Dec) + 2/3 of last year's", 'decision_mt / 3 + 2 * prev_state.decision_mt / 3, eu_cap_mt - free_allocated_mt >> )'), ('msr', 'pending_mt = 2 * prev_state.release_decision_mt / 3'): ('# --- Outtake: decided in May from the TNAC at the end of y-1 (also at', 'outtake_mt = min(release_decision_mt / 3 + pending_mt, prev_state.msr_stock_mt)'), ('msr', 'held_mt = prev_state.msr_stock_mt + intake_mt - outtake_mt'): ('# --- Invalidation: holdings above the threshold at the end of the year;', 'cancellation_mt = 0.0'), ('msr', 'msr_stock_mt = prev_state.msr_stock_mt + intake_mt - outtake_mt - cancellation_mt'): ('# --- MSR stock (no extra intake term - not modeled here) ---', 'msr_stock_mt = prev_state.msr_stock_mt + intake_mt - outtake_mt - cancellation_mt'), ('msr', 'auctioned_mt = prelim_auction_mt - intake_mt + outtake_mt - uk_withheld_mt'): ('# --- Final auctioned volume ---', 'auctioned_mt = prelim_auction_mt - intake_mt + outtake_mt - uk_withheld_mt'), ('msr', 'uk_stock_mt = prev_state.uk_msr_stock_mt'): ('# --- UK reserve: the EU mirror plus the endowment increases, both from UK', 'uk_withheld_mt = uk_intake_mt + uk_endowment_mt - uk_outtake_mt'), ('msr', 'tnac_mt = max(tnac_prev + auctioned_mt + free_allocated_mt - emissions_mt, 0.0)'): ('# --- TNAC evolution ---', 'linked_tnac_mt = max( >> )'), ('rrm', 'msr_tnac[p] = period_steps[-1].state.tnac_mt'): ('cum, offset = bank_real, 0', 'msr_supply[p] = sum( >> ) / len(years[p])'), ('rrm', 'fixed_point = all('): ('fixed_point = all(', 'gap_history.append((gap, dict(supply_real))) >> break'), ('rrm', '# Convergence: a window converges when |model TNAC - MSR TNAC - inherited gap|'): ('# Convergence: a window converges when |model TNAC - MSR TNAC - inherited gap|', 'SWING_SIGN_CHANGES = 2'), ('rrm', 'p: sum(pool_cap_mt(y) for y in ys) / len(ys) for p, ys in years.items()'): ('years = {p: period_years(p) for p in periods}', 'p: sum(pool_cap_mt(y) for y in ys) / len(ys) for p, ys in years.items() >> }'), ('pf', 'p: sum(rolling.pool_cap_mt(y) for y in period_years(p)) / len(period_years(p))'): ('cap = {', 'p: sum(rolling.pool_cap_mt(y) for y in period_years(p)) / len(period_years(p)) >> }'), ('cef', 'ets_cap_str = os.environ.get("ETS_CAP_MT")'): ('# --- ETS cap, single-year solve (ETS_CAP_MT, Mt/yr) ---', '# none counts twice. CO2Limit stays as an implied, redundant bound.'), ('cef', 'tnac_window_str = os.environ.get("ETS_TNAC_WINDOW")'): ('# --- allowance bank (TNAC), multi-period solve (rolling window or full', 'f"{period_years:g} years, must stay >= 0", >> '), ('cef', 'outside_caps = json.loads(os.environ.get("OUTSIDE_ETS_CAP_MT", "{}"))'): ('# --- cap on ETS-covered carriers outside the ETS countries, multi-period', 'f"{name}: bound outside-ETS emissions at {float(cap_mt):.2f} Mt/yr", >> )'), ('cef', 'esr_caps = json.loads(os.environ.get("ESR_CAP_MT", "{}"))'): ('# --- Effort Sharing cap per period, multi-period solve (ESR_CAP_MT, JSON', 'f"EsrCap-{period}: bound Effort Sharing emissions at {float(cap_mt):.2f} Mt/yr", >> '), ('rrm', '"price_eur_per_t": {'): ('"non_ets_price_eur_per_t": {', '"price_eur_per_t": { >> },'), ('sn', '# Banking with explicit bank variables (TnacBalance-{period}, see'): ('# Banking with explicit bank variables (TnacBalance-{period}, see', 'logger.info(f"Bank at end of period (Mt): {n.meta[\'ets_bank_mt_by_year\']}")'), ('pypsa', 'period_weighting = n.investment_period_weightings.objective[window.periods]'): ('window = n.optimize._window.subset(sns)', 'period_weight = xr.DataArray(period_weighting)'), ('pypsa', '# investment'): ('# investment', 'cost_weight = active_ext.any(dim="snapshot")'), ('pypsa', 'weight = window.snapshot_weightings("objective")'): ('# Weightings', 'weight = apply_period_weighting(weight, period_weighting)'), ('pypsa', 'cost = c.da[cost_type].sel(snapshot=sns, name=active_names)'): ('cost = c.da[cost_type].sel(snapshot=sns, name=active_names)', '(operation * cost * weight).sum(dim=["name", "snapshot"]) >> )'), ('pypsa', 'obj_expr = expected_capex + (1 - omega) * expected_opex + omega * cvar >> else:'): ('# Final objective: CAPEX + (1-omega) * E[OPEX] + omega * CVaR', 'm.objective = obj_expr'), ('ppe', 'def apply_investment_period_weightings('): ('2050       10.0   6.436916 >> if n.investment_periods.empty:', 'n.investment_period_weightings["objective"] = objective_w'), ('sn', '# ETS/MSR drivers: discount weights from the calendar years of each period'): ('# ETS/MSR drivers: discount weights from the calendar years of each period', 'apply_period_years(n, snakemake.config)'), ('msr', '# --- EU aviation cap (allowances issued for aviation), MtCO2 ---'): ('# --- EU aviation cap (allowances issued for aviation), MtCO2 ---', 'EU_AVIATION_ANNUAL_REDUCTION_MT = 1.330226'), ('rrm', '# commit P1 (and, in the last window, P2 as well): its net emissions enter'): ('# commit P1 (and, in the last window, P2 as well): its net emissions enter', 'bank_real = bank_model if bank_model is not None else model_tnac[y1]'), ('rrm', 'def iterate_window('): ('def iterate_window(', '"""MSR TNAC and mean annual supply per period for the window\'s net emissions.""" >> annual = window_annual(net_real, years, committed_net)'), ('msr', 'UPPER_THRESHOLD_MT = 833.0'): ('UPPER_THRESHOLD_MT = 833.0', '# The 833-1096 band also applies after 2030 (Decision 2015/1814 Art. 1(5): only'), ('rrm', 'REFUELEU_SYNTHETIC = {'): ('REFUELEU_SYNTHETIC = {', 'REFUELEU_SYNTHETIC = { >> }'), ('rrm', 'FUELEU_GHG_CUT = {'): ('FUELEU_GHG_CUT = {', 'FUELEU_GHG_CUT = { >> }'), ('msr', 'EU_ETS_CAP_PUBLISHED_MT = {'): ('EU_ETS_CAP_PUBLISHED_MT = {', 'EU_ETS_LRF = 0.044')}


add("""<h1>EU ETS and MSR in PyPSA-Eur (ETS industry version)</h1>
<p class="sub">How the EU Emissions Trading System (EU ETS) and its Market Stability Reserve (MSR) are represented in this extension of PyPSA-Eur: the approach, the equations added to the optimisation, the MSR simulation that runs alongside it, and their parameters and assumptions. The logic of the MSR loop comes from the LIMES-EU model: the MSR is simulated year by year outside the optimisation, the allowance supply it returns is passed back to the optimisation, and the two are iterated until their allowance banks agree; model years and calendar years are translated into each other and the rolling windows are set up in the same way. Every equation names the code that implements it. Generated from the repository by doc/ets/build_ets_doc.py; version 37, 2027-01-01 (changes in section D).</p>
<p><b>In short.</b></p>
<ul>
<li>The EU ETS enters the cost optimisation as an allowance bank: the allowances in circulation (TNAC) at the end of a model year equal the previous bank plus supply minus allowance demand, and the bank can never be negative (A.15). The dual of this constraint is the allowance price (A.16).</li>
<li>Allowance demand is computed bottom-up from the CO<sub>2</sub> flows of the covered technologies: power, district heating, industry, hydrogen, refining and oil and gas production, aviation and shipping (sections c–e). Removal credits from 2040, zero-rated e-fuels and a charge on captured fossil CO<sub>2</sub> that is not stored adjust it (section d).</li>
<li>Allowance supply is set by the MSR, simulated year by year outside the optimisation from the model's emissions. Optimisation and simulation are iterated until the bank of the model and the TNAC of the MSR agree (section g.1).</li>
<li>Two foresight modes: perfect foresight over 2025–2060, or rolling windows of two model years, the first one optionally longer (section g.2).</li>
<li>Optional: the fuel mandates of ReFuelEU Aviation and FuelEU Maritime (section h; off by default).</li>
<li>Differences from PyPSA-Eur and from current legislation are stated where they occur. Assumptions are marked as such.</li>
</ul>
<div class="toc">
<div>Overview</div>
<div>A. Mathematical model</div>
<div>&nbsp;&nbsp;a. Indices, sets, parameters and variables</div>
<div>&nbsp;&nbsp;b. Objective function</div>
<div>&nbsp;&nbsp;c. Scope of the EU ETS</div>
<div>&nbsp;&nbsp;d. Emissions, credits and charges</div>
<div>&nbsp;&nbsp;e. The EU ETS: allowance demand, supply, banking</div>
<div>&nbsp;&nbsp;f. Other caps</div>
<div>&nbsp;&nbsp;g.1 The Market Stability Reserve (MSR)</div>
<div>&nbsp;&nbsp;g.2 Myopia representation (rolling windows)</div>
<div>&nbsp;&nbsp;h. Transport fuel mandates (option)</div>
<div>B. Status in the current runs</div>
<div>C. Running the model</div>
<div>D. Changes in this version</div>
</div>

<h2>Overview</h2>
<p>The EU ETS enters the optimisation through a banking constraint: the allowances in circulation (TNAC) at the end of each model year equal those of the previous model year plus supply minus allowance demand over the years the model year represents, and they can never be negative (no borrowing). The supply is a parameter of the optimisation. In the first iteration it equals the cap; afterwards it is the supply that a separate, annual simulation of the Market Stability Reserve returns for the model's emissions. The two are iterated until they agree (section g.1). The MSR rules are non-linear and therefore not part of the optimisation.</p>
<p>The ETS sectors (power, district heating, industry with endogenous process routes, hydrogen, refining, oil and gas production, aviation and maritime) are all modelled bottom-up in PyPSA-Eur. The ETS demand is therefore a sum over the CO<sub>2</sub> flows of the covered links, and carbon removals and synthetic fuels need their own accounting (section d).</p>
<p>Industry and heat follow the current PyPSA-Eur master: endogenous steel and cement chains, industrial process heat in three temperature bands (100–200, 200–500 and above 500 °C), the waste chain and the endogenous choice of shipping fuels. On top of it this extension adds the ETS and MSR layer described here, endogenous steam crackers for high-value chemicals (HVC), a limit on the pace of the industrial transition, early retirement of industrial plants, separate accounting of the biomass CO<sub>2</sub> of cement kilns, a shipping fleet with fleet renewal, and the rules of the 2025 seed solve (section B).</p>
<p class="note">Units: everything is in real EU ETS units (the cap is not scaled to the model's coverage). The 28 modelled countries are EU27 without CY and MT, plus NO, CH and GB. Not represented: the ETS countries CY, MT, IS, LI (about 9 Mt, under 1 % of verified emissions). Coke ovens (EU ETS activity 22, 4.9 Mt in 2024) are covered by the coal input of the BOF route, which includes the coal for coke oven gas.</p>
""")

add('<h2 class="pb">A. Mathematical model</h2>')
add("<h3>a. Indices, sets, parameters and variables</h3>")
add("<p>Table A1 to Table A4 give the symbols used in the equations of the optimisation. Variables, inputs passed from the drivers and the quantities of the MSR simulation (Table A5, section g.1) carry their names in the code: model variables as in linopy (the suffix -&lt;t&gt; of the model year is written as subscript t), driver and simulation quantities as the Python names. Variables are non-negative unless stated otherwise.</p>")
add(table("Table A1. Indices.", ["Symbol", "Description"], [
    [v("t"), "model year (investment period, representative year): 2025, 2030, …, 2060"],
    [v("t2"), "calendar year (MSR simulation)"],
    [v("τ"), "snapshot (time step; 730 segments per year in the base run, 50 in the test)"],
    [v("r"), "region (country)"],
    [v("l"), "link (any conversion, transport or emission process)"],
    [v("k"), "carrier of a link"],
    [v("f"), "synthetic fuel pool: oil (Fischer-Tropsch), gas (Sabatier), methanol"],
    [v("c"), "carbon market outside the EU ETS pool (country)"],
], ["18%", "82%"]))
add(table("Table A2. Sets.", ["Symbol", "Description"], [
    [v("R<sup>ETS</sup>"), "regions in the allowance pool: EU member states modelled, NO, CH and (with --uk-linked) GB"],
    [v("T<sub>t</sub>"), "snapshots of model year t"],
    [v("Y<sub>t</sub>"), "calendar years represented by model year t: t−2 … t+2; 2025 → {2026, 2027} (later years than the last published TNAC)"],
    [v("L<sup>ETS</sup>"), "links whose carrier is ETS-covered (ETS_CO2_PORTS) and whose port goes to the CO<sub>2</sub> atmosphere bus"],
    [v("L<sup>EU</sup>"), "EU-level links: one link for all countries (no country)"],
    [v("L<sup>trans</sup>"), "aviation and shipping emission links"],
    [v("L<sup>rem</sup>"), "removal links: direct air capture (DAC) and biogenic carbon capture (BECCS, carriers containing \"bio\" and ending in \"CC\", e.g. \"cement biogenic emission CC\", the capture of the kiln biomass CO<sub>2</sub>)"],
    [v("L<sup>fos</sup>"), "other links feeding \"co2 stored\" (fossil and process CO<sub>2</sub> capture, e.g. \"cement emission CC\", \"steel emission CC\", \"SMR CC\")"],
    [v("L<sup>fos,ETS1</sup>"), "fossil capture links of ETS-covered carriers"],
    [v("L<sup>syn</sup><sub>f</sub>"), "synthesis links of fuel pool f (taking CO<sub>2</sub> from \"co2 stored\")"],
    [v("L<sup>use</sup><sub>f</sub>"), "ETS carriers burning the fuel of pool f"],
    [v("L<sup>ESR-</sup>"), "links outside the Effort Sharing scope: all ETS carriers in any country, aviation and shipping fuels, steam cracker plastics carbon, HVC to air"],
], ["18%", "82%"]))
add(table("Table A3. Parameters.", ["Symbol", "Description", "Unit"], [
    [v("ρ"), "social discount rate", "–"],
    ["|" + v("Y<sub>t</sub>") + "|", "number of calendar years represented by model year t (2 for 2025, else 5); code: period_years (PF_PERIOD_YEARS), whose function period_years(t) returns Y<sub>t</sub> itself", "yr"],
    [v("w<sub>τ</sub>"), "length (weighting) of snapshot τ (snapshot_weightings.generators)", "h"],
    [v("nyears<sub>t</sub>"), "years covered by the snapshots of t: Σ<sub>τ∈T<sub>t</sub></sub> w<sub>τ</sub> / 8760 (= 1)", "yr"],
    [v("weightings.objective<sub>t</sub>"), "objective weighting of model year t (n.investment_period_weightings.objective): Σ<sub>y∈Y<sub>t</sub></sub> (1+ρ)<sup>−(y−t<sub>0</sub>)</sup>", "–"],
    [v("ε<sub>l</sub>"), "CO<sub>2</sub> per MWh of link flow at the port to a CO<sub>2</sub> bus (port_efficiency)", "tCO<sub>2</sub>/MWh"],
    [v("scope<sub>t,l</sub>"), "ETS scope share of link l (A.2; ets_scope)", "–"],
    [v("σ<sub>t,k</sub>"), "ETS countries' share of the demand served by EU-level carrier k (A.3; eu_level_shares)", "–"],
    [v("κ<sub>t,k</sub>"), "coverage share of aviation and shipping emissions (Table A6; transport_coverage)", "–"],
    [v("pool_cap_mt<sub>t</sub>"), "pool cap, averaged over Y<sub>t</sub> (A.14, A.21)", "Mt/yr"],
    [v("supply<sub>t</sub>"), "allowance supply per year of model year t; code: supply_by_year in ETS_TNAC_WINDOW, supply_real in the drivers (A.14, A.31–A.32)", "Mt/yr"],
    [v("initial_tnac_mt"), "bank at the start of the horizon or window, in ETS_TNAC_WINDOW (bank_real in the drivers)", "Mt"],
    [v("ETS_CREDIT_MAX_MT<sub>t</sub>"), "cap on credited removals (A.7; credit_max_real_mt)", "Mt/yr"],
    [v("ESR_CAP_MT<sub>t</sub>"), "Effort Sharing cap (A.17); env ESR_ZERO_YEAR moves the year it reaches zero (default 2050)", "Mt/yr"],
    [v("OUTSIDE_ETS_CAP_MT<sub>c,t</sub>"), "cap of a carbon market outside the pool (A.18)", "Mt/yr"],
    [v("ETS_CAP_MT"), "cap of the 2025 seed solve (A.19)", "Mt/yr"],
], ["20%", "64%", "16%"]))
add(table("Table A4. Variables (names as in the code).", ["Name", "Description", "Unit"], [
    [v("objective"), "total system cost (n.model.objective)", "EUR"],
    [v("Link-p<sub>τ,l</sub>"), "flow of link l at its input bus", "MW"],
    [v("EtsRate<sub>τ</sub>"), "ETS emission rate, auxiliary", "tCO<sub>2</sub>/h"],
    [v("emissions<sub>t</sub>"), "gross ETS emissions of model year t; code: ets_expr, from _co2_emissions_expression_by_period", "tCO<sub>2</sub>"],
    [v("EtsRemovalCredit<sub>t</sub>"), "removals credited against the EU ETS", "tCO<sub>2</sub>"],
    [v("EtsEfuelZeroRating<sub>t,f</sub>, EtsEfuelZeroRating<sub>t</sub>"), "e-fuel emissions zero-rated in the ETS, per fuel pool and total", "tCO<sub>2</sub>"],
    [v("EtsFossilCcuCharge<sub>t</sub>"), "fossil CO<sub>2</sub> captured at EU ETS1 installations but not stored, charged to the EU ETS (A.11)–(A.12)", "tCO<sub>2</sub>"],
    [v("ChargedFuel<sub>t</sub>"), "charged fossil CO<sub>2</sub> burnt outside the ETS and taken off the cap outside the ETS (A.17); code: EsrChargedFuel-t on the Effort Sharing cap, NonEtsChargedFuel[-t] on the non-ETS cap", "tCO<sub>2</sub>"],
    [v("EsrUncreditedRemoval<sub>t</sub>"), "stored removals not credited to the EU ETS, added back to the Effort Sharing emissions (A.17; only with ESR_NO_REMOVALS=1)", "tCO<sub>2</sub>"],
    [v("deductions<sub>t</sub>"), "credit + zero-rating − CCU charge (expression from _ets_deductions)", "tCO<sub>2</sub>"],
    [v("net_model_mt<sub>t</sub>"), "allowances to be surrendered per year, (emissions − deductions) / (10<sup>6</sup> nyears), read by the drivers (net_real)", "Mt/yr"],
    [v("TNAC<sup>model</sup><sub>t</sub>"), "total number of allowances in circulation (TNAC) at the end of t", "tCO<sub>2</sub>"],
    [v("removals<sub>t</sub>, sequestered<sub>t</sub>, fossil<sub>t</sub>, fossil_ets<sub>t</sub>, captured<sub>t</sub>, ccu<sub>t,f</sub>, use<sub>t,f</sub>"), "removals from the atmosphere (via EtsRemovalRate), CO<sub>2</sub> sequestered (Co2SequesteredRate), fossil and process CO<sub>2</sub> captured into \"co2 stored\" in all countries (_is_fossil_capture), the same at EU ETS1 installations with their scope share (_is_ets1_fossil_capture), CO<sub>2</sub> captured by DAC/BECCS, CO<sub>2</sub> into the synthesis of pool f, ETS emissions of the users of pool f (via EfuelUserRate-f): expressions of Link-p", "tCO<sub>2</sub>"],
], ["26%", "58%", "16%"]))

add("<h3>b. Objective function</h3>")
add(eq("Objective function",
    [v("objective") + " = Σ<sub>t</sub> " + v("W<sub>t</sub>") + " ( Σ<sub>c</sub> " + v("c̄<sub>c</sub> K<sub>c,t</sub>") + " + Σ<sub>τ∈T<sub>t</sub></sub> " + v("w<sub>τ</sub>") + " Σ<sub>c</sub> " + v("o<sub>c,τ</sub> p<sub>c,τ</sub>") + " )",
     v("W<sub>t</sub>") + " = " + v("weightings.objective<sub>t</sub>") + " = Σ<sub>y∈Y<sub>t</sub></sub> (1+ρ)<sup>−(y−t<sub>0</sub>)</sup> &nbsp;&nbsp; (our change, PF_PERIOD_YEARS; PyPSA-Eur default: " + v("Y<sub>t</sub>") + " = the years from t to the next model year)"],
    "Total discounted system cost of PyPSA-Eur (annualised investment, fuel, operation and maintenance) over the model years. There is no CO<sub>2</sub> cost term: the ETS enters through the banking constraint (A.15), and its price is that constraint's dual (A.16). Investment is annualised, so capacity remaining after the horizon needs no salvage value. <b>Our change:</b> PyPSA multiplies every investment and operating cost of model year t by W<sub>t</sub> (code below, optimize.py). PyPSA-Eur sets W<sub>t</sub> to the discounted sum over the years from t to the next model year (prepare_perfect_foresight.py). The ETS/MSR drivers replace it after the network is built (apply_period_years, called in solve_network.py before the solve) with the discounted sum over the calendar years Y<sub>t</sub> that the model year stands for in the bank balance (A.15), e.g. 2028–2032 for 2030 and only 2026–2027 for 2025, whose earlier years are history. The same W<sub>t</sub> converts the bank's dual into a price (A.16). No other objective term is added (no slack on the ETS cap, no external carbon price).",
    [("c̄<sub>c</sub>, K<sub>c,t</sub>", "annualised investment cost and capacity of component c active in t (existing extendable capacity as a constant)"), ("o<sub>c,τ</sub>, p<sub>c,τ</sub>", "marginal cost (fuel, variable O&M) and dispatch in snapshot τ"), ("w<sub>τ</sub>", "snapshot objective weighting (hours)"), ("W<sub>t</sub>", "investment period objective weighting n.investment_period_weightings.objective"), ("ρ", "social discount rate (costs.social_discountrate)"), ("t<sub>0</sub>", "first model year of the network")],
    [("pypsa", 'period_weighting = n.investment_period_weightings.objective[window.periods]', "period weighting"), ("pypsa", '# investment', "investment × W<sub>t</sub>"), ("pypsa", 'capex_terms.append((caps_lin * lin_weight * periodic_cost).sum(dim=sum_dim))', "capex term"), ("pypsa", 'weight = window.snapshot_weightings("objective")', "operation: w<sub>τ</sub> × W<sub>t</sub>"), ("pypsa", 'cost = c.da[cost_type].sel(snapshot=sns, name=active_names)', "marginal costs"), ("pypsa", 'obj_expr = expected_capex + (1 - omega) * expected_opex + omega * cvar >> else:', "objective = capex + opex"), ("ppe", 'def apply_investment_period_weightings(', "PyPSA-Eur default W<sub>t</sub>"), ("ppe", 'def get_investment_weighting(time_weighting: pd.Series, r: float = 0.01) -> pd.Series:', "discount sum"), ("sn", 'def period_years_override() -> dict[int, list[int]]:', "PF_PERIOD_YEARS"), ("sn", 'def apply_period_years(n: pypsa.Network, config: dict) -> None:', "apply_period_years (our change)"), ("sn", '# ETS/MSR drivers: discount weights from the calendar years of each period', "called before the solve")]))

add("<h3>c. Scope of the EU ETS</h3>")
add("""<p>Which emissions need allowances is decided per link (ETS_CO2_PORTS, with the industry part in INDUSTRY_CO2_PORTS). The covered carriers are:</p>
<ul>
<li>power and heat: fossil power plants (CCGT, OCGT, coal, lignite, oil, coal CC), district-heating CHPs and heat-only boilers above 20 MW (gas, oil, coal, lignite), micro gas CHP;</li>
<li>hydrogen and chemicals: SMR and SMR CC (uncaptured residual), gas-based methanol (grey methanol), the steam cracker furnace (\"HVC process emissions\", vented or captured);</li>
<li>industrial fuel use: naphtha, gas (also with capture) and coal for industry, and the process heat plants of the three temperature bands burning gas (also with capture), coal or oil (\"heat100-200 industry gas\", …, \"heat500+ industry oil\");</li>
<li>industrial process emissions: steel (\"steel emission\", vented from the \"BOF emission\" and \"gas DRI emission\" buses, or captured by \"steel emission CC\" with its uncaptured share), cement (\"cement emission\": calcination and the fossil kiln fuels gas and waste, vented or captured by \"cement emission CC\"), the other process emissions of PyPSA-Eur's industry sector ratios (\"process emissions\", also with capture), and the ferroalloys process emissions the sector ratios miss (our addition, from the national inventories: \"ferroalloys process emissions\", vented or captured by \"ferroalloys process emissions CC\");</li>
<li>fuel supply: oil refining and gas production (\"oil refining\", \"gas upstream\");</li>
<li>aviation and shipping, with their coverage shares (\"aviation emissions\", \"shipping emissions\", \"shipping methanol emissions\", \"shipping LNG emissions\"; Table A6).</li>
</ul>
<p>Not covered: road transport, residential heating, agriculture, waste incineration (waste CHP) and the plastics carbon that leaves the installation (HVC to air). Biomass of every kind (solid biomass, biogas, bioliquids, including PyPSA-Eur's &quot;unsustainable&quot; biomass) has no CO<sub>2</sub> port in the ETS, as in PyPSA-Eur: sustainable biomass is zero-rated in the EU ETS (Implementing Regulation (EU) 2018/2066 Art. 38); counting the &quot;unsustainable&quot; share as zero too is an assumption, because it is not a category of the Renewable Energy Directive.</p>
<p><b>Process emissions from the inventories (our addition).</b> PyPSA-Eur's industry sector ratios miss the process CO<sub>2</sub> of ferroalloys (inventory category 2C2). It is added from the national inventories of 2024: 3.7 Mt/yr in the 28 countries (Eurostat env_air_gge, GB: DESNZ final UK greenhouse gas emissions 1990–2024; data/industry/additional_process_emissions.csv). The file also holds lime (2A2) and carbide, titanium dioxide and soda ash (2B5–2B7); they are not added, because the JRC-IDEES process emissions behind the sector ratios equal the inventory's mineral (2.A) and chemical industry (2.B), so they are already in the cement and HVC process emissions (JRC-IDEES-2023, EmissionsComparison_UNFCCC, EU27 2021); only the metal industry (2.C) is short there. Per node a load on the \"ferroalloys process emissions\" bus holds the country's inventory emissions, scaled with the production of other non-ferrous metals and split over the nodes by it (assumption). From the bus the CO<sub>2</sub> is vented or captured with the cement capture technology. Both links are ETS-covered (config industry.additional_process_emissions, year 2024).</p>""" + code([("psn", 'def add_additional_process_emissions(n, costs, inputs, options, cf_industry):', "add_additional_process_emissions"), ("psn", 'ADDITIONAL_PROCESS_EMISSIONS = {', "category and scaling subsector (only ferroalloys)"), ("cef", '# process emissions from the inventories (industry.additional_process_emissions)', "ETS ports")]) + """
<p><b>Biomass CO<sub>2</sub> of cement kilns (our change).</b> In PyPSA-Eur the biomass CO<sub>2</sub> of the kiln joins the calcination and fossil fuel CO<sub>2</sub> on the cement emission bus, so captured CO<sub>2</sub> cannot be told apart. Here it has a bus of its own, \"cement biogenic emission\", outside the ETS. From there it is vented carbon-neutrally or captured by \"cement biogenic emission CC\". The capture takes the stored CO<sub>2</sub> out of the atmosphere and counts as a removal (L<sup>rem</sup>, A.6). The proposal COM(2026) 616 asks the monitoring rules to set the order of capture for CO<sub>2</sub> from a mix of zero-rated and other sources (Art. 14(1) as amended); the separate bus is our reading of it. One capture plant serves one kiln, so the biogenic capture capacity per node and model year is at most the fossil capture capacity times the kiln's ratio of biomass CO<sub>2</sub> (with biomass heat) to process CO<sub>2</sub> (CementBiogenicCapture; assumption). Both kinds of CO<sub>2</sub> leave in the same flue gas. Per node and snapshot the biogenic CO<sub>2</sub> vented without capture is therefore at most this ratio times the fossil CO<sub>2</sub> vented without capture (CementCaptureShare; assumption). It is a limit, not an equality, because kilns on waste or gas vent no biogenic CO<sub>2</sub>. Both constraints use the highest ratio of the kiln vintages at the node, so that no vintage is forced to capture (assumption).</p>""" + code([("psn", 'def separate_cement_biogenic_co2(n: pypsa.Network, cf_industry: dict) -> None:', "separate_cement_biogenic_co2"), ("sn", 'def add_cement_biogenic_capture_limit(n: pypsa.Network) -> None:', "add_cement_biogenic_capture_limit"), ("sn", 'def add_cement_capture_share(n: pypsa.Network) -> None:', "add_cement_capture_share"), ("sn", 'def _kiln_biogenic_ratio(n: pypsa.Network) -> pd.Series:', "_kiln_biogenic_ratio"), ("cef", 'def _is_removal(links):', "_is_removal")]))
add(eq("ETS scope share of a link",
    [v("scope<sub>t,l</sub>") + " = 1 if region(" + v("l") + ") ∈ " + v("R<sup>ETS</sup>") + ", &nbsp; 0 otherwise",
     v("scope<sub>t,l</sub>") + " = " + v("σ<sub>t,k(l)</sub>") + " &nbsp; for " + v("l ∈ L<sup>EU</sup>") + " &nbsp; (= 1 if all modelled regions are in " + v("R<sup>ETS</sup>") + ")",
     v("scope<sub>t,l</sub>") + " ← " + v("scope<sub>t,l</sub> κ<sub>t,k(l)</sub>") + " &nbsp; for " + v("l ∈ L<sup>trans</sup>") + " &nbsp; (own coverage of CH and GB for their links)"],
    "Gives the share of a link's emissions that counts in the EU ETS. A link in a pool country counts fully, one in another country not at all. An EU-level link (e.g. the single gas for industry link) counts with the ETS countries' share of the demand it serves. Aviation and shipping count only with their covered share (intra-EEA flights, intra-EU voyages plus half of extra-EU voyages). The coverage share is applied last, after the country and EU-level shares, so an EU-level aviation or shipping link counts with σ κ. With GB linked, all 28 modelled countries are in the pool, so EU-level links count fully (σ = 1) and EU-level aviation and shipping links with κ. In the current runs the aviation and shipping emission links are located at the nodes (regional oil demand), so none is EU-level.",
    [("scope", "scope share"), ("region(l)", "country of the first bus of l located at a node"), ("σ", "EU-level demand share (A.3)"), ("κ", "coverage share (Table A6)"), ("k(l)", "carrier of l"), ("EEA", "European Economic Area"), ("CH", "Switzerland"), ("GB", "Great Britain")],
    [("cef", 'def ets_scope(n, links, periods):', "ets_scope"), ("cef", 'def _apply_eu_level_shares(scope, links, periods, eu_level):', "_apply_eu_level_shares"), ("cef", 'def _apply_transport_coverage(scope, links, periods, country):', "_apply_transport_coverage"), ("cef", 'ETS_COUNTRIES = {', "ETS_COUNTRIES"), ("cef", 'ETS_CO2_PORTS = {', "ETS_CO2_PORTS"), ("cef", 'INDUSTRY_CO2_PORTS = {', "INDUSTRY_CO2_PORTS")]))
add(eq("EU-level demand share",
    [v("σ<sub>t,k</sub>") + " = Σ<sub>r∈R<sup>ETS</sup></sub> Σ<sub>j</sub> " + v("a<sub>k,j</sub> D<sub>r,j,t</sub>") + " / Σ<sub>r</sub> Σ<sub>j</sub> " + v("a<sub>k,j</sub> D<sub>r,j,t</sub>")],
    "Share of the pool countries in the industrial energy demand that an EU-level link serves, from the demand per node of each model year.",
    [("D<sub>r,j,t</sub>", "industrial energy demand of region r in demand column j"), ("a<sub>k,j</sub>", "weight of column j for carrier k (e.g. coal for industry = coal + 1.366 × coke)")],
    [("ewf", 'def eu_level_shares(resources_dir: Path, horizons) -> dict[str, dict[str, float]]:', "eu_level_shares"), ("ewf", 'EU_LEVEL_SHARE_COLUMNS = {', "EU_LEVEL_SHARE_COLUMNS")]))
add(table("Table A6. Coverage of aviation and shipping emissions (κ).", ["System", "Carrier", "κ", "Basis"], [
    ["EU ETS", "aviation", "62.0 / 134.8 = 0.460", "EEA verified 2025, intra-EEA flights / model 2025 CO<sub>2</sub>"],
    ["EU ETS", "shipping (oil, methanol, LNG)", "87.0 / 125.5 = 0.693 × phase-in", "phase-in 0.7 (2025), 1.0 from 2026"],
    ["UK ETS (GB)", "aviation", "8.59 / 38.9 = 0.221", "UK ETS 2025"],
    ["UK ETS (GB)", "shipping", "2.19 / 9.6 = 0.228 × start; GB linked from 2028: (2.19 + 0.5 · 4.956) / 9.6 = 0.486", "domestic maritime: UK ETS cap addition for 2027 (first full year), start 0 (2025), 0.5 (2026), 1 later. GB linked from 2028: plus half of the voyages between a UK and a non-UK port (linking agreement, draft legal text of 26 November 2026, UK Parliament deposited paper DEP2026-0718, Art. 3: Directive 2003/87/EC Art. 3ga applied to the UK, no phase-in), taken as half of the 2024 UK international shipping CO<sub>2</sub>, 4.956 Mt (bunkers sold at UK ports; DESNZ, Annual statement of emissions for 2024, Table 2)"],
    ["Swiss ETS (CH)", "aviation", "1.06 / 5.1 = 0.208", "2026 Swiss aviation cap"],
]) + code([("ewf", '# (ETS_TRANSPORT_COVERAGE): EEA verified 2025 (gap-filled) / model 2025 CO2 of', "constants"), ("ewf", 'def transport_coverage(years) -> dict[str, dict[str, float]]:', "transport_coverage"), ("ewf", 'def outside_transport_coverage(', "outside_transport_coverage"), ("ewf", 'def _outside_covered_mt(', "_outside_covered_mt (GB linked)"), ("ewf", 'UK_INTERNATIONAL_SHIPPING_MT = 4.956', "UK_INTERNATIONAL_SHIPPING_MT")]))

add("<h3>d. Emissions, credits and charges</h3>")
add(eq("ETS emission rate",
    [v("EtsRate<sub>τ</sub>") + " = Σ<sub>l∈L<sup>ETS</sup></sub> " + v("Link-p<sub>τ,l</sub> ε<sub>l</sub> scope<sub>t(τ),l</sub>") + " &nbsp;&nbsp; ∀ τ"],
    "One auxiliary variable per snapshot that collects the ETS-covered CO<sub>2</sub> flow of all covered links. The constraints below sum only this variable, which keeps their rows short for the barrier solver; it is mathematically the same as summing over all links.",
    [("EtsRate<sub>τ</sub>", "emission rate"), ("Link-p", "link flow"), ("ε", "CO<sub>2</sub> per MWh at the atmosphere port"), ("scope", "scope share (A.2)"), ("t(τ)", "model year of snapshot τ")],
    [("cef", 'def _emission_rate_variable(n, port_map, name, horizon=None):', "_emission_rate_variable"), ("rrm", 'env["ETS_SPARSE_EMISSIONS"] = "1"', "ETS_SPARSE_EMISSIONS")]))
add(eq("Gross ETS emissions",
    [v("emissions<sub>t</sub>") + " = Σ<sub>τ∈T<sub>t</sub></sub> " + v("w<sub>τ</sub> EtsRate<sub>τ</sub>") + " &nbsp;&nbsp; ∀ t"],
    "Emissions of the covered links in the representative year of t, summed over its snapshots weighted by their length.",
    [("w<sub>τ</sub>", "snapshot length (h)"), ("T<sub>t</sub>", "snapshots of t")],
    [("cef", 'def _co2_emissions_expression_by_period(n, port_map, period):', "_co2_emissions_expression_by_period")]))
add(eq("Removal credit: removals",
    [v("EtsRemovalCredit<sub>t</sub>") + " ≤ " + v("removals<sub>t</sub>") + " = Σ<sub>τ∈T<sub>t</sub></sub> " + v("w<sub>τ</sub>") + " Σ<sub>l∈L<sup>rem</sup></sub> (−" + v("Link-p<sub>τ,l</sub> ε<sub>l</sub>") + ") " + v("scope<sub>t,l</sub>") + " &nbsp;&nbsp; ∀ t ≥ " + v("t<sup>cr</sup>") + ", &nbsp; " + v("t<sup>cr</sup>") + " = 2040 (current law), 2030 (--ets-review)"],
    "Removals can be credited against the allowance demand from the first model year in which the EU cap is zero (2040). Under the review proposal (--ets-review, section i) the credit starts with the model year 2030, whose years 2028–2032 include the first year of the proposal's removal volume (2031). The credit is at most the CO<sub>2</sub> that DAC and BECCS in pool countries actually take out of the atmosphere (the atmosphere port of these links has negative ε). BECCS includes the capture of the kiln biomass CO<sub>2</sub> (\"cement biogenic emission CC\", section c): it is a removal outside the ETS and counts under the same credit cap (A.7) as all other removals. Operators may in the proposal compensate their own fossil emissions with their own certified BioCCS, which reduces the removals the Commission buys (COM(2026) 616 Art. 14(1a), Art. 9c(5)); in the model the kiln capture shares the one capped credit and so comes out of the same volume. That such a compensation cannot go below zero for an installation is not modelled per installation: the credit is one EU-wide quantity.",
    [("EtsRemovalCredit", "removal credit"), ("removals", "CO<sub>2</sub> taken out of the atmosphere by removal links (EtsRemovalRate)"), ("DAC", "direct air capture"), ("BECCS", "bioenergy with carbon capture and storage"), ("L<sup>rem</sup>", "removal links"), ("t<sup>cr</sup>", "first model year with a credit (credit_from_year)")],
    [("cef", 'def _removal_credit(n, snapshots, name, horizon=None):', "_removal_credit"), ("cef", 'def _is_removal(links):', "_is_removal"), ("psn", 'def separate_cement_biogenic_co2(n: pypsa.Network, cf_industry: dict) -> None:', "kiln biomass CO<sub>2</sub> bus and capture"), ("cef", 'def _removal_credit_enabled(period=None):', "start year"), ("rrm", 'def credit_from_year() -> int:', "credit_from_year")]))
add(eq("Removal credit: policy cap",
    [v("EtsRemovalCredit<sub>t</sub>") + " ≤ " + v("ETS_CREDIT_MAX_MT<sub>t</sub>") + " · 10<sup>6</sup> · " + v("nyears<sub>t</sub>"),
     v("ETS_CREDIT_MAX_MT<sub>t</sub>") + " = (1 + " + v("UK_CREDIT_SHARE") + ") · " + v("credit_max_real_mt<sub>t</sub>") + " &nbsp;&nbsp; (UK_CREDIT_SHARE = UK_MSR_SHARE = 0.067 with GB linked, otherwise 0; assumption)",
     "current law: " + v("credit_max_real_mt<sub>t</sub>") + " = 50 for t ≤ 2045, linear to 100 in 2060, flat after",
     "--ets-review: " + v("credit_max_real_mt<sub>t</sub>") + " = (1/|<i>Y<sub>t</sub></i>|) Σ<sub>t2∈Y<sub>t</sub></sub> " + v("rc(t2)") + ", &nbsp; " + v("rc(t2)") + " = 0 (t2 ≤ 2030), 2 + 46 · (t2 − 2031)/9 (2031–2040), 48 + 52 · (t2 − 2040)/20 (2040–2060), 100 (t2 ≥ 2060)"],
    "Limits credited removals. Under current law: 50 Mt/yr up to 2045, rising to 100 Mt/yr in 2060 (assumption). Under the review proposal the cap stands for the 250 Mt that COM(2026) 616 auctions in 2031–2040 to buy carbon removals (Art. 9c(1)), rising to 48 Mt in 2040 (Art. 9c(4)): 2 Mt in 2031, a straight line to 48 Mt in 2040, 250 Mt over 2031–2040; after 2040 a straight line to 100 Mt in 2060 (assumption). Each model year takes the mean over its years Y<sub>t</sub> (Table A8): 1.8 / 22.4 / 46.5 / 61.0 / 74.0 / 87.0 / 98.4 Mt/yr in 2030–2060, before the GB factor. The model year 2040 includes 2041–2042, which lie on the line after 2040. It is a cap, not a fixed volume: if removals cost more than the allowance price, fewer are credited and the supply is lower. With GB in the pool, GB's removals count in the pool's credit, so the cap grows by 6.7 %, the UK reserve's share of the EU reserve flows (A.27; assumption: the draft EU-UK linking agreement sets no removal volume).",
    [("ETS_CREDIT_MAX_MT", "credit cap passed to the solve (Mt/yr)"), ("credit_max_real_mt", "credit cap of the EU ETS (Mt/yr)"), ("rc(t2)", "annual credit cap under --ets-review (REVIEW_CREDIT_MAX_REAL_MT; Mt/yr)"), ("Y<sub>t</sub>", "calendar years of model year t (t−2 … t+2)"), ("nyears", "years of the snapshots")],
    [("cef", 'nyears = n.snapshot_weightings.generators.loc[snapshots].sum() / 8760 >> n.model.add_constraints(', "-max"), ("rrm", 'def credit_max_real_mt(period: int) -> float:', "credit_max_real_mt"), ("rrm", 'REVIEW_CREDIT_MAX_REAL_MT = {2031: 2.0, 2040: 48.0, 2060: 100.0}', "REVIEW_CREDIT_MAX_REAL_MT"), ("rrm", 'def review_credit_max_annual_mt(year: int) -> float:', "review_credit_max_annual_mt"), ("rrm", 'def credit_env(horizons) -> dict[str, str]:', "credit_env"), ("rrm", 'UK_CREDIT_SHARE = msr.UK_MSR_SHARE', "UK_CREDIT_SHARE")]))
add(eq("Removal credit: permanence",
    [v("EtsRemovalCredit<sub>t</sub>") + " ≤ " + v("sequestered<sub>t</sub>") + " − (" + v("fossil<sub>t</sub>") + " − " + v("fossil_ets<sub>t</sub>") + ")"],
    "Credited removals must be matched by CO<sub>2</sub> that is permanently sequestered; captured CO<sub>2</sub> used in fuels is re-emitted and earns no credit. All modelled countries share the CO<sub>2</sub> storage, so the check is on the total. The storage backs first the fossil and process CO<sub>2</sub> captured outside EU ETS1 installations (fossil − fossil_ets), because that CO<sub>2</sub> has no source charge; only the rest can back credited removals. Fossil CO<sub>2</sub> captured at ETS1 installations but not stored is charged at its source (A.11)–(A.12). So a credited tonne cannot be passed on for fuels.",
    [("sequestered", "CO<sub>2</sub> flowing into the \"co2 sequestered\" store, all countries (Co2SequesteredRate)"), ("fossil, fossil_ets", "fossil and process CO<sub>2</sub> captured into \"co2 stored\", all countries and at ETS1 installations, scoped (Table A4)")],
    [("cef", 'n.model.add_constraints(lhs <= 0, name=f"{name}-permanence")', "-permanence"), ("cef", 'def _sequestered(n, snapshots):', "_sequestered"), ("cef", 'def _fossil_capture(n, snapshots, ets1=False, horizon=None):', "_fossil_capture")]))
add(eq("E-fuel zero-rating",
    [v("EtsEfuelZeroRating<sub>t,f</sub>") + " ≤ " + v("ccu<sub>t,f</sub>") + " = CO<sub>2</sub> taken from \"co2 stored\" by " + v("L<sup>syn</sup><sub>f</sub>"),
     v("EtsEfuelZeroRating<sub>t,f</sub>") + " ≤ Σ<sub>τ∈T<sub>t</sub></sub> " + v("w<sub>τ</sub>") + " Σ<sub>l∈L<sup>use</sup><sub>f</sub></sub> " + v("Link-p<sub>τ,l</sub> ε<sub>l</sub> scope<sub>t,l</sub>") + " + Σ<sub>b∈B<sup>mix</sup><sub>f</sub></sub> " + v("u<sub>t,b</sub>"),
     v("u<sub>t,b</sub>") + " ≤ " + v("in<sub>t,b,f</sub>") + ", &nbsp; " + v("u<sub>t,b</sub>") + " ≤ " + v("out<sub>t,b</sub>") + ", &nbsp; " + v("u<sub>t,b</sub>") + " ≥ 0 &nbsp;&nbsp; ∀ " + v("b ∈ B<sup>mix</sup><sub>f</sub>"),
     v("EtsEfuelZeroRating<sub>t</sub>") + " = Σ<sub>f</sub> " + v("EtsEfuelZeroRating<sub>t,f</sub>")],
    "Synthetic fuels from captured CO<sub>2</sub> (RFNBOs) count as zero emission when burnt in the ETS, as in the EU monitoring rules. Per fuel pool the zero-rated amount is at most the CO<sub>2</sub> that went into the fuel and at most the ETS emissions of the carriers burning that fuel type (book and claim within the pool). Two gas users do not emit directly: the gas of cement kilns (\"cement heat gas\") and of gas-based direct reduction (\"gas DRI\") sends its CO<sub>2</sub> to an emission bus of the plant, where it mixes with calcination CO<sub>2</sub> and other fuels or meets the capture choice. For each such bus a variable u<sub>t,b</sub> counts towards the gas pool's users. It is at most the gas CO<sub>2</sub> into the bus and at most the ETS-covered emissions out of it, so captured CO<sub>2</sub>, which is not emitted, is not zero-rated.",
    [("EtsEfuelZeroRating", "zero-rated e-fuel emissions"), ("f", "fuel pool: oil (Fischer-Tropsch, FT), gas (Sabatier methanation), methanol"), ("Ccu", "CO<sub>2</sub> used in synthesis"), ("L<sup>use</sup><sub>f</sub>", "ETS carriers burning pool f"), ("B<sup>mix</sup><sub>f</sub>", "emission buses shared by users of pool f with other CO<sub>2</sub>: per node the \"cement emission\" bus (users \"cement heat gas\") and the \"gas DRI emission\" bus (users \"gas DRI\"), gas pool only (EFUEL_MIXED_BUS_USERS)"), ("u<sub>t,b</sub>", "ETS emissions of pool f's fuel on bus b, LP variable EtsEfuelZeroRating[-t]-gas-&lt;bus&gt; (tCO<sub>2</sub>)"), ("in<sub>t,b,f</sub>", "CO<sub>2</sub> of pool f's fuel into bus b, Σ<sub>τ∈T<sub>t</sub></sub> w<sub>τ</sub> Link-p ε scope (tCO<sub>2</sub>)"), ("out<sub>t,b</sub>", "ETS-covered emissions of the links leaving bus b, Σ<sub>τ∈T<sub>t</sub></sub> w<sub>τ</sub> Link-p ε scope (tCO<sub>2</sub>)"), ("RFNBO", "renewable fuel of non-biological origin")],
    [("cef", 'def _efuel_zero_rating(n, snapshots, name, horizon=None):', "_efuel_zero_rating"), ("cef", 'EFUEL_POOLS = {', "EFUEL_POOLS"), ("cef", 'EFUEL_MIXED_BUS_USERS = {"gas": {"cement heat gas": "bus2", "gas DRI": "bus2"}}', "EFUEL_MIXED_BUS_USERS"), ("cef", 'def _mixed_bus_use(n, snapshots, users, name, horizon=None):', "_mixed_bus_use")]))
add(eq("Origin of zero-rated CO<sub>2</sub>",
    [v("EtsEfuelZeroRating<sub>t</sub>") + " + " + v("EtsRemovalCredit<sub>t</sub>") + " ≤ " + v("captured<sub>t</sub>") + " + " + v("EtsFossilCcuCharge<sub>t</sub>") + " − " + v("ChargedFuel<sub>t</sub>")],
    "Each tonne of CO<sub>2</sub> captured by DAC or BECCS backs either a credited removal or a zero-rated fuel, never both. Fossil CO<sub>2</sub> already charged at its EU ETS1 source (A.11)–(A.12) may back zero-rated fuel too; other fossil CO<sub>2</sub> may not. Charged CO<sub>2</sub> that the cap outside the ETS has already taken off as burnt there (ChargedFuel<sub>t</sub>, A.17) cannot back zero-rated fuel as well.",
    [("captured", "CO<sub>2</sub> captured by DAC and BECCS into \"co2 stored\", all countries"), ("EtsFossilCcuCharge", "fossil CCU charge (A.11)"), ("ChargedFuel<sub>t</sub>", "charged CO<sub>2</sub> burnt outside the ETS (A.17; 0 without a cap outside the ETS)")],
    [("cef", 'def _efuel_origin_constraints(n):', "_efuel_origin_constraints")]))
add(eq("Fossil CCU charge: upper bound",
    [v("EtsFossilCcuCharge<sub>t</sub>") + " ≤ " + v("fossil_ets<sub>t</sub>")],
    "Captured CO<sub>2</sub> counts as not emitted only if it is stored permanently or permanently chemically bound (Directive 2003/87/EC Art. 12(3a), (3b)). Fossil CO<sub>2</sub> passed on for synthetic fuels is therefore charged at the capturing installation and added to the ETS emissions (A.13). The charge is on in every solve with an ETS cap; there is no option to switch it off. It is at most the fossil CO<sub>2</sub> captured at EU ETS1 installations: the capture links of ETS-covered carriers, with their scope share (A.2). Only this charged CO<sub>2</sub> can back zero-rated fuel (A.10): fossil CO<sub>2</sub> in RFNBOs must come from ETS1 activities (assumption). With --efuel-zero-rating the fuel made from it is zero-rated where it is burnt (A.9), so the tonne counts once. Without the option the fuel is not zero-rated and its CO<sub>2</sub> counts again where it is burnt in the ETS. The RFNBO cut-off for fossil CO<sub>2</sub> (incorporated before 2036 for power, before 2041 otherwise; Delegated Regulation (EU) 2023/1185) is not applied: fuel from charged fossil CO<sub>2</sub> stays zero-rated in every model year (assumption). <b>Our change:</b> PyPSA-Eur has no ETS; captured CO<sub>2</sub> is not counted anywhere.",
    [("EtsFossilCcuCharge", "fossil CCU charge"), ("CCU", "carbon capture and utilisation"), ("fossil_ets", "fossil capture at ETS1 installations, scoped (Table A4)"), ("ETS1", "the EU ETS for installations, aviation and maritime"), ("RFNBO", "renewable fuel of non-biological origin")],
    [("cef", 'def _fossil_ccu_charge(n, name):', "_fossil_ccu_charge"), ("cef", 'def _fossil_ccu_constraints(n, horizon=None):', "_fossil_ccu_constraints"), ("cef", 'charge - (0 if fossil is None else fossil) <= 0, name=f"{name}-ets1"', "-ets1"), ("cef", 'def _is_ets1_fossil_capture(links):', "_is_ets1_fossil_capture")]))
add(eq("Fossil CCU charge: lower bound",
    [v("EtsFossilCcuCharge<sub>t</sub>") + " ≥ " + v("fossil<sub>t</sub>") + " + " + v("EtsRemovalCredit<sub>t</sub>") + " − " + v("sequestered<sub>t</sub>") + " &nbsp;&nbsp; (model years with a removal credit)",
     v("EtsFossilCcuCharge<sub>t</sub>") + " ≥ " + v("fossil_ets<sub>t</sub>") + " − " + v("sequestered<sub>t</sub>") + " &nbsp;&nbsp; (other model years)"],
    "Fossil CO<sub>2</sub> captured at ETS1 installations and not covered by sequestration has to be charged. In model years with a removal credit the storage backs, in this order, the fossil capture outside ETS1 (A.8), the credited removals and then the ETS1 capture; in the other model years it backs the ETS1 capture. The storage is shared by all modelled countries and is not traced per source (simplification): CO<sub>2</sub> stored from any capture counts against the ETS1 capture.",
    [("sequestered, fossil", "CO<sub>2</sub> sequestered and fossil capture, all countries (Table A4)")],
    [("cef", 'n.model.add_constraints(charge - rhs >= 0, name=f"{name}-bound")', "-bound")]))

add('<h3 class="pb">e. The EU ETS: allowance demand, supply and banking</h3>')
add(eq("Total demand of allowances (EUA)",
    [v("deductions<sub>t</sub>") + " = " + v("EtsRemovalCredit<sub>t</sub>") + " + " + v("EtsEfuelZeroRating<sub>t</sub>") + " − " + v("EtsFossilCcuCharge<sub>t</sub>") + " &nbsp;&nbsp; ∀ t",
     "allowance demand: " + v("emissions<sub>t</sub>") + " − " + v("deductions<sub>t</sub>") + " &nbsp;&nbsp; (tCO<sub>2</sub>); &nbsp; " + v("net_model_mt<sub>t</sub>") + " = (" + v("emissions<sub>t</sub>") + " − " + v("deductions<sub>t</sub>") + ") / (10<sup>6</sup> · " + v("nyears<sub>t</sub>") + ")"],
    "The allowances that must be surrendered: gross ETS emissions minus credited removals and zero-rated e-fuels, plus the fossil CCU charge. Aviation and maritime are included in emissions<sub>t</sub> through their coverage shares (Table A6), not through separate caps.",
    [("deductions", "what is subtracted from the gross ETS emissions"), ("net_model_mt", "net ETS emissions per year read by the drivers (Mt/yr)"), ("EUA", "EU allowance")],
    [("cef", 'def _ets_deductions(n, snapshots, period=None, horizon=None):', "_ets_deductions"), ("rrm", 'net_model = {', "net emissions read by the driver")]))
add(eq("Supply of allowances (EUA)",
    [v("supply<sub>t</sub>") + " = " + v("pool_cap_mt<sub>t</sub>") + " = (1/|<i>Y<sub>t</sub></i>|) Σ<sub>t2∈Y<sub>t</sub></sub> " + v("pool_cap_mt(t2)") + " &nbsp;&nbsp; (first iteration)",
     v("supply<sub>t</sub>") + " from the MSR simulation (A.31)–(A.32) &nbsp;&nbsp; (later iterations)"],
    "Allowance supply per year of model year t. The first iteration uses the cap of the pool averaged over the years t represents; afterwards the supply comes from the MSR simulation.",
    [("supply<sub>t</sub>", "allowance supply per year (code: supply_by_year; supply_real in the drivers)"), ("pool_cap_mt", "pool cap: model-year mean, or annual for t2 (A.21)"), ("|Y<sub>t</sub>|", "number of years represented by t")],
    [("rrm", 'p: sum(pool_cap_mt(y) for y in ys) / len(ys) for p, ys in years.items()', "first guess (rolling)"), ("pf", 'p: sum(rolling.pool_cap_mt(y) for y in period_years(p)) / len(period_years(p))', "first guess (PF)"), ("rrm", 'env["ETS_TNAC_WINDOW"] = json.dumps(', "passed to the LP (ETS_TNAC_WINDOW)")]))
add(eq("Banking of allowances",
    [v("TNAC<sup>model</sup><sub>t</sub>") + " = " + v("TNAC<sup>model</sup><sub>t−1</sub>") + " + |" + v("Y<sub>t</sub>") + "| (" + v("supply<sub>t</sub>") + " − " + v("emissions<sub>t</sub>") + " + " + v("deductions<sub>t</sub>") + ") &nbsp;&nbsp; ∀ t",
     v("TNAC<sup>model</sup><sub>t</sub>") + " ≥ 0 &nbsp;&nbsp; ∀ t"],
    "The bank at the end of model year t equals the bank before plus supply minus demand, each for every year t represents. All terms in Mt (Mt per year inside the brackets); the code works in tonnes over the snapshots of the representative year, i.e. supply_by_year · 10<sup>6</sup> · nyears with nyears = snapshot weights / 8760 = 1. The bank cannot be negative, so there is no borrowing; banking lets the model shift abatement in time. For the first model year of the horizon or window TNAC<sup>model</sup><sub>t−1</sub> is initial_tnac_mt: the TNAC at the start of the MSR simulation (A.29; 1023.5 Mt published for the end of 2025, 1090.9 Mt with the UK bank when GB is linked; 173 Mt less with --ets-review, Table A8), or in later rolling windows the bank of the last committed model year. There is no end year of trading: the ETS continues with a zero cap and removal credits.",
    [("TNAC<sup>model</sup>", "bank of the model = its TNAC (LP variable TNAC_model)"), ("|Y<sub>t</sub>|", "number of years represented by t"), ("emissions, deductions", "gross ETS emissions and deductions of the representative year (A.5, A.13)"), ("initial_tnac_mt", "starting bank (Mt)")],
    [("cef", 'tnac_window_str = os.environ.get("ETS_TNAC_WINDOW")', "TnacBalance-t"), ("rrm", 'def period_years(period: int) -> list[int]:', "Y<sub>t</sub> (period_years)")]))
add(eq("Allowance price",
    [v("ets_tnac_price_eur_per_t_by_year<sub>t</sub>") + " = − " + v("dual<sub>t</sub>") + " · " + v("n_years<sub>t</sub>") + " / " + v("weightings.objective<sub>t</sub>")],
    "The allowance price in EUR/t of year t is the dual of the banking constraint, converted from discounted objective units: one more allowance per year adds n_years<sub>t</sub> (= |<i>Y<sub>t</sub></i>|) tonnes; dividing by the objective weighting removes the discounting. After each solve record_ets_results stores the prices, the bank, the removal credit, the e-fuel zero-rating and the fossil CCU charge in n.meta, which is kept in the exported network; the drivers read them from there (price_eur_per_t). <b>Our change:</b> PyPSA keeps the duals of its own global constraints only, not those of the constraints added here. While the bank links two model years, their duals are equal and the price rises with the discount rate (Hotelling rule). In the 2025 seed the price is the dual of the seed cap (A.19).",
    [("ets_tnac_price_eur_per_t_by_year", "allowance price (EUR/t), stored in n.meta"), ("dual", "n.model.dual of TnacBalance-t"), ("n_years", "years of t"), ("weightings.objective", "n.investment_period_weightings.objective (Table A3)")],
    [("sn", 'def record_ets_results(n: pypsa.Network, condition) -> None:', "record_ets_results"), ("sn", '# Banking with explicit bank variables (TnacBalance-{period}, see', "price recovery"), ("sn", 'record_ets_results(n, condition)', "called after the solve"), ("rrm", '"price_eur_per_t": {', "read by the driver")]))

add("<h3>f. Other caps</h3>")
add(eq("Effort Sharing cap",
    ["Σ<sub>τ∈T<sub>t</sub></sub> " + v("w<sub>τ</sub>") + " (net fill of \"co2 atmosphere\") − Σ<sub>τ</sub> " + v("w<sub>τ</sub>") + " Σ<sub>l∈L<sup>ESR-</sup></sub> " + v("Link-p<sub>τ,l</sub> ε<sub>l</sub>") + " + " + v("EtsRemovalCredit<sub>t</sub> + EtsEfuelZeroRating<sub>t</sub> − ChargedFuel<sub>t</sub> − b<sub>t</sub>") + " [+ " + v("EsrUncreditedRemoval<sub>t</sub>") + "] ≤ " + v("ESR_CAP_MT<sub>t</sub>") + " · 10<sup>6</sup> · " + v("nyears<sub>t</sub>"),
     "0 ≤ " + v("ChargedFuel<sub>t</sub>") + " ≤ " + v("EtsFossilCcuCharge<sub>t</sub>") + ", &nbsp; " + v("ChargedFuel<sub>t</sub>") + " ≤ " + v("burnt<sub>t</sub>"),
     "0 ≤ " + v("b<sub>t</sub>") + " ≤ " + v("EtsEfuelZeroRating<sub>t</sub>") + ", &nbsp; " + v("b<sub>t</sub>") + " + " + v("ChargedFuel<sub>t</sub>") + " ≤ " + v("EtsFossilCcuCharge<sub>t</sub>") + " &nbsp;&nbsp; (" + v("b<sub>t</sub>") + " = 0 without --efuel-zero-rating)",
     v("ESR_CAP_MT<sub>t</sub>") + " = " + v("E<sup>ESR</sup><sub>2025</sub>") + " · ℓ(t)/ℓ(2025)",
     "ℓ(y) = 0.80 − 0.04 (y − 2025) for y ≤ 2030; &nbsp; ℓ(y) = max(0.60 (" + v("Z") + " − y)/(" + v("Z") + " − 2030), 0) for y > 2030; &nbsp; " + v("Z") + " = ESR_ZERO_YEAR, default 2050",
     "[ " + v("EsrUncreditedRemoval<sub>t</sub>") + " ≥ " + v("sequestered<sub>t</sub>") + " − (" + v("fossil<sub>t</sub>") + " − " + v("EtsFossilCcuCharge<sub>t</sub>") + ") − " + v("EtsRemovalCredit<sub>t</sub>") + ", &nbsp; ≥ 0 ] &nbsp;&nbsp; (only with ESR_NO_REMOVALS=1)"],
    "Caps the emissions of the sectors under the Effort Sharing Regulation (ESR: buildings, road transport, agriculture, small industry, waste) in every model year after the seed, all modelled countries in one pool. "
    "<b>Scope:</b> net emissions to the atmosphere minus everything in an ETS (EU, UK, Swiss) and minus aviation, shipping, the steam cracker plastics carbon and HVC to air (ESR_EXCLUDED_CARRIERS). Removals credited to the EU ETS and zero-rated e-fuels leave this side, so no tonne counts twice. <b>Fossil CCU charge:</b> fossil CO<sub>2</sub> charged at its ETS1 source (A.11)–(A.12) is taken off this side only where it is burnt here or backs zero-rated fuel. ChargedFuel<sub>t</sub> is the charged CO<sub>2</sub> burnt in this scope: at most the charge and at most the CO<sub>2</sub> burnt from the fuel pools (oil, gas, methanol; mass balance as in A.9) by carriers outside the ETS and outside ESR_EXCLUDED_CARRIERS. With the e-fuel zero-rating, b<sub>t</sub> is the charged CO<sub>2</sub> that backs zero-rated fuel: its +EtsEfuelZeroRating<sub>t</sub> here already stands for it. Charged CO<sub>2</sub> burnt by ETS carriers without zero-rating, or by aviation and shipping, never counted on this side, so it is not taken off. Simplification: which captured tonnes back the zero-rating (charged fossil or DAC/BECCS CO<sub>2</sub>) is not tracked. The same correction applies to the cap on all non-ETS emissions (NonEtsCap: in the seed from an economy-wide CO2Limit, A.19, or per model year from NON_ETS_CAP_MT), there without excluded carriers; kerosene and shipping fuel burn into the transport emission buses, so charged fuel burnt there is not claimed (conservative). Simplification: all shipping is left out, although domestic navigation outside the maritime ETS belongs to the ESR in the inventory. "
    "<b>Path:</b> the cap is the seed's own 2025 emissions in this scope, scaled with ℓ(y), the ESR emissions relative to 2005, taken at the model year t (not averaged over Y<sub>t</sub>): 0.80 in 2025 (EEA: −19.8 % in 2023, about unchanged in 2024) and 0.60 in 2030, the −40 % target of Regulation (EU) 2018/842 as amended by Regulation (EU) 2023/857. The ESR sets no targets after 2030. Our assumption: the path falls linearly to zero in Z = 2050, the net-zero year of the European Climate Law (Regulation (EU) 2021/1119), applied to this scope: 0.45 in 2035, 0.30 in 2040, 0.15 in 2045 and 0 from 2050 on. Before 2026-12-07 the 2025–2030 pace of −4 % of 2005 per year was continued, which reaches zero in 2045 (now ESR_ZERO_YEAR=2045). The 2040 target of the Climate Law (−90 % net, economy-wide) and ETS2 (Directive (EU) 2023/959, buildings and road transport fuels from 2028) are not modelled separately; ETS2 would cover part of this scope with its own cap and price. "
    "<b>Removals (ESR_NO_REMOVALS):</b> by default CO<sub>2</sub> removals (DAC, BECCS) that are stored but not credited to the EU ETS stay in the atmosphere balance and lower the ESR emissions. Credited and uncredited removals are then interchangeable, which ties the ETS price to the ESR price. The ESR counts no technical removals (only a limited LULUCF flexibility), so with ESR_NO_REMOVALS=1 the variable EsrUncreditedRemoval<sub>t</sub> adds them back: at least the CO<sub>2</sub> sequestered beyond the credited removals and the fossil CO<sub>2</sub> stored (the storage backs the credits first, then fossil capture). The fossil CO<sub>2</sub> stored is all fossil capture minus the part charged at its source (A.11)–(A.12). These removals then count nowhere. E-fuels from DAC or biogenic CO<sub>2</sub> burnt in ESR sectors stay carbon-neutral there, as only sequestered CO<sub>2</sub> is added back.",
    [("ESR", "Effort Sharing Regulation"), ("L<sup>ESR-</sup>", "links outside the ESR scope"), ("ℓ(y)", "ESR emissions relative to 2005"), ("Z", "year in which ℓ reaches zero (ESR_ZERO_YEAR)"), ("E<sup>ESR</sup><sub>2025</sub>", "seed emissions in this scope (Mt/yr; esr_mt of the seed)"), ("EsrUncreditedRemoval", "stored removals not credited to the EU ETS, taken out of the ESR balance (tCO<sub>2</sub>)"), ("sequestered, fossil", "CO<sub>2</sub> sequestered and fossil and process CO<sub>2</sub> captured into \"co2 stored\", all countries (Table A4)"), ("LULUCF", "land use, land-use change and forestry"), ("HVC", "high-value chemicals"), ("ChargedFuel<sub>t</sub>", "charged CO<sub>2</sub> burnt in this scope (Table A4)"), ("b<sub>t</sub>", "charged CO<sub>2</sub> backing zero-rated fuel, LP variable EsrChargedFuel-t-zero-rated (tCO<sub>2</sub>)"), ("burnt<sub>t</sub>", "CO<sub>2</sub> to the atmosphere from links fed by the oil, gas and methanol buses (EFUEL_POOLS) outside the ETS carriers and ESR_EXCLUDED_CARRIERS, all countries (rate EsrChargedFuelBurntRate; tCO<sub>2</sub>)")],
    [("cef", 'esr_caps = json.loads(os.environ.get("ESR_CAP_MT", "{}"))', "EsrCap-t"), ("cef", 'def _charge_outside_ets(n, snapshots, name, suffix, excluded=()):', "_charge_outside_ets"), ("cef", 'def _esr_excluded_rate_variable(n):', "excluded rate"), ("cef", 'ESR_EXCLUDED_CARRIERS = [', "ESR_EXCLUDED_CARRIERS"), ("cef", 'def _esr_removal_constraints(n):', "EsrUncreditedRemoval-t"), ("rrm", 'ESR_ZERO_YEAR_DEFAULT = 2050', "path constants"), ("rrm", 'def esr_level(year: int) -> float:', "esr_level"), ("rrm", 'def non_ets_policy_env(self) -> dict[str, str]:', "non_ets_policy_env")]))
add(eq("Cap of a carbon market outside the pool",
    ["Σ<sub>τ∈T<sub>t</sub></sub> " + v("w<sub>τ</sub>") + " Σ<sub>l</sub> " + v("Link-p<sub>τ,l</sub> ε<sub>l</sub> scope<sup>c</sup><sub>t,l</sub>") + " ≤ " + v("OUTSIDE_ETS_CAP_MT<sub>c,t</sub>") + " · 10<sup>6</sup> · " + v("nyears<sub>t</sub>") + " &nbsp;&nbsp; (no bank, no removal credit)"],
    "Separate cap for a carbon market not linked to the EU ETS (GB as UK ETS without --uk-linked). It bounds the gross emissions of the covered carriers in c per model year; there is no bank and no removal credit (assumption: only runs with GB linked are used). Empty in the current runs: GB and CH are both in the pool.",
    [("c", "country of the outside market"), ("scope<sup>c</sup>", "scope of c: own links fully, EU-level links with c's demand share, own transport coverage"), ("OUTSIDE_ETS_CAP_MT", "its cap")],
    [("cef", 'outside_caps = json.loads(os.environ.get("OUTSIDE_ETS_CAP_MT", "{}"))', "OutsideEtsCap"), ("rrm", 'def outside_ets_env(self, years) -> dict[str, str]:', "outside_ets_env")]))
add(eq("Seed cap of 2025",
    [v("emissions") + " − " + v("EtsEfuelZeroRating") + " + " + v("EtsFossilCcuCharge") + " ≤ " + v("ETS_CAP_MT") + " · 10<sup>6</sup> · " + v("nyears") + ", &nbsp; " + v("ETS_CAP_MT") + " = 1000 + 122.9 + 86.7 + 115.3 = 1324.9 Mt"],
    "A one-year (myopic) solve of 2025 with a fixed cap; its optimal fleet becomes the fixed 2025 fleet of the first window. The cap is a stylised 1000 Mt plus aviation and maritime (62.0 + 87.0 × 0.7), the 2025 UK ETS cap (GB linked) and refining and oil and gas production. Its dual gives the seed price (42.5 EUR/t). If the network has an economy-wide CO2Limit, the rest of the economy gets CO2Limit − ETS_CAP_MT (NonEtsCap, with the correction for the fossil CCU charge of A.17). "
    "<b>Seed rules (our change, assumptions).</b> The seed stands for 2026–2027, so it may not rebuild the fleet: new power capacity (wind, solar, run-of-river, CCGT, OCGT, coal, lignite, oil, nuclear) and new decentral heat pumps and gas boilers are at most 25 % of the existing capacity of the same country and technology (SEED_BUILD_CAP; none where no fleet exists; air and ground heat pumps share one cap). Decentral resistive heaters are not capped: they are the peak backup of decentral heating, and with a cap the capped fleet could not cover the heat peak of the 730-segment year. Decentral oil boilers burn at least the oil of households and services of Eurostat 2024 (SEED_OIL_HEAT); this minimum also applies to the 2025 period of every multi-period solve (rolling windows and perfect foresight). The existing industrial process heat plants enter the seed per node and temperature band with the country's present fuel mix (gas, solid biomass, coal, oil; heat demand of the base year plus 1 % spare capacity, five vintages over a 25-year life; coal fired like solid biomass, oil like gas); new process heat plants are not offered in the base year, so the present mix is kept. With the shipping fleet (section B) the seed builds no methanol or LNG ships; today's LNG ships supply 11 % of the shipping demand (fossil LNG share of the energy reported under FuelEU Maritime for 2025: DNV 2026, Pooling under FuelEU Maritime, p. 8, Figure 1-3, from EMSA and European Commission data); oil supplies the rest.",
    [("ETS_CAP_MT", "seed cap"), ("CO2Limit", "PyPSA's economy-wide CO<sub>2</sub> constraint")],
    [("cef", 'ets_cap_str = os.environ.get("ETS_CAP_MT")', "EtsCap"), ("cef", 'if (', "NonEtsCap"), ("rrm", 'env["ETS_CAP_MT"] = str(', "seed cap"), ("rrm", 'SEED_BUILD_CAP = 0.25', "SEED_BUILD_CAP"), ("cef", 'def _add_first_horizon_build_cap(n, horizon):', "BuildCap"), ("cef", 'BUILD_CAP_DECENTRAL_HEAT = (', "decentral heating capped"), ("rrm", 'SEED_OIL_HEAT = REPO_ROOT / "data" / "heating_oil_eurostat_2024.csv"', "SEED_OIL_HEAT"), ("cef", 'def _add_first_horizon_oil_heat(n, horizon):', "OilHeatMin"), ("rrm", 'env["FIRST_HORIZON_OIL_HEAT_YEAR"] = str(self.horizons[0])', "oil heating minimum in the base year of every solve"), ("aeb", 'def add_existing_industry_heat(', "existing process heat plants")]))

# ---- g.1 MSR
add('<h3 class="pb">g.1 The Market Stability Reserve (MSR)</h3>')
add("""<p>The MSR withholds allowances from auctions when the TNAC is high and releases them when it is low (Decision (EU) 2015/1814 as amended, latest by Decision (EU) 2023/852). Its rules depend on thresholds and are therefore simulated outside the optimisation: from the model's allowance demand the simulation computes, year by year, the intake, release, cancellation, the allowances actually auctioned and the TNAC. The resulting supply is translated back to model years and the optimisation is solved again, until the TNAC of the optimisation and of the simulation agree (Figure A1).</p>
<p>The simulation runs on the allowance pool: the EU cap plus the caps of the linked Swiss and (with --uk-linked) UK systems, whose allowances are valid in both systems (for the UK: draft EU-UK ETS linking agreement of 26 November 2026, European Commission, Art. 7(1)). The pool has one TNAC, but the EU MSR decides on the EU TNAC only: the pool TNAC minus the part held in the UK (A.29). The Swiss ETS counts as EU in the MSR (simplification: about 0.3 % of the pool cap), so with GB linked only the UK part is left out, and without GB nothing is. The EU intake is withheld from the auctions of the EU and Swiss caps (A.24). With GB linked a UK reserve mirrors the EU intake and releases at 6.7 % from 2028 (A.27). The simulation starts from the published state at the end of 2025. Its quantities are named as in scripts/msr_simulation.py (fields of MsrState and MsrStepResult, in Mt) and indexed by the calendar year t2.</p>""")
add(table("Table A5. Indices, parameters and variables of the MSR simulation (annual, Mt).", ["Symbol", "Description", "Value / rule"], [
    ["<b>Index</b>", "", ""],
    [v("t2"), "calendar year", "2026 … end of horizon"],
    ["<b>Parameters</b>", "", ""],
    [v("eu_ets_cap_mt<sub>t2</sub>"), "EU ETS cap", "(A.20)"],
    [v("pool_cap_mt<sub>t2</sub>"), "pool cap (EU + CH + GB)", "(A.21)"],
    [v("linked_cap_mt<sub>t2</sub>"), "UK cap left out by the EU MSR (GB linked; 0 otherwise; code: linked_cap_mt(t2, msr_outside_countries()))", "(A.21)"],
    [v("eu_cap_mt<sub>t2</sub>"), "EU part of the pool cap (incl. the Swiss cap)", "(A.22)"],
    [v("linked_emissions_mt<sub>t2</sub>"), "allowance demand in GB (UK ETS scope), annual", "(A.29)"],
    [v("emissions_mt<sub>t2</sub>"), "allowance demand from the optimisation, annual", "(A.30)"],
    [v("free_allocation_mt<sub>t2</sub>"), "free allocation after the CBAM reduction (EU ETS, stationary)", "480.6 Mt in 2025, 351.2 in 2030; then at most 43 % of the cap (review 47 %)"],
    [v("prelim_auction_mt<sub>t2</sub>"), "preliminary auction volume", "(A.22)"],
    [v("free_allocated_mt<sub>t2</sub>"), "free allocation", "(A.22)"],
    [v("UPPER_THRESHOLD_MT"), "upper TNAC threshold", "833"],
    [v("SPECIAL_REGIME_UPPER_MT"), "upper end of the special intake band", "1096"],
    [v("LOWER_THRESHOLD_MT"), "lower TNAC threshold", "400"],
    [v("intake_rate_for_year<sub>t2</sub>"), "intake rate", "24 % to 2030, 12 % after"],
    [v("OUTTAKE_RATE_MT"), "release volume", "100"],
    [v("INVALIDATION_THRESHOLD_MT"), "MSR holdings above this at the end of a year are invalidated", "400"],
    [v("UK_MSR_SHARE"), "UK reserve share of the EU intake and releases", "0.067"],
    [v("UK_MSR_INITIAL_MT, UK_MSR_2032_MT"), "UK reserve endowment at the start (2028) and by 2032", "29.5, 34.5"],
    ["<b>Variables</b>", "", ""],
    [v("tnac_mt<sub>t2</sub>"), "total number of allowances in circulation (pool)", "(A.29)"],
    [v("linked_tnac_mt<sub>t2</sub>"), "part of tnac_mt held in the UK (floored at zero)", "(A.29)"],
    [v("TNAC<sub>EU,t2</sub>"), "EU TNAC on which the EU MSR decides: tnac_mt − linked_tnac_mt", "(A.23)"],
    [v("decision_mt<sub>t2</sub>"), "intake volume decided in May of t2", "(A.23)"],
    [v("intake_mt<sub>t2</sub>"), "intake into the MSR in calendar year t2", "(A.24)"],
    [v("release_decision_mt<sub>t2</sub>"), "release volume decided in May of t2", "(A.25)"],
    [v("outtake_mt<sub>t2</sub>"), "release from the MSR in calendar year t2", "(A.25)"],
    [v("cancellation_mt<sub>t2</sub>"), "allowances invalidated from the MSR", "(A.26)"],
    [v("msr_stock_mt<sub>t2</sub>"), "MSR holdings at the end of t2", "(A.27)"],
    [v("auctioned_mt<sub>t2</sub>"), "allowances finally auctioned", "(A.28)"],
    [v("uk_msr_stock_mt<sub>t2</sub>"), "UK reserve holdings at the end of t2", "(A.27)"],
    [v("uk_intake_mt, uk_outtake_mt, uk_endowment_mt<sub>t2</sub>"), "UK reserve intake, release and endowment increase", "(A.27)"],
    [v("uk_withheld_mt<sub>t2</sub>"), "net withholding from UK auctions", "(A.27)"],
], ["26%", "46%", "28%"]))
add(eq("EU ETS cap",
    [v("eu_ets_cap_mt<sub>t2</sub>") + " = " + v("cap<sup>pub</sup><sub>t2</sub>") + " for 2024 ≤ t2 ≤ 2027 &nbsp; (1386.05 / 1298.13 / 1185.42 / 1099.28 Mt for t2 = 2024 / 2025 / 2026 / 2027)",
     v("eu_ets_cap_mt<sub>t2</sub>") + " = max(" + v("eu_ets_cap_mt<sub>t2−1</sub>") + " − λ<sub>t2</sub> · R, 0) for t2 ≥ 2028; &nbsp; λ = 4.4 %; &nbsp; R = 87.924231 / 0.043 = 2044.75 Mt; &nbsp; λ · R = 89.97 Mt/yr",
     v("eu_aviation_cap_mt<sub>2025</sub>") + " = 26.233; &nbsp; " + v("eu_aviation_cap_mt<sub>t2</sub>") + " = max(" + v("eu_aviation_cap_mt<sub>t2−1</sub>") + " − 1.330 · f<sub>t2</sub>, 0), &nbsp; f = 1 (t2 ≤ 2027), 4.4/4.3 (t2 ≥ 2028)"],
    "The cap of stationary installations and maritime transport (EEA). For 2024–2027 it is the cap published by the Commission (COM(2026) 596 Table 1; 2024 also Decision (EU) 2023/1575), which already contains the rebasing of 2024 and 2026, maritime transport and the exclusion of small installations. From 2028 the cap falls each year by the linear reduction factor of Directive 2003/87/EC (Art. 9: 4.4 % from 2028) times the reference quantity R. R is the 2008–2012 average plus maritime transport 2018–2019, whose 4.3 % are 87,924,231 allowances a year (Decision (EU) 2023/1575 recital 3); the yearly falls of COM(2026) 596 Table 1 fit it. The reduction is 89.97 Mt/yr. Art. 9 sets no end year: the reduction continues after 2030; the cap is 829.37 Mt in 2030, 379.53 Mt in 2035 and zero from 2040. The published caps are history: a scenario rule (ETS_RULES lrf, Table C1) or --ets-review (Table A8) changes λ from 2028 on only. Aviation has its own cap (in the pool, A.21): 26.233 M in 2025, −1.330 M a year (COM(2025) 735), from 2028 scaled by 4.4/4.3 like the stationary factor (assumption), zero in 2045.",
    [("cap<sup>pub</sup><sub>t2</sub>", "published EU ETS cap of t2 (Mt/yr; code: EU_ETS_CAP_PUBLISHED_MT)"), ("λ<sub>t2</sub>", "linear reduction factor (% of R a year; code: EU_ETS_LRF)"), ("R", "reference quantity of the linear reduction (Mt; code: EU_ETS_LRF_REFERENCE_MT)"), ("eu_aviation_cap_mt", "EU aviation cap (Mt/yr)"), ("f", "scaling of the aviation reduction")],
    [("msr", 'def eu_ets_cap_mt(year: int, review: bool | None = None) -> float:', "eu_ets_cap_mt"), ("msr", 'EU_ETS_CAP_PUBLISHED_MT = {', "published caps, λ, R"), ("msr", 'def _eu_ets_annual_reduction_mt(year: int, review: bool | None = None) -> float:', "annual reduction λ · R"), ("msr", 'def eu_aviation_cap_mt(year: int) -> float:', "eu_aviation_cap_mt"), ("msr", '# --- EU aviation cap (allowances issued for aviation), MtCO2 ---', "aviation constants")]))
add(eq("Pool cap",
    [v("pool_cap_mt<sub>t2</sub>") + " = " + v("eu_ets_cap_mt<sub>t2</sub>") + " + " + v("eu_aviation_cap_mt<sub>t2</sub>") + " + " + v("booster_mt<sub>t2</sub>") + " + Σ<sub>c∈{CH, GB}</sub> " + v("outside_ets_cap_mt<sup>c</sup><sub>t2</sub>"),
     v("outside_ets_cap_mt<sup>c</sup><sub>t2</sub>") + " = legislated cap (+ UK maritime, CH aviation) for t2 ≤ 2030; &nbsp; " + v("outside_ets_cap_mt<sup>c</sup><sub>2030</sub> · eu_ets_cap_mt<sub>t2</sub> / eu_ets_cap_mt<sub>2030</sub>") + " after",
     "GB linked with --ets-transport: " + v("outside_ets_cap_mt<sup>GB</sup><sub>t2</sub>") + " = legislated cap + UK maritime for t2 ≤ 2027; &nbsp; = " + v("ceiling<sub>t2</sub>") + " (62.2 / 59.5 / 57.6 for t2 = 2028 / 2029 / 2030); &nbsp; = " + v("UK_MSR_SHARE · (eu_ets_cap_mt<sub>t2</sub> + eu_aviation_cap_mt<sub>t2</sub>)") + " for t2 ≥ 2031",
     v("linked_cap_mt<sub>t2</sub>") + " = " + v("outside_ets_cap_mt<sup>GB</sup><sub>t2</sub>") + " with GB linked, else 0"],
    "Cap of the allowance pool: the EU cap, the EU aviation cap (with --ets-transport) and the caps of the linked Swiss and UK systems. To 2030 the linked caps are the legislated ones; after 2030 the Swiss cap, and the UK cap without --ets-transport, follow the EU cap's relative path. With GB linked and --ets-transport (the current runs) the UK cap follows the linking agreement (draft legal text of 26 November 2026, UK Parliament deposited paper DEP2026-0718, Art. 8). In 2028–2030 it is the agreement's ceiling, 62.2 / 59.5 / 57.6 M (Art. 8(1)), which includes international maritime (Table A6). The UK sets its own cap at or below the ceiling and has not yet set it, so the model takes the ceiling (assumption). From 2031 the UK cap is at most 7.1 % of the EU cap for the jointly covered activities (Art. 8(3)); the model takes UK_MSR_SHARE = 6.7 %, the share of the UK reserve in the EU reserve flows (A.27), of the EU stationary and aviation caps (assumption): 50.8 Mt in 2031, 26.3 Mt in 2035, 0.4 Mt in 2040 (only the aviation cap is left). In 2025–2027 the legislated UK cap with the domestic maritime addition applies. With --uk-linked GB is in the pool from 2025, although the link is to operate from 1 January 2028 (UK-EU linking agreement, agreed 20 November 2026; assumption). The UK cap linked_cap_mt is passed to the MSR separately: the EU MSR decides without it (A.23, A.29), and the UK reserve is fed from it (A.27). The Swiss cap stays in the EU part (simplification: about 0.3 % of the pool cap). With --investment-booster the pool also gets the booster's 400 Mt (COM(2026) 616 Art. 10cc(1)), which come from reserves outside this cap. Under the handout rule (the default) they enter in the years they are paid to the plants, 2028–2037 (Table C1): after every solve the payments of that solve replace the earlier ones, before the MSR simulation, at most 400 Mt in total. Under the budget and allowance rules they enter as 133.3 Mt/yr in 2028–2030.",
    [("CH", "Switzerland (Swiss ETS)"), ("GB", "Great Britain (UK ETS, linked with --uk-linked)"), ("linked_cap_mt", "UK cap left out by the EU MSR (msr_outside_countries: the linked countries without CH)"), ("ceiling<sub>t2</sub>", "UK cap ceiling of the linking agreement, Art. 8(1) (UK_LINKED_CAP_CEILING_MT; Mt/yr)"), ("M", "million allowances"), ("booster_mt<sub>t2</sub>", "Investment Booster supply in year t2, 0 without --investment-booster (code: extra_supply_mt; Mt/yr)")],
    [("rrm", 'def pool_cap_mt(year: int) -> float:', "pool_cap_mt"), ("msr", 'def extra_supply_mt(year: int) -> float:', "extra_supply_mt"), ("rrm", 'bank.issue(res, log)', "booster supply after each solve (rolling)"), ("rrm", 'def linked_cap_mt(year: int, countries=None) -> float:', "linked_cap_mt"), ("rrm", 'def msr_outside_countries() -> list[str]:', "msr_outside_countries"), ("rrm", 'def outside_ets_cap_mt(country: str, year: int, transport: bool = False) -> float:', "outside_ets_cap_mt"), ("rrm", 'OUTSIDE_ETS_CAP_REAL_MT = {', "legislated caps"), ("rrm", 'UK_LINKED_CAP_CEILING_MT = {2028: 62.2, 2029: 59.5, 2030: 57.6}', "UK_LINKED_CAP_CEILING_MT")]))
add(eq("Preliminary auction and free allocation",
    [v("free_allocated_mt<sub>t2</sub>") + " = min(" + v("free_allocation_mt<sub>t2</sub>") + ", " + v("eu_cap_mt<sub>t2</sub>") + "), &nbsp; " + v("eu_cap_mt<sub>t2</sub>") + " = " + v("pool_cap_mt<sub>t2</sub>") + " − " + v("linked_cap_mt<sub>t2</sub>"),
     v("free_allocation_mt<sub>t2</sub>") + " = " + v("free_allocation_before_cbam_mt<sub>t2</sub>") + " × (1 − 0.51 × (1 − " + v("cbam_factor<sub>t2</sub>") + "))",
     v("prelim_auction_mt<sub>t2</sub>") + " = " + v("pool_cap_mt<sub>t2</sub>") + " − " + v("free_allocated_mt<sub>t2</sub>")],
    "Splits the cap into auctioned and freely allocated allowances. The MSR can only withhold allowances from auctions. 2025–2030: the volumes of the Commission (COM(2026) 596). CBAM goods, 51 % of the free allocation, lose it with the CBAM factor of Directive 2003/87/EC Art. 10a(1a): none from 2034; review proposal (COM(2026) 616): 15 % in 2034–2037, none from 2038. After 2030 at most 43 % of the EU cap (Art. 10(1): 57 % auctioned; assumption: the share stays, as current law sets no allocation rules after 2030), with the review 47 % and none after 2040. The free allocation of the Swiss and UK systems counts as auctioned (simplification). eu_cap_mt includes the Swiss cap (see A.21). The split does not change the supply, and the auction volume did not limit the intake in the runs checked. Free allocation per sector of a finished run: scripts/free_allocation.py.",
    [("prelim_auction_mt", "preliminary auction"), ("free_allocated_mt", "free allocation"), ("eu_cap_mt", "EU part of the pool cap (EU stationary and aviation caps, booster, Swiss cap)"), ("cbam_factor", "share of the free allocation of CBAM goods still given")],
    [("msr", 'def free_allocation_mt(year: int, review: bool | None = None) -> float:', "free_allocation_mt"), ("msr", 'def cbam_factor(year: int, review: bool | None = None) -> float:', "cbam_factor"), ("msr", 'prelim_auction_mt = cap_mt - free_allocated_mt', "")]))
add(eq("Intake decision",
    [v("TNAC<sub>EU,t2−1</sub>") + " = " + v("tnac_mt<sub>t2−1</sub>") + " − " + v("linked_tnac_mt<sub>t2−1</sub>") + " &nbsp;&nbsp; (with --ets-review + 173 up to the 2027 decision, Table A8)",
     v("decision_mt<sub>t2</sub>") + " = " + v("TNAC<sub>EU,t2−1</sub>") + " − 833 &nbsp;&nbsp; if 833 < " + v("TNAC<sub>EU,t2−1</sub>") + " ≤ 1096",
     v("decision_mt<sub>t2</sub>") + " = " + v("intake_rate_for_year<sub>t2</sub> · TNAC<sub>EU,t2−1</sub>") + " &nbsp; if " + v("TNAC<sub>EU,t2−1</sub>") + " > 1096",
     v("decision_mt<sub>t2</sub>") + " = 0 &nbsp; if " + v("TNAC<sub>EU,t2−1</sub>") + " ≤ 833"],
    "The volume the Commission decides each May from the TNAC at the end of the previous year. The EU MSR counts EU allowances only: the decision uses the EU TNAC, the pool TNAC minus the part held in the UK (A.29). For the UK the draft EU-UK linking agreement (Annex 1 B) excludes the TNAC rules of Decision 2015/1814 (Art. 1(3)–(4a)); the GOV.UK explainer of the linking agreement (20 November 2026) states that the EU MSR stays on the EU TNAC. The Swiss part is not taken out: the Swiss ETS counts as EU here (simplification, about 0.3 % of the pool cap). Since 2024 a TNAC between 833 and 1096 Mt only has its excess above 833 Mt taken in. The band also applies after 2030 (only the doubling of the rate ends in 2030); with the 12 % rate it creates a step at 1096 Mt (263 vs 131.5 Mt).",
    [("decision_mt", "intake decision"), ("intake_rate_for_year", "intake rate"), ("TNAC<sub>EU</sub>", "EU TNAC (Mt)"), ("linked_tnac_mt", "UK part of the TNAC (A.29)")],
    [("msr", 'def intake_decision_mt(year: int, tnac_prev_mt: float) -> float:', "intake_decision_mt"), ("msr", 'def decision_tnac_mt(year: int, tnac_prev_mt: float) -> float:', "decision_tnac_mt"), ("msr", 'UPPER_THRESHOLD_MT = 833.0', "thresholds")]))
add(eq("Intake",
    [v("intake_mt<sub>t2</sub>") + " = min(⅓ " + v("decision_mt<sub>t2</sub>") + " + ⅔ " + v("decision_mt<sub>t2−1</sub>") + ", " + v("eu_cap_mt<sub>t2</sub>") + " − " + v("free_allocated_mt<sub>t2</sub>") + ")"],
    "A decision applies from 1 September to 31 August, so a calendar year gets one third of this year's decision and two thirds of last year's, at most the EU auction volume: the EU reserve takes allowances from the auctions of the EU and Swiss caps, not from the UK cap.",
    [("intake_mt", "intake")],
    [("msr", 'tnac_prev = prev_state.tnac_mt', "")]))
add(eq("Release",
    [v("release_decision_mt<sub>t2</sub>") + " = min(100, max(" + v("msr_stock_mt<sub>t2−1</sub>") + " − ⅔ " + v("release_decision_mt<sub>t2−1</sub>") + ", 0)) &nbsp; if " + v("TNAC<sub>EU,t2−1</sub>") + " < 400, else 0",
     v("outtake_mt<sub>t2</sub>") + " = min(⅓ " + v("release_decision_mt<sub>t2</sub>") + " + ⅔ " + v("release_decision_mt<sub>t2−1</sub>") + ", " + v("msr_stock_mt<sub>t2−1</sub>") + ")"],
    "When the EU TNAC (A.23) falls below 400 Mt, 100 Mt are released (or what the reserve still holds after the release already under way). Like the intake, a release runs over 12 months from 1 September (Decision 2015/1814 Art. 1(6), (8)).",
    [("release_decision_mt", "release decision"), ("outtake_mt", "release"), ("msr_stock_mt", "MSR holdings")],
    [("msr", 'pending_mt = 2 * prev_state.release_decision_mt / 3', "")]))
add(eq("Cancellation",
    [v("cancellation_mt<sub>t2</sub>") + " = max(" + v("msr_stock_mt<sub>t2−1</sub>") + " + " + v("intake_mt<sub>t2</sub>") + " − " + v("outtake_mt<sub>t2</sub>") + " − 400, 0)"],
    "Holdings of the MSR above 400 Mt at the end of a year, after its intake and release, are invalidated. By law this happens on 1 January of the next year; it is counted in the year that ends, as the Commission does (COM(2026) 596, Section 3.5: 270 Mt in 2025, 400 Mt left on 1 January 2026). With --ets-review the threshold is 700 Mt from the end of 2026 and falls by 4 % a year from 2029 (Table A8).",
    [("cancellation_mt", "invalidated allowances (Mt/yr)")],
    [("msr", 'held_mt = prev_state.msr_stock_mt + intake_mt - outtake_mt', "invalidation"), ("msr", 'def invalidation_threshold_mt(year: int) -> float:', "invalidation_threshold_mt")]))
add(eq("MSR holdings and UK reserve",
    [v("msr_stock_mt<sub>t2</sub>") + " = " + v("msr_stock_mt<sub>t2−1</sub>") + " + " + v("intake_mt<sub>t2</sub>") + " − " + v("outtake_mt<sub>t2</sub>") + " − " + v("cancellation_mt<sub>t2</sub>"),
     "UK reserve (GB linked, t2 ≥ 2028): " + v("S<sub>2027</sub>") + " = 29.5 (set at the start of 2028), &nbsp; " + v("S<sub>t2</sub>") + " = " + v("S<sub>t2−1</sub>") + " + " + v("uk_intake_mt<sub>t2</sub>") + " + " + v("uk_endowment_mt<sub>t2</sub>") + " − " + v("uk_outtake_mt<sub>t2</sub>") + ", &nbsp; " + v("S") + " = " + v("uk_msr_stock_mt"),
     v("uk_outtake_mt<sub>t2</sub>") + " = min(0.067 · " + v("outtake_mt<sub>t2</sub>") + ", " + v("S<sub>t2−1</sub>") + "), &nbsp; " + v("uk_intake_mt<sub>t2</sub>") + " = min(0.067 · " + v("intake_mt<sub>t2</sub>") + ", " + v("linked_cap_mt<sub>t2</sub>") + ") for t2 ≥ 2031, else 0",
     v("uk_endowment_mt<sub>t2</sub>") + " = min(" + v("E<sub>t2</sub>") + " − " + v("E<sub>t2−1</sub>") + ", " + v("linked_cap_mt<sub>t2</sub>") + " − " + v("uk_intake_mt<sub>t2</sub>") + ") for t2 ≥ 2029",
     v("E<sub>t2</sub>") + " = 29.5 + 5 · (t2 − 2028)/4 for 2028 ≤ t2 ≤ 2032; &nbsp; " + v("E<sub>t2</sub>") + " = 34.5 + (max(34.5, 0.067 · " + v("msr_stock_mt<sub>2029</sub>") + ") − 34.5) · min(t2 − 2032, 2)/2 for t2 > 2032",
     v("uk_withheld_mt<sub>t2</sub>") + " = " + v("uk_intake_mt<sub>t2</sub>") + " + " + v("uk_endowment_mt<sub>t2</sub>") + " − " + v("uk_outtake_mt<sub>t2</sub>")],
    "Stock of the EU reserve, and with --uk-linked the UK reserve. Source of the UK rules: draft EU-UK ETS linking agreement of 26 November 2026 (European Commission), Art. 11 and Annex 1 B. Decision 2015/1814 Art. 1(3)–(4a), (5a), 1a, 2 and 3 do not apply to the UK, so the UK reserve has no TNAC rule and no invalidation of its own; Art. 1(5)–(7) are mirrored at 6.7 %: the UK reserve takes in 6.7 % of the EU intake from 2031 and releases 6.7 % of the EU releases from 2028. Endowment: at least 29.5 M at the start of the link, aimed at 1 January 2028 (GOV.UK linking agreement explainer, 20 November 2026), 34.5 M by the end of 2032, and by the end of 2034 at least 6.7 % of the EU reserve at the end of 2029. Assumptions: the initial 29.5 M come from UK allowances outside circulation (not in the UK bank), so they do not lower the supply; the later increases are withheld from UK auctions, evenly over 2029–2032 and 2033–2034; the release after price spikes (Directive 2003/87/EC Art. 29a) is not modelled, as for the EU reserve. The UK withholding is bounded by the UK cap linked_cap_mt. The net withholding uk_withheld_mt lowers the auctioned volume (A.28) and the UK supply (A.29). With ETS_NO_MSR=1 the UK reserve stays empty.",
    [("msr_stock_mt", "EU MSR holdings"), ("S, uk_msr_stock_mt", "UK reserve holdings (Mt)"), ("uk_intake_mt, uk_outtake_mt", "UK reserve intake and release (Mt/yr)"), ("uk_endowment_mt", "increase of the endowment, withheld from UK auctions (Mt/yr)"), ("E<sub>t2</sub>", "endowment of the UK reserve at the end of t2 (uk_msr_endowment_mt; Mt)"), ("uk_withheld_mt", "net withholding from UK auctions (Mt/yr)"), ("linked_cap_mt", "UK cap (A.21)"), ("M", "million allowances")],
    [("msr", 'msr_stock_mt = prev_state.msr_stock_mt + intake_mt - outtake_mt - cancellation_mt', "EU reserve"), ("msr", 'uk_stock_mt = prev_state.uk_msr_stock_mt', "UK reserve"), ("msr", 'def uk_msr_endowment_mt(year: int, eu_msr_reference_mt: float = 0.0) -> float:', "uk_msr_endowment_mt"), ("msr", 'UK_MSR_START_YEAR = 2028', "UK_MSR constants")]))
add(eq("Allowances auctioned",
    [v("auctioned_mt<sub>t2</sub>") + " = " + v("prelim_auction_mt<sub>t2</sub>") + " − " + v("intake_mt<sub>t2</sub>") + " + " + v("outtake_mt<sub>t2</sub>") + " − " + v("uk_withheld_mt<sub>t2</sub>")],
    "Allowances actually auctioned in the pool: the EU reserve's intake and release, and the UK reserve's net withholding (A.27; zero without GB linked).",
    [("auctioned_mt", "allowances auctioned")],
    [("msr", 'auctioned_mt = prelim_auction_mt - intake_mt + outtake_mt - uk_withheld_mt', "")]))
add(eq("TNAC",
    [v("tnac_mt<sub>t2</sub>") + " = max(" + v("tnac_mt<sub>t2−1</sub>") + " + " + v("auctioned_mt<sub>t2</sub>") + " + " + v("free_allocated_mt<sub>t2</sub>") + " − " + v("emissions_mt<sub>t2</sub>") + ", 0)",
     v("linked_tnac_mt<sub>t2</sub>") + " = max(" + v("linked_tnac_mt<sub>t2−1</sub>") + " + " + v("linked_cap_mt<sub>t2</sub>") + " − " + v("uk_withheld_mt<sub>t2</sub>") + " − " + v("linked_emissions_mt<sub>t2</sub>") + ", 0)",
     v("linked_model_mt<sub>t</sub>") + " = (1/(10<sup>6</sup> " + v("nyears<sub>t</sub>") + ")) Σ<sub>τ∈T<sub>t</sub></sub> " + v("w<sub>τ</sub>") + " Σ<sub>l∈L<sup>ETS</sup></sub> " + v("Link-p<sub>τ,l</sub> ε<sub>l</sub> scope<sub>t,l</sub> λ<sub>t,l</sub>") + ", &nbsp; " + v("λ<sub>t,l</sub>") + " = 1 if region(" + v("l") + ") = GB, 0 for other regions, " + v("σ<sup>GB</sup><sub>t,k(l)</sub> / σ<sub>t,k(l)</sub>") + " for " + v("l ∈ L<sup>EU</sup>"),
     v("linked_emissions_mt<sub>t2</sub>") + " from " + v("linked_model_mt<sub>t</sub>") + " as in (A.30)",
     v("tnac_mt<sub>2025</sub>") + " = 1023.49 + 67.4 [GB linked] − 173 [--ets-review] (= 1090.9 with GB, 917.9 with GB and --ets-review), &nbsp; " + v("linked_tnac_mt<sub>2025</sub>") + " = 67.4 [GB linked], else 0, &nbsp; " + v("decision_mt<sub>2025</sub>") + " = 275.53, &nbsp; " + v("msr_stock_mt<sub>2025</sub>") + " = 400, &nbsp; " + v("release_decision_mt<sub>2025</sub>") + " = 0"],
    "Allowances in circulation, floored at zero (the convergence tests use the value without the floor, A.33). The simulation starts at the end of 2025 from the published state: TNAC 1023.49 Mt, MSR holdings 400 Mt, and the published 2025 intake decision of 275.53 Mt (24 % of the end-2024 TNAC), of which two thirds are withheld to August 2026 (A.24). No release is under way. With GB linked the UK bank at the end of 2025 is added: 67.4 Mt = UK allowances issued 2021–2025 (547.8 M, NAO and DESNZ) minus UK ETS emissions 2021–2025 (480.4 Mt); the UK publishes no TNAC. The UK bank is the start of the UK part linked_tnac_mt (the Swiss bank is not published; it is in neither part), so the EU TNAC at the end of 2025 is 1023.49 Mt with and without GB (850.49 Mt with --ets-review, where the decisions up to 2027 add the 173 Mt back, Table A8), and the 2026 decision computed by the rule (A.23) is 1023.49 − 833 = 190.49 Mt, equal to the published decision (C/2026/2957). The UK part then grows with the UK cap and shrinks with the UK reserve's withholding (A.27) and the allowance demand in GB. That demand, linked_model_mt per model year, is measured in the solved network: links in GB with their scope (own transport coverage, Table A6), EU-level links with GB's share of the demand they serve instead of the pool countries' share. The Swiss cap and demand stay in the EU part (simplification, about 0.3 % of the pool cap). It is gross: removal credits, the e-fuel zero-rating and the fossil CCU charge count as EU. The annual values come from the same interpolation as the pool demand (A.30). The UK part is floored at zero: once the UK has used its own allowances, the EU allowances it surrenders leave the EU TNAC like EU emissions (assumption). Without the floor the EU TNAC would count GB's shortfall as EU allowances still in circulation, about 300 Mt above the pool TNAC by 2040 as the UK cap falls to zero. Open point: how the EU TNAC will count EU allowances surrendered in the UK is not settled. Simplification: GB is in the pool from 2025, so its bank, cap and demand enter the UK part from 2026, although the link is aimed at 1 January 2028.",
    [("tnac_mt", "TNAC of the pool"), ("emissions_mt", "allowance demand of the pool"), ("linked_tnac_mt", "part of the TNAC held in the UK (Mt)"), ("linked_emissions_mt", "annual allowance demand in GB (Mt/yr)"), ("linked_model_mt<sub>t</sub>", "the same per model year, from the solved network (Mt/yr)"), ("λ<sub>t,l</sub>", "GB share of link l"), ("σ<sup>GB</sup><sub>t,k</sub>", "GB share of the demand served by EU-level carrier k (country_shares; cf. A.3)"), ("region(l), k(l)", "as in (A.2)")],
    [("msr", 'tnac_mt = max(tnac_prev + auctioned_mt + free_allocated_mt - emissions_mt, 0.0)', ""), ("msr", 'def seed_state_from_published_tnac(', "initial state"), ("msr", 'PUBLISHED_TNAC_MT = {', "published values"), ("rrm", 'def seed_state() -> msr.MsrState:', "seed_state (UK bank)"), ("rrm", '# UK ETS bank at the end of 2025 (Mt): UKAs issued minus emissions over', "UK_BANK_END_2025_MT"), ("ewf", 'def linked_ets_emissions_by_period_mt(', "linked_ets_emissions_by_period_mt"), ("rrm", 'def simulate_msr(state, years, net_real_by_year, linked_real_by_year):', "simulate_msr")]))

add("<h4>Translation between model years and calendar years</h4>")
add(eq("Annual allowance demand",
    [v("x<sub>t</sub>") + " = (1/|<i>Y<sub>t</sub></i>|) Σ<sub>t2∈Y<sub>t</sub></sub> t2, &nbsp;&nbsp; " + v("L") + " = piecewise linear through the points (" + v("x<sub>t</sub>") + ", " + v("net_real<sub>t</sub>") + "), constant before the first and after the last point",
     v("emissions_mt<sub>t2</sub>") + " = max(" + v("L") + "(t2), 0) · " + v("net_real<sub>t</sub>") + " / [(1/|<i>Y<sub>t</sub></i>|) Σ<sub>t2′∈Y<sub>t</sub></sub> max(" + v("L") + "(t2′), 0)], &nbsp; t2 ∈ " + v("Y<sub>t</sub>") + " &nbsp; (" + v("emissions_mt<sub>t2</sub>") + " = " + v("net_real<sub>t</sub>") + " if " + v("net_real<sub>t</sub>") + " ≤ 0)",
     "rolling: one more point (" + v("x<sub>c</sub>") + ", mean of " + v("emissions_mt<sub>t2</sub>") + " over " + v("Y<sub>c</sub>") + ") for the last committed model year " + v("c"),
     "option \"line\": " + v("emissions_mt<sub>t2<sub>k</sub></sub>") + " = " + v("previous") + " + " + v("k") + " · " + v("slope") + ", &nbsp; " + v("slope") + " = 2(" + v("net_real<sub>t</sub>") + " − " + v("previous") + ")/(" + v("n") + " + 1), &nbsp; k = 1 … " + v("n")],
    "Each model year stands for the years around it, and its value is their mean. The MSR needs annual values, because its thresholds act on the TNAC of each year. The annual demand is read from a straight line through the midpoints of the model years (value: the model-year mean) and each model year's years are then rescaled so that their mean equals the model value. The total over Y<sub>t</sub> is therefore the same as in the banking constraint (A.15). Before the first and after the last midpoint the line is flat. Negative points of the line count as zero before the rescaling; a model year with a zero or negative mean (net removals) is flat at its mean. In a rolling window the line also passes through the midpoint and mean of the last committed model year, so the path continues from the committed years; committed years keep their values. \"Midpoint\" is the default of both drivers, rolling and perfect foresight (--interpolation midpoint, run suffix _im). \"Line\" is the earlier method, kept as an option (--interpolation line, Table C1): within each model year a straight line from the last annual value before t that keeps the mean (negative values set to zero and the rest rescaled; the first model year flat). When the model-year means fall fast it zig-zags (a later year above an earlier one although the means fall), which moves MSR threshold crossings from one year to another.",
    [("x<sub>t</sub>", "midpoint of the calendar years of model year t (year; 2026.5 for 2025, 2030 for 2030)"), ("L", "line through the midpoints (Mt/yr)"), ("c", "last committed model year before the window (rolling; anchor in window_annual)"), ("net_real<sub>t</sub>", "net_model_mt of the model year (Mt/yr)"), ("emissions_mt", "annual demand passed to the MSR step (Mt/yr)"), ("previous", "\"line\": last annual value before t (start_value; the last committed year in window_annual; Mt/yr)"), ("k", "\"line\": position of the year in Y<sub>t</sub>"), ("n", "\"line\": number of years of t"), ("slope", "\"line\": annual change (Mt/yr per year)")],
    [("msr", 'def interpolate_midpoint(', "interpolate_midpoint"), ("msr", 'def interpolate_period_emissions(', "interpolate_period_emissions (\"line\")"), ("msr", 'INTERPOLATION_METHODS = ("line", "midpoint")', "INTERPOLATION_METHODS"), ("rrm", 'def window_annual(', "window_annual"), ("rrm", 'INTERPOLATION = "midpoint"', "INTERPOLATION (rolling)"), ("pf", 'default=rolling.INTERPOLATION,', "--interpolation (perfect foresight)")]))
add(eq("Supply and TNAC per model year",
    [v("msr_supply<sub>t</sub>") + " = (1/|<i>Y<sub>t</sub></i>|) Σ<sub>t2∈Y<sub>t</sub></sub> (" + v("auctioned_mt<sub>t2</sub>") + " + " + v("free_allocated_mt<sub>t2</sub>") + "), &nbsp;&nbsp; " + v("msr_tnac<sub>t</sub>") + " = " + v("tnac_mt") + " in the last year of " + v("Y<sub>t</sub>")],
    "Flows are averaged over the years of the model year, stocks are taken at its last year.",
    [("msr_supply", "supply returned by the MSR"), ("msr_tnac", "translated MSR TNAC")],
    [("rrm", 'msr_tnac[p] = period_steps[-1].state.tnac_mt', ""), ("pf", 'def msr_response(', "msr_response")]))
add(eq("Supply update",
    [v("supply<sup>k+1</sup><sub>t</sub>") + " = " + v("supply<sup>k</sup><sub>t</sub>") + " + " + v("f<sub>t</sub>") + " · " + v("r<sup>k</sup><sub>t</sub>") + ", &nbsp;&nbsp; " + v("r<sup>k</sup><sub>t</sub>") + " = " + v("msr_supply<sup>k</sup><sub>t</sub>") + " − " + v("supply<sup>k</sup><sub>t</sub>"),
     "rolling (secant step): " + v("f<sub>t</sub>") + " = (" + v("supply<sup>k</sup><sub>t</sub>") + " − " + v("supply<sup>k−1</sup><sub>t</sub>") + ") / (" + v("r<sup>k−1</sup><sub>t</sub>") + " − " + v("r<sup>k</sup><sub>t</sub>") + "), bounded to [0.25, 4]; &nbsp; " + v("f<sub>t</sub>") + " = 1 in the first iteration or if this is ≤ 0",
     "perfect foresight: " + v("f<sub>t</sub>") + " = 1, halved (down to 0.25) when the largest gap stops shrinking"],
    "The next supply guess moves from the supply the model was given towards the supply the MSR issued for the model's emissions (the residual r). A plain step can approach the fixed point slowly: more banking in the first model year of a window raises the MSR intake in the second, which lowers its supply, which raises banking again, so each step is a roughly constant fraction q of the previous one. The secant step takes the root of the line through the last two (supply, residual) points, separately for each model year of the window. For steps that shrink by q it equals 1/(1 − q) (Aitken acceleration); for an alternation (q < 0) it damps the step to about 1/(1 + |q|), so no separate damping rule is needed. A slow drift inside the 833–1096 Mt band is shortened by a band jump (A.34), after which the secant history starts again.",
    [("k", "iteration"), ("f<sub>t</sub>", "step factor (secant_factor; perfect foresight: relaxation)"), ("r<sub>t</sub>", "residual: MSR supply minus the supply guess"), ("msr_supply<sub>t</sub>", "supply issued by the MSR (A.31)"), ("q", "ratio of successive steps")],
    [("rrm", 'def secant_factor(', "secant_factor"), ("rrm", 'f"{ {p: round(f, 2) for p, f in factors.items()} }" >> supply_real = {', "secant step"), ("pf", 'state["relaxation"] = max(', "perfect foresight")]))
add(eq("Convergence",
    [v("model_raw<sub>t</sub>") + " = " + v("TNAC<sup>model</sup><sub>t</sub>") + " (A.15), &nbsp; " + v("msr_raw<sub>t</sub>") + " = TNAC of the MSR (A.29) at the end of t without the floor at zero",
     v("gap<sub>t</sub>") + " = " + v("model_raw<sub>t</sub>") + " − " + v("msr_raw<sub>t</sub>") + " − " + v("inherited") + " = Σ<sub>t′≤t</sub> |" + v("Y<sub>t′</sub>") + "| (" + v("supply<sub>t′</sub>") + " − " + v("msr_supply<sub>t′</sub>") + ")",
     "rolling: |" + v("gap<sub>t</sub>") + "| ≤ 50 Mt for both model years of the window &nbsp;∨&nbsp; look-ahead swing &nbsp;∨&nbsp; fixed point",
     "look-ahead swing: |" + v("gap<sub>P1</sub>") + "| ≤ 50 Mt in the last 3 iterations &nbsp;∧&nbsp; " + v("gap<sub>P2</sub>") + " changed sign ≥ 2 times over the last 4 &nbsp;∧&nbsp; max − min of " + v("supply<sub>P2</sub>") + " over the last 3 ≤ 2 · 50 Mt / |" + v("Y<sub>P2</sub>") + "| (= 20 Mt/yr)",
     "fixed point: |" + v("msr_supply<sub>t</sub>") + " − " + v("supply<sup>k</sup><sub>t</sub>") + "| ≤ 0.01 Mt/yr ∀ t",
     "perfect foresight: |" + v("gap<sub>t</sub>") + "| ≤ 50 Mt ∀ t &nbsp;∨&nbsp; fixed point &nbsp; (no inherited gap, no look-ahead swing)"],
    "Optimisation and MSR agree when the bank of the model equals the TNAC of the MSR at the end of each model year. Both start from the same bank and see the same emissions, so their difference is the cumulative difference between the supply the model was given and the supply the MSR issues (second line): a small gap means the supply is a fixed point. The gap is taken without the floor at zero. At the end of a window (and of the perfect-foresight horizon) the model empties its bank, and the floored MSR TNAC is then zero as well, whatever the supply of the last model year; only the unfloored MSR TNAC, negative when the MSR issues less than the model used, shows a second-year supply that is still too high. Because banking ties the price of the first model year to the supply of the second, both model years are tested. The MSR intake is not continuous in the TNAC: after 2030 it falls from 263 to 131.5 Mt when the TNAC rises above 1096 Mt (A.23). When the TNAC passes this value during the years of the second model year, a small change of that year's supply moves the crossing by one year, and the second-year gap jumps across the tolerance without closing. Such a window is accepted once the first-year gap holds and the second-year gap keeps changing sign for nearly unchanged supply (look-ahead swing; assumption). The first-year price then depends on the iteration at which the window stops, within the range of the swing. The unfloored values are test quantities only: the bank in the optimisation (A.15) and the MSR simulation (A.29) stay floored at zero. inherited is the gap that an earlier window handed on without converging; a later window cannot close it. A first window of three or more model years (--first-window-periods, Table C1) tests all of them. With --fixed-price-2025 the first model year has no bank balance; its TNAC guess must agree with the MSR instead. At most 15 iterations per window, and up to 14 more in the window that searches a premium per product group (Table C1). A window whose unfloored MSR TNAC (msr_raw) in both model years returns to the value of two iterations before, within 11 Mt (0.003 GtC), in two iterations in a row is stopped (limit cycle): at an MSR threshold the TNAC can alternate between two values, so no fixed point exists. The unfloored value is used because an empty second-year bank gives a floored TNAC of zero in every iteration, which would look like a cycle. The window is then committed as not converged, and its gap is handed on as inherited. The perfect-foresight driver applies the same test, 50 Mt in every model year with unfloored TNACs, or a fixed point. It has no inherited gap (one horizon) and no look-ahead swing, because no model year is committed before the others. With the Industrial Decarbonisation Bank (Table C1) both drivers also require that the premium of the supported plants meets its budget, under the handout rule that its allowances sum to 400 Mt (scripts/industrial_bank.py); until then a steady TNAC does not count as a limit cycle.",
    [("model_raw, msr_raw", "TNAC of the model and of the MSR without the floor at zero"), ("gap", "model minus MSR TNAC, less the inherited gap"), ("inherited", "gap handed on by an earlier window"), ("fixed point", "the MSR issues the supply the model was given"), ("GtC", "gigatonnes of carbon"), ("P1, P2", "first and second model year of the window")],
    [("rrm", 'gap = {p: model_raw[p] - msr_raw[p] - inherited for p in periods}', "gap rule"), ("rrm", 'def lookahead_swing(', "lookahead_swing"), ("rrm", 'fixed_point = all(', "fixed point"), ("rrm", '# Convergence: a window converges when |model TNAC - MSR TNAC - inherited gap|', "tolerances"), ("rrm", 'tnac_history.append(dict(msr_raw))  # unfloored: an empty P2 bank is no cycle >> if (', "limit cycle"), ("pf", 'gap[p] = cum - msr_raw[p]  # both unfloored', "perfect foresight: gap"), ("pf", 'if budget_met and (worst <= args.gap_tol or fixed_point):', "perfect foresight: test")]))
add(eq("Band jump (rolling only)",
    ["if ≥ BAND_JUMP_AFTER (3) changes " + v("drift") + " of " + v("msr_tnac<sub>P1</sub>") + " have the same sign and 833 < " + v("msr_tnac<sub>P1</sub>") + " ≤ 1096:",
     v("estimate") + " = " + v("msr_tnac<sub>P1</sub>") + " + " + v("rate · q") + "/(1 − " + v("q") + "), &nbsp; " + v("q") + " = min(" + v("drift<sub>−1</sub>/drift<sub>−2</sub>, drift<sub>−2</sub>/drift<sub>−3</sub>") + "), " + v("target") + " = " + v("estimate") + " at most BAND_EDGE_MARGIN_MT (5) inside the band edge",
     "demand " + v("net") + " + " + v("m") + "(" + v("net") + " − " + v("previous_net") + "), " + v("m") + " ∈ [0, MAX_JUMP_FACTOR (10)] by bisection until " + v("msr_tnac<sub>P1</sub>") + " = target"],
    "Inside the band the intake is TNAC − 833, so the TNAC feeds back almost one to one and drifts slowly. The jump extrapolates where the drift ends and takes the MSR supply for that point. The drift is the raw change of the first-year MSR TNAC from one iteration to the next; the supply itself moves by the secant step (A.32). It does not act above 1096 Mt.",
    [("drift", "same-sign changes of the P1 TNAC between successive iterations (Mt, raw, not scaled by the step factor)"), ("rate", "the latest of them"), ("q", "ratio of successive changes"), ("m", "stretch factor of the last demand change"), ("net, previous_net", "net_real of this and the previous iteration"), ("P1", "first model year of the window (y1)")],
    [("rrm", 'if len(self.drift) >= max(BAND_JUMP_AFTER, 3):', ""), ("rrm", 'def extend_to_target(', "extend_to_target")]))

# Figure A1
add("""<div class="fig"><svg viewBox="0 0 640 250" width="100%" role="img" aria-label="Iteration between optimisation and MSR simulation">
<defs><marker id="ar" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#1f4e79"/></marker></defs>
<g font-family="Segoe UI, Arial" font-size="11" fill="#1b1f24">
<rect x="10" y="20" width="170" height="52" rx="6" fill="#f4f6f8" stroke="#1f4e79"/>
<text x="95" y="40" text-anchor="middle">First iteration:</text><text x="95" y="58" text-anchor="middle">supply = pool_cap_mt (A.14)</text>
<rect x="235" y="20" width="170" height="52" rx="6" fill="#e8eef5" stroke="#1f4e79"/>
<text x="320" y="40" text-anchor="middle" font-weight="600">Run PyPSA-Eur (LP)</text><text x="320" y="58" text-anchor="middle">banking (A.15)</text>
<rect x="460" y="20" width="170" height="52" rx="6" fill="#f4f6f8" stroke="#1f4e79"/>
<text x="545" y="40" text-anchor="middle">net_real, TNAC_model per model year</text><text x="545" y="58" text-anchor="middle">→ annual values (A.30)</text>
<rect x="460" y="120" width="170" height="52" rx="6" fill="#e8eef5" stroke="#1f4e79"/>
<text x="545" y="140" text-anchor="middle" font-weight="600">Simulate MSR</text><text x="545" y="158" text-anchor="middle">(A.20)–(A.29), 2026 →</text>
<rect x="235" y="120" width="170" height="52" rx="6" fill="#f4f6f8" stroke="#1f4e79"/>
<text x="320" y="140" text-anchor="middle">→ model years (A.31):</text><text x="320" y="158" text-anchor="middle">msr_supply, msr_tnac</text>
<rect x="10" y="120" width="170" height="52" rx="6" fill="#fff" stroke="#1f4e79"/>
<text x="95" y="140" text-anchor="middle">Converged? (A.33)</text><text x="95" y="158" text-anchor="middle">no → update (A.32)</text>
<rect x="10" y="205" width="170" height="36" rx="6" fill="#f4f6f8" stroke="#1d6b3a"/>
<text x="95" y="228" text-anchor="middle">yes → results / commit</text>
<line x1="180" y1="46" x2="233" y2="46" stroke="#1f4e79" marker-end="url(#ar)"/>
<line x1="405" y1="46" x2="458" y2="46" stroke="#1f4e79" marker-end="url(#ar)"/>
<line x1="545" y1="72" x2="545" y2="118" stroke="#1f4e79" marker-end="url(#ar)"/>
<line x1="460" y1="146" x2="407" y2="146" stroke="#1f4e79" marker-end="url(#ar)"/>
<line x1="235" y1="146" x2="182" y2="146" stroke="#1f4e79" marker-end="url(#ar)"/>
<line x1="95" y1="172" x2="95" y2="203" stroke="#1d6b3a" marker-end="url(#ar)"/>
<path d="M120,120 L120,95 L300,95 L300,74" fill="none" stroke="#1f4e79" marker-end="url(#ar)"/>
</g></svg>
<div class="tcap">Figure A1. Iterative coupling of the optimisation with the MSR simulation.</div></div>""")

# ---- g.2 Myopia
add('<h3 class="pb">g.2 Myopia representation (rolling windows)</h3>')
add("""<p>The model can run with perfect foresight over 2025–2060 (one optimisation per MSR iteration) or with rolling horizons. In the rolling setup each optimisation covers two model years (ten years, e.g. [2030, 2035] for 2028–2037) and moves on by one model year (five years). The MSR loop runs around each window (Figure A2). The first window can look further ahead (--first-window-periods 3: 2025, 2030 and 2035); still only its first model year is committed, and the later windows keep two. With --start-2030 there is no 2025 model year: the first window is [2030, 2035] on the 2025 fleet of the seed (Table C1).</p>
<p>When a window has converged, the investments of its first model year are fixed and become the brownfield of the next window; the next window starts with the second model year. The bank of the first model year is handed on as initial_tnac_mt (bank_real) of the next window, and the annual allowance demand of its years joins the MSR history. The MSR is simulated again from 2025 in every iteration, over the committed years and the window. The 2025 fleet is fixed at the optimum of the seed solve (A.19), so the first window only dispatches it. Investments are annualised, so no salvage value is needed at the window end.</p>""")
add(eq("Handover between windows",
    [v("initial_tnac_mt") + "(window " + v("P1<sup>+</sup>") + ") = " + v("TNAC<sup>model</sup><sub>P1</sub>") + "(window " + v("P1") + "), &nbsp;&nbsp; " + v("K<sub>P1</sub>") + " fixed, &nbsp;&nbsp; " + v("emissions_mt<sub>t2</sub>") + ", t2 ∈ " + v("Y<sub>P1</sub>") + " committed"],
    "Commits the first model year of a converged window: capacities, the bank handed on to the next window, and the annual allowance demand for the MSR history.",
    [("P1", "first model year of the window"), ("P1<sup>+</sup>", "next window"), ("K", "installed capacities")],
    [("rrm", '# commit P1 (and, in the last window, P2 as well): its net emissions enter', "commit P1, hand the bank on"), ("rrm", 'def iterate_window(', "iterate_window"), ("rrm", 'def window_overlay(self, years: tuple[int, ...], seed: Path) -> Path:', "window_overlay (brownfield)")]))
add("""<div class="fig"><svg viewBox="0 0 640 200" width="100%" role="img" aria-label="Rolling windows">
<g font-family="Segoe UI, Arial" font-size="11" fill="#1b1f24">
<text x="10" y="18" font-weight="600">Perfect foresight</text>
<rect x="110" y="8" width="520" height="18" fill="#e8eef5" stroke="#1f4e79"/><text x="370" y="21" text-anchor="middle">one LP 2025–2060, MSR loop around it</text>
<g font-size="10" fill="#5b6470">
<text x="125" y="48">2025</text><text x="190" y="48">2030</text><text x="255" y="48">2035</text><text x="320" y="48">2040</text><text x="385" y="48">2045</text><text x="450" y="48">2050</text><text x="515" y="48">2055</text><text x="580" y="48">2060</text></g>
<text x="10" y="72" font-weight="600">Rolling</text>
<rect x="110" y="60" width="130" height="18" fill="#e8eef5" stroke="#1f4e79"/><text x="142" y="73" text-anchor="middle">2025</text><text x="207" y="73" text-anchor="middle">2030</text><text x="248" y="73">window 1</text>
<rect x="175" y="86" width="130" height="18" fill="#e8eef5" stroke="#1f4e79"/><text x="207" y="99" text-anchor="middle">2030</text><text x="272" y="99" text-anchor="middle">2035</text><text x="313" y="99">window 2</text>
<rect x="240" y="112" width="130" height="18" fill="#e8eef5" stroke="#1f4e79"/><text x="272" y="125" text-anchor="middle">2035</text><text x="337" y="125" text-anchor="middle">2040</text><text x="378" y="125">window 3</text>
<text x="440" y="125" fill="#5b6470">…</text>
<rect x="500" y="138" width="130" height="18" fill="#e8eef5" stroke="#1f4e79"/><text x="532" y="151" text-anchor="middle">2055</text><text x="597" y="151" text-anchor="middle">2060</text><text x="490" y="151" text-anchor="end">last window</text>
<rect x="110" y="60" width="65" height="18" fill="none" stroke="#1d6b3a" stroke-width="2"/>
<rect x="175" y="86" width="65" height="18" fill="none" stroke="#1d6b3a" stroke-width="2"/>
<rect x="240" y="112" width="65" height="18" fill="none" stroke="#1d6b3a" stroke-width="2"/>
<rect x="110" y="172" width="14" height="10" fill="none" stroke="#1d6b3a" stroke-width="2"/><text x="130" y="181" font-size="10">first model year: committed after convergence (capacities, bank, annual demand); MSR loop around each window</text>
</g></svg>
<div class="tcap">Figure A2. Perfect and myopic foresight.</div></div>""")

# ---- h fuel mandates
add('<h3 class="pb">h. Transport fuel mandates (option)</h3>')
add("""<p>With --fuel-mandates (run suffix _fm) the minimum shares of ReFuelEU Aviation (Regulation (EU) 2023/2405, Annex I) and FuelEU Maritime (Regulation (EU) 2023/1805, Art. 4(2)) enter the optimisation as constraints per model year. The option is off by default. The constraints act in multi-period solves only (rolling windows and perfect foresight); the single-year 2025 seed (A.19) has none. Both mandates are book-and-claim on the EU-wide fuel pools: the compliant fuel is counted against the total, not traced to the plane or ship that uses it. <b>Our change:</b> PyPSA-Eur has no such mandates; aviation and shipping fuels are chosen on cost alone.</p>""")
add(eq("Mandate shares per model year",
    [v("share<sub>t</sub>") + " = (1/|<i>Y<sub>t</sub></i>|) Σ<sub>t2∈Y<sub>t</sub></sub> " + v("share(t2)") + ", &nbsp; " + v("share") + " ∈ {" + v("saf, synthetic, cut") + "}, &nbsp; " + v("share(t2)") + " = value of the last listed year ≤ t2 (0 before the first)",
     v("saf(t2)") + " = 2 % (2025), 6 % (2030), 20 % (2035), 34 % (2040), 42 % (2045), 70 % (2050 and later)",
     v("synthetic(t2)") + " = 1.2 % (2030–2031), 2 % (2032–2034), 5 % (2035), 10 % (2040), 15 % (2045), 35 % (2050 and later)",
     v("cut(t2)") + " = 2 % (2025), 6 % (2030), 14.5 % (2035), 31 % (2040), 62 % (2045), 80 % (2050 and later)",
     v("shipping<sub>t</sub>") + " = " + v("cut<sub>t</sub>") + " · " + v("κ<sup>ship</sup>") + ", &nbsp; " + v("κ<sup>ship</sup>") + " = 87.0 / 125.5 = 0.693"],
    "Turns the legal shares, which step up in given years, into one share per model year: a model year stands for the years Y<sub>t</sub>, so it takes the mean of their values (Table A7). The SAF share and its synthetic sub-share are those of ReFuelEU Aviation Annex I; the synthetic sub-share of 2030–2034 is the average required for 2030–2031 and 2032–2034. FuelEU Maritime limits the GHG intensity of the energy used on board against 91.16 gCO<sub>2</sub>e/MJ. The model takes the required reduction as the share of shipping energy that must be non-fossil (simplification: compliant fuels at zero GHG intensity, fossil fuels at the reference value). FuelEU covers intra-EU voyages fully and extra-EU voyages by half, as the maritime ETS, so the share is scaled by the maritime coverage share (Table A6, without the 2025 phase-in).",
    [("share(t2)", "legal share in calendar year t2 (–)"), ("saf", "minimum share of sustainable aviation fuel (SAF) in aviation kerosene, ReFuelEU Aviation (REFUELEU_SAF; –)"), ("synthetic", "minimum share of synthetic aviation fuel, part of the SAF share (REFUELEU_SYNTHETIC; –)"), ("cut", "GHG intensity reduction of FuelEU Maritime (FUELEU_GHG_CUT; –)"), ("shipping<sub>t</sub>", "required non-fossil share of all shipping energy of model year t (–)"), ("κ<sup>ship</sup>", "maritime coverage share (MARITIME_ETS_COVERAGE; –)"), ("GHG", "greenhouse gas")],
    [("rrm", 'REFUELEU_SAF = {2025: 0.02, 2030: 0.06, 2035: 0.20, 2040: 0.34, 2045: 0.42, 2050: 0.70}', "REFUELEU_SAF"), ("rrm", 'REFUELEU_SYNTHETIC = {', "REFUELEU_SYNTHETIC"), ("rrm", 'FUELEU_GHG_CUT = {', "FUELEU_GHG_CUT"), ("rrm", 'def fuel_mandates(horizons: list[int]) -> dict[str, dict[str, float]]:', "fuel_mandates"), ("rrm", 'rr.env["TRANSPORT_FUEL_MANDATES"] = json.dumps(fuel_mandates(rr.horizons))', "TRANSPORT_FUEL_MANDATES (apply_policy_options)"), ("ewf", 'MARITIME_ETS_COVERAGE = 87.0 / 125.5', "MARITIME_ETS_COVERAGE")]))
add(table("Table A7. Mandate shares per model year (A.36), in %.", ["Model year t", "Y<sub>t</sub>", "saf<sub>t</sub>", "synthetic<sub>t</sub>", "cut<sub>t</sub>", "shipping<sub>t</sub>"], [
    ["2025", "2026–2027", "2.0", "0", "2.0", "1.39"],
    ["2030", "2028–2032", "4.4", "0.88", "4.4", "3.05"],
    ["2035", "2033–2037", "14.4", "3.8", "11.1", "7.69"],
    ["2040", "2038–2042", "28.4", "8.0", "24.4", "16.91"],
    ["2045", "2043–2047", "38.8", "13.0", "49.6", "34.38"],
    ["2050", "2048–2052", "58.8", "27.0", "72.8", "50.47"],
    ["2055, 2060", "2053–2062", "70.0", "35.0", "80.0", "55.46"],
]))
add(eq("ReFuelEU Aviation",
    [v("bio_kero<sub>t</sub>") + " + " + v("FtClaimAviation<sub>t</sub>") + " ≥ " + v("saf<sub>t</sub>") + " · " + v("kerosene<sub>t</sub>") + " &nbsp;&nbsp; ∀ t",
     v("FtClaimAviation<sub>t</sub>") + " ≥ " + v("synthetic<sub>t</sub>") + " · " + v("kerosene<sub>t</sub>") + " &nbsp;&nbsp; ∀ t",
     v("kerosene<sub>t</sub>") + " = Σ<sub>τ∈T<sub>t</sub></sub> " + v("w<sub>τ</sub>") + " Σ<sub>l: kerosene for aviation</sub> " + v("Link-p<sub>τ,l</sub>") + ", &nbsp; " + v("bio_kero<sub>t</sub>") + " = Σ<sub>τ∈T<sub>t</sub></sub> " + v("w<sub>τ</sub>") + " Σ<sub>l: bio kerosene for aviation</sub> " + v("Link-p<sub>τ,l</sub>")],
    "Sustainable aviation fuel, biogenic kerosene plus synthetic Fischer-Tropsch fuel, must reach the SAF share of the kerosene used for aviation, and synthetic fuel alone its sub-share. The mandate covers all fuel taken on at EU airports, so the share applies to all aviation kerosene, not only to the ETS-covered intra-EEA part. Simplifications: the mandate applies in every modelled country (NO, CH and GB included); all Fischer-Tropsch output counts as synthetic fuel, whatever the origin of its CO<sub>2</sub>; the claims are independent of the e-fuel zero-rating in the ETS (A.9).",
    [("kerosene<sub>t</sub>", "kerosene used for aviation in the representative year of t, fossil, biogenic and synthetic (MWh)"), ("bio_kero<sub>t</sub>", "biogenic oil moved to aviation by the zero-rating links \"bio kerosene for aviation\" (MWh)"), ("FtClaimAviation<sub>t</sub>", "Fischer-Tropsch fuel claimed for aviation, LP variable FtClaimAviation-t (MWh)"), ("saf<sub>t</sub>, synthetic<sub>t</sub>", "mandate shares (A.36; –)"), ("SAF", "sustainable aviation fuel")],
    [("cef", 'def _transport_fuel_mandates(n):', "_transport_fuel_mandates"), ("cef", 'mandates = json.loads(os.environ.get("TRANSPORT_FUEL_MANDATES", "{}"))', "TRANSPORT_FUEL_MANDATES"), ("cef", 'n.model.add_constraints(lhs >= 0, name=f"SafMandate-{period}")', "SafMandate-t"), ("cef", 'n.model.add_constraints(lhs >= 0, name=f"SafMandate-{period}") >> n.model.add_constraints(', "SyntheticMandate-t")]))
add(eq("FuelEU Maritime and Fischer-Tropsch claims",
    [v("bio_ship<sub>t</sub>") + " + " + v("FtClaimShipping<sub>t</sub>") + " + " + v("ammonia<sub>t</sub>") + " + " + v("methanol<sub>t</sub>") + " ≥ " + v("shipping<sub>t</sub>") + " · (" + v("oil<sub>t</sub>") + " + " + v("LNG<sub>t</sub>") + " + " + v("ammonia<sub>t</sub>") + " + " + v("methanol<sub>t</sub>") + ") &nbsp;&nbsp; ∀ t",
     v("FtClaimAviation<sub>t</sub>") + " + " + v("FtClaimShipping<sub>t</sub>") + " ≤ " + v("FT<sub>t</sub>") + " = Σ<sub>τ∈T<sub>t</sub></sub> " + v("w<sub>τ</sub>") + " Σ<sub>l: Fischer-Tropsch</sub> " + v("Link-p<sub>τ,l</sub> η<sub>l</sub>") + " &nbsp;&nbsp; ∀ t"],
    "Non-fossil energy, biogenic shipping oil, claimed Fischer-Tropsch fuel and the fuel of ammonia and methanol ships, must reach the required share of the fuel used by ships (A.36). Simplifications: ammonia and methanol count as compliant whatever their origin, LNG counts as fossil, and the mandate applies in every modelled country. The two Fischer-Tropsch claims together are at most the Fischer-Tropsch output of the model year, so no synthetic fuel counts for both mandates.",
    [("oil<sub>t</sub>, LNG<sub>t</sub>, ammonia<sub>t</sub>, methanol<sub>t</sub>", "fuel used by the links \"shipping oil\" (fossil, biogenic and synthetic), \"shipping LNG\", \"shipping ammonia\", \"shipping methanol\", weighted sum over T<sub>t</sub> (MWh)"), ("bio_ship<sub>t</sub>", "biogenic oil moved to shipping by the zero-rating links \"bio shipping oil\" (MWh)"), ("FtClaimShipping<sub>t</sub>", "Fischer-Tropsch fuel claimed for shipping, LP variable FtClaimShipping-t (MWh)"), ("FT<sub>t</sub>", "Fischer-Tropsch fuel output (MWh)"), ("η<sub>l</sub>", "efficiency of Fischer-Tropsch link l (MWh fuel/MWh input)"), ("LNG", "liquefied natural gas")],
    [("cef", 'n.model.add_constraints(lhs >= 0, name=f"ShippingMandate-{period}")', "ShippingMandate-t"), ("cef", 'x_av = n.model.add_variables(lower=0, name=f"FtClaimAviation-{period}") >> n.model.add_constraints(', "FtClaims-t"), ("rrm", 'conv += "_fm" if self.fuel_mandates else ""', "run suffix _fm")]))

# ---- C status
add('<h3 class="pb">i. ETS review proposal (option)</h3>')
add("""<p>With --ets-review (run suffix _rvg) the drivers apply the European Commission's proposal COM(2026) 616 of 17 July 2026 for the ETS 1 after 2030 (amending Directive 2003/87/EC and Decision (EU) 2015/1814; <a href="https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:52026PC0616">EUR-Lex</a>), the source for these rules except the invalidation and the lower start of the bank (Table A8). The option is off by default. Table A8 lists what changes against current law; everything else stays as in sections e–g.</p>""")
add(table("Table A8. Rules under --ets-review.", ["Item", "Current law (default)", "--ets-review", "Basis"], [
    ["Linear reduction factor (A.20)", "4.4 % of R = 2044.75 Mt (89.97 Mt/yr) from 2028; cap 829.37 Mt in 2030, 379.53 in 2035, 0 from 2040", "3.7 % in 2031–2035, 1.7 % from 2036, of the same reference R: −75.66, then −34.76 Mt/yr; cap 829.4 Mt in 2030 (as current law), 451.1 in 2035, 277.3 in 2040, 103.5 in 2045, 0 from 2048", "Art. 9; the fallback to 2.7 % from 2036 without international credits (Art. 9b(4)) is not modelled"],
    ["Aviation cap (A.20)", "−1.330 Mt/yr, scaled by 4.4/4.3 from 2028", "−1.330 Mt/yr scaled by LRF / 4.3 % from 2031", "assumption"],
    ["Carbon removals", "credit from 2040, cap 50 → 100 Mt/yr (A.7)", "250 Mt over 2031–2040 as the credit cap (A.6)–(A.7): 2 Mt in 2031 rising to 48 Mt in 2040, then to 100 Mt in 2060; credit from model year 2030; no extra supply", "Art. 9c(1),(4); after 2040 assumption. Operators' own BioCCS (e.g. the kiln biomass capture, section c) counts within the same capped credit, so it reduces the remaining volume one to one (Art. 9c(5), Art. 14(1a)); not modelled: its limit to the installation's own fossil emissions, the Commission as buyer and the cancellation of the units (Art. 9c(6)), the 10 Mt contingency (Art. 9c(2))"],
    ["MSR intake (A.23)–(A.24)", "24 % to 2030, then 12 %; band 833–1096 Mt", "12 % from 2028; band 833–946.6 Mt (upper threshold / (1 − 0.12)); from 2029 the threshold falls by 4 % a year (799.7 Mt in 2029, 510.4 Mt in 2040), also after 2040", "Art. 2(2); from 2028: detailed explanation of the proposal"],
    ["MSR release (A.25)", "100 Mt below 400 Mt", "lower threshold 400 Mt, new buffer 300 Mt: release = 400 − TNAC between 300 and 400 Mt, 100 Mt below 300 Mt; from 2029 thresholds, buffer and release fall by 4 % a year (2040: 245.1, 183.8 and 61.3 Mt), also after 2040", "Art. 2(2)–(3): \"From 2029, ... shall decrease annually by 4 %, rounded to the nearest million, as specified in the Annex\", with no end year; the Annex table runs 2028–2040, so the decline after 2040 is our reading of the text (assumption). The model does not round to whole millions (difference below 0.5 Mt)"],
    ["Invalidation (A.26)", "MSR holdings above 400 Mt", "above 700 Mt from the end of 2026; the threshold falls by 4 % a year from 2029 (1 January 2029: 672 Mt, 2040: 429 Mt), also after 2040", "not in COM(2026) 616: COM(2026) 153 as adopted (<a href=\"https://data.consilium.europa.eu/doc/document/PE-67-2026-REV-1/en/pdf\">PE-CONS 67/1/26 REV 1</a>), from its entry into force, assumed before the invalidation of 1 January 2027, which is counted in 2026. The decision fixes 700 Mt; its recital 4 asks the ETS review for an annual decrease without a rate. The 4 % from 2029 are an assumption, as for the other MSR parameters"],
    ["Start TNAC (A.29)", "published TNAC end of 2025", "published TNAC minus 173 Mt (net aviation demand 2012–2023); the MSR decisions of 2026 and 2027 still use the published TNAC (the bank plus 173 Mt), from 2028 the bank itself", "MSR decisions: Art. 2(1); 173 Mt and 2028: detailed explanation of the proposal. The lower bank of the companies is our own assumption, not in the proposal: airlines have surrendered these allowances, so they are no longer in circulation"],
], ["16%", "20%", "34%", "30%"]))

add("<h2>B. Status in the current runs</h2>")
add('<p>Setting of the current runs: 28 countries, one node each (EU27 without CY and MT, plus NO, CH and GB); GB linked to the EU ETS with its 2025 bank (--uk-linked); aviation and maritime in the ETS, with the EU aviation allowances in the pool (--ets-transport); refining and oil and gas production in the model (config/config.fuelsupply.yaml); e-fuel zero-rating (--efuel-zero-rating); fossil CCU charge (always on); Effort Sharing cap (--non-ets-policy); social discount rate ρ = 5 % (costs.social_discountrate 0.05 by a configuration overlay; PyPSA-Eur default 2 %), which sets the period weights W<sub>t</sub> (A.1) and the rise of the ETS price while the bank links model years (A.16); annuities of investments keep the technology discount rate (7 % where the technology data give none, costs.fill_values; 4 % for decentral heating and rooftop solar in the technology data). Industry early retirement (INDUSTRY_EARLY_RETIREMENT=2025) and the industry transition limit (INDUSTRY_TRANSITION_LIMIT=1). No transport fuel mandates (--fuel-mandates off). Annual allowance demand by midpoint interpolation (A.30) in both drivers. Rolling windows converge on the gap rule with the secant step, or are accepted on a look-ahead swing; perfect foresight uses the same gap test in every model year. The port to the current PyPSA-Eur master (industry and heat below) is not yet in a completed 730-segment run.</p>')
add("""<h4>Industry and heat</h4>
<p>Industry and heat are those of the current PyPSA-Eur master (config/config.ets_eur28.yaml): endogenous steel and cement (sector.endogenous_sectors), process heat above 100 °C in the bands heat100-200, heat200-500 and heat500+ (sector.industry_heat), the waste chain, and the endogenous choice of shipping fuels among oil, methanol and LNG (sector.shipping_endogenous). Heat below 100 °C stays with the low-temperature heat of PyPSA-Eur. Existing steel, cement, ammonia and methanol plants are in the base year (existing_capacities.industry_plants). <b>Our additions:</b></p>
<ul>
<li>Steam crackers for high-value chemicals (sector.endo_industry): naphtha steam crackers per node with the existing plants of the base year, and electric steam crackers. The existing units (Neuwirth et al. 2024, Supplementary Data 2) are grouped per node by the year of their last modernisation, like the other existing industry plants (existing_capacities.grouping_years_industry): a unit older than its lifetime counts as reinvested at the end of each lifetime, one of unknown age as half way through it (assumption); minimum part load 0.3 (sector.min_part_load_hvc). The furnace CO<sub>2</sub> of the naphtha crackers is ETS-covered (\"HVC process emissions\", vented or captured); the electric crackers pass the fuel gas to the gas bus. The carbon of the products leaves as plastic waste through the waste chain, outside the ETS.</li>
<li>Biomass CO<sub>2</sub> of cement kilns on its own bus, its capture a removal (section c, A.6).</li>
<li>Process emissions of ferroalloys from the national inventories, 3.7 Mt/yr in 2024, ETS-covered (section c); lime and the other chemical processes are already in the cement and HVC process emissions.</li>
<li>Industry inputs: GB industrial final energy after 2019 is the Eurostat 2019 value scaled with the growth of the matching sectors in DUKES 2026 table 1.1 (DESNZ), because Eurostat has no UK data after 2019; today's agriculture and road electricity are taken out of the base electricity load, as PyPSA-Eur adds them as loads of their own; industrial biogas (JRC-IDEES \"Biogases\") counts as gas demand, not solid biomass (industry.biogas_as_gas, config/config.bf2025.yaml).</li>
<li>Existing process heat plants in the base year (A.19).</li>
<li>Hydrogen process heat (our change): hydrogen boilers and firing cost 1.3 times the capital cost of the gas technology and the same running cost (Ricardo-AEA 2012, cited in TNO 2020, Technology factsheet H2 industrial boiler; sector.industry_heat.hydrogen_capital_cost_factor 1.3, hydrogen_vom_factor 1.0); PyPSA-Eur has 10 times both as a placeholder, as the technology data give no hydrogen firing costs.</li>
<li>Shipping fleet (sector.shipping_fleet, on in config/config.ets_eur28.yaml): PyPSA-Eur's endogenous choice lets the cheapest fuel take the whole shipping demand in any year, without ships. Here oil keeps PyPSA-Eur's link and may be burnt in any ship; it has no minimum load and covers the rest of the shipping demand (our change: PyPSA-Eur runs every listed fuel at constant output). Methanol and LNG ships pay the extra investment over the diesel container ship per MW of fuel: methanol the difference of the technology data ("Container, methanol" minus "Container, diesel"), LNG 16 % of the diesel ship (a 15,000 TEU LNG newbuild at 174 against 150 million USD on fuel oil: Maersk Mc-Kinney Moller Center for Zero Carbon Shipping 2022, Preparing container vessels for conversion to green fuels, section 2.2.1); one ship uses the diesel ship's fuel per km over 180,000 km/yr (assumption). The ships live as long as the diesel container ship of the technology data (31–33 years, by build year; sector.shipping_fleet.lifetime empty). The new ships of each fuel, and the new methanol and LNG ships of a node and build year together (ShippingRenewal), serve at most 1/lifetime of the shipping demand per year times the years since the previous model year (fleet renewal; assumption; sector.shipping_fleet.newbuild_share_per_year empty). The ships supply the shipping demand directly and run at constant output until they retire, so a ship once built stays in use and burns only its own fuel. In the base year no new ones are built; today's LNG ships, built 2020, serve 11 % of the demand (A.19). Not yet in a completed run.</li>
<li>Early retirement (INDUSTRY_EARLY_RETIREMENT=&lt;first year&gt;): in multi-period solves the minimum load of an industrial plant applies only in its build period (plants older than the first year count as built then), so later it can stop running. Always for the process heat plants, with the option also for BOF, EAF, DRI, gas DRI, H2 DRI, cement kiln, the steam crackers, Haber-Bosch, SMR, SMR CC, grey methanol and methanolisation. The fixed costs are sunk, so retiring saves only the operating costs.</li>
<li>Industry transition limit (INDUSTRY_TRANSITION_LIMIT=1, or &lt;share&gt;[,&lt;share 2030&gt;]): per sector, the low-carbon routes built in a model year may serve at most 25 % of the sector's demand of that model year, 10 % in 2030 (assumption: a sector takes at least 20 years, about one reinvestment cycle of large plants; few first-of-a-kind plants by 2030). Sectors: steel, cement, HVC, hydrogen (H2 for industry plus the H2 of the ammonia demand), gas and solid biomass for industry, and each heat band. A capture unit counts with the product whose emissions it captures. Only the fossil capture of the kiln (\"cement emission CC\") counts; the biogenic capture is bounded by it (section c). Multi-period solves from 2030; conventional plants and electrolysis are not limited. With INDUSTRY_TRANSITION_PROCESS_CC=1 (option, off by default) the capture of the other process emissions (\"process emissions CC\", \"ferroalloys process emissions CC\") is limited too: each emission stream is a sector of its own, a unit counts with the CO<sub>2</sub> entering it (1 t per t CO<sub>2</sub>), and the sector size is the stream's mean emissions in the model year (snapshot-weighted mean of its load, t CO<sub>2</sub>/h). The size counts only the process-emission loads: with methanol-to-olefins (sector.methanol.meoh_to_oa) on or sector.endo_industry.endo_hvc off, other CO<sub>2</sub> also enters the \"process emissions\" bus and is not counted (not the case in the current runs: meoh_to_oa false, endo_hvc true). Without the option these units are not limited.</li>
</ul>""" + code([("sn", 'def allow_industry_retirement(n: pypsa.Network) -> None:', "allow_industry_retirement"), ("sn", 'INDUSTRY_RETIREMENT_CARRIERS = [', "INDUSTRY_RETIREMENT_CARRIERS"), ("sn", 'INDUSTRY_TRANSITION_SHARES = (0.25, 0.10)', "transition shares"), ("sn", 'INDUSTRY_TRANSITION_ROUTES = {', "INDUSTRY_TRANSITION_ROUTES"), ("sn", 'PROCESS_CC_ROUTES = {', "PROCESS_CC_ROUTES"), ("sn", 'def industry_transition_routes() -> dict[str, tuple[str, str, str | None]]:', "industry_transition_routes"), ("sn", 'def add_industry_transition_limit(n: pypsa.Network) -> None:', "add_industry_transition_limit"), ("aeb", 'def add_existing_crackers(', "existing crackers"), ("aeb", 'def group_existing_crackers(', "grouped by build year"), ("psn", 'p_min_pu=0 if fleet else 1,', "oil shipping without minimum load (fleet)"), ("psn", 'def add_shipping_fleet(', "add_shipping_fleet"), ("psn", 'lifetime = cf["lifetime"] or reference["lifetime"]', "ship lifetime and fleet renewal"), ("sn", 'def add_shipping_renewal_limit(n: pypsa.Network) -> None:', "joint fleet renewal limit"), ("psn", 'def add_existing_shipping_fleet(n: pypsa.Network, cf: dict) -> None:', "add_existing_shipping_fleet (base year)")]))
add(table("Table B1. Active equations.", ["Equations", "Status", "Note"], [
    ["(A.1) objective", '<span class="on">active</span>', "PyPSA objective, period weights W<sub>t</sub> from PF_PERIOD_YEARS"],
    ["(A.2)–(A.3), Table A6 scope", '<span class="on">active</span>', "all 28 countries in the pool: EU-level links fully covered; GB maritime with half of the UK international voyages from 2028 (κ = 0.486): in the code since 2026-12-27, not yet in a completed run"],
    ["(A.4)–(A.5) emissions", '<span class="on">active</span>', ""],
    ["(A.6)–(A.8) removal credit", '<span class="on">active from 2040</span>', "cap 50 → 100 Mt/yr × 1.067 (current law); with --ets-review from 2030, cap 2 → 48 Mt/yr in 2031–2040 (250 Mt), then → 100 in 2060, × 1.067; includes the capture of the kiln biomass CO<sub>2</sub>"],
    ["(A.9)–(A.10) e-fuel zero-rating", '<span class="on">active</span>', ""],
    ["(A.11)–(A.12) fossil CCU charge", '<span class="on">active</span>', "in every solve with an ETS cap (no option)"],
    ["(A.13)–(A.16) demand, supply, bank, price", '<span class="on">active</span>', ""],
    ["(A.17) Effort Sharing cap", '<span class="on">active</span>', "zero in 2050 (default); ESR_NO_REMOVALS=1 in the current runs (run suffix _esrnr); 2025 seed level 1132.4 Mt → caps 849/637/425/212/0 Mt/yr in 2030/35/40/45/50+ (730 segments); both under review"],
    ["(A.18) outside caps", '<span class="off">empty</span>', "GB and CH in the pool; no removal credit"],
    ["(A.19) seed cap", '<span class="on">2025 only</span>', "1324.9 Mt binds, 42.5 EUR/t"],
    ["(A.20)–(A.29) MSR", '<span class="on">active</span>', "release over 12 months; aviation cap in the pool; UK bank in the start TNAC; the EU MSR decides on the EU TNAC and the UK reserve mirrors it (A.23, A.27, A.29): in the code since 2026-12-24, not yet in a completed run; UK cap from the linking agreement (A.21: ceiling 2028–2030, 6.7 % of the EU caps from 2031): in the code since 2026-12-27, not yet in a completed run"],
    ["(A.30)–(A.35) coupling, myopia", '<span class="on">active</span>', "annual demand through the model-year midpoints (A.30); two-model-year windows; gap rule 50 Mt in every model year of the window with the secant step, or look-ahead swing"],
    ["(A.36)–(A.38) transport fuel mandates", '<span class="off">off</span>', "option --fuel-mandates (run suffix _fm); test runs only"],
]))

# ---- D running
add('<h2 class="pb">C. Running the model</h2>')
add("""<p>Both drivers build the shared resources of the base configuration, solve the 2025 seed (A.19) and then run the MSR loop; they keep their state after each iteration and continue from it when started again. The run name is the base name plus suffixes for the options, so runs with different options never share results.</p>
<pre class="snip">export INDUSTRY_EARLY_RETIREMENT=2025 INDUSTRY_TRANSITION_LIMIT=1 ESR_NO_REMOVALS=1
pixi run python scripts/run_rolling_msr.py \\
    --configfile config/config.ets_eur28.yaml config/config.ppm091.yaml config/config.bf2025.yaml \\
                 config/config.fuelsupply.yaml \\
    --ets-transport --non-ets-policy --uk-linked --efuel-zero-rating --tag _er_esrnr_itl
# perfect foresight
pixi run python cluster/run_perfect_msr_2060.py --configfile (as above) \\
    --ets-transport --non-ets-policy --uk-linked --efuel-zero-rating --tag _er_esrnr_itl \\
    --initial-guess rolling:results/&lt;rolling run&gt;/rolling_msr_summary.json</pre>""")
add(table("Table C1. Options of the drivers (rolling: scripts/run_rolling_msr.py; perfect foresight: cluster/run_perfect_msr_2060.py).", ["Option", "Effect", "Driver"], [
    ["--ets-transport", "aviation (intra-EEA) and maritime in the EU ETS with their coverage shares (Table A6); EU aviation allowances in the pool cap (A.21). Required: the cap is in real units and needs the whole ETS scope", "both"],
    ["--uk-linked", "GB in the EU ETS pool over the whole horizon, with its 2025 bank (A.21, A.29); with --ets-transport the UK cap follows the linking agreement (A.21) and GB maritime covers half of the UK international voyages from 2028 (Table A6); the EU MSR decides without the UK part, and a UK reserve mirrors it from 2028 (A.27); removal credit cap × 1.067 (A.7)", "both"],
    ["--non-ets-policy", "Effort Sharing cap (A.17) and the caps of carbon markets outside the pool (A.18)", "both"],
    ["--efuel-zero-rating", "zero-rating of e-fuels made from CO<sub>2</sub> of DAC, of biogenic capture or of fossil capture charged at its source (A.9)–(A.10); biomethane zero-rated as well unless env ETS_BIOMETHANE_ZERO_RATING=0; run suffix _ef_bm_fc (_ef_fc without biomethane). The fossil CCU charge (A.11)–(A.12) is on in every run and has no option", "both"],
    ["--gap-tol", "tolerance of the convergence test in Mt, default 50 (A.33); run suffix _gt&lt;tol&gt;swr (rolling), _gt&lt;tol&gt; (perfect foresight)", "both"],
    ["--interpolation {midpoint, line}", "annual allowance demand from the model-year means (A.30): midpoint (the default of both drivers, rolling and perfect foresight; line through the model-year midpoints, each model year rescaled to its mean; run suffix _im) or line (the earlier method, kept as an option; run names without _im)", "both"],
    ["--ets-review", "cap, MSR and carbon-removal rules of the Commission's proposal COM(2026) 616 (section i, Table A8); off by default; run suffix _rvg. Suffixes of earlier rules: _rvf, invalidation threshold fixed at 700 Mt; _rve, also the bank at the published TNAC (_rvd: also the bank 173 Mt lower from the start; _rvc: 173 Mt taken from the TNAC already for the 2026 decision, 100 Mt minimum intake; _rv: also the 250 Mt as extra supply)", "both"],
    ["--fuel-mandates", "ReFuelEU Aviation and FuelEU Maritime fuel mandates in every multi-period solve (A.36)–(A.38); off by default; run suffix _fm", "both"],
    ["--investment-booster", "Industrial Decarbonisation Bank, phase 1, Investment Booster (COM(2026) 616 Art. 10cc(1)): 400 Mt from reserves outside the cap as extra supply (A.21), paid as a uniform premium per tonne of CO<sub>2</sub> avoided by new industrial plants over 10 years (scripts/industrial_bank.py). Default rule handout (run suffix _ib_ho): the premium is paid in allowances (Art. 10cd(6)), each year premium × tonnes avoided / ETS price of the model year, in 2028–2037 for the plants built in model year 2030 (10 years, Art. 10cd(5)); the premium is iterated until these allowances sum to 400 Mt. One uniform premium stands in for the fixed premium given first come, first served until the 400 Mt are used (Art. 10cd(1); assumption). The ETS price is that of the model year, not the auction average of the legal text (assumption). In rolling runs a model year not yet solved continues the tonnes and price of the last solved one, and a later window pays its years again. Paid only to plants in EU27 and NO (Art. 10cd(1): projects within the Union; Norway applies the Directive through the EEA Agreement); GB and CH plants get nothing (all rules). Eligible routes: see scripts/solve_network.py (INDUSTRIAL_BANK_CARRIERS); electrolysis is credited against SMR hydrogen (Commission, Industrial Decarbonisation Bank discussion paper of 20 October 2026, Annex A row 7); routes that Annex A excludes or leaves under consideration stay eligible for now (assumption, under review). Existing plants on the supported routes get the same premium in the objective, unpaid, so that replacing them earns nothing (perfect foresight: the 2025 plants only). Hydrogen used in a supported route (DRI, process heat, methanol) is charged with the emissions of SMR hydrogen, whatever its source: clean hydrogen earns them back where it is made. Ammonia is not charged, because its conventional route uses SMR hydrogen as well (assumption). Off by default", "both"],
    ["--industrial-bank-ccfds", "phase 2 (Art. 10cc(2)): 400 Mt within the cap in 2031–2040, same premium per build period instead of contracts for difference; off by default; run suffix _ccfd", "both"],
    ["--industrial-bank-rule {handout, budget, allowance}", "handout: default with --investment-booster alone (see above; run suffix _ho), not allowed with --industrial-bank-ccfds; budget: default otherwise, the premium is iterated until premium × tonnes over the contract equals the allowances × ETS price of the build model year, booster supply 133.3 Mt/yr in 2028–2030 (no suffix); allowance: one allowance per tonne avoided, tonnes capped at the allowances, booster supply as under budget (run suffix _al)", "both"],
    ["--industrial-bank-baseline &lt;json&gt;", "pays only the tonnes above the same scenario without the bank (additionality). The file holds that run's avoided emissions per build model year, route and model year (python scripts/industrial_bank.py). They are netted within a product group, so a switch between supported routes of one product is not additional. Product groups: steel (with its DRI fuels), hydrogen, HVC, each process heat band, every other route by itself; run suffix _add", "both"],
    ["--industrial-bank-premium-by-group", "a premium per product group instead of one for all: each group gets the lowest premium at which its additional plants are built. The window that commits the plants is first solved at uniform premiums from 25 to 200 EUR/t in steps of 25, then twice at premiums in between. The 400 Mt go first to the steps with the fewest allowances per additional tonne (assumption; the proposal is first come, first served). The last step may be paid for part of its tonnes only. Groups without additional tonnes get no premium. Needs the handout rule and --industrial-bank-baseline; off by default; run suffix _pg", "both"],
    ["--industrial-bank-hold-baseline", "holding premium: the booster's extra allowances lower the ETS price, so a group without a premium can lose plants of the baseline. Such a group gets the lowest premium that keeps them (to within 6.25 EUR/t). It is paid on the baseline tonnes too and competes for the same 400 Mt (assumption). Needs --industrial-bank-premium-by-group; off by default; run suffix _hb", "both"],
    ["--industrial-bank-wacc-cut &lt;x&gt;", "supported plants financed x percentage points below the WACC of the cost data over their lifetime (test assumption); with a premium per product group only the plants of groups that get one; run suffix _wc&lt;x&gt;", "both"],
    ["--start-2030", "no 2025 model year: the horizon starts in 2030 (rolling: first window 2030–2035) on the 2025 fleet of the seed. The ETS emissions of 2026–2027 are an input: the reported emissions of 2025 (EU ETS 1163 Mt, COM(2026) 596, Section 3.1.1; with GB linked UK ETS 71.1 Mt installations and 8.6 Mt aviation, DESNZ, Report on the functioning of the UK carbon market for 2025, Section 7.2), falling by 2 % a year. This is the fall of the EU ETS emissions from 2024 to 2025 (COM(2026) 596); its continuation, also for the UK, is an assumption. UK maritime and the Swiss installations count at their caps (assumption). The MSR simulation turns these emissions into the bank at the end of 2027. Needs --ets-transport; not with the three options below; off by default; run suffix _st30", "both"],
    ["--fixed-price-2025 &lt;EUR/t&gt;", "the net ETS emissions of model year 2025 pay this fixed allowance price instead of entering the bank balance (A.15). The bank starts after 2025 from the TNAC of the MSR, which is iterated with the supply (A.33). 73.43 EUR/t is the average auction price of 2025 (COM(2026) 596). Off by default; run suffix _p25x&lt;price&gt;", "rolling"],
    ["--first-window-periods &lt;n&gt;", "model years solved together in the first window, default 2 (section g.2); only the first is committed; run suffix _fw&lt;n&gt;", "rolling"],
    ["--observed-power-2025 &lt;percent&gt;", "electricity from coal, lignite and gas (CHP included) per country in model year 2025 within this range of the net generation observed in 2025 (Eurostat nrg_cb_pem; coal split into hard coal and lignite with nrg_bal_peh), at least ± 0.5 TWh/yr. Output outside the range costs 300 EUR/MWh, so the solve stays feasible (both assumptions). No range for CH, GB and NO (no Eurostat data). The allowance price stays a result. Off by default; run suffix _pw&lt;percent&gt;", "rolling"],
    ["--warm-start &lt;suffix&gt;", "the converged supply of run &lt;base&gt;_&lt;suffix&gt; (base = run.name of the configuration) as the first guess per window (e.g. a coarser temporal resolution first)", "rolling"],
    ["--resume-from &lt;suffix&gt; --resume-windows &lt;n&gt;", "take over the first n committed windows of run &lt;base&gt;_&lt;suffix&gt; and continue with this run's options; both runs must start from the same bank (A.29)", "rolling"],
    ["--initial-guess", "first supply guess: cap, rolling:&lt;summary json&gt; or pf:&lt;state json&gt; (another perfect-foresight run, e.g. coarser; also gives the first industrial bank premiums)", "perfect foresight"],
    ["--skip-final", "no final solve at the tighter barrier tolerance (iterations: Gurobi BarConvTol 1e-4; final solve with the converged supply: 1e-5). All perfect-foresight solves use Gurobi's homogeneous barrier (BarHomogeneous=1), because the default barrier stalls with numerical trouble once the MSR cuts the late-period supply to almost zero", "perfect foresight"],
    ["--gurobi PARAM=VALUE", "further Gurobi parameter, repeatable; BarHomogeneous=0 switches the homogeneous barrier off", "perfect foresight"],
    ["(no option) load shedding", "unless the configuration enables load shedding itself, every solve (2025 seed, rolling windows, perfect foresight) allows it at 10,000 EUR per MWh or t for HVC, steel, the DRI reduction agent and decentral heat only (assumption); suffix _lsr of the run and its seed", "both"],
    ["--seq-limit", "CO<sub>2</sub> sequestration limit per year (JSON), overriding the configuration", "both"],
    ["--no-credit", "no removal credit (A.6)–(A.8); run suffix _nocr", "both"],
    ["env ESR_ZERO_YEAR=&lt;year&gt;", "year in which the Effort Sharing path reaches zero (A.17), default 2050; runs with 2050 carry the suffix _ez50", "both"],
    ["env ETS_CREDIT_CAP_SCALE=&lt;x&gt;", "scales the cap on the removal credit (A.7); run suffix _cs&lt;x&gt;", "both"],
    ["env ETS_NO_INVALIDATION=1", "sensitivity: the MSR invalidates no allowances (A.26); off by default; run suffix _noinv", "both"],
    ["env ETS_RULES=&lt;json&gt;", "single cap and MSR rules of a scenario, {rule: {year: value}}, each from its year on instead of the rule of current law or of --ets-review: lrf (% a year of R, A.20; acts from 2028, the caps to 2027 are published; also scales the aviation cap), msr-upper-threshold (Mt) and msr-intake-rate (% of the TNAC) (A.23; the band then ends at threshold / (1 − rate)), msr-lower-threshold and msr-release (Mt, A.25), msr-invalidation-threshold (Mt, A.26; the year is that of the 1 January invalidation, so a value for 2031 acts on the holdings at the end of 2030), removal-credit-from (year, A.6; a changed lrf does not move it). Years from 2027; a value set here has no yearly decline. Off by default; run suffix _rules&lt;hash&gt;", "both"],
    ["env ESR_NO_REMOVALS=1", "stored removals not credited to an ETS do not lower the Effort Sharing emissions (A.17); run suffix _esrnr", "both"],
    ["env INDUSTRY_EARLY_RETIREMENT=&lt;year&gt;", "minimum load of industrial plants only in their build period, plants older than &lt;year&gt; counted as built then (section B); run tag _er, to be given in --tag (the drivers stop without it). The run folder stores the values of such options in run_options.json, and the drivers stop if a started run continues with other values", "both"],
    ["env INDUSTRY_TRANSITION_LIMIT=1 or &lt;share&gt;[,&lt;share 2030&gt;]", "new low-carbon industrial routes per model year at most this share of the sector's demand, default 25 % and 10 % in 2030 (section B); run tag _itl, to be given in --tag", "both"],
    ["env INDUSTRY_TRANSITION_PROCESS_CC=1", "the capture of the other process emissions (process emissions, ferroalloys) also in the industry transition limit, each stream a sector sized by its emissions (section B); needs INDUSTRY_TRANSITION_LIMIT (the drivers stop without it); off by default; run tag _itp, to be given in --tag", "both"],
]))
add(code([("rrm", 'def reported_emissions(year: int) -> tuple[float, float]:', "--start-2030: emissions of 2026–2027"), ("rrm", 'def reported_start(seed, period: int):', "--start-2030: bank at the end of 2027"), ("cef", 'for p, price in json.loads(os.environ.get("ETS_FIXED_PRICE", "{}")).items():', "--fixed-price-2025"), ("rrm", 'def window_periods(self, y1: int, y2: int) -> tuple[int, ...]:', "--first-window-periods"), ("cef", 'def _add_observed_fossil_power(n):', "--observed-power-2025")]))

# ---- E changes
add("<h2>D. Changes in this version</h2>")
add("""<p>Version 37 (2027-01-01), compared with version 36:</p>
<ul>
<li>--ets-review (A.26, Table A8; run suffix _rvg, was _rvf): the 700 Mt invalidation threshold falls by 4 % a year from 2029 (assumption; recital 4 of the adopted decision asks for a decrease without a rate).</li>
</ul>""")
add("""<p>Version 36 (2027-01-01), compared with version 35:</p>
<ul>
<li>Table C1: run folders store the options their name does not show (run_options.json). No equations changed.</li>
</ul>""")
add("""<p>Version 35 (2026-12-31), compared with version 34:</p>
<ul>
<li>Table C1: default load shedding of all solves, suffix _lsr of the run and its seed. No equations changed.</li>
</ul>""")
add("""<p>Version 34 (2026-12-31), compared with version 33:</p>
<ul>
<li>Cancellation (A.26): MSR holdings at the end of the year, after its intake and release, counted in that year (before: holdings at the end of the previous year). ETS_RULES (Table C1): the year of msr-invalidation-threshold is that of the 1 January invalidation.</li>
<li>--ets-review (Table A8, A.23, A.29; run suffix _rvf, was _rve): the bank starts 173 Mt lower (assumption); the MSR decisions of 2026 and 2027 still use the published TNAC; 700 Mt invalidation threshold from the end of 2026.</li>
<li>Cement kilns (section c): biogenic CO<sub>2</sub> vented without capture limited by the fossil CO<sub>2</sub> vented (CementCaptureShare); highest ratio of the kiln vintages.</li>
<li>Investment Booster (Table C1): new options for a premium per product group and a holding premium; baseline netted per product group; hydrogen used in supported routes charged with SMR emissions; WACC cut only for groups that get a premium.</li>
<li>Table C1: new options --start-2030, --fixed-price-2025, --first-window-periods and --observed-power-2025; section g.2 and (A.33) adapted.</li>
<li>Code references refreshed. No equations renumbered.</li>
</ul>
<p>Version 33 (2026-12-29), compared with version 32:</p>
<ul>
<li>Removal credit, permanence (A.8): the credit is at most the CO<sub>2</sub> sequestered minus the fossil capture outside ETS1 installations.</li>
<li>Fossil CCU charge, lower bound (A.12): in model years with a removal credit at least all fossil capture plus the credit minus the CO<sub>2</sub> sequestered, otherwise at least the ETS1 fossil capture minus the CO<sub>2</sub> sequestered.</li>
<li>Effort Sharing cap (A.17) and non-ETS cap: the charge is taken off only for charged CO<sub>2</sub> burnt there and, with the zero-rating, for charged CO<sub>2</sub> backing zero-rated fuel (new variables ChargedFuel<sub>t</sub>, b<sub>t</sub>; Table A4).</li>
<li>Origin of zero-rated CO<sub>2</sub> (A.10): minus the charged CO<sub>2</sub> taken off outside the ETS.</li>
<li>Section c and B: additional process emissions from the inventories for ferroalloys only (3.7 Mt/yr); lime and the other chemical processes are already in the cement and HVC process emissions; their capture units removed from the industry transition option (Table C1).</li>
<li>Section B: ships supply the shipping demand directly at constant output, with one joint fleet renewal limit per node and build year; existing steam crackers grouped per node by build year.</li>
<li>Code references refreshed. No equations renumbered.</li>
</ul>
<p>Version 32 (2026-12-29), compared with version 31:</p>
<ul>
<li>Fossil CCU charge (A.11)–(A.12): on in every solve with an ETS cap; option --fossil-ccu-charge removed (Tables B1 and C1, run commands); --efuel-zero-rating alone gives the run suffix _ef_bm_fc.</li>
<li>Fossil CCU charge: the non-ETS part EtsFossilCcuOutside is removed; the charge is at most the ETS1 fossil capture and at least the ETS1 fossil capture plus the removal credit minus the CO<sub>2</sub> sequestered.</li>
<li>Removal credit, permanence (A.8): the credit is at most the CO<sub>2</sub> sequestered; the fossil capture term without the charge is removed.</li>
<li>Origin of zero-rated CO<sub>2</sub> (A.10): zero-rating plus removal credit at most the DAC/BECCS capture plus the charge.</li>
<li>Cap of a carbon market outside the pool (A.18): no removal credit (OutsideEtsCredit removed); Effort Sharing cap (A.17) without it.</li>
<li>Equations renumbered: the non-ETS part of the fossil CCU charge (A.12) is removed, so (A.13)–(A.39) become (A.12)–(A.38).</li>
</ul>
<p>Version 31 (2026-12-29), compared with version 30:</p>
<ul>
<li>Investment Booster (Table C1, A.22): new default rule handout (run suffix _ib_ho): the premium is paid in allowances in 2028–2037, summing to 400 Mt, and these allowances are the booster supply in the years paid (before: 133.3 Mt/yr in 2028–2030, kept for the budget and allowance rules).</li>
<li>Table C1: --industrial-bank-rule has the choices handout, budget and allowance; budget is the default with --industrial-bank-ccfds.</li>
<li>Industrial Decarbonisation Bank: only plants in EU27 and NO are paid; electrolysis is credited against SMR hydrogen.</li>
<li>(A.34): under the handout rule the bank test is that the allowances paid sum to 400 Mt.</li>
</ul>
<p>Version 30 (2026-12-29), compared with version 29:</p>
<ul>
<li>Table C1: perfect-foresight solves use Gurobi's homogeneous barrier by default (--gurobi BarHomogeneous=0 switches it off); barrier tolerances stated.</li>
</ul>
<p>Version 29 (2026-12-29), compared with version 28:</p>
<ul>
<li>Units note: the coke ovens (EU ETS activity 22, 4.9 Mt in 2024) are covered by the coal input of the BOF route; only CY, MT, IS, LI are not represented.</li>
<li>(A.20): the oil heating minimum also applies to the 2025 period of every multi-period solve, not only the seed.</li>
<li>Section B: hydrogen process heat at 1.3 times the gas capital cost and the same running cost (PyPSA-Eur placeholder: 10 times).</li>
</ul>
<p>Version 28 (2026-12-29), compared with version 27:</p>
<ul>
<li>Section B and (A.20): shipping fleet: today's LNG ships 11 % of the shipping demand (was 8 %; DNV 2026, FuelEU Maritime 2025 reporting data).</li>
<li>Section B: LNG ship premium 16 % of the diesel ship (was 25 %; Maersk Mc-Kinney Moller Center 2022).</li>
<li>Section B: ship lifetime from the technology data of the diesel container ship (31–33 years, was 25), fleet renewal 1/lifetime per year (was 4 %/yr).</li>
<li>Section B: with the shipping fleet, oil has no minimum load and covers the rest of the shipping demand.</li>
</ul>
<p>Version 27 (2026-12-29), compared with version 26:</p>
<ul>
<li>Section B and (A.20): shipping fleet (sector.shipping_fleet): methanol and LNG ships pay the investment premium over the diesel ship, new ones at most 4 %/yr fleet renewal, in use until they retire after 25 years; in 2025 only today's LNG ships (8 % of the shipping demand), the rest oil.</li>
</ul>
<p>Version 26 (2026-12-29), compared with version 25:</p>
<ul>
<li>Section B and Table C1: option INDUSTRY_TRANSITION_PROCESS_CC (run tag _itp) adds the capture of the other process emissions to the industry transition limit, sized by the emissions of each stream.</li>
</ul>
<p>Version 25 (2026-12-29), compared with version 24:</p>
<ul>
<li>EU ETS cap (A.21): the published caps 2024–2027 (COM(2026) 596 Table 1), then −4.4 % of the reference 2044.75 Mt (89.97 Mt/yr, Decision (EU) 2023/1575 recital 3) from 2028, zero from 2040; before: from the 2024 cap with −84 / −86 Mt/yr and a −27 Mt rebasing in 2026.</li>
<li>Table A8: the review factors apply to the same reference (−75.66, then −34.76 Mt/yr; before: −72.3 and −33.2 of 1954.5 Mt); review cap zero from 2048 (before: 2050).</li>
<li>Pool cap (A.22): UK cap from 2031 follows the new EU cap (50.8 Mt in 2031, 26.3 Mt in 2035).</li>
<li>Table C1: the scenario rule lrf changes the cap from 2028 on only.</li>
</ul>
<p>Version 24 (2026-12-28), compared with version 23:</p>
<ul>
<li>Section c: process emissions of lime, chemicals and ferroalloys from the national inventories (21.2 Mt/yr in 2024) added to the covered carriers, with their own paragraph.</li>
<li>(A.9): the gas of cement kilns and gas DRI counts for the gas pool through their shared emission buses (u<sub>t,b</sub>, _mixed_bus_use).</li>
<li>Section B: inventory process emissions and the restored industry inputs (GB industry from DUKES, agriculture and road electricity out of the base load, industrial biogas as gas).</li>
<li>Code links point to the branch ets_upstream.</li>
</ul>
<p>Version 23 (2026-12-28), compared with version 22:</p>
<ul>
<li>Industry and heat from the current PyPSA-Eur master: process heat bands heat100-200, heat200-500, heat500+, PyPSA-Eur's steel and cement chains, waste chain, endogenous shipping fuels; overview and section B updated.</li>
<li>Section c: covered carriers listed by group with their names in the code (ETS_CO2_PORTS, INDUSTRY_CO2_PORTS).</li>
<li>Section c, (A.6), Table A8: the kiln biomass CO<sub>2</sub> has its own bus outside the ETS; its capture is a removal under the capped credit (COM(2026) 616 Art. 9c(5), Art. 14(1a)), bounded per node by the fossil capture capacity.</li>
<li>(A.17): the ETS results of a solve are stored in n.meta (record_ets_results).</li>
<li>(A.20): seed rules stated: build cap on power, decentral heat pumps and gas boilers (resistive heaters not capped), oil heating minimum, existing process heat plants.</li>
<li>Section B: early retirement and the industry transition limit described; only fossil kiln capture counts in the limit; config.maintain.yaml and config.shipping_endo.yaml removed from the setting; 4 % technology discount rate attributed to decentral heating and rooftop solar.</li>
<li>Table C1: INDUSTRY_EARLY_RETIREMENT and INDUSTRY_TRANSITION_LIMIT; run commands with --tag.</li>
<li>Code references follow PyPSA 1.4 (objective, A.1) and the reformatted mandate constraints (A.38–A.39).</li>
</ul>
<p>Version 22 (2026-12-27), compared with version 21:</p>
<ul>
<li>Pool cap (A.22): with GB linked and --ets-transport the UK cap is the linking agreement's ceiling in 2028–2030 (62.2 / 59.5 / 57.6 Mt, Art. 8(1)) and 6.7 % of the EU stationary and aviation caps from 2031 (Art. 8(3): at most 7.1 %); before: the legislated UK cap, after 2030 on the EU cap's relative path.</li>
<li>Table A6: with GB linked, GB maritime coverage from 2028 adds half of the UK international shipping CO<sub>2</sub> (4.956 Mt in 2024): 0.486 instead of 0.228.</li>
<li>Tables B1 and C1 updated accordingly.</li>
</ul>
<p>Version 21 (2026-12-24), compared with version 20:</p>
<ul>
<li>MSR (g.1, A.22)–(A.30): the Swiss ETS counts as EU in the MSR (simplification, about 0.3 % of the pool cap); only the UK part is left out of the EU TNAC (msr_outside_countries).</li>
<li>TNAC (A.30): the UK part linked_tnac_mt is floored at zero; EU allowances surrendered in the UK leave the EU TNAC like EU emissions.</li>
<li>UK reserve (A.28): intake and endowment increase are bounded by the UK cap alone (before: UK and Swiss caps).</li>
<li>Table A8: the review's 4 %/yr decline of thresholds, buffer and release continues after 2040 (Art. 2(2)–(3), no end year; Annex to 2040), without rounding to whole millions.</li>
</ul>
<p>Version 20 (2026-12-24), compared with version 19:</p>
<ul>
<li>MSR intake and release (A.24)–(A.26): the EU MSR decides on the EU TNAC, the pool TNAC minus the linked systems' part; its intake is at most the EU auction volume.</li>
<li>TNAC (A.30): new linked part, from the UK bank at the end of 2025 plus the UK and Swiss caps minus the UK reserve withholding and their measured allowance demand; the 2026 decision is 190.49 Mt also with GB linked.</li>
<li>MSR holdings (A.28), allowances auctioned (A.29): new UK reserve with --uk-linked: 29.5 Mt from 2028, 34.5 Mt by 2032, at least 6.7 % of the EU reserve of 2029 by 2034; 6.7 % of the EU intake from 2031 and of the EU releases from 2028.</li>
<li>Pool cap (A.22), free allocation (A.23): the linked caps are passed separately; free allocation at most the EU cap.</li>
<li>Removal credit (A.7): the addition for GB is 6.7 % (UK_MSR_SHARE), was 6 %.</li>
<li>Open point stated in (A.30): how the EU TNAC counts EU allowances surrendered in the UK.</li>
</ul>
<p>Version 19 (2026-12-21), compared with version 18:</p>
<ul>
<li>--ets-review (section i, Table A8): the aviation correction of 173 Mt only changes the TNAC the MSR decides on, from the 2028 decision; the bank starts as under current law. Run suffix _rve.</li>
<li>Free allocation: the volumes of the Commission to 2030 and the CBAM phase-out replace the straight line from 50 % (2025) to 0 (2040); no effect on the supply. New script for the free allocation per sector.</li>
<li>Removal credit (A.7): the addition for GB is 6 % flat.</li>
</ul>
<p>Version 18 (2026-12-19), compared with version 17:</p>
<ul>
<li>New option in Table C1: ETS_RULES, which changes the linear reduction factor and single MSR rules from a given year on. Without it, all rules are unchanged.</li>
</ul>
<p>Version 17 (2026-12-17), compared with version 16:</p>
<ul>
<li>Industrial Decarbonisation Bank (Table C1): replacing existing plants earns no premium; the premium search also follows changes of the ETS price between the solves.</li>
<li>New option in Table C1: ETS_NO_INVALIDATION, a sensitivity in which the MSR invalidates no allowances. The invalidation under current law (A.27) is unchanged.</li>
</ul>
<p>Version 16 (2026-12-17), compared with version 15:</p>
<ul>
<li>MSR intake (A.24), convergence (A.34): the minimum intake volume is removed; it is not in the Decision in force and never changed a result under current law.</li>
<li>--ets-review (section i, Table A8): the MSR decides on the uncorrected TNAC to 2027 and on the corrected one from 2028; the 700 Mt invalidation threshold cites the adopted text (PE-CONS 67/26). Run suffix _rvd.</li>
<li>Blast furnace capture: needs heat from gas, as cement capture, and the CO<sub>2</sub> it does not capture counts in the ETS.</li>
<li>New in Table C1: the Industrial Decarbonisation Bank options (also A.22 and A.34), the scale of the removal credit cap, and the run suffixes _nocr and _cs&lt;x&gt;.</li>
</ul>
<p>Version 15 (2026-12-13), compared with version 14:</p>
<ul>
<li>New section i and Table A8: rules of the ETS review proposal COM(2026) 616 (option --ets-review, Table C1), cited from the proposal only.</li>
<li>Cap of a carbon market outside the pool (A.19): its removal credit keeps the current-law start (2040) and cap under --ets-review.</li>
<li>Removal credit (A.6)–(A.7) under --ets-review: the 250 Mt that the proposal auctions in 2031–2040 to buy removals are the credit cap (2 Mt in 2031 rising to 48 Mt in 2040, then to 100 Mt in 2060), from model year 2030, instead of extra allowance supply spread evenly with the credit from 2040. Since run suffix _rvc (before _rv).</li>
</ul>
<p>Version 14 (2026-12-09), compared with version 13:</p>
<ul>
<li>Effort Sharing cap (A.18) documented in full: scope, legal basis, path and removals. The path reaches zero in 2050 (default since 2026-12-07; before, 2045). The option ESR_NO_REMOVALS takes stored removals that are not credited to an ETS out of the Effort Sharing balance (variable EsrUncreditedRemoval<sub>t</sub>, Table A4). Both are set in the current runs (Table B1). Both env options are listed in Table C1.</li>
<li>Section B: the current runs use a social discount rate of 5 % (PyPSA-Eur default 2 %) and industry early retirement; the technology discount rates of the annuities are unchanged.</li>
</ul>
<p>Version 13 (2026-12-01), compared with version 12:</p>
<ul>
<li>Annual allowance demand (A.31), Table C1: "midpoint" is the default of both drivers, rolling and perfect foresight; "line" is the earlier method, kept as an option.</li>
<li>Result at 730 segments, rolling, midpoint against line: run time 7:16 against 9:00 h; 15 against 19 solves; window 2030-2035 converged in 4 against 11 iterations.</li>
<li>Same runs: prices 2025-2060 51/197/465/633/796/726/600/503 against 50/214/462/659/829/724/597/504 EUR/t; MSR cancellation 1412 against 1566 Mt.</li>
<li>Same runs: the seeds differ (midpoint run on the rebuilt seed _smr, line run on the earlier seed), so part of the difference may come from the seed.</li>
<li>Result at 50 segments, perfect foresight, midpoint against line: 4 iterations in 58 min against 3 iterations in 47 min; identical prices 484/518/572/632/698/580/466/404 EUR/t. Midpoint gives no speed gain for perfect foresight.</li>
<li>New option --fuel-mandates (run suffix _fm, off by default): ReFuelEU Aviation and FuelEU Maritime fuel mandates, section h, (A.37)–(A.39), Table A7; Tables B1 and C1.</li>
<li>Test at 50 segments, rolling, midpoint with mandates against midpoint without: prices 2025-2060 31/169/357/506/654/475/428/340 against 31/166/368/504/648/498/447/377 EUR/t; window 2030-2035 converged in 8 against 4 iterations, 51 against 41 min. Which mandates bind is not yet checked.</li>
</ul>
<p>Version 12 (2026-11-30), compared with version 11:</p>
<ul>
<li>Annual allowance demand (A.31): new default "midpoint" - a straight line through the model-year midpoints (value: the model-year mean), each model year rescaled to its mean; in a rolling window the line also passes through the last committed model year. The earlier method stays as option --interpolation line; midpoint runs carry the suffix _im (Table C1).</li>
<li>Reason: the earlier method zig-zags when the model-year means fall fast (730 segments: 2032 = 342, 2037 = 568 Mt/yr although the means fell), which moved MSR threshold crossings from one year to another.</li>
<li>Test at 50 segments, midpoint against line: window 2030-2035 converged in 4 instead of 9 iterations, without a look-ahead swing; run time 41 instead of 51 min; price 2030 207 → 166, 2045 725 → 648, 2050 479 → 498 EUR/t; MSR cancellation 1543 → 1272 Mt.</li>
<li>Header: version number corrected.</li>
</ul>
<p>Version 11 (2026-11-29), compared with version 10:</p>
<ul>
<li>Band jump (A.35): the drift is the raw change of the first-year MSR TNAC between iterations. The rolling driver no longer halves a step factor when this change flips sign; that factor was no longer applied to the supply (secant step, A.33) but still scaled the drift.</li>
<li>Rolling run suffix _gt&lt;tol&gt;swr (before _gt&lt;tol&gt;sw), Table C1. The current rolling run takes over the windows 2025–2045 of the previous run, where no band jump occurred.</li>
<li>MSR start (A.30) stated in full: published end-2025 TNAC 1023.49 Mt, holdings 400 Mt, published 2025 intake decision 275.53 Mt withheld to August 2026; the 2026 decision follows from the rule (190.49 Mt, equal to the published one; 257.9 Mt with the UK bank). (A.16): the start bank includes the UK bank when GB is linked.</li>
</ul>
<p>Version 10 (2026-11-29), compared with version 9:</p>
<ul>
<li>Convergence (A.34): the limit-cycle stop compares the unfloored MSR TNAC (msr_raw) in both model years; before, the floored TNAC, for which an empty second-year bank looked like a cycle.</li>
<li>Perfect foresight: the value of --gap-tol is used in the convergence test (before only in the run name).</li>
<li>Scope (A.2): EU-level shares first, aviation and shipping coverage last, so EU-level aviation and shipping links keep their coverage share.</li>
<li>Table C1: --warm-start and --resume-from take the suffix of run &lt;base&gt;_&lt;suffix&gt;; --resume-from added.</li>
<li>Section c: biomass of every kind outside the ETS, with its source; (A.22): GB linked from 2025 and no UK reserve, stated as assumptions.</li>
<li>GitHub page: the code line after Table A6 and the run commands of section C render correctly.</li>
</ul>
<p>Version 9 (2026-11-29), compared with version 8:</p>
<ul>
<li>Convergence (A.34): the gap test is the only rolling rule; the earlier default (relative gap of 5 % plus a change of the MSR TNAC of at most 11 Mt) and its variant with the TNAC change alone are removed, with the options --tnac-tol and --no-consistency-test. Perfect foresight uses the same absolute, unfloored gap test (50 Mt in every model year, or a fixed point) instead of the relative test on floored TNACs.</li>
<li>Supply update (A.33): the plain step of the rolling driver is removed; rolling windows always use the secant step.</li>
</ul>
<p>Version 8 (2026-11-29), compared with version 7:</p>
<ul>
<li>Header: origin of the MSR-loop logic. The document describes this model only; model comparisons removed. Sections renumbered (B status, C running, D changes; g.1 MSR, g.2 myopia).</li>
<li>Convergence (A.34): a rolling window is also accepted on a look-ahead swing - the first-year gap holds while the second-year gap keeps changing sign for nearly unchanged supply, caused by the steps of the MSR intake at 1096 and 933 Mt.</li>
</ul>
<p>Version 7 (2026-11-29), compared with version 6 (2026-11-28):</p>
<ul>
<li>Convergence of the rolling windows (A.34): the gap rule tests both model years of a window, with the MSR TNAC taken without the floor at zero. Testing the first model year alone stopped windows too early, because the floored TNACs at the end of a window are zero whatever the supply of the second model year, while that supply sets the first-year price through banking.</li>
<li>Supply update (A.33): secant step per model year with the gap rule.</li>
<li>Notation as in the paper: emissions<sub>t</sub> (code: ets_expr), supply<sub>t</sub> (code: supply_by_year) and |Y<sub>t</sub>| (code: period_years) in the banking equation (A.16); the bank variable is TNAC<sup>model</sup> (code: TNAC_model, formerly EtsBank).</li>
<li>Perfect foresight: option --initial-guess pf: (start from another perfect-foresight run).</li>
<li>Document: one source for the GitHub page and the PDF; code references anchored to the text of a line, checked at every build; no LaTeX snippets.</li>
</ul>""")


# ======================================================================
# rendering
# ======================================================================

CSS = """
@page { size: A4; margin: 17mm 15mm 17mm 15mm; }
:root { --ink:#1b1f24; --muted:#5b6470; --rule:#d5dae0; --accent:#1f4e79; --box:#f4f6f8; --on:#1d6b3a; --off:#8a5a00; }
body { font-family: "Segoe UI", Calibri, Arial, sans-serif; font-size: 9.8pt; line-height: 1.42; color: var(--ink); background:#fff; margin:0; }
h1 { font-size: 18pt; margin: 0 0 2mm 0; color: var(--accent); }
h2 { font-size: 13pt; margin: 6mm 0 2mm 0; color: var(--accent); border-bottom: 1px solid var(--rule); padding-bottom: 1mm; break-after: avoid; }
h3 { font-size: 11pt; margin: 5mm 0 1.5mm 0; color: var(--accent); break-after: avoid; }
h4 { font-size: 10pt; margin: 4mm 0 1mm 0; color: var(--accent); break-after: avoid; }
p { margin: 1mm 0 2mm 0; }
ul { margin: 1mm 0 2mm 0; padding-left: 5mm; } li { margin: 0.5mm 0; }
.sub { color: var(--muted); font-size: 9.3pt; }
.note { font-size: 9pt; color: var(--muted); }
.eqtitle { font-weight: 600; margin: 4mm 0 1mm 0; break-after: avoid; }
.eq { background: var(--box); border-left: 3px solid var(--accent); padding: 2mm 3mm; margin: 0 0 1.5mm 0; font-family: "Cambria Math", Cambria, "Times New Roman", serif; font-size: 10.3pt; break-inside: avoid; break-after: avoid; }
.eq .lbl { float: right; font-family: "Segoe UI", Arial, sans-serif; font-size: 9pt; color: var(--muted); }
.eq div { margin: 0.6mm 0; }
.desc { font-size: 9.2pt; margin: 0 0 1mm 0; padding: 0 0 0 3mm; border-left: 3px solid var(--rule); }
.desc p { margin: 0.6mm 0; }
.code { font-family: Consolas, "Courier New", monospace; font-size: 8.3pt; color: var(--muted); margin: 0 0 2mm 3mm; }
.code a { color: var(--accent); text-decoration: none; }
.sniphead { font-family: Consolas, "Courier New", monospace; font-size: 7.6pt; color: var(--muted); margin: 1mm 0 0 3mm; }
pre.snip { font-family: Consolas, "Courier New", monospace; font-size: 7.2pt; line-height: 1.28; white-space: pre-wrap; word-break: break-word; margin: 0.4mm 0 2mm 3mm; padding: 1.5mm 2mm; border: 1px solid var(--rule); border-radius: 2px; background: #fbfbfc; }
.tcap { font-weight: 600; font-size: 9.3pt; margin: 3mm 0 1mm 0; break-after: avoid; }
table { border-collapse: collapse; width: 100%; margin: 0 0 3mm 0; font-size: 8.9pt; }
th, td { border-bottom: 1px solid var(--rule); padding: 1mm 1.6mm; text-align: left; vertical-align: top; }
th { background: var(--box); font-weight: 600; }
tr { break-inside: avoid; }
.on { color: var(--on); font-weight: 600; } .off { color: var(--off); font-weight: 600; }
.toc { columns: 2; font-size: 9.3pt; margin: 2mm 0 3mm 0; }
.fig { margin: 4mm 0; break-inside: avoid; }
.pb { break-before: page; }
"""


def _unmark(text, mode):
    def sub(mo):
        kind, data = mo.group(1), json.loads(base64.b64decode(mo.group(2)))
        return render_eq(data, mode) if kind == "eq" else render_code(data, mode)

    return re.sub(r"\x00(\w+):([A-Za-z0-9+/=]+)\x00", sub, text)


def _slug(heading):
    text = re.sub(r"<[^>]+>", "", _html.unescape(heading)).strip().lower()
    return re.sub(r"\s", "-", re.sub(r"[^\w\s-]", "", text))


def _figures(text, mode):
    """Inline SVG for the HTML; for GitHub one SVG file per figure."""
    count = [0]

    def sub(mo):
        count[0] += 1
        svg = mo.group(0)
        if mode == "html":
            return svg
        name = f"figure_{count[0]}.svg"
        standalone = svg.replace("<svg ", '<svg xmlns="http://www.w3.org/2000/svg" ', 1)
        # white background (GitHub's dark theme) and a fixed size
        vb = re.search(r'viewBox="0 0 (\d+) (\d+)"', svg)
        standalone = re.sub(r'width="100%"', f'width="{vb.group(1)}" height="{vb.group(2)}"', standalone, count=1)
        standalone = re.sub(r"(<svg[^>]*>)", r'\1<rect width="100%" height="100%" fill="#ffffff"/>', standalone, count=1)
        (DOC / name).write_text(standalone + "\n", encoding="utf-8")
        return f'<img src="{name}" width="100%" alt="Figure {count[0]}">'

    return re.sub(r"<svg .*?</svg>", sub, text, flags=re.S)


def render(mode):
    body = _figures(_unmark("\n\n".join(H), mode), mode)
    if mode == "html":
        title = re.search(r"<h1>(.*?)</h1>", body).group(1)
        return (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{title}</title>'
                f"<style>{CSS}</style></head><body>\n{body}\n</body></html>\n")
    # GitHub: headings in Markdown (anchors, outline), generated table of contents
    toc = []

    def heading(mo):
        level, inner = int(mo.group(1)), mo.group(2).strip()
        if level in (2, 3):
            toc.append(("  " * (level - 2)) + f"- [{re.sub(r'<[^>]+>', '', inner)}](#{_slug(inner)})")
        # blank lines around: an HTML block only ends at a blank line
        return "\n\n" + "#" * level + " " + inner + "\n\n"

    body = re.sub(r"<h([1-4])[^>]*>(.*?)</h\1>", heading, body, flags=re.S)
    body = re.sub(r'<div class="toc">.*?</div>\s*</div>', "\x00TOC\x00", body, flags=re.S)
    body = body.replace("\x00TOC\x00", "\n\n**Contents**\n\n" + "\n".join(toc) + "\n\n")
    note = ("<!-- Generated by doc/ets/build_ets_doc.py - do not edit by hand; "
            "edit the generator and build again. -->\n")
    return note + re.sub(r"\n{3,}", "\n\n", body).strip() + "\n"


def _browser():
    for name in ("msedge", "chrome", "google-chrome", "chromium"):
        if shutil.which(name):
            return shutil.which(name)
    for p in (r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Google\Chrome\Application\chrome.exe"):
        if Path(p).exists():
            return p
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--no-pdf", action="store_true", help="skip printing the PDF")
    args = parser.parse_args()
    md, page = render("md"), render("html")
    if ERRORS:
        print("Stale code references (nothing written):", *sorted(set(ERRORS)), sep="\n  ")
        sys.exit(1)
    (DOC / "README.md").write_text(md, encoding="utf-8")
    html_path = DOC / "ets_msr_documentation.html"
    html_path.write_text(page, encoding="utf-8")
    print(f"{N[0]} equations -> {DOC / 'README.md'}, {html_path}")
    if args.no_pdf:
        return
    browser = _browser()
    if browser is None:
        print("no Edge/Chrome found: print the HTML to PDF by hand")
        return
    pdf = DOC / "ets_msr_documentation.pdf"
    subprocess.run([browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf}", html_path.as_uri()], timeout=180, check=False,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"PDF: {pdf}" if pdf.exists() else "PDF not written (is the file open in a viewer?)")


if __name__ == "__main__":
    main()
