#!/bin/bash
# 28-country base run with one node per country (build_price_variant.py --eur28
# --adm): eur34 without the Western Balkans (AL, BA, ME, MK, RS, XK), clustering
# mode administrative at level 0, London kept in GB (no separate GBI node).
# Time resolution from RES (default 730seg), e.g.
#   sbatch --export=ALL,RES=50seg cluster/build_eur28_adm.sbatch
# SUFFIX (default empty) is appended to the run name, e.g. SUFFIX=_ip for a
# rebuild that must not reuse an earlier build's networks.
# Needs data/busshapes/bidding_zones_*.geojson (retrieve_bidding_zones, run on a
# login node: compute nodes are offline).
#SBATCH --job-name=buildeur28adm
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=150G
#SBATCH --time=24:00:00
#SBATCH --output=cluster/logs/%x-%j.out
#SBATCH --error=cluster/logs/%x-%j.err
#SBATCH --partition=priority
#SBATCH --qos=priority
#SBATCH --exclude=csp14c01

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export PATH="$HOME/.pixi/bin:$PATH"   # batch jobs do not read ~/.bashrc
export PYTHONIOENCODING=utf-8
export ETS_CLUSTERS=28
RES="${RES:-730seg}"
SUFFIX="${SUFFIX:-}"
mkdir -p cluster/logs

echo "node: $(hostname)  cores: ${SLURM_CPUS_PER_TASK}  resolution: ${RES}  start: $(date)"
pixi run python cluster/build_variant.py --eur28 --adm --resolution "${RES}" ${SUFFIX:+--suffix "${SUFFIX}"}
# one AC bus per country, no GBI
pixi run python - "resources/pathway_myopia_vs_perfect_eu27_fixed25_${RES}_2060_tyndp_eur28_adm${SUFFIX}/networks/base_s_28.nc" <<'EOF'
import sys
import pypsa
n = pypsa.Network(sys.argv[1])
ac = n.buses[n.buses.carrier == "AC"]
print(f"CHECK AC buses {len(ac)} countries {ac.country.nunique()} names {sorted(ac.index)}")
if len(ac) != ac.country.nunique() or "GBI" in ac.index:
    sys.exit("CHECK failed: not one AC bus per country")
EOF
echo "end: $(date)"
