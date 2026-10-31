#!/bin/bash
# Pack everything the cluster runs need into one archive, independent of git
# (the added cost years and resources/ are gitignored). Run from the repo root
# in Git Bash:
#
#     bash cluster/make_bundle.sh
#
# Produces pypsa_cluster_bundle.tar.gz (~5-6 GB) in the repo root.
set -euo pipefail
cd "$(dirname "$0")/.."

RUN=pathway_myopia_vs_perfect_eu27_fixed25_730seg_2060
OUT=pypsa_cluster_bundle.tar.gz

for f in resources/$RUN/networks/base_s_29___2025_brownfield.nc \
         resources/$RUN/networks/base_s_29___2060.nc \
         resources/$RUN/costs_2030_processed.csv \
         config/_myopia_vs_perfect_eu27_fixed25_730seg_2060_perfect.generated.yaml \
         data/costs/primary/v0.13.3/costs_2060.csv; do
    [ -e "$f" ] || { echo "missing: $f" >&2; exit 1; }
done

tar -czf "$OUT" \
    --exclude='data/cutout' \
    --exclude='__pycache__' \
    --exclude='gurobi.lic' \
    Snakefile pixi.toml pixi.lock matplotlibrc ruff.toml \
    rules scripts config envs cluster data \
    "resources/$RUN"

ls -lh "$OUT"
