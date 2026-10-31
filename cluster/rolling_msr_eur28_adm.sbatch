#!/bin/bash
# Rolling window 2025-2060 with TNAC/MSR iteration as _dc_p25 (2025 at a fixed
# allowance price of 73 EUR/t) on the 28-country base run with one node per
# country (cluster/build_eur28_adm.sbatch): first without, then with the non-ETS
# cap (-65 % by 2050). Time resolution from RES (default 730seg), e.g.
#   sbatch --export=ALL,RES=50seg cluster/rolling_msr_eur28_adm.sbatch
# SUFFIX: run name suffix of the base run (as in build_eur28_adm.sbatch).
# Progress is stored after every committed window, so if the time limit is
# reached, submit again.
#SBATCH --job-name=rolleur28adm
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
pixi run python cluster/run_rolling_msr.py --threads "${SLURM_CPUS_PER_TASK}" --resolution "${RES}" --tag _p25 \
    --fixed-price-2025 73 --source-tag "2060_tyndp_eur28_adm${SUFFIX}"
echo "no cap done: $(date)"
pixi run python cluster/run_rolling_msr.py --threads "${SLURM_CPUS_PER_TASK}" --resolution "${RES}" --tag _p25_ne65 \
    --fixed-price-2025 73 --source-tag "2060_tyndp_eur28_adm${SUFFIX}" --non-ets-reduction 0.65
echo "end: $(date)"
