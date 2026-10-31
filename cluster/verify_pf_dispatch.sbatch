#!/bin/bash
# Test 2 of the PF verification (scripts/verify_pf_dispatch.py): every period of
# a solved PF network dispatched as a single-year overnight network with fixed
# capacities and an annual ETS cap = the PF net ETS emissions of the period.
# Progress is kept in report.json, so a resubmit continues with the next period.
#SBATCH --job-name=verifypf2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=120G
#SBATCH --time=12:00:00
#SBATCH --output=cluster/logs/%x-%j.out
#SBATCH --error=cluster/logs/%x-%j.err
#SBATCH --partition=priority
#SBATCH --qos=priority
#SBATCH --exclude=csp14c01

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export PATH="$HOME/.pixi/bin:$PATH"
export PYTHONIOENCODING=utf-8
# NETWORK: solved PF network (a rolling window or a PF MSR run's final.nc)
NETWORK="${NETWORK:?set NETWORK=results/<run>/windows/window_<p1>_<p2>.nc}"
# shellcheck disable=SC2086
pixi run python cluster/run_verify_pf.py scripts/verify_pf_dispatch.py \
    --network "${NETWORK}" --threads "${SLURM_CPUS_PER_TASK}" \
    ${PERIODS:+--periods "${PERIODS}"} ${RUN:+--run "${RUN}"}
