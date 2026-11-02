#!/bin/bash
# Rolling window 2025-2060 with TNAC/MSR iteration as _p25 (2025 at a fixed
# allowance price of 73 EUR/t) on the 28-country setup with one node per
# country (config/config.ets_eur28.yaml): first without, then with the non-ETS
# cap (-65 % by 2050). The driver builds the shared resources and the 2025 seed
# itself on the first run. Further config files (e.g. another resolution) in
# CONFIGS, e.g.
#   sbatch --export=ALL,CONFIGS=config/my_overlay.yaml cluster/rolling_msr_eur28_adm.sbatch
# A test variant gets its own run name (TAG: suffix after _p25) and, if its
# overlay changes the network, its own 2025 seed (ARGS="--seed-tag <suffix>");
# NON_ETS=0 skips the second run with the non-ETS cap, e.g.
#   sbatch --export=ALL,CONFIGS=my.yaml,TAG=_my,NON_ETS=0,ARGS="--seed-tag _my" \
#     cluster/rolling_msr_eur28_adm.sbatch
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
CONFIGS="config/config.ets_eur28.yaml ${CONFIGS:-}"
mkdir -p cluster/logs

echo "node: $(hostname)  cores: ${SLURM_CPUS_PER_TASK}  configs: ${CONFIGS}  start: $(date)"
# shellcheck disable=SC2086
pixi run python cluster/run_rolling_msr.py --threads "${SLURM_CPUS_PER_TASK}" --configfile ${CONFIGS} \
    --tag "_p25${TAG:-}" --fixed-price-2025 73 ${ARGS:-}
echo "no cap done: $(date)"
if [ "${NON_ETS:-1}" != "0" ]; then
    # shellcheck disable=SC2086
    pixi run python cluster/run_rolling_msr.py --threads "${SLURM_CPUS_PER_TASK}" --configfile ${CONFIGS} \
        --tag "_p25${TAG:-}_ne65" --fixed-price-2025 73 --non-ets-reduction 0.65 ${ARGS:-}
fi
echo "end: $(date)"
