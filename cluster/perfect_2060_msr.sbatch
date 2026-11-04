#!/bin/bash
# Perfect foresight 2025-2060 with TNAC/MSR iteration (cluster/run_perfect_msr_2060.py).
# Each iteration is a full 8-period solve; the driver stores its state
# after every iteration, so if the 24 h limit of QoS priority is reached, simply
# submit again and it continues:   sbatch cluster/perfect_2060_msr.sbatch
#
# QoS priority allows 64 CPUs per user; memory counts as ~5.4 GB per CPU, so
# more than ~340 GB would raise the job above 64 CPUs and keep it pending.
# Threads: the memory of Gurobi's nested-dissection ordering grows with the thread
# count; 32 threads peak at ~230 GB on full eur28 (plain model), 64 can exceed 320 GB.
#SBATCH --job-name=pfmsr2060
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32  # 320 GB counts as ~59 CPUs anyway: no room for a parallel run
#SBATCH --mem=320G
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
mkdir -p cluster/logs

echo "node: $(hostname)  cores: ${SLURM_CPUS_PER_TASK}  start: $(date)"
# start from the supply of the rolling run (scripts/run_rolling_msr.py, tag _p25);
# periods it does not cover fall back to the cap (INITIAL=cap: cap only).
# Further config files in CONFIGS, further driver arguments in ARGS, e.g. a short
# test (the --export values must not contain commas):
#   sbatch --cpus-per-task=30 --mem=150G --time=12:00:00 \
#     --export=ALL,INITIAL=cap,TAG=_test,ARGS="--end-year 2035 --max-iterations 2 --skip-final" \
#     cluster/perfect_2060_msr.sbatch
CONFIGS="config/config.ets_eur28.yaml ${CONFIGS:-}"
ROLLING="${ROLLING:-results/ets_eur28_rolling_msrc_cr50to100_cov_crk_tg_lh_li_dc_bj_p25}"
INITIAL="${INITIAL:-rolling:${ROLLING}/rolling_msr_summary.json}"
# 2025 at a fixed price of 73 EUR/t as the rolling _p25 runs (TAG: further suffix).
# Default barrier ordering; --bar-order 0 (minimum degree) needs less memory but ~10x
# the work per iteration.
# shellcheck disable=SC2086
pixi run python cluster/run_perfect_msr_2060.py --threads "${SLURM_CPUS_PER_TASK}" \
    --configfile ${CONFIGS} --initial-guess "${INITIAL}" \
    --fixed-price-2025 73 --tag "_p25${TAG:-}" ${ARGS:-}
echo "end: $(date)"
