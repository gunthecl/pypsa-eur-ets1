#!/bin/bash
# Perfect foresight 2025-2060 with TNAC/MSR iteration (cluster/run_perfect_msr_2060.py).
# Each iteration is a full 8-period solve (~1.5-2 h); the driver stores its state
# after every iteration, so if the 24 h limit of QoS priority is reached, simply
# submit again and it continues:   sbatch cluster/perfect_2060_msr.sbatch
#
# QoS priority allows 64 CPUs per user; memory counts as ~5.4 GB per CPU, so
# more than ~340 GB would raise the job above 64 CPUs and keep it pending.
#SBATCH --job-name=pfmsr2060
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64  # peak memory ~290 GB counts as ~54 CPUs anyway: no room for a parallel run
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
mkdir -p cluster/logs

echo "node: $(hostname)  cores: ${SLURM_CPUS_PER_TASK}  start: $(date)"
# start from the supply of the rolling run with the same credit cap (_cr50to100_..._tg_lh_li);
# periods it does not cover fall back to the cap
pixi run python cluster/run_perfect_msr_2060.py --threads "${SLURM_CPUS_PER_TASK}" \
    --initial-guess rolling:results/pathway_myopia_vs_perfect_eu27_fixed25_730seg_2060_tyndp_rolling_msrc_cr50to100_cov_crk_tg_lh_li/rolling_msr_summary.json
echo "end: $(date)"
