#!/bin/bash
# Test 2 of the PF verification (scripts/verify_pf_dispatch.py): every period of
# the final PF network dispatched as a single-year overnight network with fixed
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
RUN=pathway_myopia_vs_perfect_eu27_fixed25_730seg_2060_tyndp_pfmsrc_cr50to100_cov_crk_tg_li_rollguess
pixi run python cluster/run_verify_pf.py scripts/verify_pf_dispatch.py \
    --network results/$RUN/networks/final.nc \
    --config config/_myopia_vs_perfect_eu27_fixed25_730seg_2060_tyndp_pfmsrc_cr50to100_cov_crk_tg_li_rollguess_t64_tol1.0e-05.generated.yaml \
    --out results/verify_pf/test2_pf_final --threads "${SLURM_CPUS_PER_TASK}" \
    --periods "${PERIODS:-2025,2030,2035,2040,2045,2050,2055,2060}"
