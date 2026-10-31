# SPDX-FileCopyrightText: : 2023- The PyPSA-Eur Authors
#
# SPDX-License-Identifier: MIT
"""
Cluster wrapper for the rolling-window run with TNAC/MSR iteration
(scripts/run_rolling_msr_fixed25.py), 2025-2060, 730 segments: opens the Gurobi
licence tunnel, checks the licence and runs the driver with the job's thread
count. The driver stores its progress after every committed window, so a
resubmitted job continues with the next window.

    pixi run python cluster/run_rolling_msr.py --threads 32
"""

import argparse
import logging
import os
import sys
from pathlib import Path

import pypsa
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "data"))

import run_rolling_msr_fixed25 as rolling  # noqa: E402
from gurobi_hpc import (  # noqa: E402
    check_gurobi_license,
    ensure_tunnel,
    setup_gurobi_tunnel_and_env,
)

# no GitHub version check when loading networks (urlopen without timeout
# through the licence proxy)
pypsa.options.general.allow_network_requests = False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 12))
    )
    parser.add_argument(
        "--tunnel-config", default=str(Path(__file__).with_name("gurobi_tunnel.yaml"))
    )
    parser.add_argument("--max-windows", type=int, default=None)
    args, extra = (
        parser.parse_known_args()
    )  # extra: passed on to run_rolling_msr_fixed25.py
    logging.basicConfig(level=logging.INFO, format="[cluster] %(message)s")
    os.chdir(REPO_ROOT)
    tunnel_config = yaml.safe_load(Path(args.tunnel_config).read_text(encoding="utf-8"))
    tunnel = setup_gurobi_tunnel_and_env(tunnel_config)
    # reopen the licence tunnel before every Snakemake call if it has dropped
    run_snakemake = rolling.d.run_snakemake

    def run_snakemake_with_tunnel(*a, **k):
        ensure_tunnel(tunnel_config)
        return run_snakemake(*a, **k)

    rolling.d.run_snakemake = run_snakemake_with_tunnel
    try:
        if not check_gurobi_license():
            raise SystemExit(
                "No Gurobi licence available - check tunnel and licence paths."
            )
        sys.argv = [
            "run_rolling_msr_fixed25.py",
            "--resolution",
            "730seg",
            "--threads",
            str(args.threads),
        ]
        if args.max_windows is not None:
            sys.argv += ["--max-windows", str(args.max_windows)]
        sys.argv += extra
        rolling.main()
    finally:
        if tunnel is not None:
            tunnel.terminate()


if __name__ == "__main__":
    main()
