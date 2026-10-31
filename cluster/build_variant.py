# SPDX-FileCopyrightText: : 2023- The PyPSA-Eur Authors
#
# SPDX-License-Identifier: MIT
"""
Cluster wrapper for scripts/build_price_variant.py: opens the Gurobi licence
tunnel (the myopic 2025 solve at the end needs it), reopens it before every
Snakemake call and runs the builder with the given arguments.

    ETS_CLUSTERS=39 pixi run python cluster/build_variant.py --eur34
"""

import logging
import os
import sys
from pathlib import Path

import pypsa
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "cluster"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "data"))

from gurobi_hpc import (  # noqa: E402
    check_gurobi_license,
    ensure_tunnel,
    setup_gurobi_tunnel_and_env,
)

# no GitHub version check when loading networks (urlopen without timeout
# through the licence proxy)
pypsa.options.general.allow_network_requests = False


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[cluster] %(message)s")
    os.chdir(REPO_ROOT)
    sys.argv = ["build_price_variant.py", *sys.argv[1:]]
    import build_price_variant as builder  # reads its options from sys.argv

    tunnel_config = yaml.safe_load(
        Path(__file__).with_name("gurobi_tunnel.yaml").read_text(encoding="utf-8")
    )
    tunnel = setup_gurobi_tunnel_and_env(tunnel_config)
    run_snakemake = builder.d.run_snakemake

    def run_snakemake_with_tunnel(*a, **k):
        ensure_tunnel(tunnel_config)
        return run_snakemake(*a, **k)

    builder.d.run_snakemake = run_snakemake_with_tunnel
    try:
        if not check_gurobi_license():
            raise SystemExit(
                "No Gurobi licence available - check tunnel and licence paths."
            )
        builder.main()
    finally:
        if tunnel is not None:
            tunnel.terminate()


if __name__ == "__main__":
    main()
