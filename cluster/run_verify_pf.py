# SPDX-FileCopyrightText: : 2023- The PyPSA-Eur Authors
#
# SPDX-License-Identifier: MIT
"""
Cluster wrapper for the PF verification scripts (scripts/verify_pf_dispatch.py,
scripts/verify_pf_overnight.py): opens the Gurobi licence tunnel, checks the
licence and runs the given script with its arguments.

    pixi run python cluster/run_verify_pf.py scripts/verify_pf_dispatch.py --network ... --out ...
"""

import logging
import os
import runpy
import sys
from pathlib import Path

import pypsa
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "cluster"))

from gurobi_hpc import check_gurobi_license, setup_gurobi_tunnel_and_env  # noqa: E402

# no GitHub version check when loading networks (urlopen without timeout
# through the licence proxy)
pypsa.options.general.allow_network_requests = False


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[cluster] %(message)s")
    os.chdir(REPO_ROOT)
    script, *args = sys.argv[1:]
    tunnel_config = yaml.safe_load(
        Path(__file__).with_name("gurobi_tunnel.yaml").read_text(encoding="utf-8")
    )
    tunnel = setup_gurobi_tunnel_and_env(tunnel_config)
    try:
        if not check_gurobi_license():
            raise SystemExit(
                "No Gurobi licence available - check tunnel and licence paths."
            )
        sys.argv = [script, *args]
        runpy.run_path(script, run_name="__main__")
    finally:
        if tunnel is not None:
            tunnel.terminate()


if __name__ == "__main__":
    main()
