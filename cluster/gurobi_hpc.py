# SPDX-FileCopyrightText: : 2023- The PyPSA-Eur Authors
#
# SPDX-License-Identifier: MIT
"""
Gurobi licence access on HPC compute nodes without internet access.

Adapted from pik-piam/pypsa-eur-iam, scripts/remind/_remind_helpers.py
(setup_gurobi_tunnel_and_env, check_gurobi_license): an SSH SOCKS tunnel to a
login node carries the licence check, and the Gurobi environment variables
point to the shared licence. The variables are set in os.environ, so every
process started afterwards (Snakemake, solve_network) inherits them.
"""

import logging
import multiprocessing
import os
import socket
import subprocess

logger = logging.getLogger(__name__)

DEFAULT_TUNNEL_PORT = 1080


def tunnel_port(tunnel_config: dict) -> int:
    """
    Local SOCKS port: the configured port plus an offset from the Slurm job id,
    so jobs that share a node do not compete for the same port.
    """
    base = int(tunnel_config.get("tunnel_port", DEFAULT_TUNNEL_PORT))
    return base + int(os.environ.get("SLURM_JOB_ID", 0)) % 1000


def setup_gurobi_tunnel_and_env(tunnel_config: dict) -> subprocess.Popen | None:
    """
    Open the SSH SOCKS tunnel and set the Gurobi environment variables.
    Returns the tunnel process (to be terminated at the end), or None if
    use_tunnel is false or an already open tunnel is reused.
    """
    if not tunnel_config.get("use_tunnel", False):
        return None
    user = os.getenv("USER")
    port = tunnel_port(tunnel_config)
    login_host = tunnel_config["login_host"]
    timeout = tunnel_config.get("timeout_s", 60)

    # BatchMode: never wait for a password/passphrase prompt (a batch job cannot
    # answer one); an optional passphrase-free cluster-internal key logs in
    identity = tunnel_config.get("ssh_identity_file")
    identity_opt = f"-i {os.path.expanduser(identity)} " if identity else ""
    # The backgrounded ssh (-f) keeps the stdout/stderr it was started with for
    # its whole life. They go to a log file: an unread pipe fills up, ssh then
    # blocks on writing and the tunnel silently stops relaying (jobs hung after
    # the solve on urlopen calls through the proxy).
    log_path = os.path.join(
        os.environ.get("SLURM_SUBMIT_DIR", os.getcwd()),
        "cluster",
        "logs",
        f"ssh_tunnel_{os.environ.get('SLURM_JOB_ID', 'local')}.log",
    )
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    # the backgrounded ssh outlives the process that opened it: a second run in
    # the same job finds the port (job-id offset) already served by that tunnel
    if tunnel_alive(tunnel_config):
        logger.info(f"Reusing the SSH tunnel already open on port {port}")
        socks_proc = None
    else:
        socks_proc = _open_tunnel(
            port, identity_opt, user, login_host, timeout, log_path
        )
    _set_gurobi_env(tunnel_config, port)
    return socks_proc


def _open_tunnel(
    port, identity_opt, user, login_host, timeout, log_path
) -> subprocess.Popen:
    ssh_command = (
        f"ssh -fN -D {port} {identity_opt}"
        f"-o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ExitOnForwardFailure=yes "
        f"-o ServerAliveInterval=60 -o ConnectTimeout={timeout} {user}@{login_host}"
    )
    logger.info(f"Opening SSH tunnel to {login_host} on port {port} (log: {log_path})")
    with open(log_path, "ab") as log:
        socks_proc = subprocess.Popen(
            ssh_command, shell=True, stdin=subprocess.DEVNULL, stdout=log, stderr=log
        )
    try:
        # with -f the foreground ssh exits once the tunnel is up
        if socks_proc.wait(timeout=timeout + 2) != 0:
            with open(log_path, errors="replace") as log:
                err = log.read()
            raise RuntimeError(f"SSH tunnel to {login_host} failed:\n{err[-2000:]}")
    except subprocess.TimeoutExpired:
        logger.error("SSH tunnel did not come up in time.")
    return socks_proc


def _set_gurobi_env(tunnel_config: dict, port: int) -> None:
    os.environ["https_proxy"] = f"socks5://127.0.0.1:{port}"
    license_file = os.path.expanduser(tunnel_config["grb_license_file"])
    if not os.path.isfile(license_file):
        raise FileNotFoundError(f"Gurobi licence file not found: {license_file}")
    os.environ["GRB_LICENSE_FILE"] = license_file
    # optional: CA bundle for HTTPS through the tunnel, shared Gurobi installation
    if "ssl_cert_file" in tunnel_config:
        os.environ["SSL_CERT_FILE"] = tunnel_config["ssl_cert_file"]
    if "grb_cafile" in tunnel_config:
        os.environ["GRB_CAFILE"] = tunnel_config["grb_cafile"]
    if "gurobi_home" in tunnel_config:
        os.environ["GUROBI_HOME"] = tunnel_config["gurobi_home"]
        os.environ["PATH"] += f":{os.environ['GUROBI_HOME']}/bin"
        if "LD_LIBRARY_PATH" in os.environ:
            os.environ["LD_LIBRARY_PATH"] += f":{os.environ['GUROBI_HOME']}/lib"
    # no GRB_CURLVERBOSE: its HTTP trace prints the WLS secret key into the logs
    os.environ["GRB_SERVER_TIMEOUT"] = "10"


def tunnel_alive(tunnel_config: dict) -> bool:
    """True if the local SOCKS port of the tunnel accepts connections."""
    if not tunnel_config.get("use_tunnel", False):
        return True
    port = tunnel_port(tunnel_config)
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=5):
            return True
    except OSError:
        return False


def ensure_tunnel(tunnel_config: dict) -> None:
    """
    Reopen the SOCKS tunnel if it has dropped (long jobs lost it after
    ~1.5 h, and every later Gurobi licence request then failed).
    """
    if tunnel_alive(tunnel_config):
        return
    logger.warning("Gurobi licence tunnel is down - reopening it")
    setup_gurobi_tunnel_and_env(tunnel_config)
    if not tunnel_alive(tunnel_config):
        raise RuntimeError("Could not reopen the Gurobi licence tunnel")


def _check_license(queue) -> None:
    import gurobipy

    try:
        env = gurobipy.Env(empty=True)
        env.start()
        env.dispose()
        queue.put(True)
    except gurobipy.GurobiError as e:
        logger.error(f"Gurobi licence check failed: {e}")
        queue.put(False)


def check_gurobi_license(attempts: int = 3, timeout: int = 30) -> bool:
    """
    Start a Gurobi environment in a subprocess (a hanging licence request
    cannot block the caller) and report whether a licence was granted.
    """
    for attempt in range(1, attempts + 1):
        queue = multiprocessing.Queue()
        proc = multiprocessing.Process(target=_check_license, args=(queue,))
        proc.start()
        proc.join(timeout)
        if proc.is_alive():
            proc.terminate()
            logger.warning(f"Licence check timed out (attempt {attempt}/{attempts})")
            continue
        if not queue.empty() and queue.get():
            logger.info("Gurobi licence is available.")
            return True
    return False
