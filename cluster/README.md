# ETS/MSR runs on the PIK cluster

Job scripts and drivers for the EU ETS runs with allowance banking (TNAC) and the
Market Stability Reserve (scripts/msr_simulation.py):

| Script | What it does |
|---|---|
| `build_eur28_adm.sbatch` | Base run for 28 countries (EU27 without CY/MT, plus GB, NO, CH), one node per country, TYNDP 2026 commodity prices (`cluster/build_variant.py`) |
| `rolling_msr_eur28_adm.sbatch` | Rolling window 2025-2060 (two periods per window) with the MSR loop; 2025 at a fixed allowance price of 73 EUR/t; first without, then with a non-ETS cap (-65 % by 2050) (`cluster/run_rolling_msr.py`) |
| `perfect_2060_msr.sbatch` | Perfect foresight 2025-2060 with the MSR loop, starting from the supply of a rolling run (`cluster/run_perfect_msr_2060.py`) |
| `verify_pf_dispatch.sbatch` | Checks a perfect-foresight result by dispatching every period as a single-year network (`scripts/verify_pf_dispatch.py`) |

Time resolution 730 segments (`RES`, e.g. `--export=ALL,RES=50seg` for quick tests),
Gurobi barrier without crossover. All drivers store their progress, so a job that hits
the 24 h limit continues where it stopped when submitted again.

## Resources (measured)

| Job | Cores / memory | Run time |
|---|---|---|
| Rolling window, 28 nodes, 730seg | 32 / 150 GB | ~6 h per variant (16-20 solves of ~20-25 min) |
| Perfect foresight, 8 periods, 730seg | 64 / 320 GB | 1.5-2 h per iteration |

QoS `priority` allows 64 CPUs per user and counts memory as CPUs (~5.4 GB each), so a
job above ~340 GB never starts there; use `--partition=standard --qos=short` for it.

## 1. Transfer

Option A, archive of a laptop run (code, configs, data and the run's `resources/`). On the laptop, in Git Bash:

```bash
bash cluster/make_bundle.sh                 # creates pypsa_cluster_bundle.tar.gz (~5-6 GB)
scp pypsa_cluster_bundle.tar.gz pik-cluster:/p/tmp/<user>/
```

On the cluster:

```bash
mkdir -p /p/tmp/<user>/pypsa-adb-industry && cd /p/tmp/<user>/pypsa-adb-industry
tar -xzf ../pypsa_cluster_bundle.tar.gz
```

Option B, git: clone the repository on the cluster, then copy the gitignored inputs:
`data/` except `data/cutout` (including `data/costs/primary/v0.13.3/costs_20{45,55,60}.csv`)
and, to reuse a laptop run, its `resources/<run>/`.

## 2. Environment

```bash
curl -fsSL https://pixi.sh/install.sh | bash   # if pixi is not available
pixi install                                    # uses pixi.lock, same versions as the laptop
pixi run python -c "import gurobipy, pypsa; print(gurobipy.gurobi.version(), pypsa.__version__)"
```

## 3. Gurobi licence

A laptop licence (academic named-user, tied to `HOSTNAME`/`HOSTID`) only works on
that machine; Gurobi rejects it on cluster nodes, and a named-user key generated on the
cluster would be tied to the node it was activated on. Use your own **academic WLS licence**
instead (free, from the Gurobi user portal: Licenses -> Request -> "WLS Academic"). It is
not tied to a machine and does not depend on the Gurobi version, but needs internet.

Compute nodes are offline, so the driver uses the setup of pik-piam/pypsa-eur-iam
(`scripts/remind/_remind_helpers.py`, `setup_gurobi_tunnel_and_env`): it opens an SSH SOCKS
tunnel to a login node (`ssh -fN -D 26998 $USER@login02`), routes HTTPS through it and points
`GRB_LICENSE_FILE` at your licence. Settings: `cluster/gurobi_tunnel.yaml`.

1. Download the WLS `gurobi.lic` (it contains `WLSACCESSID`, `WLSSECRET`, `LICENSEID`), copy it
   to the cluster and keep it private:

   In PowerShell (`pik-cluster` is the alias for `hpc.pik-potsdam.de` in `~/.ssh/config`):

   ```powershell
   scp "<local path to>\gurobi.lic" pik-cluster:~/gurobi.lic
   ssh pik-cluster "chmod 600 ~/gurobi.lic && grep -E '^(WLSACCESSID|LICENSEID)' ~/gurobi.lic"
   ```

   Do not put it into the repo or the bundle. Another location: set `grb_license_file` in
   `gurobi_tunnel.yaml`.
2. Check that compute nodes can SSH to the login node without a password: from an
   interactive job, `ssh login02 hostname` must work without a prompt.
3. Test in an interactive job (`srun --pty --partition=priority --time=00:20:00 bash`):

   ```bash
   pixi run python -c "
   import sys, yaml; sys.path.insert(0, 'cluster')
   from gurobi_hpc import setup_gurobi_tunnel_and_env, check_gurobi_license
   t = setup_gurobi_tunnel_and_env(yaml.safe_load(open('cluster/gurobi_tunnel.yaml')))
   print('licence ok:', check_gurobi_license()); t and t.terminate()"
   ```

   If it fails with certificate errors, uncomment `ssl_cert_file`/`grb_cafile` in
   `gurobi_tunnel.yaml` (the CA bundle pypsa-eur-iam uses at PIK).

At job start the drivers check the licence before building any network, so a missing
or rejected licence ends the job within a minute. A WLS licence allows a limited number
of simultaneous sessions, so several jobs at the same time may need several free sessions.

## Relation to `pik_hpc_profile_smk8`

The PIK Snakemake profile (pik-piam/pypsa-eur-iam) submits every rule as its own SLURM
job via the SLURM executor. These drivers instead use one allocation in which Snakemake
runs locally, because they call only a few rules per solve (e.g. `prepare_perfect_foresight`,
`solve_sector_network_perfect`) and with the profile their resources would come from the
rule definitions: the solve would get `solving: mem` (30 GB) and 6 h,
`prepare_perfect_foresight` the profile default of 1 GB / 20 min - both far too little. `restart-times: 2` would also rerun a
failed multi-hour solve twice. Partition (`priority`) and the excluded node follow the profile.

The driver keeps `--rerun-triggers mtime` (the profile uses `code`/`input`/`params`): the
archive does not carry Snakemake's metadata, and the scripts changed after the input
networks were built, so a code trigger could rebuild upstream rules instead of reusing the
copied `resources/`. Compute nodes are offline; `storage-cached-http-skip-remote-checks`
is set in the driver as in the profile, and nothing needs downloading.

## 4. Submit

From the repo root, after checking the `#SBATCH` lines (partition, qos). The job scripts
contain no SLURM account; set yours once, e.g. in `~/.bashrc`:

```bash
export SBATCH_ACCOUNT=<your account>
```

```bash
mkdir -p cluster/logs                          # SLURM opens the log files before the script runs
sbatch cluster/build_eur28_adm.sbatch          # base run, once
sbatch cluster/rolling_msr_eur28_adm.sbatch    # rolling window with the MSR
sbatch cluster/perfect_2060_msr.sbatch         # perfect foresight with the MSR
```

If a job ends immediately (`JobState=FAILED` right after the start), check that
`cluster/logs/` exists; without it SLURM cannot write the log and the job fails silently.

Monitor:

```bash
squeue -u $USER
grep committed cluster/logs/<job name>-<jobid>.out   # rolling: one line per committed window
```

## 5. Results

- Rolling window: `results/<run>/rolling_msr_summary.json` (per window: iterations, supply,
  net emissions, prices, model and MSR TNAC) and `results/<run>/msr_state.csv` (per year:
  cap, supply, intake, release, TNAC, MSR stock).
- Perfect foresight: `results/<run>/pfmsr_state.json` (per iteration) and
  `results/<run>/networks/final.nc`.
- ETS prices per period (EUR/t) are also stored in the networks' `meta`.

## Troubleshooting

- **Out of memory**: raise `--mem`, or reduce `--cpus-per-task` (threads add some memory).
- **Infeasible**: the job stops with a traceback; computing the infeasible subsystem can take
  hours on this model size, so cancel it (`scancel <jobid>`) and diagnose with smaller runs.
- **Snakemake tries to rebuild inputs**: the archive includes all inputs of this run. If it
  still wants to rerun upstream rules, check that file timestamps survived the transfer
  (`tar` keeps them) and that `resources/<run>/` is complete.
- **Locked directory** after a killed job: `pixi run snakemake --configfile <the run's config> --unlock`.
