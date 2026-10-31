# ETS/MSR runs on the PIK cluster

Job scripts and drivers for the EU ETS runs with allowance banking (TNAC) and the
Market Stability Reserve (scripts/msr_simulation.py):

| Script | What it does |
|---|---|
| `rolling_msr_eur28_adm.sbatch` | Rolling window 2025-2060 (two periods per window) with the MSR loop (`scripts/run_rolling_msr.py` via `cluster/run_rolling_msr.py`); 2025 at a fixed allowance price of 73 EUR/t; first without, then with a non-ETS cap (-65 % by 2050) |
| `perfect_2060_msr.sbatch` | Perfect foresight 2025-2060 with the MSR loop, starting from the supply of a rolling run (`cluster/run_perfect_msr_2060.py`) |
| `verify_pf_dispatch.sbatch` | Checks a perfect-foresight result (a rolling window or a PF run, `NETWORK`) by dispatching every period as a single-year network (`scripts/verify_pf_dispatch.py`) |

The setup is `config/config.ets_eur28.yaml`: 28 countries (EU27 without CY/MT, plus GB,
NO, CH), one node per country, 730 time segments, TYNDP 2026 commodity prices. Further
config files go in `CONFIGS` (e.g. `--export=ALL,CONFIGS=config/my_overlay.yaml`). The
drivers build the shared resources (`resources/ets_eur28/`), the grid path and the
myopic 2025 seed (`results/ets_eur28_seed2025/`) themselves on the first run; each run
keeps its own composed networks. Gurobi barrier without crossover. All drivers store
their progress, so a job that hits the 24 h limit continues where it stopped when
submitted again.

`build_eur28_adm.sbatch`, `build_variant.py` and `make_bundle.sh` belong to the earlier
workflow (before PyPSA-Eur v2026.09) and no longer work.

## Resources (measured)

| Job | Cores / memory | Run time |
|---|---|---|
| Rolling window, 28 nodes, 730seg | 32 / 150 GB | ~6 h per variant (16-20 solves of ~20-25 min) |
| Perfect foresight, 8 periods, 730seg | 64 / 320 GB | 1.5-2 h per iteration |

QoS `priority` allows 64 CPUs per user and counts memory as CPUs (~5.4 GB each), so a
job above ~340 GB never starts there; use `--partition=standard --qos=short` for it.

## 1. Transfer

Code: clone the repository on the cluster, or copy a commit from the laptop (Git Bash):

```bash
git archive --format=tar HEAD | gzip > code.tar.gz
scp code.tar.gz pik-cluster:/p/tmp/<user>/
# on the cluster, in an empty folder:  tar -xzf ../code.tar.gz
```

Data: `data/` is gitignored. Compute nodes are offline, so everything the workflow
downloads must be there before a job starts. Reuse an existing data folder without
extra space as hard links (`cp -aln <old checkout>/data/. data/`), copy files only the
laptop has (e.g. manual downloads, `data/costs/archive/v0.15.0/costs_20{55,60}.csv`),
then check on a login node that nothing is left to download:

```bash
pixi run snakemake --configfile config/config.ets_eur28.yaml -n --quiet rules     results/ets_eur28/networks/solved_2060.nc      # no retrieve_* jobs may remain
```

Missing downloads can be run on the login node (`--until retrieve_<name>`).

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
runs locally, because they call only a few rules per solve (`compose_network`,
`solve_network`) and with the profile their resources would come from the
rule definitions: the solve would get `solving: mem` (30 GB) and 6 h,
`compose_network` the profile default of 1 GB / 20 min - both far too little. `restart-times: 2` would also rerun a
failed multi-hour solve twice. Partition (`priority`) and the excluded node follow the profile.

The driver keeps `--rerun-triggers mtime` (the profile uses `code`/`input`/`params`): the
ETS settings reach the solves through environment variables, which Snakemake does not
track, so the drivers decide themselves what to rebuild (they delete the composed and
solved networks of a window before building it). Compute nodes are offline; `storage-cached-http-skip-remote-checks`
is set in the driver as in the profile, and nothing needs downloading.

## 4. Submit

From the repo root, after checking the `#SBATCH` lines (partition, qos). The job scripts
contain no SLURM account; set yours once, e.g. in `~/.bashrc`:

```bash
export SBATCH_ACCOUNT=<your account>
```

```bash
mkdir -p cluster/logs                          # SLURM opens the log files before the script runs
sbatch cluster/rolling_msr_eur28_adm.sbatch    # rolling window with the MSR (builds the resources)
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
  net emissions, prices, model and MSR TNAC), `results/<run>/msr_state.csv` (per year:
  cap, supply, intake, release, TNAC, MSR stock), the solved windows
  `results/<run>/windows/window_<P1>_<P2>.nc` and the committed periods
  `results/<run>/committed/committed_<P1>.nc`.
- Perfect foresight: `results/<run>/pfmsr_state.json` (per iteration) and
  `results/<run>/networks/final.nc`.
- ETS prices per period (EUR/t) are also stored in the networks' `meta`.

## Troubleshooting

- **Out of memory**: raise `--mem`, or reduce `--cpus-per-task` (threads add some memory).
- **Infeasible**: the job stops with a traceback; computing the infeasible subsystem can take
  hours on this model size, so cancel it (`scancel <jobid>`) and diagnose with smaller runs.
- **Snakemake tries to download**: a dataset is missing in `data/` (see 1. Transfer).
- **Locked directory** after a killed job: `pixi run snakemake --configfile config/config.ets_eur28.yaml --unlock`.
