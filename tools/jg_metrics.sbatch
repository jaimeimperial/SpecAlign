#!/bin/bash -l
# JasperGold metrics as a Slurm batch job. A template: set the partition,
# account and resource lines for your cluster before submitting.
#
#   sbatch tools/jg_metrics.sbatch                          # all designs
#   sbatch tools/jg_metrics.sbatch --designs uart --no-coverage
#   sbatch --time=04:00:00 tools/jg_metrics.sbatch --baseline
#
# Arguments are passed straight to tools/jg_metrics.py. Submit from the
# repository root; the log lands there as jg_metrics_<jobid>.out.
#
# Environment (set these in your shell, or uncomment the lines below):
#   JG_HOME        JasperGold installation; $JG_HOME/bin is added to PATH.
#                  Leave unset if `jg` is already on PATH.
#   CDS_LIC_FILE   your Cadence license server, port@host
#   PYTHON         Python 3 interpreter (default: python3). jg_metrics.py uses
#                  only the standard library.

#SBATCH --job-name=jg_metrics
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=%x_%j.out
##SBATCH --partition=<partition>
##SBATCH --account=<account>

set -euo pipefail

# export JG_HOME=/path/to/jasper
# export CDS_LIC_FILE=<port>@<license-host>

if [ -n "${JG_HOME:-}" ]; then
    export PATH="$JG_HOME/bin:$PATH"
fi
command -v jg >/dev/null || { echo "jg not found: set JG_HOME or add it to PATH" >&2; exit 1; }

cd "${SLURM_SUBMIT_DIR:-$PWD}"
echo "[$(date)] $(hostname) job ${SLURM_JOB_ID:-local}: jg_metrics.py $*"
# jg_metrics.py caps JasperGold's engine jobs to the CPUs Slurm allocated
# (--cpus-per-task above, less one), so the job stays inside its allocation.
"${PYTHON:-python3}" -u tools/jg_metrics.py "$@"
echo "[$(date)] done"
