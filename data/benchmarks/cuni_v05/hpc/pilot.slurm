#!/usr/bin/env bash
#SBATCH --job-name=alloyphase
#SBATCH --array=0-2%2
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --output=/tmp/v05-final-slurm/logs/%A_%a.log
set -euo pipefail
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
ARRAY_INDEX="${SLURM_ARRAY_TASK_ID:?Missing array index}"
TASK_ID="$(sed -n "$((ARRAY_INDEX+1))p" /tmp/v05-final-slurm/task_indices.txt)"
[[ "$TASK_ID" =~ ^[0-9]+$ ]] || { echo "Invalid array task mapping" >&2; exit 2; }
cd /workspace/scratch/a9d5d9d8b8af/alloyphase
exec python /workspace/scratch/a9d5d9d8b8af/alloyphase/campaign_cli.py worker /tmp/v05-bench-campaign --index "$TASK_ID"
