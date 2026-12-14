#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
set -euo pipefail
: "${REPO:?PhaseMoE checkout}" "${ENV_DIR:?pinned Linux environment}"
: "${SNAPSHOT:?local model snapshot}" "${DEVICE:?device profile}" "${RESULTS:?scratch output parent}"
cd "$REPO"
export HF_HUB_OFFLINE=1
export TRITON_CACHE_DIR="${SLURM_TMPDIR:-$RESULTS}/triton-$SLURM_JOB_ID"
mkdir -p "$RESULTS"
srun "$ENV_DIR/bin/python" -m vllm_main_integration.phase_2_handoff.run_device \
    --device "$DEVICE" --snapshot "$SNAPSHOT" --output "$RESULTS/${DEVICE}-${SLURM_JOB_ID}"
