# Shared setup sourced by the Slurm scripts: work from the submit directory, stay offline (compute
# nodes have no internet), and activate the environment named by VENV, or the script's default.
# A cluster account other than the default one is selected by exporting SBATCH_ACCOUNT.
#
#   source hpc/env.sh <default_venv>
cd "${SLURM_SUBMIT_DIR}"
export HF_HUB_OFFLINE=1 WANDB_MODE=offline PYTHONUNBUFFERED=1 PYTHONPATH="${SLURM_SUBMIT_DIR}"
unset ROCR_VISIBLE_DEVICES  # Slurm sets it, and verl rejects it alongside CUDA_VISIBLE_DEVICES.
source "${VENV:-$1}/bin/activate"
