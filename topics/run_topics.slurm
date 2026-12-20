#!/bin/bash
#SBATCH --job-name=leibham-topics
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
# ---- EDIT for your cluster -------------------------------------------------
##SBATCH --partition=gpu
##SBATCH --account=my-project
# -----------------------------------------------------------------------------
#
# Submit from code/topics/:
#     mkdir -p logs && sbatch run_topics.slurm
# Sensitivity runs (separate output folders):
#     sbatch --export=ALL,TAG=cw200,EXTRA_ARGS="--chunk-words 200" run_topics.slurm
#     sbatch --export=ALL,TAG=nocap,EXTRA_ARGS="--group-cap 0 --models joint" run_topics.slurm
# Only re-fit / re-analyse (after editing config.OVERRIDES or label files):
#     sbatch --export=ALL,STEPS="fit analyze" run_topics.slurm
set -euo pipefail

# ---- EDIT for your cluster (same as in setup_env.sh) ------------------------
# module purge
# module load Python/3.11.5-GCCcore-13.2.0
ENV_DIR="${ENV_DIR:-$HOME/envs/leibham-topics}"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
# -----------------------------------------------------------------------------

STEPS="${STEPS:-all}"
TAG="${TAG:-main}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
source "$ENV_DIR/bin/activate"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1      # model was downloaded by setup_env.sh
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export NUMBA_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MPLBACKEND=Agg

OUT="output_${TAG}"
echo "Job ${SLURM_JOB_ID:-local} on $(hostname) | steps=$STEPS | out=$OUT | extra=$EXTRA_ARGS"
nvidia-smi || true
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"

# shellcheck disable=SC2086
python -u pipeline.py $STEPS --out "$OUT" $EXTRA_ARGS

# snapshot of the results (small files only; cache/ and models/ stay in $OUT)
SNAP="results_${TAG}_$(date +%Y%m%d-%H%M)"
cp -r "$OUT/results" "$SNAP"
echo "Results copied to $(pwd)/$SNAP"
