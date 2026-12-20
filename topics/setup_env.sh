#!/bin/bash
# One-off environment setup. Run on the LOGIN node (needs internet):
#     bash setup_env.sh
# Creates a venv, installs the pinned requirements and downloads the embedding
# model into $HF_HOME so that compute nodes can run offline.
set -euo pipefail

# ---- EDIT for your cluster -------------------------------------------------
# module purge
# module load Python/3.11.5-GCCcore-13.2.0      # e.g. `module avail python`
# module load CUDA/12.4.0                       # only needed if torch can't find CUDA
ENV_DIR="${ENV_DIR:-$HOME/envs/leibham-topics}"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
EMBED_MODEL="${EMBED_MODEL:-sentence-transformers/all-mpnet-base-v2}"
# Set TORCH_INDEX=https://download.pytorch.org/whl/cu118 if the GPU driver predates CUDA 12.
TORCH_INDEX="${TORCH_INDEX:-}"
# -----------------------------------------------------------------------------

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

python3 --version
python3 -m venv "$ENV_DIR"
source "$ENV_DIR/bin/activate"
pip install --upgrade pip wheel
if [ -n "$TORCH_INDEX" ]; then
    pip install torch==2.5.1 --index-url "$TORCH_INDEX"
fi
pip install -r "$HERE/requirements.txt"

python - <<EOF
from sentence_transformers import SentenceTransformer
SentenceTransformer("$EMBED_MODEL")
import bertopic, gensim, hdbscan, umap, torch
print("OK: bertopic", bertopic.__version__, "| torch", torch.__version__, "| CUDA build", torch.version.cuda)
EOF

echo "Environment ready: $ENV_DIR (HF_HOME=$HF_HOME)"
