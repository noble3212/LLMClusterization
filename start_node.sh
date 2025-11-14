#!/bin/bash
# ==============================================
# start_node.sh
# Start DeepSpeed AI node for inference only
# ==============================================

# -----------------------------
# CONFIGURATION
# -----------------------------
NODE_RANK=${NODE_RANK:-0}            # default to 0
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1} # default to localhost
MASTER_PORT=${MASTER_PORT:-29500}    # default port
NUM_NODES=${NUM_NODES:-1}           # single-node for now
NUM_GPUS=$(nvidia-smi --list-gpus | wc -l)

# Paths for CUDA
export CUDA_HOME=/usr
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH

# Virtual environment
VENV_PATH="$HOME/clusterization/ai_cluster_venv"
if [ ! -d "$VENV_PATH" ]; then
    echo "[INFO] Creating virtual environment..."
    python3 -m venv "$VENV_PATH"
fi
source "$VENV_PATH/bin/activate"

# Ensure pip and packages
pip install --upgrade pip
pip install numpy==1.26.3 deepspeed torch==2.2.0+cu121 torchvision==0.17.0+cu121 torchaudio==2.2.0+cu121 -f https://download.pytorch.org/whl/torch_stable.html

# -----------------------------
# RUN INFERENCE SCRIPT
# -----------------------------
# Replace "your_model_inference.py" with your actual script
MODEL_SCRIPT="$HOME/clusterization/run_distributed_model.py"

echo "[INFO] Launching DeepSpeed node..."
deepspeed --num_nodes $NUM_NODES --num_gpus $NUM_GPUS --node_rank $NODE_RANK --master_addr $MASTER_ADDR --master_port $MASTER_PORT "$MODEL_SCRIPT"
