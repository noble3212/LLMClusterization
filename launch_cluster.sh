#!/bin/bash
# USAGE: NODE_RANK=<0|1> MASTER_ADDR=<IP> ./launch_cluster.sh

export NUM_NODES=2
export NODE_RANK=${NODE_RANK:-0}
export MASTER_ADDR=${MASTER_ADDR:-192.168.1.10}
export MASTER_PORT=${MASTER_PORT:-29500}

echo "Starting DeepSpeed cluster..."
deepspeed --num_nodes $NUM_NODES --num_gpus 1 \
    --node_rank $NODE_RANK \
    run_distributed_model.py
