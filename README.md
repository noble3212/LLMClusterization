# LLMClusterization
Spent 2 hours fighting the required packages. However this is supposed to allow a local model from huggingface etc. To be able to run on multiple nodes. Please note 10GB eth. is reccomended. 


# 🖥️ VRAM-Aware DeepSpeed Multi-Node Cluster for Hugging Face 70B Models

This repository, **`clusterization`**, demonstrates how to run a **single Hugging Face 70B model** (e.g., Meta-LLaMA-3-70B-Instruct) across **multiple nodes with heterogeneous GPUs** using **DeepSpeed inference**. The system automatically detects GPU VRAM and applies 4-bit quantization on smaller GPUs.

---

## ✅ Features

- Runs a **single large model** across multiple nodes
- Supports **heterogeneous GPUs** (1080 Ti, 3060, 1070, etc.)
- Automatically detects **GPU VRAM** and chooses **FP16 / 4-bit inference**
- Simple **one-command launch** for each node
- Tested on **Ubuntu 24.04** with CUDA 11.8+
- Compatible with Hugging Face Transformers

---

## 🛠️ Prerequisites

Install on **all nodes**:

```bash
sudo apt update && sudo apt upgrade -y
sudo apt install python3.11 python3.11-venv python3.11-dev -y

# Create virtual environment
python3.11 -m venv ~/clusterization/venv
source ~/clusterization/venv/bin/activate

# Install packages
pip install --upgrade pip
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install transformers accelerate deepspeed bitsandbytes
