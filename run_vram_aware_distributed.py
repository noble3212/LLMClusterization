import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import deepspeed
import subprocess

# === CONFIG ===
MODEL_NAME = "meta-llama/Meta-Llama-3-70B-Instruct"
MAX_NEW_TOKENS = 50

# === GPU VRAM Detection ===
def get_gpu_vram():
    try:
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"]
        ).decode().strip().split("\n")
        return [int(x)//1024 for x in output]  # GB
    except Exception as e:
        print("Failed to detect GPU VRAM, defaulting to 8GB")
        return [8]

gpu_vram_list = get_gpu_vram()
print(f"Detected GPUs VRAM (GB): {gpu_vram_list}")

# === Choose dtype / quantization based on smallest GPU ===
dtype = torch.float16
use_4bit = False
if min(gpu_vram_list) < 12:
    try:
        from transformers import BitsAndBytesConfig
        bnb_config = BitsAndBytesConfig(load_in_4bit=True)
        use_4bit = True
        print("Using 4-bit quantization for small GPUs")
    except ImportError:
        print("bitsandbytes not installed, using float16")

# === Load model and tokenizer ===
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

if use_4bit:
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, device_map="auto", quantization_config=bnb_config)
else:
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=dtype)

# === DeepSpeed Multi-node Setup ===
num_nodes = int(os.environ.get("NUM_NODES", 2))
node_rank = int(os.environ.get("NODE_RANK", 0))
master_addr = os.environ.get("MASTER_ADDR", "192.168.1.10")
master_port = int(os.environ.get("MASTER_PORT", 29500))

# === Automatic layer allocation based on VRAM ===
# DeepSpeed handles tensor parallelism, here we just set mp_size=num_nodes
model = deepspeed.init_inference(
    model,
    mp_size=num_nodes,
    dtype=dtype,
    replace_method="auto"
)

# === Run prompt ===
prompt = "Write a short poem about heterogeneous GPU AI clustering:"
inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

with torch.no_grad():
    outputs = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS)

print(tokenizer.decode(outputs[0], skip_special_tokens=True))
