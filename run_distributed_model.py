import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import deepspeed
import os

# === CONFIGURATION ===
MODEL_NAME = "DeepSeek/DeepSeek-70B"
MAX_NEW_TOKENS = 32768

# === GPU Detection ===
import subprocess

def get_gpu_vram():
    try:
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"]
        ).decode().strip().split("\n")
        return [int(x)//1024 for x in output]  # GB
    except:
        return [8]  # fallback

gpu_vram_list = get_gpu_vram()
print(f"Detected GPUs VRAM (GB): {gpu_vram_list}")

# === MODEL LOADING ===
dtype = torch.float16  # 16-bit by default
if min(gpu_vram_list) < 12:
    # small GPU fallback
    from transformers import BitsAndBytesConfig
    bnb_config = BitsAndBytesConfig(load_in_4bit=True)
    print("Using 4-bit quantization for small GPU")
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, device_map="auto", quantization_config=bnb_config)
else:
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=dtype)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# === DEEPSPEED DISTRIBUTED SETUP ===
num_nodes = int(os.environ.get("NUM_NODES", 2))
node_rank = int(os.environ.get("NODE_RANK", 0))
master_addr = os.environ.get("MASTER_ADDR", "192.168.1.10")
master_port = int(os.environ.get("MASTER_PORT", 29500))

model = deepspeed.init_inference(
    model,
    mp_size=num_nodes,
    dtype=dtype,
    replace_method="auto"
)

# === SIMPLE PROMPT TEST ===
prompt = "Write a short poem about AI clustering on a LAN:"
inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

with torch.no_grad():
    outputs = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS)

print(tokenizer.decode(outputs[0], skip_special_tokens=True))
