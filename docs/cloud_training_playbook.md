# GCP Cloud Fine-Tuning Playbook: Kimi (Moonlight-16B) & CAD-LLM

> **Project:** CAD-LLM Lab (`cad-llm-lab`)  
> **Target:** 3D Parametric CAD Generation with CadQuery  
> **Model:** `moonshotai/Moonlight-16B-A3B-Instruct` (Kimi Open-Weight MoE)  
> **Infrastructure:** Google Cloud Platform (GCP) · Mumbai (`asia-south1-b`) · `g2-standard-8` (1× NVIDIA L4 24GB)  
> **Dataset:** 99,236 clean CadQuery text-to-code training pairs  

---

## Executive Summary

This playbook documents the complete end-to-end cloud migration and fine-tuning setup executed to scale CAD-LLM from local Apple Silicon (M4 MacBook Air, 16GB) to an enterprise-grade cloud GPU environment. 

### Why Cloud Migration?
While local fine-tuning on M4 (Qwen2.5-Coder-3B, 500 steps) achieved a **66.7% solid verification rate**, scaling to 16B+ models and large context lengths exceeded local unified memory and disk limits. Transitioning to GCP provides dedicated 24GB GDDR6 GPU VRAM and 150GB persistent storage at a spot cost of **~₹36/hour**.

---

## 1. Cloud Architecture & Infrastructure Matrix

### Compute & Storage Provisioning
| Component | Specification | Purpose / Notes |
|---|---|---|
| **Instance Name** | `instance-20261027-120233` | GCP Compute Engine VM |
| **Zone / Region** | `asia-south1-b` (Mumbai) | Low latency, compliant data locality |
| **Machine Type** | `g2-standard-8` | 8 vCPUs, 32 GB System RAM |
| **Accelerator** | 1× **NVIDIA L4** (24 GB GDDR6) | Ada Lovelace architecture, FP8/BF16/Int4 native |
| **Boot Disk** | 50 GB standard (`/dev/nvme0n1p1`) | OS (Ubuntu 22.04 LTS), base packages |
| **Data Disk** | **150 GB persistent** (`/dev/nvme0n2`) | Formatted `ext4`, mounted at `/mnt/data`, added to `/etc/fstab` |
| **Swap Space** | 8.0 GB file on `/mnt/data/swapfile` | Eliminates virtual memory allocation errors during training |

### Cost Economics
* **Spot Instance Cost:** ~\$0.372/hr (≈₹36/hr)
* **On-Demand Cost:** ~\$0.889/hr (≈₹85/hr)
* **150 GB Persistent Disk:** ~\$18/mo (≈₹1,730/mo) — billed even when VM is stopped
* **Rule:** Always shut down the VM (`instances stop`) when not training. Persistent disk preserves all data.

---

## 2. Model Selection: Decoupling "Kimi" & Architecture

| Model Candidate | Architecture | Total Params | Active Params | 4-bit VRAM | L4 24GB Status | Decision |
|---|---|---|---|---|---|---|
| **`moonshotai/Moonlight-16B-A3B-Instruct`** | MoE (DeepSeek-V3 style) | 16.2 B | ~3.0 B | ~10 GB | ✅ Fits comfortably | **Selected: Champion Run** |
| **`Qwen/Qwen3-14B`** | Dense | 14 B | 14 B | ~9 GB | ✅ Fits comfortably | Baseline Comparison |
| **`Qwen/Qwen3-Coder-30B-A3B-Instruct`** | MoE | 30.5 B | ~3.3 B | ~18 GB | ⚠️ Extremely tight | Reserve for multi-GPU |

### Why Moonlight-16B?
Moonshot AI's flagship commercial models (kimi.ai) are closed-source API endpoints. However, Moonshot officially open-sourced **`Moonlight-16B-A3B-Instruct`** on Hugging Face under Apache 2.0. With 16B total parameters and only ~3B active per token, it delivers high reasoning throughput while fitting into **10 GB VRAM** in 4-bit NF4 precision.

---

## 3. Storage Setup & Disk Configuration

The default 50 GB boot disk is too small for large model weights (Moonlight BF16 shards = ~32 GB). All environments, caches, datasets, and checkpoints were anchored to `/mnt/data`.

### Mounting & Swap Setup Commands
```bash
# 1. Format and mount data disk
sudo mkfs.ext4 /dev/nvme0n2
sudo mkdir -p /mnt/data
sudo mount /dev/nvme0n2 /mnt/data
sudo chown -R $USER:$USER /mnt/data

# 2. Persist in /etc/fstab
echo "UUID=$(sudo blkid -s UUID -o value /dev/nvme0n2) /mnt/data ext4 defaults,nofail 0 2" | sudo tee -a /etc/fstab

# 3. Create 8GB swapfile (prevents fork & out-of-virtual-memory errors)
sudo fallocate -l 8G /mnt/data/swapfile
sudo chmod 600 /mnt/data/swapfile
sudo mkswap /mnt/data/swapfile
sudo swapon /mnt/data/swapfile

# 4. Route Hugging Face cache to 150GB disk
mkdir -p /mnt/data/cache/huggingface
export HF_HOME="/mnt/data/cache/huggingface"
```

---

## 4. Software Stack & Environment Locking

Due to rapid updates in PyTorch, CUDA, Unsloth, and Transformers, multiple version conflicts were encountered and resolved.

### Tested & Validated Dependency Matrix
* **OS:** Ubuntu 22.04.5 LTS (Linux Kernel 6.8.0-1070-gcp)
* **NVIDIA Driver:** 615.71.10 (CUDA UMD 13.4)
* **Python:** 3.10 / 3.11 Virtual Environment (`/mnt/data/cad-llm-cloud/.venv`)
* **PyTorch:** `2.6.0+cu124` (provides `torch.int1` and native CUDA 12.4 support)
* **Transformers:** `4.51.3`
* **PEFT:** `0.13.2`
* **TRL:** `0.11.4`
* **BitsAndBytes:** `>=0.43.0`
* **Auxiliary:** `tiktoken`, `einops`, `sentencepiece`, `protobuf`, `datasets`, `accelerate`

---

## 5. Dataset Ingestion Pipeline

Instead of uploading 150MB over consumer home broadband, the dataset was fetched directly from the upstream Hugging Face repository in **under 10 seconds** at 25 MB/s.

### Direct Ingestion Script
```python
import json, os
from huggingface_hub import hf_hub_download

os.makedirs('/mnt/data/cad-llm-cloud/data', exist_ok=True)

splits = [
    ('train', 'data/data_train.jsonl'),
    ('valid', 'data/data_val.jsonl'),
]

for split, src in splits:
  raw_path = hf_hub_download(
      repo_id='ricemonster/IEEE-T-ASE', filename=src, repo_type='model'
  )
  out_path = f'/mnt/data/cad-llm-cloud/data/{split}.jsonl'
  count = 0
  with open(raw_path) as fin, open(out_path, 'w') as fout:
    for line in fin:
      item = json.loads(line)
      record = {
          'messages': [
              {
                  'role': 'system',
                  'content': (
                      'You are an expert CAD engineer. Generate clean, valid'
                      ' CadQuery Python code that creates the requested 3D'
                      ' model. Assign the final CAD solid or assembly to'
                      ' `result`.'
                  ),
              },
              {'role': 'user', 'content': item['input']},
              {'role': 'assistant', 'content': item['output']},
          ]
      }
      fout.write(json.dumps(record) + '\n')
      count += 1
  print(f'Saved {split}: {count:,} samples -> {out_path}')
```

**Result:**
* `train.jsonl`: **99,236 samples**
* `valid.jsonl`: **5,513 samples**

---

## 6. The Production Training Script (`scripts/train_cloud.py`)

This script implements:
1. **4-bit NF4 Quantization** via BitsAndBytes (double quantization + bfloat16 compute).
2. **LoRA Fine-Tuning** on attention and MLP linear projections (Rank 16, Alpha 32).
3. **MoE Router Protection:** Explicit exclusion of the router gate layer from LoRA.
4. **Dynamic Sequence Padding:** Batched to multiples of 8 via `DataCollatorForSeq2Seq`.
5. **Memory Optimization:** Batch size = 1, Gradient Accumulation = 16 (Effective Batch = 16), Gradient Checkpointing active.

```python
import json, os, sys
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)

# 1. Environment & Caching
os.environ["HF_HOME"] = "/mnt/data/cache/huggingface"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

MODEL_ID = "moonshotai/Moonlight-16B-A3B-Instruct"
TRAIN_FILE = "/mnt/data/cad-llm-cloud/data/train.jsonl"
VALID_FILE = "/mnt/data/cad-llm-cloud/data/valid.jsonl"
OUTPUT_DIR = "/mnt/data/cad-llm-cloud/adapters/moonlight_cad_v1"
MAX_LEN = 1024

# 2. Tokenizer
print("1. Loading Tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
if tokenizer.pad_token is None:
  tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

# 3. 4-bit Model Loading
print("2. Loading Model in 4-bit NF4...")
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True,
    torch_dtype=torch.bfloat16,
)
model.config.use_cache = False
model.config.trust_remote_code = True

# Gradient checkpointing & grad hooks
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
model.enable_input_require_grads()

# 4. LoRA Adapter Configuration
print("3. Applying LoRA Adapter...")
peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)
model = get_peft_model(model, peft_config)
model.print_trainable_parameters()


# 5. Dataset Processing
def process_jsonl(path, max_records=None):
  data = []
  with open(path) as f:
    for i, line in enumerate(f):
      if max_records and i >= max_records:
        break
      try:
        msgs = json.loads(line)["messages"]
        tokenized = tokenizer.apply_chat_template(
            msgs,
            tokenize=True,
            max_length=MAX_LEN,
            truncation=True,
            add_generation_prompt=False,
        )
        data.append({
            "input_ids": tokenized,
            "attention_mask": [1] * len(tokenized),
            "labels": list(tokenized),
        })
      except Exception:
        continue
  return Dataset.from_list(data)


print("4. Pre-tokenizing Datasets...")
train_dataset = process_jsonl(TRAIN_FILE)
valid_dataset = process_jsonl(VALID_FILE, max_records=500)
print(
    f"Dataset ready -> Train: {len(train_dataset):,} | Valid:"
    f" {len(valid_dataset):,}"
)

# 6. Training Arguments & Execution
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=16,
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_steps=50,
    max_steps=2000,
    save_strategy="steps",
    save_steps=200,
    save_total_limit=3,
    logging_steps=10,
    eval_strategy="steps",
    eval_steps=200,
    bf16=True,
    fp16=False,
    optim="paged_adamw_8bit",
    report_to="none",
    remove_unused_columns=False,
    dataloader_num_workers=0,
)

data_collator = DataCollatorForSeq2Seq(
    tokenizer=tokenizer,
    pad_to_multiple_of=8,
    return_tensors="pt",
    padding=True,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=valid_dataset,
    data_collator=data_collator,
)

print("5. 🚀 Starting Training Loop...")
trainer.train()

# 7. Final Checkpoint
print(f"6. Saving final adapter to {OUTPUT_DIR}...")
trainer.model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print("✅ Training successfully finished!")
```

---

## 7. Troubleshooting & Root Cause Analysis

During setup, four critical issues were encountered, debugged, and definitively resolved:

### Pitfall 1: Boot Disk Exhaustion during Hugging Face Download
* **Symptom:** `hub/.../blobs only has 305 MB free disk space` → `OSError: files not found`.
* **Root Cause:** By default, Hugging Face downloads to `~/.cache` on the 50GB boot partition. A 16B model requires ~32GB of raw safetensors during initial pull.
* **Resolution:** Set `export HF_HOME="/mnt/data/cache/huggingface"` and wipe `~/.cache/huggingface`.

### Pitfall 2: `OSError: [Errno 12] Cannot allocate memory` during Step 0
* **Symptom:** Training crashes immediately upon step 0 initialization during `os.fork()`.
* **Root Cause:** Multi-worker DataLoader (`dataloader_num_workers=2`) attempts to fork a parent process consuming ~25GB of virtual memory on a 32GB system with 0GB swap. Linux kernel rejects the copy-on-write fork.
* **Resolution:** Set `dataloader_num_workers=0` (runs in main thread) and enable an 8GB swap file on `/mnt/data/swapfile`.

### Pitfall 3: Moonshot MoE Router `AssertionError`
* **Symptom:** `File "modeling_deepseek.py", line 440, in forward: assert not self.training -> AssertionError`.
* **Root Cause:** Moonshot's open-source modeling code was authored for inference. The MoE gating router explicitly asserts that the model is in eval mode (`assert not self.training`).
* **Resolution:** 
  1. Comment out line 440: `sed -i 's/assert not self.training/# assert not self.training/g' .../modeling_deepseek.py`.
  2. Scope LoRA target modules to attention and MLP layers only, leaving the gating router weights untouched.

### Pitfall 4: Package & Version Incompatibilities
* **Symptom:** `torch.utils._pytree has no attribute 'register_constant'` or `ImportError: tiktoken`.
* **Root Cause:** Unsloth pulled `torchao`, which clashed with PyTorch 2.6 APIs; custom BPE tokenizer required `tiktoken`.
* **Resolution:** `pip uninstall -y torchao` and `pip install tiktoken einops`.

---

## 8. Operational Commands Reference Card

### SSH & Persistent Session Management
```bash
# Attach to tmux training session
tmux attach -t train

# Detach from tmux (leaves training running in background)
Ctrl + B, then press D

# Monitor GPU VRAM & Power in real-time
watch -n 2 nvidia-smi

# Inspect training logs in real-time
tail -f /mnt/data/cad-llm-cloud/logs/train.log
```

### VM Lifecycle & Billing Control (From Mac)
```bash
# Check instance status
gcloud compute instances list

# Stop instance (HALTS ALL COMPUTE CHARGES)
gcloud compute instances stop instance-20261027-120233 --zone asia-south1-b

# Restart instance for next session
gcloud compute instances start instance-20261027-120233 --zone asia-south1-b
```

### Downloading Trained Adapters to Mac
```bash
# Download champion adapter from GCP to local project
mkdir -p /Users/luckysingh/Downloads/cad-llm-lab/models/adapters/moonlight_cloud_v1

gcloud compute scp --recurse \
  instance-20261027-120233:/mnt/data/cad-llm-cloud/adapters/moonlight_cad_v1/ \
  /Users/luckysingh/Downloads/cad-llm-lab/models/adapters/moonlight_cloud_v1/ \
  --zone asia-south1-b
```
