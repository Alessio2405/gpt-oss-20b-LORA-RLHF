
# QLoRA + Inference + RLHF for <a href="https://huggingface.co/openai/gpt-oss-20b">gpt-oss-20b<a/>

This repository contains:
- `train_qlora.py` — QLoRA training script (auto-downloads base model if missing)
- `app_infer.py` — FastAPI inference server (applies adapter if present)
- `rlhf_train.py` — RLHF pipeline skeleton (SFT -> Reward Model -> PPO)


## Quickstart
1. Create a conda/venv and install requirements:

```bash
pip install -r requirements.txt
```

2. Prepare dataset `data/support.jsonl` (JSONL with `prompt` and `response` fields).

3. Fine-tune (QLoRA):

```bash
accelerate launch train_qlora.py \
  --model_name_or_path openai/gpt-oss-20b \
  --dataset_path data/support.jsonl \
  --output_dir out/gptoss-20b-lora \
  --models_dir ./models \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --num_train_epochs 3
```

The script will automatically download the base model into `./models/openai_gpt-oss-20b/` if not already present. Adjust `--models_dir` as needed.

4. Run server (after training or to test base model):

```bash
# If adapter saved in out/gptoss-20b-lora
export ADAPTER_DIR=out/gptoss-20b-lora
export BASE_MODEL=openai/gpt-oss-20b
python app_infer.py
# or
uvicorn app_infer:app --host 0.0.0.0 --port 8080
```

5. RLHF (needs to be extended):
- Use `train_qlora.py` to create a strong SFT policy.
- Train a reward model on preference data (human labels or synthetic back-translation).
- Use `trl` (PPO) to optimize the policy using the reward model. 

## Notes 
- Downloading and running a 20B model requires lots of disk space, memory and GPU resources. The download size can be hundreds of GBs.
- QLoRA (4-bit + LoRA) reduces memory but is still heavy; ideally run on 20+ GB GPUs (A100/H100 recommended for speed).
- RLHF at this scale is expensive. For experimentation, use a smaller model (distilgpt2 or a 1–3B model) and validate the pipeline first.

---
