"""
QLoRA fine-tuning script with automatic download of base model files if not present locally.
Run with `accelerate launch` as usual.

Example:
accelerate launch train_qlora.py \
  --model_name_or_path openai/gpt-oss-20b \
  --dataset_path data/support.jsonl \
  --output_dir out/gptoss-20b-lora \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --num_train_epochs 3

Notes:
- Requires transformers, datasets, accelerate, peft, bitsandbytes, safetensors, huggingface_hub
- The script will attempt to download the base model into `--models_dir` if it's not present.
- Downloading a 20B model requires sufficient disk space and network bandwidth.
"""
import argparse
import logging
import math
import os
from pathlib import Path

import torch
from datasets import load_dataset
from huggingface_hub import snapshot_download
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_name_or_path", type=str, required=True)
    p.add_argument("--dataset_path", type=str, required=True)
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--models_dir", type=str, default="./models",
                   help="Directory to store downloaded base models")
    p.add_argument("--num_train_epochs", type=int, default=3)
    p.add_argument("--per_device_train_batch_size", type=int, default=1)
    p.add_argument("--gradient_accumulation_steps", type=int, default=8)
    p.add_argument("--learning_rate", type=float, default=2e-4)
    p.add_argument("--max_seq_length", type=int, default=1024)
    p.add_argument("--lora_r", type=int, default=8)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--save_steps", type=int, default=200)
    p.add_argument("--logging_steps", type=int, default=50)
    p.add_argument("--push_to_hub", action="store_true")
    return p.parse_args()


def ensure_local_model(repo_id: str, models_dir: Path) -> Path:
    """Ensure the HF repo `repo_id` is available locally under models_dir.
    Returns the local path where the model files are present.
    """
    models_dir.mkdir(parents=True, exist_ok=True)
    # sanitize folder name
    repo_name = repo_id.replace('/', '_')
    local_path = models_dir / repo_name
    if local_path.exists():
        logger.info('Found local model at %s', str(local_path))
        return local_path

    logger.info('Model not found locally. Downloading %s to %s ...', repo_id, str(local_path))
    # snapshot_download will write into cache_dir; we set cache_dir to models_dir so files end up there
    downloaded = snapshot_download(repo_id=repo_id, cache_dir=str(models_dir))
    # snapshot_download returns the path to the model folder (e.g. models_dir/repo_id)
    # Note: some snapshot_download versions may return a path with the original repo name.
    # Normalize to the returned path if it looks correct.
    downloaded_path = Path(downloaded)
    if downloaded_path.exists():
        logger.info('Downloaded model to %s', str(downloaded_path))
        return downloaded_path
    else:
        raise RuntimeError(f'Failed to download model {repo_id}')


def build_dataset(path: str, tokenizer, max_length: int):
    logger.info('Loading dataset from %s', path)
    raw = load_dataset('json', data_files={'train': str(path)})['train']

    def preprocess(ex):
        prompt = ex.get('prompt', '')
        response = ex.get('response', '')
        text = f"<|user|> {prompt}
<|assistant|> {response}"
        out = tokenizer(text, truncation=True, max_length=max_length)
        return out

    ds = raw.map(preprocess, remove_columns=raw.column_names)
    return ds


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    models_dir = Path(args.models_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Ensure base model is present (download if necessary)
    base_repo = args.model_name_or_path
    local_base = ensure_local_model(base_repo, models_dir)

    if not torch.cuda.is_available():
        logger.warning('No CUDA detected. Fine-tuning 20B on CPU is not practical. Use a GPU device.')

    logger.info('Loading tokenizer from local model path: %s', str(local_base))
    tokenizer = AutoTokenizer.from_pretrained(str(local_base), use_fast=False)
    if tokenizer.pad_token_id is None:
        tokenizer.add_special_tokens({'pad_token': '[PAD]'})

    logger.info('Loading base model in 4-bit from local path...')
    model = AutoModelForCausalLM.from_pretrained(
        str(local_base),
        load_in_4bit=True,
        device_map='auto',
        bnb_4bit_compute_dtype=torch.float16,
        trust_remote_code=True,
    )

    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )

    logger.info('Applying LoRA adapters...')
    model = get_peft_model(model, lora_config)

    logger.info('Building dataset...')
    dataset = build_dataset(args.dataset_path, tokenizer, args.max_seq_length)

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    total_steps = math.ceil(len(dataset) / (args.per_device_train_batch_size * args.gradient_accumulation_steps)) * args.num_train_epochs
    logger.info('Estimated total training steps: %d', total_steps)

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_train_epochs=args.num_train_epochs,
        learning_rate=args.learning_rate,
        fp16=True,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=3,
        remove_unused_columns=False,
        push_to_hub=args.push_to_hub,
        report_to=["wandb"] if "WANDB_API_KEY" in os.environ else [],
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=data_collator,
        tokenizer=tokenizer,
    )

    logger.info('Starting training...')
    trainer.train()

    logger.info('Saving PEFT adapter and tokenizer...')
    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    logger.info('Training complete — adapter saved to %s', str(output_dir))


if __name__ == '__main__':
    main()
