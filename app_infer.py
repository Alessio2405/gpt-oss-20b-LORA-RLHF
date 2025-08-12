"""
Lightweight FastAPI inference server that downloads missing model files locally (base model) before loading.
If `MODEL_DIR` (adapter folder) is not present, it will try to use the locally-downloaded base model only.
"""
from fastapi import FastAPI, Request, Response
from pydantic import BaseModel
from prometheus_client import Summary, Counter, generate_latest, CONTENT_TYPE_LATEST
import os
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from huggingface_hub import snapshot_download
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MODEL_DIR = os.environ.get('ADAPTER_DIR', './out/gptoss-20b-lora')
BASE_MODEL = os.environ.get('BASE_MODEL', 'openai/gpt-oss-20b')
MODELS_DIR = Path(os.environ.get('MODELS_DIR', './models'))

app = FastAPI()
REQUEST_TIME = Summary('request_processing_seconds', 'Time spent processing request')
REQUESTS = Counter('requests_total', 'Total HTTP requests')

class GenRequest(BaseModel):
    prompt: str
    max_new_tokens: int = 150


def ensure_local_model(repo_id: str, models_dir: Path) -> Path:
    models_dir.mkdir(parents=True, exist_ok=True)
    repo_name = repo_id.replace('/', '_')
    local_path = models_dir / repo_name
    if local_path.exists():
        logger.info('Found local model at %s', str(local_path))
        return local_path
    logger.info('Downloading base model %s to %s', repo_id, str(models_dir))
    downloaded = snapshot_download(repo_id=repo_id, cache_dir=str(models_dir))
    return Path(downloaded)

# Ensure base model files exist (download if needed)
local_base = ensure_local_model(BASE_MODEL, MODELS_DIR)

# Load tokenizer from adapter dir if exists, else base
tokenizer_dir = Path(MODEL_DIR) if Path(MODEL_DIR).exists() else local_base
logger.info('Loading tokenizer from %s', str(tokenizer_dir))
try:
    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir), use_fast=False)
except Exception:
    tokenizer = AutoTokenizer.from_pretrained(str(local_base), use_fast=False)

if tokenizer.pad_token_id is None:
    tokenizer.add_special_tokens({'pad_token': '[PAD]'})

logger.info('Loading base model in 4-bit from %s', str(local_base))
base_model = AutoModelForCausalLM.from_pretrained(
    str(local_base),
    load_in_4bit=True,
    device_map='auto',
    bnb_4bit_compute_dtype=torch.float16,
    trust_remote_code=True,
)

# If adapter exists, apply PEFT adapter; otherwise serve base-only
if Path(MODEL_DIR).exists():
    logger.info('Applying PEFT adapter from %s', MODEL_DIR)
    model = PeftModel.from_pretrained(base_model, MODEL_DIR)
else:
    logger.warning('Adapter not found at %s — serving base model only.', MODEL_DIR)
    model = base_model

model.eval()

@app.post('/generate')
@REQUEST_TIME.time()
async def generate(req: GenRequest):
    REQUESTS.inc()
    prompt = req.prompt
    inputs = tokenizer(prompt, return_tensors='pt').to(next(model.parameters()).device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=req.max_new_tokens)
    text = tokenizer.decode(out[0], skip_special_tokens=True)
    return {"text": text}

@app.get('/metrics')
def metrics():
    data = generate_latest()
    return Response(content=data, media_type=CONTENT_TYPE_LATEST)

@app.get('/health')
def health():
    return {'status': 'ok'}


if __name__ == '__main__':
    import uvicorn
    uvicorn.run('app_infer:app', host='0.0.0.0', port=8080, log_level='info')

