"""
RLHF training pipeline (practical small-scale starter).

Flow implemented here (practical, small-scale, and suitable for validating the RLHF loop):
1. (Optional) Use an existing SFT/PEFT adapter (adapter_dir) or a base model as the policy.
2. If `--generate_questions` is passed (or questions file missing), generate N questions using the policy and save to `questions_file`.
   You (a human) should answer these questions and save answers into `answers_file` as JSONL with fields {"id": int, "answer": str}.
3. Once `answers_file` is present, the script will load both questions and answers and create (prompt, human_answer) pairs.
4. For each pair, the script will generate model responses and compute a per-sample reward using an embedding-similarity reward (SBERT cosine). This avoids training a separate Reward Model for quick experiments.
5. The script runs a PPO loop using `trl.PPOTrainer` to fine-tune the policy with the computed rewards.

Notes / requirements:
- This is a STARTER template. For research-grade RLHF you should:
  - train a proper Reward Model on preference data,
  - run larger scale PPO with proper reference model, batching, normalization, clip params,
  - carefully monitor KL, reward spikes, and mode collapse.
- The script uses `sentence-transformers` for the quick reward function and `trl` for PPO.
- For real 20B experiments, run on multi-GPU infra (A100/H100), test the pipeline on a small model locally first.

Usage example (small smoke test):
python rlhf_train.py --policy_model distilgpt2 --questions_file human/questions.jsonl --answers_file human/answers.jsonl --num_questions 100 --ppo_epochs 3 --batch_size 8

To run PPO at scale with your 20B policy, replace `--policy_model` with your adapter or base model path and run on GPU with `accelerate launch` if needed.
"""

import argparse
import json
import logging
import os
import time
from pathlib import Path
from typing import List

import numpy as np
import torch
from tqdm import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    AutoModel,
)

# Optional libs; catch import errors and give helpful message
try:
    from sentence_transformers import SentenceTransformer
except Exception:
    SentenceTransformer = None

try:
    from trl import PPOTrainer, PPOConfig
except Exception:
    PPOTrainer = None
    PPOConfig = None

try:
    from peft import PeftModel
except Exception:
    PeftModel = None


logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--policy_model', type=str, default='distilgpt2',
                   help='HF model id or local path to policy. For 20B, use your adapter or base model repo id.')
    p.add_argument('--adapter_dir', type=str, default=None,
                   help='Optional PEFT adapter directory to load on top of base model')
    p.add_argument('--questions_file', type=str, default='human/questions.jsonl')
    p.add_argument('--answers_file', type=str, default='human/answers.jsonl')
    p.add_argument('--num_questions', type=int, default=100)
    p.add_argument('--generate_questions', action='store_true',
                   help='If set, generate questions and exit (so human can answer).')
    p.add_argument('--max_question_len', type=int, default=64)
    p.add_argument('--max_answer_len', type=int, default=256)

    # PPO / training params
    p.add_argument('--ppo_epochs', type=int, default=3)
    p.add_argument('--batch_size', type=int, default=8)
    p.add_argument('--learning_rate', type=float, default=1.41e-5)
    p.add_argument('--kl_coef', type=float, default=0.02)
    p.add_argument('--gen_kwargs', type=str, default='{"max_new_tokens":128}',
                   help='Generation kwargs (json string)')
    p.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    return p.parse_args()


def ensure_dir(p: Path):
    p.parent.mkdir(parents=True, exist_ok=True)


def save_jsonl(path: Path, rows: List[dict]):
    ensure_dir(path)
    with open(path, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '
')


def load_jsonl(path: Path) -> List[dict]:
    out = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def generate_questions(policy_model, tokenizer, n=100, max_len=64, device='cpu'):
    """Generate N short open-ended questions using the policy model."""
    logger.info('Generating %d synthetic questions using policy_model=%s', n, getattr(policy_model, 'name_or_path', 'model'))
    prompts = []
    template = "Generate a concise, clear question a customer might ask about software, account, billing, or product usage. Question:"
    for i in range(n):
        input_ids = tokenizer(template, return_tensors='pt').input_ids.to(device)
        with torch.no_grad():
            out = policy_model.generate(input_ids, max_new_tokens=32, do_sample=True, top_p=0.95, temperature=0.7)
        text = tokenizer.decode(out[0], skip_special_tokens=True)
        # crude extraction: keep after 'Question:' if present
        if 'Question:' in text:
            q = text.split('Question:')[-1].strip()
        else:
            q = text.strip()
        q = q.replace('
', ' ').strip()
        if len(q) > max_len:
            q = q[:max_len].rsplit(' ', 1)[0]
        prompts.append({'id': i, 'prompt': q})
    return prompts


def compute_rewards_sbert(human_answers: List[str], model_responses: List[str], embedder) -> List[float]:
    """Compute a cosine-similarity reward between model responses and human answers using sentence-transformers.
    Returns a list of rewards (floats)."""
    # embed in batches
    batch_size = 32
    rewards = []
    for i in range(0, len(human_answers), batch_size):
        ha = human_answers[i:i+batch_size]
        mr = model_responses[i:i+batch_size]
        emb_h = embedder.encode(ha, convert_to_numpy=True, show_progress_bar=False)
        emb_m = embedder.encode(mr, convert_to_numpy=True, show_progress_bar=False)
        # cosine similarity
        dot = (emb_h * emb_m).sum(axis=1)
        hn = np.linalg.norm(emb_h, axis=1)
        mn = np.linalg.norm(emb_m, axis=1)
        sim = dot / (hn * mn + 1e-9)
        # map similarity [-1,1] to positive reward [0, 1]
        sim_scaled = (sim + 1.0) / 2.0
        rewards.extend(sim_scaled.tolist())
    return rewards


def ppo_loop(policy_model, tokenizer, prompts, human_answers, args):
    """Run a PPO loop using trl. This uses a simple SBERT reward and trl.PPOTrainer.step.
    The function assumes prompts and human_answers are aligned lists of strings.
    """
    if PPOTrainer is None:
        raise RuntimeError('trl (Training Reinforcement Learning library) is required for PPO. pip install trl')
    if SentenceTransformer is None:
        raise RuntimeError('sentence-transformers is required for SBERT reward. pip install sentence-transformers')

    device = args.device
    # Create a lightweight reference model (a frozen copy) for KL control
    logger.info('Cloning reference model for PPO...')
    ref_model = AutoModelForCausalLM.from_pretrained(args.policy_model)

    # PPO config
    ppo_config = PPOConfig(
        batch_size=args.batch_size,
        ppo_epochs=args.ppo_epochs,
        learning_rate=args.learning_rate,
        # other PPOConfig fields can be added per trl version
    )

    logger.info('Initializing PPOTrainer (this may vary depending on trl version)')
    ppo_trainer = PPOTrainer(
        model=policy_model,
        ref_model=ref_model,
        tokenizer=tokenizer,
        **ppo_config.__dict__,
    )

    # Prepare SBERT embedder
    logger.info('Loading SBERT embedder for reward computation (all-MiniLM-L6-v2)')
    embedder = SentenceTransformer('all-MiniLM-L6-v2')

    gen_kwargs = json.loads(args.gen_kwargs)

    # Run PPO over data
    logger.info('Starting PPO loop over %d samples', len(prompts))
    for batch_start in range(0, len(prompts), args.batch_size):
        batch_prompts = [p['prompt'] for p in prompts[batch_start: batch_start + args.batch_size]]
        batch_human = human_answers[batch_start: batch_start + args.batch_size]

        # Generate responses from current policy
        model_responses = []
        for prompt in batch_prompts:
            inputs = tokenizer(prompt, return_tensors='pt').to(device)
            with torch.no_grad():
                out = policy_model.generate(**inputs, **gen_kwargs)
            text = tokenizer.decode(out[0], skip_special_tokens=True)
            model_responses.append(text)

        # Compute rewards via SBERT similarity
        rewards = compute_rewards_sbert(batch_human, model_responses, embedder)

        # Convert prompts and responses to tokens for PPO step
        # trl.PPOTrainer.step expects lists of queries (strings) and responses (strings) and rewards (floats)
        try:
            stats = ppo_trainer.step(batch_prompts, model_responses, rewards)
            logger.info('PPO step stats: %s', stats)
        except Exception as e:
            # Different trl versions have different APIs; try an alternative call signature
            logger.warning('PPOTrainer.step failed with exception: %s', e)
            logger.warning('Attempting alternative update using ppo_trainer.optimize_batch...')
            try:
                ppo_trainer.optimize_batch(batch_prompts, model_responses, rewards)
            except Exception as e2:
                logger.error('Alternative PPO method failed: %s', e2)
                raise

    logger.info('PPO loop complete. Consider running multiple passes or evaluation.')


def main():
    args = parse_args()
    device = args.device

    # Prepare file paths
    qpath = Path(args.questions_file)
    apath = Path(args.answers_file)
    qpath.parent.mkdir(parents=True, exist_ok=True)
    apath.parent.mkdir(parents=True, exist_ok=True)

    # Load policy model (small by default for smoke testing)
    logger.info('Loading policy model: %s', args.policy_model)
    # For large models you may want to load in 8/4-bit; for PPO we prefer a normal float model if possible
    policy_model = AutoModelForCausalLM.from_pretrained(args.policy_model).to(device)
    tokenizer = AutoTokenizer.from_pretrained(args.policy_model, use_fast=False)
    if tokenizer.pad_token_id is None:
        tokenizer.add_special_tokens({'pad_token': '[PAD]'})

    # If adapter specified and PEFT available, apply adapter as policy
    if args.adapter_dir and PeftModel is not None and Path(args.adapter_dir).exists():
        logger.info('Applying PEFT adapter from %s', args.adapter_dir)
        policy_model = PeftModel.from_pretrained(policy_model, args.adapter_dir)

    # 1) Generate questions if requested or missing
    if args.generate_questions or not qpath.exists():
        logger.info('Generating %d questions and saving to %s', args.num_questions, str(qpath))
        prompts = generate_questions(policy_model, tokenizer, n=args.num_questions, max_len=args.max_question_len, device=device)
        save_jsonl(qpath, prompts)
        logger.info('
*> Human step required: Please answer the %d questions and save answers to %s as JSONL with fields {"id": int, "answer": str}.', args.num_questions, str(apath))
        logger.info('Example line: {"id": 0, "answer": "You can reset your password by going to Settings -> Account -> Reset Password..."}')
        return

    # 2) Wait for answers file (or proceed if present)
    if not apath.exists():
        logger.info('Waiting for answers file at %s. When ready, re-run the script (or create the file now).', str(apath))
        return

    # 3) Load questions and answers, align them
    questions = load_jsonl(qpath)
    answers = load_jsonl(apath)
    # Build mapping id -> answer
    ans_map = {int(a['id']): a['answer'] for a in answers}
    human_answers = []
    prompts = []
    for q in questions:
        qid = int(q['id'])
        if qid not in ans_map:
            logger.warning('Question id %d missing in answers; skipping.', qid)
            continue
        prompts.append(q)
        human_answers.append(ans_map[qid])

    if len(prompts) == 0:
        logger.error('No matched question/answer pairs found. Exiting.')
        return

    logger.info('Found %d matched pairs. Beginning PPO fine-tuning...', len(prompts))

    # 4) Run PPO loop
    ppo_loop(policy_model, tokenizer, prompts, human_answers, args)

    # Save the fine-tuned policy for inspection
    out_dir = Path('out/ppo_policy')
    out_dir.mkdir(parents=True, exist_ok=True)
    logger.info('Saving finetuned policy to %s', str(out_dir))
    # If PEFT applied, it will save adapter weights; otherwise save whole model
    try:
        # If PEFT model, use save_pretrained
        if hasattr(policy_model, 'save_pretrained'):
            policy_model.save_pretrained(str(out_dir))
            tokenizer.save_pretrained(str(out_dir))
        else:
            torch.save(policy_model.state_dict(), out_dir / 'pytorch_model.bin')
            tokenizer.save_pretrained(str(out_dir))
    except Exception as e:
        logger.warning('Failed saving policy with error: %s. Attempting torch.save state_dict.', e)
        torch.save(policy_model.state_dict(), out_dir / 'pytorch_model.bin')

    logger.info('RLHF (PPO) run complete. Evaluate the policy and consider further rounds or training a proper Reward Model.')


if __name__ == '__main__':
    main()