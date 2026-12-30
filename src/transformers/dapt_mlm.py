import argparse
import os
import re
import time
import unicodedata
from pathlib import Path

HF_CACHE = Path(os.environ.get("HF_HOME", Path(__file__).resolve().parents[2] / "hf_cache"))
HF_CACHE.mkdir(parents=True, exist_ok=True)
os.environ["HF_HOME"] = str(HF_CACHE)
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["USE_TF"] = "0"
os.environ["USE_TORCH"] = "1"

import numpy as np
import pandas as pd
import torch
from huggingface_hub import snapshot_download
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForMaskedLM,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
_default_data = PROJECT_ROOT / "data"
BASE_DIR = Path(os.environ.get("NLP_DATA_DIR", _default_data if (_default_data / "train.csv").exists() or (_default_data / "test.csv").exists() else PROJECT_ROOT))
ART_DIR = Path(os.environ.get("NLP_ART_DIR", PROJECT_ROOT / "artifacts"))
SUB_DIR = Path(os.environ.get("NLP_SUB_DIR", PROJECT_ROOT / "submissions"))
CKPT_DIR = Path(os.environ.get("NLP_CKPT_DIR", PROJECT_ROOT / "checkpoints"))
ART_DIR.mkdir(parents=True, exist_ok=True)
SUB_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)

URL_RE = re.compile(r"https?://\S+|www\.\S+")
DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670]")
TATWEEL_RE = re.compile(r"\u0640")
FORMAT_CHARS_RE = re.compile(r"[\u200b-\u200f\ufeff]")
ELONGATION_RE = re.compile(r"([\u0621-\u064A])\1{2,}")
EXTRA_PUNCT_RE = re.compile(r"([!?.؟،])\1+")
MULTI_SPACE_RE = re.compile(r"\s+")
INDIAN_TO_ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
PERSIAN_CHAR_MAP = str.maketrans({
    "ی": "ي", "ک": "ك", "ڤ": "ف", "گ": "ك",
    "چ": "ج", "پ": "ب", "ژ": "ز", "ڨ": "ق",
    "ۑ": "ي", "ګ": "ك",
})


def clean_text(text: str, replace_slash: bool = False, replace_amp: bool = False) -> str:
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = URL_RE.sub(" ", text).replace("\r", " ").replace("\n", " ").replace("\t", " ")
    text = FORMAT_CHARS_RE.sub("", text)
    text = DIACRITICS_RE.sub("", text)
    text = TATWEEL_RE.sub("", text)
    text = text.translate(INDIAN_TO_ARABIC_DIGITS).translate(PERSIAN_CHAR_MAP)
    text = ELONGATION_RE.sub(r"\1\1", text)
    if replace_slash:
        text = text.replace("/", "-")
    if replace_amp:
        text = re.sub(r"(?<=[a-zA-Z])\s*&\s*(?=[a-zA-Z])", " and ", text)
        text = text.replace("&", " و ")
    text = EXTRA_PUNCT_RE.sub(r"\1", text)
    return MULTI_SPACE_RE.sub(" ", text).strip()


class LineDataset(Dataset):
    def __init__(self, encodings):
        self.input_ids = encodings["input_ids"]
        self.attention_mask = encodings["attention_mask"]

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return {"input_ids": self.input_ids[idx], "attention_mask": self.attention_mask[idx]}


def make_mlm_collator(tokenizer, mlm_prob: float = 0.15):
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    mask_id = tokenizer.mask_token_id
    vocab_size = tokenizer.vocab_size
    special_ids = set(tokenizer.all_special_ids)

    def collate_fn(batch):
        max_len = max(len(x["input_ids"]) for x in batch)
        if max_len % 8 != 0:
            max_len = ((max_len // 8) + 1) * 8
        bsz = len(batch)
        input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
        special_mask = torch.ones((bsz, max_len), dtype=torch.bool)
        for i, x in enumerate(batch):
            ids = x["input_ids"]
            l = len(ids)
            input_ids[i, :l] = torch.tensor(ids, dtype=torch.long)
            attention_mask[i, :l] = torch.tensor(x["attention_mask"], dtype=torch.long)
            for j, tid in enumerate(ids):
                if tid not in special_ids:
                    special_mask[i, j] = False

        labels = input_ids.clone()
        prob_mat = torch.full(labels.shape, mlm_prob)
        prob_mat.masked_fill_(special_mask, value=0.0)
        masked_indices = torch.bernoulli(prob_mat).bool()
        labels[~masked_indices] = -100

        # Standard BERT 80% [MASK] / 10% random / 10% unchanged
        indices_replaced = torch.bernoulli(torch.full(labels.shape, 0.8)).bool() & masked_indices
        input_ids[indices_replaced] = mask_id
        indices_random = torch.bernoulli(torch.full(labels.shape, 0.5)).bool() & masked_indices & ~indices_replaced
        random_words = torch.randint(vocab_size, labels.shape, dtype=torch.long)
        input_ids[indices_random] = random_words[indices_random]
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}

    return collate_fn


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--out_name", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--max_length", type=int, default=160)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    model_path = snapshot_download(repo_id=args.model_name, local_files_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    unk_id = tokenizer.unk_token_id
    replace_slash = unk_id is not None and unk_id in tokenizer.encode("/", add_special_tokens=False)
    replace_amp = unk_id is not None and unk_id in tokenizer.encode("&", add_special_tokens=False)

    # STRICTLY train.csv questions ONLY (zero validation/test leakage)
    canon_df = pd.read_csv(ART_DIR / "canonical_train_folds.csv")
    texts = [clean_text(q, replace_slash=replace_slash, replace_amp=replace_amp) for q in canon_df["question"]]
    enc = tokenizer(texts, truncation=True, max_length=args.max_length)
    ds = LineDataset(enc)
    collator = make_mlm_collator(tokenizer, mlm_prob=0.15)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, collate_fn=collator, num_workers=0, pin_memory=True)

    model = AutoModelForMaskedLM.from_pretrained(model_path, local_files_only=True).to(device)
    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias")
    groups = [
        {"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)], "weight_decay": 0.01},
        {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)], "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(groups, lr=args.lr)
    steps_per_ep = max(1, (len(loader) + args.grad_accum - 1) // args.grad_accum)
    total_steps = steps_per_ep * args.epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=int(0.06 * total_steps), num_training_steps=total_steps)

    print(f"=== DAPT MLM {args.model_name} on {len(ds)} train.csv questions | epochs={args.epochs} | bs={args.batch_size}x{args.grad_accum} | bf16={use_bf16} ===", flush=True)
    for ep in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        t0 = time.time()
        optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(loader, start=1):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                loss = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels).loss / args.grad_accum
            loss.backward()
            running += loss.item() * args.grad_accum
            if step % args.grad_accum == 0 or step == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            if step % 600 == 0 or step == len(loader):
                print(f"[DAPT {args.out_name}] Ep {ep}/{args.epochs} [{step}/{len(loader)}] | mlm_loss={running/step:.4f} | {time.time()-t0:.1f}s", flush=True)

    out_dir = CKPT_DIR / args.out_name
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    print(f"Saved DAPT MLM model & tokenizer -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
