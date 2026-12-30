import argparse
import json
import os
import re
import time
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
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForSequenceClassification,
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

CATEGORY_STANDARDIZATION = {
    "امراض العيون": "أمراض العيون",
    "الامراض الجلدية": "الأمراض الجلدية",
    "امراض نسائية": "أمراض نسائية",
    "امراض الغدد الصماء": "أمراض الغدد الصماء",
    "امراض الاطفال": "أمراض الأطفال",
    "صحة الاسنان": "صحة الأسنان",
    "امراض الدم": "أمراض الدم",
    "امراض الجهاز التنفسي": "أمراض الجهاز التنفسي",
}

URL_RE = re.compile(r"https?://\S+|www\.\S+")
DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670]")
TATWEEL_RE = re.compile(r"\u0640")
FORMAT_CHARS_RE = re.compile(r"[\u200b-\u200f\ufeff]")
EXTRA_PUNCT_RE = re.compile(r"([!?.؟،])\1+")
MULTI_SPACE_RE = re.compile(r"\s+")
INDIAN_TO_ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


def clean_for_transformer(text: str) -> str:
    """Minimal cleaning preserving Arabic orthography, stopwords, negations, and medical terms."""
    if not isinstance(text, str):
        return ""
    text = URL_RE.sub(" ", text)
    text = text.replace("\r", " ").replace("\n", " ").replace("\t", " ")
    text = FORMAT_CHARS_RE.sub("", text)
    text = DIACRITICS_RE.sub("", text)
    text = TATWEEL_RE.sub("", text)
    text = text.translate(INDIAN_TO_ARABIC_DIGITS)
    text = EXTRA_PUNCT_RE.sub(r"\1", text)
    return MULTI_SPACE_RE.sub(" ", text).strip()


def load_data():
    train_df = pd.read_csv(BASE_DIR / "train.csv")
    val_df = pd.read_csv(BASE_DIR / "validation.csv")
    test_df = pd.read_csv(BASE_DIR / "test.csv")
    lmap_df = pd.read_csv(BASE_DIR / "label_mapping.csv" if (BASE_DIR / "label_mapping.csv").exists() else PROJECT_ROOT / "results" / "label_mapping.csv")
    sub_df = pd.read_csv(BASE_DIR / "sample_submission.csv")

    l2id = dict(zip(lmap_df["category"].astype(str).str.strip(), lmap_df["label_id"].astype(int)))
    id2l = dict(zip(lmap_df["label_id"].astype(int), lmap_df["category"].astype(str).str.strip()))

    def norm_cat(s):
        return (
            s.astype(str)
            .str.strip()
            .replace(r"\s+", " ", regex=True)
            .replace(CATEGORY_STANDARDIZATION)
        )

    train_df["label_id"] = norm_cat(train_df["category"]).map(l2id).astype(int)
    val_df["label_id"] = norm_cat(val_df["category"]).map(l2id).astype(int)

    for df in (train_df, val_df, test_df):
        df["clean_text"] = df["question"].astype(str).apply(clean_for_transformer)

    return train_df, val_df, test_df, sub_df, id2l


class TokenizedTextDataset(Dataset):
    def __init__(self, encodings, labels=None):
        self.input_ids = encodings["input_ids"]
        self.attention_mask = encodings["attention_mask"]
        self.labels = labels

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        item = {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
        }
        if self.labels is not None:
            item["labels"] = int(self.labels[idx])
        return item


def make_collate_fn(pad_token_id: int, pad_to_multiple_of: int = 8):
    def collate_fn(batch):
        max_len = max(len(x["input_ids"]) for x in batch)
        if pad_to_multiple_of and max_len % pad_to_multiple_of != 0:
            max_len = ((max_len // pad_to_multiple_of) + 1) * pad_to_multiple_of
        bsz = len(batch)
        input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
        for i, x in enumerate(batch):
            l = len(x["input_ids"])
            input_ids[i, :l] = torch.tensor(x["input_ids"], dtype=torch.long)
            attention_mask[i, :l] = torch.tensor(x["attention_mask"], dtype=torch.long)
        out = {"input_ids": input_ids, "attention_mask": attention_mask}
        if "labels" in batch[0]:
            out["labels"] = torch.tensor([x["labels"] for x in batch], dtype=torch.long)
        return out
    return collate_fn


class MeanClsMsdClassifier(nn.Module):
    """Backbone encoder with [CLS] + MeanPooling concatenation and 5-branch Multi-Sample Dropout."""

    def __init__(self, model_path: str, num_labels: int = 10, local_files_only: bool = False):
        super().__init__()
        self.config = AutoConfig.from_pretrained(model_path, local_files_only=local_files_only)
        self.backbone = AutoModel.from_pretrained(model_path, config=self.config, local_files_only=local_files_only)
        hidden = self.config.hidden_size
        self.dropouts = nn.ModuleList([nn.Dropout(p) for p in (0.1, 0.2, 0.3, 0.4, 0.5)])
        self.fc = nn.Linear(hidden * 2, num_labels)

    def forward(self, input_ids, attention_mask):
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        seq = outputs.last_hidden_state
        cls_vec = seq[:, 0, :]
        mask = attention_mask.unsqueeze(-1).type_as(seq)
        mean_vec = (seq * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        feat = torch.cat([cls_vec, mean_vec], dim=-1)
        logits = sum(self.fc(drop(feat)) for drop in self.dropouts) / len(self.dropouts)
        return type("LogitOut", (), {"logits": logits})()


def seed_everything(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict_probs(model, loader, device, use_bf16=True):
    model.eval()
    all_logits = []
    for batch in loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        all_logits.append(outputs.logits.float().cpu().numpy())
    logits = np.concatenate(all_logits, axis=0)
    # Numerically stable softmax
    logits_shifted = logits - logits.max(axis=1, keepdims=True)
    exp_l = np.exp(logits_shifted)
    return exp_l / exp_l.sum(axis=1, keepdims=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--tag", type=str, required=True)
    parser.add_argument("--max_length", type=int, default=192)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--eval_batch_size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2.5e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.08)
    parser.add_argument("--label_smoothing", type=float, default=0.05)
    parser.add_argument("--weight_power", type=float, default=0.35)
    parser.add_argument("--head_type", type=str, default="default", choices=["default", "mean_cls_msd"])
    parser.add_argument("--grad_accum", type=int, default=1)
    parser.add_argument("--init_ckpt", type=str, default="")
    parser.add_argument("--clean_train", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--local_only", action="store_true")
    args = parser.parse_args()

    seed_everything(args.seed)
    if args.local_only:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        from huggingface_hub import snapshot_download
        model_path = snapshot_download(repo_id=args.model_name, local_files_only=True)
    else:
        model_path = args.model_name

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    print(f"=== Training {args.model_name} (tag={args.tag}) on {device} | bf16={use_bf16} ===")

    train_df, val_df, test_df, sample_sub_df, id2l = load_data()
    if args.clean_train:
        # Remove empty/non-informative ID 4788 and contradictory duplicate groups from train ONLY
        before_n = len(train_df)
        train_df = train_df[train_df["id"].astype(int) != 4788].copy()
        grp_n = train_df.groupby("clean_text")["label_id"].nunique()
        conflict_texts = set(grp_n[grp_n > 1].index)
        train_df = train_df[~train_df["clean_text"].isin(conflict_texts)].copy()
        train_df = train_df.drop_duplicates(subset=["clean_text"], keep="first").reset_index(drop=True)
        print(f"Cleaned train rows: {before_n} -> {len(train_df)} (removed conflicts/dups/4788)", flush=True)
    y_train = train_df["label_id"].values
    y_val = val_df["label_id"].values

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=args.local_only)

    print("Tokenizing train/val/test...")
    t0 = time.time()
    tr_enc = tokenizer(train_df["clean_text"].tolist(), truncation=True, max_length=args.max_length)
    va_enc = tokenizer(val_df["clean_text"].tolist(), truncation=True, max_length=args.max_length)
    te_enc = tokenizer(test_df["clean_text"].tolist(), truncation=True, max_length=args.max_length)
    print(f"Tokenized in {time.time()-t0:.1f}s")

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    collator = make_collate_fn(pad_token_id=pad_id, pad_to_multiple_of=8)
    train_ds = TokenizedTextDataset(tr_enc, y_train)
    val_ds = TokenizedTextDataset(va_enc, y_val)
    test_ds = TokenizedTextDataset(te_enc, None)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collator, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.eval_batch_size, shuffle=False, collate_fn=collator, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.eval_batch_size, shuffle=False, collate_fn=collator, num_workers=0, pin_memory=True)

    if args.head_type == "mean_cls_msd":
        model = MeanClsMsdClassifier(model_path, num_labels=10, local_files_only=args.local_only)
    else:
        config = AutoConfig.from_pretrained(model_path, num_labels=10, local_files_only=args.local_only)
        model = AutoModelForSequenceClassification.from_pretrained(model_path, config=config, local_files_only=args.local_only)
    if args.init_ckpt:
        print(f"Loading initial weights from {args.init_ckpt} ...", flush=True)
        model.load_state_dict(torch.load(args.init_ckpt, map_location="cpu", weights_only=True))
    model.to(device)

    # Mild power-scaled class weights for Macro F1 without hurting precision
    counts = np.bincount(y_train)
    raw_w = (len(y_train) / (len(counts) * counts)) ** args.weight_power
    raw_w = raw_w / raw_w.mean()
    class_weights = torch.tensor(raw_w, dtype=torch.float32, device=device)
    print("Class weights:", [round(float(x), 3) for x in raw_w])

    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.label_smoothing)

    # Separate weight decay from bias & LayerNorm
    no_decay = ["bias", "LayerNorm.weight", "LayerNorm.bias"]
    optimizer_grouped_parameters = [
        {
            "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
            "weight_decay": args.weight_decay,
        },
        {
            "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(optimizer_grouped_parameters, lr=args.lr)
    steps_per_epoch = (len(train_loader) + args.grad_accum - 1) // args.grad_accum
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)

    best_mf1 = -1.0
    best_acc = 0.0
    best_val_probs = None
    best_ckpt_path = CKPT_DIR / f"{args.tag}_best.pt"
    eval_every = len(train_loader) // 2  # Evaluate at mid-epoch and end of epoch

    if args.init_ckpt:
        t_init = time.time()
        init_probs = predict_probs(model, val_loader, device, use_bf16=use_bf16)
        init_preds = init_probs.argmax(axis=1)
        best_acc = accuracy_score(y_val, init_preds)
        best_mf1 = f1_score(y_val, init_preds, average="macro")
        best_val_probs = init_probs
        print(f"Init ckpt val_Acc={best_acc:.4f} | val_MacroF1={best_mf1:.5f} (eval {time.time()-t_init:.1f}s)", flush=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        t_ep = time.time()
        optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(train_loader, 1):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                raw_loss = criterion(outputs.logits.float(), labels)
                loss = raw_loss / args.grad_accum

            loss.backward()
            running_loss += raw_loss.item()

            if step % args.grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if step % 300 == 0 and step != eval_every and step != len(train_loader):
                print(
                    f"Epoch {epoch}/{args.epochs} [step {step}/{len(train_loader)}] | loss={running_loss / step:.4f} | elapsed={time.time()-t_ep:.1f}s",
                    flush=True,
                )

            if step == eval_every or step == len(train_loader):
                val_probs = predict_probs(model, val_loader, device, use_bf16=use_bf16)
                val_preds = val_probs.argmax(axis=1)
                acc = accuracy_score(y_val, val_preds)
                mf1 = f1_score(y_val, val_preds, average="macro")
                avg_loss = running_loss / step
                print(
                    f"Epoch {epoch}/{args.epochs} [step {step}/{len(train_loader)}] "
                    f"| loss={avg_loss:.4f} | val_Acc={acc:.4f} | val_MacroF1={mf1:.4f} | elapsed={time.time()-t_ep:.1f}s",
                    flush=True,
                )
                if mf1 > best_mf1:
                    best_mf1 = mf1
                    best_acc = acc
                    best_val_probs = val_probs
                    torch.save(model.state_dict(), best_ckpt_path)
                    print(f"  -> New best saved! MacroF1={best_mf1:.5f}", flush=True)
                model.train()

    # Load best checkpoint and run test prediction
    print(f"\nLoading best checkpoint ({best_mf1:.5f} MacroF1) for test inference...")
    model.load_state_dict(torch.load(best_ckpt_path, map_location=device, weights_only=True))
    test_probs = predict_probs(model, test_loader, device, use_bf16=use_bf16)

    np.save(ART_DIR / f"val_probs_{args.tag}.npy", best_val_probs.astype(np.float32))
    np.save(ART_DIR / f"test_probs_{args.tag}.npy", test_probs.astype(np.float32))

    # Print detailed report
    val_preds = best_val_probs.argmax(axis=1)
    print(f"\n=== Best Validation Report ({args.tag}) ===")
    print(classification_report(y_val, val_preds, target_names=[id2l[i] for i in range(10)], digits=4))

    # Save submission
    sub = pd.DataFrame({"id": test_df["id"].astype(int), "category": test_probs.argmax(axis=1).astype(int)})
    assert (sub["id"].values == sample_sub_df["id"].values).all()
    sub_path = SUB_DIR / f"sub_{args.tag}.csv"
    sub.to_csv(sub_path, index=False)
    print(f"Saved submission -> {sub_path}")

    meta = {
        "tag": args.tag,
        "model_name": args.model_name,
        "head_type": args.head_type,
        "best_val_accuracy": round(float(best_acc), 5),
        "best_val_macro_f1": round(float(best_mf1), 5),
        "max_length": args.max_length,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "epochs": args.epochs,
        "lr": args.lr,
        "label_smoothing": args.label_smoothing,
        "weight_power": args.weight_power,
    }
    (ART_DIR / f"metrics_{args.tag}.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
