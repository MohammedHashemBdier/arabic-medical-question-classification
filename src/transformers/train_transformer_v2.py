import argparse
import json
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
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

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
ELONGATION_RE = re.compile(r"([\u0621-\u064A])\1{2,}")
EXTRA_PUNCT_RE = re.compile(r"([!?.؟،])\1+")
MULTI_SPACE_RE = re.compile(r"\s+")
INDIAN_TO_ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
PERSIAN_CHAR_MAP = str.maketrans({
    "ی": "ي", "ک": "ك", "ڤ": "ف", "گ": "ك",
    "چ": "ج", "پ": "ب", "ژ": "ز", "ڨ": "ق",
    "ۑ": "ي", "ګ": "ك",
})


def clean_for_transformer_v2(text: str, replace_slash: bool = False, replace_amp: bool = False) -> str:
    """Unicode-normalized Arabic cleaning eliminating presentation-form/Persian UNKs while keeping medical nuance."""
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


def load_data(replace_slash: bool = False, replace_amp: bool = False):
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
        df["clean_text"] = df["question"].astype(str).apply(
            lambda s: clean_for_transformer_v2(s, replace_slash=replace_slash, replace_amp=replace_amp)
        )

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


class Wlp4ClsMeanAttnMsdClassifier(nn.Module):
    """Last-4 Weighted Layer Pooling + [CLS] + MeanPool + AttentionPool + 5-branch MSD."""

    def __init__(self, model_path: str, num_labels: int = 10, local_files_only: bool = False):
        super().__init__()
        self.config = AutoConfig.from_pretrained(
            model_path, output_hidden_states=True, local_files_only=local_files_only
        )
        self.backbone = AutoModel.from_pretrained(model_path, config=self.config, local_files_only=local_files_only)
        hidden = self.config.hidden_size
        self.layer_weights = nn.Parameter(torch.zeros(4))
        self.attn_proj = nn.Linear(hidden, hidden)
        self.attn_score = nn.Linear(hidden, 1, bias=False)
        self.head_norm = nn.LayerNorm(hidden * 3)
        self.dropouts = nn.ModuleList([nn.Dropout(p) for p in (0.1, 0.2, 0.3, 0.4, 0.5)])
        self.fc = nn.Linear(hidden * 3, num_labels)

    def forward(self, input_ids, attention_mask):
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        last4 = torch.stack(outputs.hidden_states[-4:], dim=0)  # (4, B, T, H)
        lw = torch.softmax(self.layer_weights, dim=0).view(4, 1, 1, 1)
        seq = (lw * last4).sum(dim=0)  # (B, T, H)

        cls_vec = seq[:, 0, :]
        mask = attention_mask.unsqueeze(-1).type_as(seq)
        mean_vec = (seq * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)

        attn_logits = self.attn_score(torch.tanh(self.attn_proj(seq))).squeeze(-1)
        attn_logits = attn_logits.masked_fill(attention_mask == 0, -1e4)
        attn_probs = torch.softmax(attn_logits, dim=1).unsqueeze(-1)
        attn_vec = (seq * attn_probs).sum(dim=1)

        feat = self.head_norm(torch.cat([cls_vec, mean_vec, attn_vec], dim=-1))
        logits = sum(self.fc(drop(feat)) for drop in self.dropouts) / len(self.dropouts)
        return type("LogitOut", (), {"logits": logits})()


def build_llrd_param_groups(model: nn.Module, base_lr: float, head_lr: float, weight_decay: float, llrd: float):
    """Assign Layer-wise Learning Rate Decay across transformer encoder layers and higher LR for pooling/head."""
    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias", "head_norm.weight", "head_norm.bias")
    num_layers = model.config.num_hidden_layers
    grouped = {}

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        wd = 0.0 if any(nd in name for nd in no_decay) else weight_decay

        if not name.startswith("backbone."):
            lr = head_lr
        elif "embeddings" in name or "rel_embeddings" in name:
            lr = base_lr * (llrd ** num_layers)
        elif "encoder.layer." in name:
            m = re.search(r"encoder\.layer\.(\d+)\.", name)
            layer_idx = int(m.group(1)) if m else 0
            lr = base_lr * (llrd ** (num_layers - 1 - layer_idx))
        else:
            lr = base_lr  # top pooler / final layer norm

        key = (round(lr, 10), wd)
        if key not in grouped:
            grouped[key] = {"params": [], "lr": lr, "weight_decay": wd}
        grouped[key]["params"].append(param)

    return list(grouped.values())


def seed_everything(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict_logits(model, loader, device, use_bf16=True):
    model.eval()
    all_logits = []
    for batch in loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        all_logits.append(outputs.logits.float().cpu().numpy())
    return np.concatenate(all_logits, axis=0)


def softmax_np(logits):
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp_l = np.exp(shifted)
    return exp_l / exp_l.sum(axis=1, keepdims=True)


def run_single_split(
    args,
    fold_tag,
    model_path,
    tokenizer,
    collator,
    tr_df,
    va_df,
    val_df,
    test_df,
    device,
    use_bf16,
    eval_loader_val,
    eval_loader_test,
):
    """Train one split (either full train vs validation.csv, or one CV fold vs fold-val + external val/test)."""
    tr_enc = tokenizer(tr_df["clean_text"].tolist(), truncation=True, max_length=args.max_length)
    tr_ds = TokenizedTextDataset(tr_enc, tr_df["label_id"].values)
    train_loader = DataLoader(
        tr_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collator, num_workers=0, pin_memory=True
    )

    if va_df is not None:
        va_enc = tokenizer(va_df["clean_text"].tolist(), truncation=True, max_length=args.max_length)
        va_ds = TokenizedTextDataset(va_enc, va_df["label_id"].values)
        oof_loader = DataLoader(
            va_ds, batch_size=args.eval_batch_size, shuffle=False, collate_fn=collator, num_workers=0, pin_memory=True
        )
        y_sel = va_df["label_id"].values
        sel_loader = oof_loader
    else:
        y_sel = val_df["label_id"].values
        sel_loader = eval_loader_val

    model = Wlp4ClsMeanAttnMsdClassifier(model_path, num_labels=10, local_files_only=args.local_only).to(device)
    param_groups = build_llrd_param_groups(model, args.lr, args.head_lr, args.weight_decay, args.llrd)
    optimizer = torch.optim.AdamW(param_groups, eps=1e-8)

    steps_per_epoch = max(1, (len(train_loader) + args.grad_accum - 1) // args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)

    y_train_split = tr_df["label_id"].values
    counts = np.bincount(y_train_split, minlength=10)
    raw_weights = len(y_train_split) / (10.0 * np.maximum(counts, 1))
    cls_weights = torch.tensor(raw_weights ** args.weight_power, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=cls_weights, label_smoothing=args.label_smoothing)

    best_f1 = -1.0
    best_acc = 0.0
    best_ckpt = CKPT_DIR / f"{fold_tag}_best.pt"
    eval_every = max(1, len(train_loader) // 2)

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        t_ep = time.time()
        optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(train_loader, start=1):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                logits1 = outputs.logits.float()
                if args.rdrop_alpha > 0.0:
                    logits2 = model(input_ids=input_ids, attention_mask=attention_mask).logits.float()
                    ce_loss = 0.5 * (criterion(logits1, labels) + criterion(logits2, labels))
                    p1 = F.softmax(logits1, dim=-1)
                    p2 = F.softmax(logits2, dim=-1)
                    kl1 = F.kl_div(F.log_softmax(logits1, dim=-1), p2, reduction="batchmean")
                    kl2 = F.kl_div(F.log_softmax(logits2, dim=-1), p1, reduction="batchmean")
                    loss = (ce_loss + args.rdrop_alpha * 0.5 * (kl1 + kl2)) / args.grad_accum
                else:
                    loss = criterion(logits1, labels) / args.grad_accum

            loss.backward()
            running_loss += loss.item() * args.grad_accum

            if step % args.grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if step % 300 == 0 and step != eval_every and step != len(train_loader):
                print(
                    f"[{fold_tag}] Ep {epoch}/{args.epochs} [{step}/{len(train_loader)}] | loss={running_loss/step:.4f} | {time.time()-t_ep:.1f}s",
                    flush=True,
                )

            if (epoch >= 2 and step == eval_every) or step == len(train_loader):
                sel_logits = predict_logits(model, sel_loader, device, use_bf16=use_bf16)
                sel_probs = softmax_np(sel_logits)
                preds = sel_probs.argmax(axis=1)
                acc = accuracy_score(y_sel, preds)
                mf1 = f1_score(y_sel, preds, average="macro")
                ext_msg = ""
                if va_df is not None and not args.skip_ext_val:
                    ext_probs = softmax_np(predict_logits(model, eval_loader_val, device, use_bf16=use_bf16))
                    ext_f1 = f1_score(val_df["label_id"].values, ext_probs.argmax(axis=1), average="macro")
                    ext_msg = f" | ext_val_MacroF1={ext_f1:.4f}"
                print(
                    f"[{fold_tag}] Ep {epoch}/{args.epochs} [{step}/{len(train_loader)}] | loss={running_loss/step:.4f} | sel_Acc={acc:.4f} | sel_MacroF1={mf1:.4f}{ext_msg} | {time.time()-t_ep:.1f}s",
                    flush=True,
                )
                if mf1 > best_f1:
                    best_f1 = mf1
                    best_acc = acc
                    torch.save(model.state_dict(), best_ckpt)
                    print(f"  -> New best saved! ({best_f1:.5f})", flush=True)
                model.train()

    model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=True))
    oof_probs = None
    if va_df is not None:
        oof_probs = softmax_np(predict_logits(model, sel_loader, device, use_bf16=use_bf16))
    val_probs = softmax_np(predict_logits(model, eval_loader_val, device, use_bf16=use_bf16))
    test_probs = softmax_np(predict_logits(model, eval_loader_test, device, use_bf16=use_bf16))

    np.save(ART_DIR / f"val_probs_{fold_tag}.npy", val_probs.astype(np.float32))
    np.save(ART_DIR / f"test_probs_{fold_tag}.npy", test_probs.astype(np.float32))
    if oof_probs is not None:
        np.save(ART_DIR / f"oof_probs_{fold_tag}.npy", oof_probs.astype(np.float32))

    # Free GPU memory cleanly between folds
    del model, optimizer, scheduler
    torch.cuda.empty_cache()

    return best_acc, best_f1, oof_probs, val_probs, test_probs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--tag", type=str, required=True)
    parser.add_argument("--max_length", type=int, default=192)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--eval_batch_size", type=int, default=64)
    parser.add_argument("--grad_accum", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--head_lr", type=float, default=1e-4)
    parser.add_argument("--llrd", type=float, default=0.92)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.08)
    parser.add_argument("--label_smoothing", type=float, default=0.05)
    parser.add_argument("--weight_power", type=float, default=0.25)
    parser.add_argument("--clean_train", action="store_true")
    parser.add_argument("--num_folds", type=int, default=1)
    parser.add_argument("--folds", type=str, default="all", help="Comma-separated fold indices or 'all'")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rdrop_alpha", type=float, default=0.0)
    parser.add_argument("--folds_file", type=str, default="canonical_train_folds.csv")
    parser.add_argument("--skip_ext_val", action="store_true")
    parser.add_argument("--local_only", action="store_true")
    args = parser.parse_args()

    seed_everything(args.seed)
    if os.path.isdir(args.model_name):
        model_path = args.model_name
    elif args.local_only:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        from huggingface_hub import snapshot_download
        model_path = snapshot_download(repo_id=args.model_name, local_files_only=True)
    else:
        model_path = args.model_name

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=args.local_only)
    unk_id = tokenizer.unk_token_id
    replace_slash = unk_id is not None and unk_id in tokenizer.encode("/", add_special_tokens=False)
    replace_amp = unk_id is not None and unk_id in tokenizer.encode("&", add_special_tokens=False)
    print(f"=== V2 Training {args.model_name} (tag={args.tag}) | folds={args.num_folds} | replace_slash={replace_slash} | replace_amp={replace_amp} ===", flush=True)

    train_df, val_df, test_df, sample_sub_df, id2l = load_data(replace_slash=replace_slash, replace_amp=replace_amp)
    canon_path = Path(args.folds_file) if os.path.isabs(args.folds_file) else (ART_DIR / args.folds_file)
    custom_folds_loaded = False
    if (args.num_folds == 5 or args.folds_file != "canonical_train_folds.csv") and canon_path.exists():
        canon_df = pd.read_csv(canon_path)
        canon_df["clean_text"] = canon_df["question"].astype(str).apply(
            lambda s: clean_for_transformer_v2(s, replace_slash=replace_slash, replace_amp=replace_amp)
        )
        train_df = canon_df
        custom_folds_loaded = True
        print(f"Loaded folds dataset ({canon_path.name}): {len(train_df)} rows", flush=True)
    elif args.clean_train:
        before_n = len(train_df)
        train_df = train_df[train_df["id"].astype(int) != 4788].copy()
        grp_n = train_df.groupby("clean_text")["label_id"].nunique()
        conflict_texts = set(grp_n[grp_n > 1].index)
        train_df = train_df[~train_df["clean_text"].isin(conflict_texts)].copy()
        train_df = train_df.drop_duplicates(subset=["clean_text"], keep="first").reset_index(drop=True)
        print(f"Cleaned train rows: {before_n} -> {len(train_df)}", flush=True)

    va_enc = tokenizer(val_df["clean_text"].tolist(), truncation=True, max_length=args.max_length)
    te_enc = tokenizer(test_df["clean_text"].tolist(), truncation=True, max_length=args.max_length)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    collator = make_collate_fn(pad_token_id=pad_id, pad_to_multiple_of=8)

    val_loader = DataLoader(TokenizedTextDataset(va_enc, val_df["label_id"].values), batch_size=args.eval_batch_size, shuffle=False, collate_fn=collator, num_workers=0, pin_memory=True)
    test_loader = DataLoader(TokenizedTextDataset(te_enc, None), batch_size=args.eval_batch_size, shuffle=False, collate_fn=collator, num_workers=0, pin_memory=True)

    if args.num_folds <= 1:
        tr_sub, va_sub = train_df, None
        if custom_folds_loaded and args.folds_file != "canonical_train_folds.csv":
            from sklearn.model_selection import StratifiedShuffleSplit
            sss = StratifiedShuffleSplit(n_splits=1, test_size=0.06, random_state=args.seed)
            tr_i, va_i = next(sss.split(train_df, train_df["label_id"].values))
            tr_sub = train_df.iloc[tr_i].reset_index(drop=True)
            va_sub = train_df.iloc[va_i].reset_index(drop=True)
            print(f"Single-pass custom refit split: train={len(tr_sub)}, internal_val={len(va_sub)}", flush=True)
        best_acc, best_f1, _, val_probs, test_probs = run_single_split(
            args, args.tag, model_path, tokenizer, collator,
            tr_sub, va_sub, val_df, test_df, device, use_bf16, val_loader, test_loader
        )
        metrics = {"tag": args.tag, "model_name": args.model_name, "val_accuracy": round(best_acc, 5), "val_macro_f1": round(best_f1, 5)}
        (ART_DIR / f"metrics_{args.tag}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    else:
        if "fold" in train_df.columns and args.num_folds == 5:
            splits = [
                (np.where(train_df["fold"].values != k)[0], np.where(train_df["fold"].values == k)[0])
                for k in range(5)
            ]
        else:
            skf = StratifiedKFold(n_splits=args.num_folds, shuffle=True, random_state=args.seed)
            splits = list(skf.split(train_df, train_df["label_id"].values))
        if args.folds == "all":
            fold_indices = list(range(args.num_folds))
        else:
            fold_indices = [int(x.strip()) for x in args.folds.split(",") if x.strip()]

        oof_all = np.zeros((len(train_df), 10), dtype=np.float32)
        val_sum = np.zeros((len(val_df), 10), dtype=np.float32)
        test_sum = np.zeros((len(test_df), 10), dtype=np.float32)

        for k in fold_indices:
            tr_idx, va_idx = splits[k]
            fold_tag = f"{args.tag}_f{k}"
            seed_everything(args.seed + k)
            _, _, oof_k, val_k, test_k = run_single_split(
                args, fold_tag, model_path, tokenizer, collator,
                train_df.iloc[tr_idx].reset_index(drop=True),
                train_df.iloc[va_idx].reset_index(drop=True),
                val_df, test_df, device, use_bf16, val_loader, test_loader
            )
            oof_all[va_idx] = oof_k
            val_sum += val_k
            test_sum += test_k

        # Aggregate all completed folds saved on disk (handles partial fold resumption seamlessly)
        completed_val, completed_test = [], []
        completed_oof_mask = np.zeros(len(train_df), dtype=bool)
        for k in range(args.num_folds):
            vp_path = ART_DIR / f"val_probs_{args.tag}_f{k}.npy"
            tp_path = ART_DIR / f"test_probs_{args.tag}_f{k}.npy"
            op_path = ART_DIR / f"oof_probs_{args.tag}_f{k}.npy"
            if vp_path.exists() and tp_path.exists():
                completed_val.append(np.load(vp_path))
                completed_test.append(np.load(tp_path))
                if op_path.exists():
                    _, va_idx = splits[k]
                    oof_all[va_idx] = np.load(op_path)
                    completed_oof_mask[va_idx] = True

        # Geometric mean across folds
        eps = 1e-6
        val_geo = np.exp(np.mean([np.log(np.clip(p, eps, 1.0)) for p in completed_val], axis=0))
        val_geo /= val_geo.sum(axis=1, keepdims=True)
        test_geo = np.exp(np.mean([np.log(np.clip(p, eps, 1.0)) for p in completed_test], axis=0))
        test_geo /= test_geo.sum(axis=1, keepdims=True)

        y_val = val_df["label_id"].values
        val_acc = accuracy_score(y_val, val_geo.argmax(axis=1))
        val_f1 = f1_score(y_val, val_geo.argmax(axis=1), average="macro")
        print(f"\n=== [{args.tag}] {len(completed_val)}-Fold GeoMean on validation.csv: Acc={val_acc:.5f} | MacroF1={val_f1:.5f} ===", flush=True)

        np.save(ART_DIR / f"val_probs_{args.tag}.npy", val_geo.astype(np.float32))
        np.save(ART_DIR / f"test_probs_{args.tag}.npy", test_geo.astype(np.float32))
        oof_f1 = None
        if completed_oof_mask.all():
            np.save(ART_DIR / f"oof_probs_{args.tag}.npy", oof_all.astype(np.float32))
            np.save(ART_DIR / f"oof_labels_{args.tag}.npy", train_df["label_id"].values.astype(np.int64))
            oof_f1 = float(f1_score(train_df["label_id"].values, oof_all.argmax(axis=1), average="macro"))
            print(f"=== [{args.tag}] Full Train OOF MacroF1={oof_f1:.5f} ===", flush=True)

        metrics = {
            "tag": args.tag,
            "model_name": args.model_name,
            "folds_completed": len(completed_val),
            "val_accuracy": round(float(val_acc), 5),
            "val_macro_f1": round(float(val_f1), 5),
            "oof_macro_f1": round(oof_f1, 5) if oof_f1 is not None else None,
        }
        (ART_DIR / f"metrics_{args.tag}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

        sub = pd.DataFrame({"id": test_df["id"].astype(int), "category": test_geo.argmax(axis=1).astype(int)})
        assert (sub["id"].values == sample_sub_df["id"].values).all()
        sub.to_csv(SUB_DIR / f"sub_{args.tag}.csv", index=False)


if __name__ == "__main__":
    main()
