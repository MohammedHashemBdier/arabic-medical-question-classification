import os
import argparse
import json
import re
import time
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold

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

DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670]")
TATWEEL_RE = re.compile(r"\u0640")
FORMAT_CHARS_RE = re.compile(r"[\u200b-\u200f\ufeff]")
ALEF_RE = re.compile(r"[إأآٱا]")
ELONGATION_RE = re.compile(r"([\u0621-\u064A])\1{2,}")
URL_RE = re.compile(r"https?://\S+|www\.\S+")
EXTRA_PUNCT_RE = re.compile(r"([!?.؟،])\1+")
PUNCT_SPACING_RE = re.compile(r"([!?؟،:;()/\\+\-%])")
ALLOWED_CHARS_RE = re.compile(r"[^\w\s\u0600-\u06FFa-zA-Z0-9.,!?؟،:;()/\\+\-%]")
MULTI_SPACE_RE = re.compile(r"\s+")
INDIAN_TO_ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
PERSIAN_CHAR_MAP = str.maketrans({
    "ی": "ي", "ک": "ك", "ڤ": "ف", "گ": "ك",
    "چ": "ج", "پ": "ب", "ژ": "ز", "ڨ": "ق",
    "ۑ": "ي", "ګ": "ك",
})

# Keep pronouns ("هو/هي/انا") and key quantifiers; strip pure syntactic glue for cleaner word n-grams
PURE_GLUE_STOPWORDS = {
    "من", "في", "على", "الى", "عن", "مع", "هذا", "هذه", "ذلك", "تلك",
    "الذي", "التي", "الذين", "ما", "ماذا", "هل", "كيف", "لماذا", "متى", "اين",
    "كان", "كانت", "يكون", "تكون", "قد", "لقد", "او", "ثم", "بل", "حتى",
    "اذا", "ان", "كل", "بعض",
}


def preprocess_sparse(text: str, remove_glue: bool) -> str:
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = URL_RE.sub(" ", text).replace("\r", " ").replace("\n", " ").replace("\t", " ")
    text = FORMAT_CHARS_RE.sub("", text)
    text = DIACRITICS_RE.sub("", text)
    text = TATWEEL_RE.sub("", text)
    text = text.translate(INDIAN_TO_ARABIC_DIGITS).translate(PERSIAN_CHAR_MAP)
    text = ELONGATION_RE.sub(r"\1\1", text)
    text = ALEF_RE.sub("ا", text).replace("ة", "ه").replace("ى", "ي").lower()
    text = EXTRA_PUNCT_RE.sub(r"\1", text)
    text = ALLOWED_CHARS_RE.sub(" ", text)
    text = PUNCT_SPACING_RE.sub(r" \1 ", text)
    if remove_glue:
        text = " ".join(w for w in text.split() if w not in PURE_GLUE_STOPWORDS)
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
    return train_df, val_df, test_df, sub_df, id2l


class WideDeepSparseNet(nn.Module):
    """Wide & Deep sparse TF-IDF neural architecture using weighted EmbeddingBag + Residual MLP + MSD."""

    def __init__(self, num_features: int, hidden_dim: int = 384, num_classes: int = 10, token_drop: float = 0.2):
        super().__init__()
        self.token_drop = token_drop
        self.emb_deep = nn.EmbeddingBag(num_features, hidden_dim, mode="sum")
        self.emb_wide = nn.EmbeddingBag(num_features, num_classes, mode="sum")
        nn.init.normal_(self.emb_deep.weight, std=0.05)
        nn.init.zeros_(self.emb_wide.weight)
        self.wide_bias = nn.Parameter(torch.zeros(num_classes))

        self.in_norm = nn.LayerNorm(hidden_dim)
        self.in_drop = nn.Dropout(0.35)
        self.block = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.35),
        )
        self.msd = nn.ModuleList([nn.Dropout(p) for p in (0.1, 0.2, 0.3, 0.4, 0.5)])
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward(self, indices, offsets, weights):
        if self.training and self.token_drop > 0.0:
            keep = (torch.rand_like(weights) > self.token_drop).float()
            weights = weights * (keep / (1.0 - self.token_drop))

        wide_logits = self.emb_wide(indices, offsets, per_sample_weights=weights) + self.wide_bias
        h = self.in_drop(self.in_norm(self.emb_deep(indices, offsets, per_sample_weights=weights)))
        h = h + self.block(h)
        deep_logits = sum(self.head(d(h)) for d in self.msd) / len(self.msd)
        return wide_logits + deep_logits


def iter_csr_batches(X_csr, y=None, batch_size=256, shuffle=False, rng=None):
    n = X_csr.shape[0]
    order = np.arange(n)
    if shuffle:
        rng.shuffle(order)
    for start in range(0, n, batch_size):
        idx = order[start : start + batch_size]
        sub = X_csr[idx]
        yield sub, (y[idx] if y is not None else None)


@torch.no_grad()
def predict_csr(model, X_csr, device, batch_size=512):
    model.eval()
    logits_list = []
    for sub, _ in iter_csr_batches(X_csr, None, batch_size=batch_size, shuffle=False):
        indices = torch.from_numpy(sub.indices.astype(np.int64)).to(device)
        offsets = torch.from_numpy(sub.indptr[:-1].astype(np.int64)).to(device)
        weights = torch.from_numpy(sub.data.astype(np.float32)).to(device)
        logits_list.append(model(indices, offsets, weights).cpu().numpy())
    logits = np.concatenate(logits_list, axis=0)
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp_l = np.exp(shifted)
    return exp_l / exp_l.sum(axis=1, keepdims=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", type=str, default="sparse_mlp_5f")
    parser.add_argument("--hidden_dim", type=int, default=384)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--weight_power", type=float, default=0.25)
    parser.add_argument("--label_smoothing", type=float, default=0.05)
    parser.add_argument("--num_folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_df, val_df, test_df, sub_df, id2l = load_data()
    canon_path = ART_DIR / "canonical_train_folds.csv"
    if args.num_folds == 5 and canon_path.exists():
        train_df = pd.read_csv(canon_path)
        train_df["clean_text"] = train_df["question"].astype(str).apply(lambda s: preprocess_sparse(s, False))
        splits = [
            (np.where(train_df["fold"].values != k)[0], np.where(train_df["fold"].values == k)[0])
            for k in range(5)
        ]
        print(f"Sparse MLP loaded canonical 5-fold dataset: {len(train_df)} rows", flush=True)
    else:
        train_df["clean_text"] = train_df["question"].astype(str).apply(lambda s: preprocess_sparse(s, False))
        before_n = len(train_df)
        train_df = train_df[train_df["id"].astype(int) != 4788].copy()
        grp_n = train_df.groupby("clean_text")["label_id"].nunique()
        conflict_texts = set(grp_n[grp_n > 1].index)
        train_df = train_df[~train_df["clean_text"].isin(conflict_texts)].copy()
        train_df = train_df.drop_duplicates(subset=["clean_text"], keep="first").reset_index(drop=True)
        print(f"Sparse MLP cleaned train: {before_n} -> {len(train_df)}", flush=True)
        skf = StratifiedKFold(n_splits=args.num_folds, shuffle=True, random_state=args.seed)
        splits = list(skf.split(train_df, train_df["label_id"].values))

    tr_word = train_df["question"].astype(str).apply(lambda s: preprocess_sparse(s, True))
    va_word = val_df["question"].astype(str).apply(lambda s: preprocess_sparse(s, True))
    te_word = test_df["question"].astype(str).apply(lambda s: preprocess_sparse(s, True))

    tr_char = train_df["clean_text"]
    va_char = val_df["question"].astype(str).apply(lambda s: preprocess_sparse(s, False))
    te_char = test_df["question"].astype(str).apply(lambda s: preprocess_sparse(s, False))

    y_tr_all = train_df["label_id"].values
    y_val = val_df["label_id"].values

    oof_probs = np.zeros((len(train_df), 10), dtype=np.float32)
    val_fold_probs = []
    test_fold_probs = []

    for fold, (tr_idx, va_idx) in enumerate(splits):
        t_f = time.time()
        # Fit TF-IDF strictly inside each training fold to prevent any fold OOF leakage!
        vec_w = TfidfVectorizer(ngram_range=(1, 3), min_df=2, max_features=160000, sublinear_tf=True, token_pattern=r"(?u)\b\w+\b")
        vec_c = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 6), min_df=3, max_features=220000, sublinear_tf=True)

        X_tr = hstack([vec_w.fit_transform(tr_word.iloc[tr_idx]), vec_c.fit_transform(tr_char.iloc[tr_idx])]).tocsr()
        X_va_f = hstack([vec_w.transform(tr_word.iloc[va_idx]), vec_c.transform(tr_char.iloc[va_idx])]).tocsr()
        X_ext_val = hstack([vec_w.transform(va_word), vec_c.transform(va_char)]).tocsr()
        X_ext_test = hstack([vec_w.transform(te_word), vec_c.transform(te_char)]).tocsr()

        y_tr_f = y_tr_all[tr_idx]
        y_va_f = y_tr_all[va_idx]

        counts = np.bincount(y_tr_f, minlength=10)
        raw_w = len(y_tr_f) / (10.0 * np.maximum(counts, 1))
        cls_w = torch.tensor(raw_w ** args.weight_power, dtype=torch.float32, device=device)
        criterion = nn.CrossEntropyLoss(weight=cls_w, label_smoothing=args.label_smoothing)

        model = WideDeepSparseNet(X_tr.shape[1], hidden_dim=args.hidden_dim, num_classes=10, token_drop=0.2).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs * max(1, (len(y_tr_f) + args.batch_size - 1) // args.batch_size))

        rng = np.random.default_rng(args.seed + fold)
        best_f1 = -1.0
        best_state = None

        for ep in range(1, args.epochs + 1):
            model.train()
            for sub, yb in iter_csr_batches(X_tr, y_tr_f, batch_size=args.batch_size, shuffle=True, rng=rng):
                indices = torch.from_numpy(sub.indices.astype(np.int64)).to(device)
                offsets = torch.from_numpy(sub.indptr[:-1].astype(np.int64)).to(device)
                weights = torch.from_numpy(sub.data.astype(np.float32)).to(device)
                targets = torch.from_numpy(yb.astype(np.int64)).to(device)

                optimizer.zero_grad(set_to_none=True)
                logits = model(indices, offsets, weights)
                loss = criterion(logits, targets)
                loss.backward()
                optimizer.step()
                scheduler.step()

            vp = predict_csr(model, X_va_f, device)
            f1 = f1_score(y_va_f, vp.argmax(axis=1), average="macro")
            if f1 > best_f1:
                best_f1 = f1
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        oof_k = predict_csr(model, X_va_f, device)
        val_k = predict_csr(model, X_ext_val, device)
        test_k = predict_csr(model, X_ext_test, device)

        oof_probs[va_idx] = oof_k
        val_fold_probs.append(val_k)
        test_fold_probs.append(test_k)
        ext_f1 = f1_score(y_val, val_k.argmax(axis=1), average="macro")
        print(f"Fold {fold} | dims={X_tr.shape[1]} | oof_MacroF1={best_f1:.5f} | ext_val_MacroF1={ext_f1:.5f} | {time.time()-t_f:.1f}s", flush=True)

        del model, optimizer, scheduler
        torch.cuda.empty_cache()

    eps = 1e-6
    val_geo = np.exp(np.mean([np.log(np.clip(p, eps, 1.0)) for p in val_fold_probs], axis=0))
    val_geo /= val_geo.sum(axis=1, keepdims=True)
    test_geo = np.exp(np.mean([np.log(np.clip(p, eps, 1.0)) for p in test_fold_probs], axis=0))
    test_geo /= test_geo.sum(axis=1, keepdims=True)

    val_acc = accuracy_score(y_val, val_geo.argmax(axis=1))
    val_f1 = f1_score(y_val, val_geo.argmax(axis=1), average="macro")
    oof_f1 = f1_score(y_tr_all, oof_probs.argmax(axis=1), average="macro")
    print(f"\n=== [{args.tag}] OOF MacroF1={oof_f1:.5f} | Val Acc={val_acc:.5f} | Val MacroF1={val_f1:.5f} ===", flush=True)
    print(classification_report(y_val, val_geo.argmax(axis=1), target_names=[id2l[i] for i in range(10)], digits=4))

    np.save(ART_DIR / f"oof_probs_{args.tag}.npy", oof_probs.astype(np.float32))
    np.save(ART_DIR / f"oof_labels_{args.tag}.npy", y_tr_all.astype(np.int64))
    np.save(ART_DIR / f"val_probs_{args.tag}.npy", val_geo.astype(np.float32))
    np.save(ART_DIR / f"test_probs_{args.tag}.npy", test_geo.astype(np.float32))

    metrics = {
        "tag": args.tag,
        "oof_macro_f1": round(float(oof_f1), 5),
        "val_accuracy": round(float(val_acc), 5),
        "val_macro_f1": round(float(val_f1), 5),
    }
    (ART_DIR / f"metrics_{args.tag}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
