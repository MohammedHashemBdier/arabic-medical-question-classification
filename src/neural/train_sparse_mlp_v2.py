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
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.preprocessing import StandardScaler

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


def extract_domain_features(questions: pd.Series) -> np.ndarray:
    """Extract dense medical/linguistic structural features complementary to bag-of-ngrams."""
    q = questions.astype(str)
    q_norm = q.apply(lambda s: preprocess_sparse(s, False))
    n_chars = np.log1p(q.str.len().values)
    n_words = np.log1p(q.str.split().str.len().values)
    avg_wlen = q.str.len().values / np.maximum(q.str.split().str.len().values, 1)
    n_digits = np.log1p(q.str.count(r"\d+").values)
    has_latin = q.str.contains(r"[a-zA-Z]{2,}", regex=True).astype(np.float32).values
    latin_cnt = np.log1p(q.str.count(r"[a-zA-Z]{2,}").values)
    has_bp_slash = q.str.contains(r"\d+\s*/\s*\d+", regex=True).astype(np.float32).values
    has_percent = q.str.contains(r"%|بالمائة|في المائة|بالمئه", regex=True).astype(np.float32).values
    has_qmark = q.str.contains(r"[؟?]", regex=True).astype(np.float32).values
    has_child = q_norm.str.contains(r"طفل|ابني|بنتي|رضيع|ولدي|عمره\s+\d+|مولود", regex=True).astype(np.float32).values
    has_female = q_norm.str.contains(r"دوره|حمل|حامل|مهبل|رحم|مبيض|رضاعه|ولاده|جماع", regex=True).astype(np.float32).values
    has_blood = q_norm.str.contains(r"هيموجلوبين|فقر\s*دم|انيميا|صفائح|كريات|فصيله|تخثر|سيوله|تحليل\s+دم|الحديد", regex=True).astype(np.float32).values
    has_resp = q_norm.str.contains(r"سعال|كحه|بلغم|ربو|شعب|تنفس|صدر|رئه|كورونا|جيوب|حنجره", regex=True).astype(np.float32).values
    has_bp_word = q_norm.str.contains(r"ضغط|الضغط|كونكور|املور|ضغطي|هبوط|ارتفاع", regex=True).astype(np.float32).values
    has_eye = q_norm.str.contains(r"عين|شبكيه|قرنيه|نظاره|نظر|جفن|دموع|حول", regex=True).astype(np.float32).values
    has_dental = q_norm.str.contains(r"اسنان|سن|ضرس|لثه|تقويم|عصب|حشو|فك", regex=True).astype(np.float32).values
    has_skin = q_norm.str.contains(r"جلد|حبوب|حكه|اكزيما|صدفيه|بقع|شعر|تساقط|طفح|قشره", regex=True).astype(np.float32).values
    has_endo = q_norm.str.contains(r"غده|درقيه|سكري|سكر|انسولين|جلوكوفاج|هرمون|كوليسترول", regex=True).astype(np.float32).values

    return np.column_stack([
        n_chars, n_words, avg_wlen, n_digits, has_latin, latin_cnt, has_bp_slash, has_percent,
        has_qmark, has_child, has_female, has_blood, has_resp, has_bp_word, has_eye, has_dental,
        has_skin, has_endo,
    ]).astype(np.float32)


class WideDeepHybridSparseNet(nn.Module):
    """Multi-granularity sparse TF-IDF + dense structural domain fusion net with 2 residual blocks + MSD."""

    def __init__(self, num_sparse: int, num_dense: int, hidden_dim: int = 512, num_classes: int = 10, token_drop: float = 0.22):
        super().__init__()
        self.token_drop = token_drop
        self.emb_deep = nn.EmbeddingBag(num_sparse, hidden_dim, mode="sum")
        self.emb_wide = nn.EmbeddingBag(num_sparse, num_classes, mode="sum")
        nn.init.normal_(self.emb_deep.weight, std=0.04)
        nn.init.zeros_(self.emb_wide.weight)
        self.wide_bias = nn.Parameter(torch.zeros(num_classes))

        self.dense_proj = nn.Sequential(
            nn.Linear(num_dense, 64),
            nn.LayerNorm(64),
            nn.GELU(),
        )
        self.in_norm = nn.LayerNorm(hidden_dim)
        self.in_drop = nn.Dropout(0.35)
        self.fuse = nn.Sequential(
            nn.Linear(hidden_dim + 64, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.35),
        )
        self.block1 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.35),
        )
        self.block2 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.35),
        )
        self.msd = nn.ModuleList([nn.Dropout(p) for p in (0.1, 0.2, 0.3, 0.4, 0.5)])
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward(self, indices, offsets, weights, dense_x):
        if self.training and self.token_drop > 0.0:
            keep = (torch.rand_like(weights) > self.token_drop).float()
            weights = weights * (keep / (1.0 - self.token_drop))

        wide_logits = self.emb_wide(indices, offsets, per_sample_weights=weights) + self.wide_bias
        s_vec = self.in_drop(self.in_norm(self.emb_deep(indices, offsets, per_sample_weights=weights)))
        d_vec = self.dense_proj(dense_x)
        h = self.fuse(torch.cat([s_vec, d_vec], dim=-1))
        h = h + self.block1(h)
        h = h + self.block2(h)
        deep_logits = sum(self.head(d(h)) for d in self.msd) / len(self.msd)
        return wide_logits + deep_logits


def iter_csr_batches(X_csr, X_dense, y=None, batch_size=256, shuffle=False, rng=None):
    n = X_csr.shape[0]
    order = np.arange(n)
    if shuffle:
        rng.shuffle(order)
    for start in range(0, n, batch_size):
        idx = order[start : start + batch_size]
        yield X_csr[idx], X_dense[idx], (y[idx] if y is not None else None)


@torch.no_grad()
def predict_hybrid(model, X_csr, X_dense, device, batch_size=512):
    model.eval()
    logits_list = []
    for sub, d_sub, _ in iter_csr_batches(X_csr, X_dense, None, batch_size=batch_size, shuffle=False):
        indices = torch.from_numpy(sub.indices.astype(np.int64)).to(device)
        offsets = torch.from_numpy(sub.indptr[:-1].astype(np.int64)).to(device)
        weights = torch.from_numpy(sub.data.astype(np.float32)).to(device)
        dx = torch.from_numpy(d_sub).to(device)
        logits_list.append(model(indices, offsets, weights, dx).cpu().numpy())
    logits = np.concatenate(logits_list, axis=0)
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp_l = np.exp(shifted)
    return exp_l / exp_l.sum(axis=1, keepdims=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", type=str, default="sparse_mlp_v2_5f")
    parser.add_argument("--hidden_dim", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1.8e-3)
    parser.add_argument("--weight_decay", type=float, default=1.5e-4)
    parser.add_argument("--weight_power", type=float, default=0.30)
    parser.add_argument("--label_smoothing", type=float, default=0.05)
    parser.add_argument("--folds_file", type=str, default="canonical_train_folds.csv")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    folds_path = Path(args.folds_file) if Path(args.folds_file).is_absolute() else (ART_DIR / args.folds_file)
    canon_df = pd.read_csv(folds_path)
    print(f"Loaded folds file {folds_path.name}: {len(canon_df)} rows", flush=True)
    val_df = pd.read_csv(BASE_DIR / "validation.csv")
    test_df = pd.read_csv(BASE_DIR / "test.csv")
    lmap_df = pd.read_csv(BASE_DIR / "label_mapping.csv" if (BASE_DIR / "label_mapping.csv").exists() else PROJECT_ROOT / "results" / "label_mapping.csv")

    l2id = dict(zip(lmap_df["category"].astype(str).str.strip(), lmap_df["label_id"].astype(int)))
    id2l = dict(zip(lmap_df["label_id"].astype(int), lmap_df["category"].astype(str).str.strip()))
    val_df["label_id"] = (
        val_df["category"].astype(str).str.strip().replace(r"\s+", " ", regex=True).replace(CATEGORY_STANDARDIZATION).map(l2id).astype(int)
    )

    tr_w = canon_df["question"].astype(str).apply(lambda s: preprocess_sparse(s, True))
    va_w = val_df["question"].astype(str).apply(lambda s: preprocess_sparse(s, True))
    te_w = test_df["question"].astype(str).apply(lambda s: preprocess_sparse(s, True))

    tr_c = canon_df["question"].astype(str).apply(lambda s: preprocess_sparse(s, False))
    va_c = val_df["question"].astype(str).apply(lambda s: preprocess_sparse(s, False))
    te_c = test_df["question"].astype(str).apply(lambda s: preprocess_sparse(s, False))

    print("Extracting domain structural features...", flush=True)
    D_tr_all = extract_domain_features(canon_df["question"])
    D_val_raw = extract_domain_features(val_df["question"])
    D_test_raw = extract_domain_features(test_df["question"])

    y_tr_all = canon_df["label_id"].values
    y_val = val_df["label_id"].values
    folds = canon_df["fold"].values

    oof_probs = np.zeros((len(canon_df), 10), dtype=np.float32)
    val_fold_probs, test_fold_probs = [], []

    for fold in range(5):
        tf = time.time()
        tr_idx = np.where(folds != fold)[0]
        va_idx = np.where(folds == fold)[0]

        vec_w = TfidfVectorizer(ngram_range=(1, 3), min_df=2, max_features=180000, sublinear_tf=True, token_pattern=r"(?u)\b\w+\b")
        vec_cwb = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 7), min_df=3, max_features=260000, sublinear_tf=True)
        vec_cspan = TfidfVectorizer(analyzer="char", ngram_range=(4, 5), min_df=6, max_features=100000, sublinear_tf=True)

        X_tr = hstack([vec_w.fit_transform(tr_w.iloc[tr_idx]), vec_cwb.fit_transform(tr_c.iloc[tr_idx]), vec_cspan.fit_transform(tr_c.iloc[tr_idx])]).tocsr()
        X_oof = hstack([vec_w.transform(tr_w.iloc[va_idx]), vec_cwb.transform(tr_c.iloc[va_idx]), vec_cspan.transform(tr_c.iloc[va_idx])]).tocsr()
        X_ext_val = hstack([vec_w.transform(va_w), vec_cwb.transform(va_c), vec_cspan.transform(va_c)]).tocsr()
        X_ext_test = hstack([vec_w.transform(te_w), vec_cwb.transform(te_c), vec_cspan.transform(te_c)]).tocsr()

        scaler = StandardScaler()
        D_tr = scaler.fit_transform(D_tr_all[tr_idx]).astype(np.float32)
        D_oof = scaler.transform(D_tr_all[va_idx]).astype(np.float32)
        D_val = scaler.transform(D_val_raw).astype(np.float32)
        D_test = scaler.transform(D_test_raw).astype(np.float32)

        y_tr_f = y_tr_all[tr_idx]
        y_va_f = y_tr_all[va_idx]
        counts = np.bincount(y_tr_f, minlength=10)
        raw_w = len(y_tr_f) / (10.0 * np.maximum(counts, 1))
        cls_w = torch.tensor(raw_w ** args.weight_power, dtype=torch.float32, device=device)
        criterion = nn.CrossEntropyLoss(weight=cls_w, label_smoothing=args.label_smoothing)

        model = WideDeepHybridSparseNet(X_tr.shape[1], D_tr.shape[1], hidden_dim=args.hidden_dim, num_classes=10, token_drop=0.22).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs * max(1, (len(y_tr_f) + args.batch_size - 1) // args.batch_size))

        rng = np.random.default_rng(args.seed + fold)
        best_f1 = -1.0
        best_state = None
        for ep in range(1, args.epochs + 1):
            model.train()
            for sub, d_sub, yb in iter_csr_batches(X_tr, D_tr, y_tr_f, batch_size=args.batch_size, shuffle=True, rng=rng):
                indices = torch.from_numpy(sub.indices.astype(np.int64)).to(device)
                offsets = torch.from_numpy(sub.indptr[:-1].astype(np.int64)).to(device)
                weights = torch.from_numpy(sub.data.astype(np.float32)).to(device)
                dx = torch.from_numpy(d_sub).to(device)
                targets = torch.from_numpy(yb.astype(np.int64)).to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(indices, offsets, weights, dx), targets)
                loss.backward()
                optimizer.step()
                scheduler.step()

            vp = predict_hybrid(model, X_oof, D_oof, device)
            f1 = f1_score(y_va_f, vp.argmax(axis=1), average="macro")
            if f1 > best_f1:
                best_f1 = f1
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        oof_k = predict_hybrid(model, X_oof, D_oof, device)
        val_k = predict_hybrid(model, X_ext_val, D_val, device)
        test_k = predict_hybrid(model, X_ext_test, D_test, device)
        oof_probs[va_idx] = oof_k
        val_fold_probs.append(val_k)
        test_fold_probs.append(test_k)
        ext_f1 = f1_score(y_val, val_k.argmax(axis=1), average="macro")
        print(f"Fold {fold} | dims={X_tr.shape[1]} | oof_MacroF1={best_f1:.5f} | ext_val_MacroF1={ext_f1:.5f} | {time.time()-tf:.1f}s", flush=True)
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
    np.save(ART_DIR / f"val_probs_{args.tag}.npy", val_geo.astype(np.float32))
    np.save(ART_DIR / f"test_probs_{args.tag}.npy", test_geo.astype(np.float32))
    (ART_DIR / f"metrics_{args.tag}.json").write_text(
        json.dumps({"tag": args.tag, "oof_macro_f1": round(float(oof_f1), 5), "val_accuracy": round(float(val_acc), 5), "val_macro_f1": round(float(val_f1), 5)}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
