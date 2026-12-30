import json
import os
import re
import time
import unicodedata
from pathlib import Path

HF_CACHE = Path(os.environ.get("HF_HOME", Path(__file__).resolve().parents[2] / "hf_cache"))
HF_CACHE.mkdir(parents=True, exist_ok=True)
os.environ["HF_HOME"] = str(HF_CACHE)
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "true"
os.environ["USE_TF"] = "0"

import numpy as np
import pandas as pd
from huggingface_hub import snapshot_download
from scipy.sparse import hstack
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.svm import LinearSVC
from transformers import AutoTokenizer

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
ELONGATION_RE = re.compile(r"([\u0621-\u064A])\1{2,}")
URL_RE = re.compile(r"https?://\S+|www\.\S+")
EXTRA_PUNCT_RE = re.compile(r"([!?.؟،])\1+")
MULTI_SPACE_RE = re.compile(r"\s+")
INDIAN_TO_ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
PERSIAN_CHAR_MAP = str.maketrans({
    "ی": "ي", "ک": "ك", "ڤ": "ف", "گ": "ك",
    "چ": "ج", "پ": "ب", "ژ": "ز", "ڨ": "ق",
    "ۑ": "ي", "ګ": "ك",
})


def clean_text(text: str, replace_slash: bool = False) -> str:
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
        text = text.replace("&", " و ")
    text = EXTRA_PUNCT_RE.sub(r"\1", text)
    return MULTI_SPACE_RE.sub(" ", text).strip()


def tokenize_corpus(tok, texts):
    return [" ".join(tok.tokenize(t[:1200])) for t in texts]


def main():
    t0 = time.time()
    canon_df = pd.read_csv(ART_DIR / "canonical_train_folds.csv")
    val_df = pd.read_csv(BASE_DIR / "validation.csv")
    test_df = pd.read_csv(BASE_DIR / "test.csv")
    lmap_df = pd.read_csv(BASE_DIR / "label_mapping.csv" if (BASE_DIR / "label_mapping.csv").exists() else PROJECT_ROOT / "results" / "label_mapping.csv")

    l2id = dict(zip(lmap_df["category"].astype(str).str.strip(), lmap_df["label_id"].astype(int)))
    val_df["label_id"] = (
        val_df["category"].astype(str).str.strip().replace(r"\s+", " ", regex=True).replace(CATEGORY_STANDARDIZATION).map(l2id).astype(int)
    )

    print("Loading fast Arabic WordPiece tokenizers for morphological subword TF-IDF...", flush=True)
    tok_ara = AutoTokenizer.from_pretrained(snapshot_download("aubmindlab/bert-base-arabertv02", local_files_only=True), local_files_only=True)
    tok_arb = AutoTokenizer.from_pretrained(snapshot_download("UBC-NLP/ARBERTv2", local_files_only=True), local_files_only=True)

    tr_s1 = pd.Series(tokenize_corpus(tok_ara, [clean_text(q, True) for q in canon_df["question"]]))
    va_s1 = pd.Series(tokenize_corpus(tok_ara, [clean_text(q, True) for q in val_df["question"]]))
    te_s1 = pd.Series(tokenize_corpus(tok_ara, [clean_text(q, True) for q in test_df["question"]]))

    tr_s2 = pd.Series(tokenize_corpus(tok_arb, [clean_text(q, False) for q in canon_df["question"]]))
    va_s2 = pd.Series(tokenize_corpus(tok_arb, [clean_text(q, False) for q in val_df["question"]]))
    te_s2 = pd.Series(tokenize_corpus(tok_arb, [clean_text(q, False) for q in test_df["question"]]))
    print(f"Tokenized subword corpora in {time.time()-t0:.1f}s", flush=True)

    y_all = canon_df["label_id"].values
    y_val = val_df["label_id"].values
    folds = canon_df["fold"].values

    oof_probs = np.zeros((len(canon_df), 10), dtype=np.float32)
    val_list, test_list = [], []

    for k in range(5):
        tk = time.time()
        tr_idx = np.where(folds != k)[0]
        va_idx = np.where(folds == k)[0]

        v1 = TfidfVectorizer(ngram_range=(1, 3), min_df=2, max_features=200000, sublinear_tf=True, token_pattern=r"\S+", lowercase=False)
        v2 = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=160000, sublinear_tf=True, token_pattern=r"\S+", lowercase=False)

        X_tr = hstack([v1.fit_transform(tr_s1.iloc[tr_idx]), v2.fit_transform(tr_s2.iloc[tr_idx])]).tocsr()
        X_oof = hstack([v1.transform(tr_s1.iloc[va_idx]), v2.transform(tr_s2.iloc[va_idx])]).tocsr()
        X_va = hstack([v1.transform(va_s1), v2.transform(va_s2)]).tocsr()
        X_te = hstack([v1.transform(te_s1), v2.transform(te_s2)]).tocsr()

        y_tr_k = y_all[tr_idx]
        y_va_k = y_all[va_idx]
        counts = np.bincount(y_tr_k, minlength=10)
        pow35_w = {i: float((len(y_tr_k) / (10.0 * counts[i])) ** 0.35) for i in range(10)}
        sqrt_w = {i: float((len(y_tr_k) / (10.0 * counts[i])) ** 0.5) for i in range(10)}

        svc = CalibratedClassifierCV(LinearSVC(C=0.45, class_weight=pow35_w, random_state=42 + k), cv=3, method="sigmoid")
        svc.fit(X_tr, y_tr_k)
        sgd = SGDClassifier(loss="log_loss", alpha=4e-6, max_iter=150, class_weight=sqrt_w, random_state=42 + k)
        sgd.fit(X_tr, y_tr_k)

        oof_k = 0.65 * svc.predict_proba(X_oof) + 0.35 * sgd.predict_proba(X_oof)
        val_k = 0.65 * svc.predict_proba(X_va) + 0.35 * sgd.predict_proba(X_va)
        test_k = 0.65 * svc.predict_proba(X_te) + 0.35 * sgd.predict_proba(X_te)

        oof_probs[va_idx] = oof_k
        val_list.append(val_k)
        test_list.append(test_k)
        print(f"Fold {k} | oof_MacroF1={f1_score(y_va_k, oof_k.argmax(axis=1), average='macro'):.5f} | {time.time()-tk:.1f}s", flush=True)

    eps = 1e-6
    val_geo = np.exp(np.mean([np.log(np.clip(x, eps, 1.0)) for x in val_list], axis=0))
    val_geo = (val_geo / val_geo.sum(axis=1, keepdims=True)).astype(np.float32)
    test_geo = np.exp(np.mean([np.log(np.clip(x, eps, 1.0)) for x in test_list], axis=0))
    test_geo = (test_geo / test_geo.sum(axis=1, keepdims=True)).astype(np.float32)

    oof_f1 = f1_score(y_all, oof_probs.argmax(axis=1), average="macro")
    val_acc = accuracy_score(y_val, val_geo.argmax(axis=1))
    val_f1 = f1_score(y_val, val_geo.argmax(axis=1), average="macro")
    print(f"\nSubword-5F OOF F1={oof_f1:.5f} | Val Acc={val_acc:.5f} | Val MacroF1={val_f1:.5f}", flush=True)

    np.save(ART_DIR / "oof_probs_subword_5f.npy", oof_probs)
    np.save(ART_DIR / "val_probs_subword_5f.npy", val_geo)
    np.save(ART_DIR / "test_probs_subword_5f.npy", test_geo)
    (ART_DIR / "metrics_subword_5f.json").write_text(
        json.dumps({"oof_macro_f1": round(float(oof_f1), 5), "val_accuracy": round(float(val_acc), 5), "val_macro_f1": round(float(val_f1), 5)}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
