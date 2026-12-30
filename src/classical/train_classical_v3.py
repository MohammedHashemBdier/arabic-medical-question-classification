import os
import json
import re
import time
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, RidgeClassifier, SGDClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC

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
ALEF_RE = re.compile(r"[إأآٱ]")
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


def preprocess_text(text: str, normalize_orthography: bool) -> str:
    """Clean Arabic medical text while keeping stopwords, pronouns, and medical cues."""
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = URL_RE.sub(" ", text).replace("\r", " ").replace("\n", " ").replace("\t", " ")
    text = FORMAT_CHARS_RE.sub("", text)
    text = DIACRITICS_RE.sub("", text)
    text = TATWEEL_RE.sub("", text)
    text = text.translate(INDIAN_TO_ARABIC_DIGITS).translate(PERSIAN_CHAR_MAP)
    text = ELONGATION_RE.sub(r"\1\1", text)
    if normalize_orthography:
        text = ALEF_RE.sub("ا", text).replace("ة", "ه").replace("ى", "ي")
    text = text.lower()
    text = EXTRA_PUNCT_RE.sub(r"\1", text)
    text = ALLOWED_CHARS_RE.sub(" ", text)
    text = PUNCT_SPACING_RE.sub(r" \1 ", text)
    return MULTI_SPACE_RE.sub(" ", text).strip()


def load_data():
    train_df = pd.read_csv(BASE_DIR / "train.csv")
    val_df = pd.read_csv(BASE_DIR / "validation.csv")
    test_df = pd.read_csv(BASE_DIR / "test.csv")
    lmap_df = pd.read_csv(BASE_DIR / "label_mapping.csv" if (BASE_DIR / "label_mapping.csv").exists() else PROJECT_ROOT / "results" / "label_mapping.csv")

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
    return train_df, val_df, test_df, id2l


def main():
    t0 = time.time()
    train_df, val_df, test_df, id2l = load_data()
    y_tr = train_df["label_id"].values
    y_va = val_df["label_id"].values

    print("Preprocessing train/val/test (light + normalized, keeping stopwords)...", flush=True)
    tr_light = train_df["question"].astype(str).apply(lambda s: preprocess_text(s, False))
    va_light = val_df["question"].astype(str).apply(lambda s: preprocess_text(s, False))
    te_light = test_df["question"].astype(str).apply(lambda s: preprocess_text(s, False))

    tr_norm = train_df["question"].astype(str).apply(lambda s: preprocess_text(s, True))
    va_norm = val_df["question"].astype(str).apply(lambda s: preprocess_text(s, True))
    te_norm = test_df["question"].astype(str).apply(lambda s: preprocess_text(s, True))

    print("Vectorizing multi-orthography Word (1,3) + Char_wb (2,6) + Char span (4,5)...", flush=True)
    vec_word_light = TfidfVectorizer(
        ngram_range=(1, 3), min_df=2, max_features=200000, sublinear_tf=True, token_pattern=r"(?u)\b\w+\b"
    )
    vec_word_norm = TfidfVectorizer(
        ngram_range=(1, 3), min_df=2, max_features=200000, sublinear_tf=True, token_pattern=r"(?u)\b\w+\b"
    )
    vec_char_wb = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(2, 6), min_df=3, max_features=350000, sublinear_tf=True
    )
    vec_char_span = TfidfVectorizer(
        analyzer="char", ngram_range=(4, 5), min_df=6, max_features=200000, sublinear_tf=True
    )

    X_tr = hstack([
        vec_word_light.fit_transform(tr_light),
        vec_word_norm.fit_transform(tr_norm),
        vec_char_wb.fit_transform(tr_norm),
        vec_char_span.fit_transform(tr_norm),
    ]).tocsr()
    X_va = hstack([
        vec_word_light.transform(va_light),
        vec_word_norm.transform(va_norm),
        vec_char_wb.transform(va_norm),
        vec_char_span.transform(va_norm),
    ]).tocsr()
    X_te = hstack([
        vec_word_light.transform(te_light),
        vec_word_norm.transform(te_norm),
        vec_char_wb.transform(te_norm),
        vec_char_span.transform(te_norm),
    ]).tocsr()
    print(f"V3 feature matrix: train={X_tr.shape}, val={X_va.shape} ({time.time()-t0:.1f}s)", flush=True)

    counts = np.bincount(y_tr)
    pow35_weights = {i: float((len(y_tr) / (len(counts) * counts[i])) ** 0.35) for i in range(len(counts))}
    sqrt_weights = {i: float((len(y_tr) / (len(counts) * counts[i])) ** 0.5) for i in range(len(counts))}

    configs = [
        ("v3_svc_c035_pow35", CalibratedClassifierCV(LinearSVC(C=0.35, class_weight=pow35_weights, random_state=42), cv=5, method="sigmoid")),
        ("v3_svc_c035_bal", CalibratedClassifierCV(LinearSVC(C=0.35, class_weight="balanced", random_state=42), cv=5, method="sigmoid")),
        ("v3_ridge_a12_pow35", CalibratedClassifierCV(RidgeClassifier(alpha=1.2, class_weight=pow35_weights, random_state=42), cv=3, method="sigmoid")),
        ("v3_sgd_logloss_sqrt", SGDClassifier(loss="log_loss", alpha=3.5e-6, max_iter=150, class_weight=sqrt_weights, random_state=42)),
        ("v3_logreg_sqrt_c3", LogisticRegression(C=3.0, max_iter=1000, class_weight=sqrt_weights, random_state=42)),
        ("v3_comp_nb_a02", ComplementNB(alpha=0.2)),
    ]

    probs_val, probs_test, results = {}, {}, []
    for name, clf in configs:
        t1 = time.time()
        clf.fit(X_tr, y_tr)
        vp = clf.predict_proba(X_va)
        tp = clf.predict_proba(X_te)
        preds = vp.argmax(axis=1)
        acc = accuracy_score(y_va, preds)
        mf1 = f1_score(y_va, preds, average="macro")
        print(f"{name:22s} | Acc={acc:.5f} | MacroF1={mf1:.5f} | {time.time()-t1:.1f}s", flush=True)
        probs_val[name] = vp
        probs_test[name] = tp
        results.append({"model": name, "accuracy": round(acc, 5), "macro_f1": round(mf1, 5)})

    ens_val = (
        0.30 * probs_val["v3_svc_c035_bal"]
        + 0.25 * probs_val["v3_svc_c035_pow35"]
        + 0.20 * probs_val["v3_ridge_a12_pow35"]
        + 0.15 * probs_val["v3_sgd_logloss_sqrt"]
        + 0.10 * probs_val["v3_logreg_sqrt_c3"]
    )
    ens_test = (
        0.30 * probs_test["v3_svc_c035_bal"]
        + 0.25 * probs_test["v3_svc_c035_pow35"]
        + 0.20 * probs_test["v3_ridge_a12_pow35"]
        + 0.15 * probs_test["v3_sgd_logloss_sqrt"]
        + 0.10 * probs_test["v3_logreg_sqrt_c3"]
    )
    ens_preds = ens_val.argmax(axis=1)
    ens_acc = accuracy_score(y_va, ens_preds)
    ens_mf1 = f1_score(y_va, ens_preds, average="macro")
    print(f"\n{'classical_v3_ens':22s} | Acc={ens_acc:.5f} | MacroF1={ens_mf1:.5f}", flush=True)
    print(classification_report(y_va, ens_preds, target_names=[id2l[i] for i in range(10)], digits=4))

    np.save(ART_DIR / "val_probs_classical_v3.npy", ens_val.astype(np.float32))
    np.save(ART_DIR / "test_probs_classical_v3.npy", ens_test.astype(np.float32))
    np.save(ART_DIR / "val_probs_classical_v3_ridge.npy", probs_val["v3_ridge_a12_pow35"].astype(np.float32))
    np.save(ART_DIR / "test_probs_classical_v3_ridge.npy", probs_test["v3_ridge_a12_pow35"].astype(np.float32))
    results.append({"model": "classical_v3_ens", "accuracy": round(ens_acc, 5), "macro_f1": round(ens_mf1, 5)})
    (ART_DIR / "classical_v3_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
