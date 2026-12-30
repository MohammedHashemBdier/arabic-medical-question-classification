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
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import accuracy_score, f1_score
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

GENERAL_STOPWORDS_NORM = {
    "من", "في", "على", "الى", "عن", "مع", "هذا", "هذه", "ذلك", "تلك",
    "الذي", "التي", "الذين", "ما", "ماذا", "هل", "كيف", "لماذا", "متى", "اين",
    "انا", "نحن", "هو", "هي", "هم", "هن", "كان", "كانت", "يكون", "تكون",
    "قد", "لقد", "او", "ثم", "بل", "حتى", "اذا", "ان", "كل", "بعض",
}


def preprocess(text: str, remove_stopwords: bool) -> str:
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
    if remove_stopwords:
        text = " ".join(w for w in text.split() if w not in GENERAL_STOPWORDS_NORM)
    return MULTI_SPACE_RE.sub(" ", text).strip()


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

    tr_w = canon_df["question"].astype(str).apply(lambda s: preprocess(s, True))
    va_w = val_df["question"].astype(str).apply(lambda s: preprocess(s, True))
    te_w = test_df["question"].astype(str).apply(lambda s: preprocess(s, True))

    tr_c = canon_df["question"].astype(str).apply(lambda s: preprocess(s, False))
    va_c = val_df["question"].astype(str).apply(lambda s: preprocess(s, False))
    te_c = test_df["question"].astype(str).apply(lambda s: preprocess(s, False))

    y_all = canon_df["label_id"].values
    y_val = val_df["label_id"].values
    folds = canon_df["fold"].values

    oof_probs = np.zeros((len(canon_df), 10), dtype=np.float32)
    val_list, test_list = [], []

    for k in range(5):
        tk = time.time()
        tr_idx = np.where(folds != k)[0]
        va_idx = np.where(folds == k)[0]

        vec_w = TfidfVectorizer(ngram_range=(1, 3), min_df=2, max_features=200000, sublinear_tf=True, token_pattern=r"(?u)\b\w+\b")
        vec_c = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 6), min_df=3, max_features=300000, sublinear_tf=True)

        X_tr = hstack([vec_w.fit_transform(tr_w.iloc[tr_idx]), vec_c.fit_transform(tr_c.iloc[tr_idx])]).tocsr()
        X_oof = hstack([vec_w.transform(tr_w.iloc[va_idx]), vec_c.transform(tr_c.iloc[va_idx])]).tocsr()
        X_va = hstack([vec_w.transform(va_w), vec_c.transform(va_c)]).tocsr()
        X_te = hstack([vec_w.transform(te_w), vec_c.transform(te_c)]).tocsr()

        y_tr_k = y_all[tr_idx]
        y_va_k = y_all[va_idx]
        counts = np.bincount(y_tr_k, minlength=10)
        pow35_w = {i: float((len(y_tr_k) / (10.0 * counts[i])) ** 0.35) for i in range(10)}
        sqrt_w = {i: float((len(y_tr_k) / (10.0 * counts[i])) ** 0.5) for i in range(10)}

        svc_bal = CalibratedClassifierCV(LinearSVC(C=0.35, class_weight="balanced", random_state=42 + k), cv=3, method="sigmoid")
        svc_bal.fit(X_tr, y_tr_k)
        svc_pow = CalibratedClassifierCV(LinearSVC(C=0.35, class_weight=pow35_w, random_state=142 + k), cv=3, method="sigmoid")
        svc_pow.fit(X_tr, y_tr_k)
        sgd_log = SGDClassifier(loss="log_loss", alpha=4e-6, max_iter=150, class_weight=sqrt_w, random_state=42 + k)
        sgd_log.fit(X_tr, y_tr_k)
        lr_c3 = LogisticRegression(C=3.0, tol=1e-3, max_iter=300, class_weight=sqrt_w, random_state=42 + k)
        lr_c3.fit(X_tr, y_tr_k)

        oof_k = (
            0.35 * svc_bal.predict_proba(X_oof)
            + 0.25 * svc_pow.predict_proba(X_oof)
            + 0.20 * sgd_log.predict_proba(X_oof)
            + 0.20 * lr_c3.predict_proba(X_oof)
        )
        val_k = (
            0.35 * svc_bal.predict_proba(X_va)
            + 0.25 * svc_pow.predict_proba(X_va)
            + 0.20 * sgd_log.predict_proba(X_va)
            + 0.20 * lr_c3.predict_proba(X_va)
        )
        test_k = (
            0.35 * svc_bal.predict_proba(X_te)
            + 0.25 * svc_pow.predict_proba(X_te)
            + 0.20 * sgd_log.predict_proba(X_te)
            + 0.20 * lr_c3.predict_proba(X_te)
        )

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
    print(f"\nClassical-V4-5F OOF F1={oof_f1:.5f} | Val Acc={val_acc:.5f} | Val MacroF1={val_f1:.5f} | total={time.time()-t0:.1f}s", flush=True)

    np.save(ART_DIR / "oof_probs_classical_v4_5f.npy", oof_probs)
    np.save(ART_DIR / "val_probs_classical_v4_5f.npy", val_geo)
    np.save(ART_DIR / "test_probs_classical_v4_5f.npy", test_geo)
    (ART_DIR / "metrics_classical_v4_5f.json").write_text(
        json.dumps({"oof_macro_f1": round(float(oof_f1), 5), "val_accuracy": round(float(val_acc), 5), "val_macro_f1": round(float(val_f1), 5)}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
