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

# Keep pronouns & key negation/medical indicators; strip syntactic prepositions
PURE_GLUE_STOPWORDS = {
    "من", "في", "على", "الى", "عن", "مع", "هذا", "هذه", "ذلك", "تلك",
    "الذي", "التي", "الذين", "ما", "ماذا", "هل", "كيف", "لماذا", "متى", "اين",
    "كان", "كانت", "يكون", "تكون", "قد", "لقد", "او", "ثم", "بل", "حتى",
    "اذا", "ان", "كل", "بعض",
}


def preprocess(text: str, remove_glue: bool) -> str:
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


def fit_predict_nbsvm_ovr(X_tr, y_tr, X_oof, X_val, X_test, alpha: float = 0.5, C: float = 1.2):
    """Wang & Manning (2012) One-vs-Rest Multinomial NB-LogReg with normalized probabilities."""
    n_classes = 10
    n_oof, n_val, n_test = X_oof.shape[0], X_val.shape[0], X_test.shape[0]
    p_oof = np.zeros((n_oof, n_classes), dtype=np.float32)
    p_val = np.zeros((n_val, n_classes), dtype=np.float32)
    p_test = np.zeros((n_test, n_classes), dtype=np.float32)

    total_sum = np.asarray(X_tr.sum(axis=0)).ravel()
    for c in range(n_classes):
        pos_mask = y_tr == c
        pos_vec = np.asarray(X_tr[pos_mask].sum(axis=0)).ravel() + alpha
        neg_vec = (total_sum - (pos_vec - alpha)) + alpha
        p_norm = pos_vec / pos_vec.sum()
        q_norm = neg_vec / neg_vec.sum()
        r = np.log(p_norm / q_norm)

        X_tr_r = X_tr.multiply(r).tocsr()
        clf = LogisticRegression(C=C, solver="liblinear", dual=True, max_iter=500, random_state=42 + c)
        clf.fit(X_tr_r, pos_mask.astype(int))

        p_oof[:, c] = clf.predict_proba(X_oof.multiply(r).tocsr())[:, 1]
        p_val[:, c] = clf.predict_proba(X_val.multiply(r).tocsr())[:, 1]
        p_test[:, c] = clf.predict_proba(X_test.multiply(r).tocsr())[:, 1]

    p_oof /= np.maximum(p_oof.sum(axis=1, keepdims=True), 1e-9)
    p_val /= np.maximum(p_val.sum(axis=1, keepdims=True), 1e-9)
    p_test /= np.maximum(p_test.sum(axis=1, keepdims=True), 1e-9)
    return p_oof, p_val, p_test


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

    oof_lin = np.zeros((len(canon_df), 10), dtype=np.float32)
    oof_nb = np.zeros((len(canon_df), 10), dtype=np.float32)
    val_lin_list, test_lin_list = [], []
    val_nb_list, test_nb_list = [], []

    for k in range(5):
        tk = time.time()
        tr_idx = np.where(folds != k)[0]
        va_idx = np.where(folds == k)[0]

        vec_w = TfidfVectorizer(ngram_range=(1, 3), min_df=2, max_features=180000, sublinear_tf=True, token_pattern=r"(?u)\b\w+\b")
        vec_c = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 6), min_df=3, max_features=260000, sublinear_tf=True)

        X_tr = hstack([vec_w.fit_transform(tr_w.iloc[tr_idx]), vec_c.fit_transform(tr_c.iloc[tr_idx])]).tocsr()
        X_oof = hstack([vec_w.transform(tr_w.iloc[va_idx]), vec_c.transform(tr_c.iloc[va_idx])]).tocsr()
        X_va = hstack([vec_w.transform(va_w), vec_c.transform(va_c)]).tocsr()
        X_te = hstack([vec_w.transform(te_w), vec_c.transform(te_c)]).tocsr()

        y_tr_k = y_all[tr_idx]
        y_va_k = y_all[va_idx]
        counts = np.bincount(y_tr_k, minlength=10)
        pow35_w = {i: float((len(y_tr_k) / (10.0 * counts[i])) ** 0.35) for i in range(10)}
        sqrt_w = {i: float((len(y_tr_k) / (10.0 * counts[i])) ** 0.5) for i in range(10)}

        svc = CalibratedClassifierCV(LinearSVC(C=0.5, class_weight=pow35_w, random_state=42 + k), cv=3, method="sigmoid")
        svc.fit(X_tr, y_tr_k)
        sgd_log = SGDClassifier(loss="log_loss", alpha=4e-6, max_iter=150, class_weight=sqrt_w, random_state=42 + k)
        sgd_log.fit(X_tr, y_tr_k)
        sgd_hub = SGDClassifier(loss="modified_huber", alpha=8e-6, max_iter=150, class_weight=sqrt_w, random_state=42 + k)
        sgd_hub.fit(X_tr, y_tr_k)

        oof_k_lin = 0.50 * svc.predict_proba(X_oof) + 0.30 * sgd_log.predict_proba(X_oof) + 0.20 * sgd_hub.predict_proba(X_oof)
        val_k_lin = 0.50 * svc.predict_proba(X_va) + 0.30 * sgd_log.predict_proba(X_va) + 0.20 * sgd_hub.predict_proba(X_va)
        test_k_lin = 0.50 * svc.predict_proba(X_te) + 0.30 * sgd_log.predict_proba(X_te) + 0.20 * sgd_hub.predict_proba(X_te)

        oof_k_nb, val_k_nb, test_k_nb = fit_predict_nbsvm_ovr(X_tr, y_tr_k, X_oof, X_va, X_te, alpha=0.5, C=1.2)

        oof_lin[va_idx] = oof_k_lin
        oof_nb[va_idx] = oof_k_nb
        val_lin_list.append(val_k_lin)
        test_lin_list.append(test_k_lin)
        val_nb_list.append(val_k_nb)
        test_nb_list.append(test_k_nb)

        f1_lin = f1_score(y_va_k, oof_k_lin.argmax(axis=1), average="macro")
        f1_nb = f1_score(y_va_k, oof_k_nb.argmax(axis=1), average="macro")
        print(f"Fold {k} | lin_oof_F1={f1_lin:.5f} | nbsvm_oof_F1={f1_nb:.5f} | {time.time()-tk:.1f}s", flush=True)

    def geo_avg(lst):
        eps = 1e-6
        g = np.exp(np.mean([np.log(np.clip(x, eps, 1.0)) for x in lst], axis=0))
        return (g / g.sum(axis=1, keepdims=True)).astype(np.float32)

    val_lin = geo_avg(val_lin_list)
    test_lin = geo_avg(test_lin_list)
    val_nb = geo_avg(val_nb_list)
    test_nb = geo_avg(test_nb_list)

    print(f"\nClassical-5F OOF F1={f1_score(y_all, oof_lin.argmax(axis=1), average='macro'):.5f} | Val Acc={accuracy_score(y_val, val_lin.argmax(axis=1)):.5f} | Val F1={f1_score(y_val, val_lin.argmax(axis=1), average='macro'):.5f}", flush=True)
    print(f"NBSVM-5F     OOF F1={f1_score(y_all, oof_nb.argmax(axis=1), average='macro'):.5f} | Val Acc={accuracy_score(y_val, val_nb.argmax(axis=1)):.5f} | Val F1={f1_score(y_val, val_nb.argmax(axis=1), average='macro'):.5f}", flush=True)

    np.save(ART_DIR / "oof_probs_classical_5f.npy", oof_lin)
    np.save(ART_DIR / "val_probs_classical_5f.npy", val_lin)
    np.save(ART_DIR / "test_probs_classical_5f.npy", test_lin)

    np.save(ART_DIR / "oof_probs_nbsvm_5f.npy", oof_nb)
    np.save(ART_DIR / "val_probs_nbsvm_5f.npy", val_nb)
    np.save(ART_DIR / "test_probs_nbsvm_5f.npy", test_nb)
    print(f"Total classical_oof runtime: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
