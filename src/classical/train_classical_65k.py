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
from sklearn.metrics import f1_score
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


def fit_predict_nbsvm_ovr(X_tr, y_tr, X_oof, X_test, alpha: float = 0.5, C: float = 1.2):
    n_classes = 10
    p_oof = np.zeros((X_oof.shape[0], n_classes), dtype=np.float32)
    p_test = np.zeros((X_test.shape[0], n_classes), dtype=np.float32)
    total_sum = np.asarray(X_tr.sum(axis=0)).ravel()
    for c in range(n_classes):
        pos_mask = y_tr == c
        pos_vec = np.asarray(X_tr[pos_mask].sum(axis=0)).ravel() + alpha
        neg_vec = (total_sum - (pos_vec - alpha)) + alpha
        r = np.log((pos_vec / pos_vec.sum()) / (neg_vec / neg_vec.sum()))
        clf = LogisticRegression(C=C, solver="liblinear", dual=True, max_iter=500, random_state=42 + c)
        clf.fit(X_tr.multiply(r).tocsr(), pos_mask.astype(int))
        p_oof[:, c] = clf.predict_proba(X_oof.multiply(r).tocsr())[:, 1]
        p_test[:, c] = clf.predict_proba(X_test.multiply(r).tocsr())[:, 1]
    p_oof /= np.maximum(p_oof.sum(axis=1, keepdims=True), 1e-9)
    p_test /= np.maximum(p_test.sum(axis=1, keepdims=True), 1e-9)
    return p_oof, p_test


def main():
    t0 = time.time()
    canon_df = pd.read_csv(ART_DIR / "trainval_65k_folds.csv")
    test_df = pd.read_csv(BASE_DIR / "test.csv")

    tr_w = canon_df["question"].astype(str).apply(lambda s: preprocess(s, True))
    te_w = test_df["question"].astype(str).apply(lambda s: preprocess(s, True))
    tr_c = canon_df["question"].astype(str).apply(lambda s: preprocess(s, False))
    te_c = test_df["question"].astype(str).apply(lambda s: preprocess(s, False))

    y_all = canon_df["label_id"].values
    folds = canon_df["fold"].values

    oof_v4 = np.zeros((len(canon_df), 10), dtype=np.float32)
    oof_nb = np.zeros((len(canon_df), 10), dtype=np.float32)
    test_v4_list, test_nb_list = [], []

    for k in range(5):
        tk = time.time()
        tr_idx = np.where(folds != k)[0]
        va_idx = np.where(folds == k)[0]

        vec_w = TfidfVectorizer(ngram_range=(1, 3), min_df=2, max_features=220000, sublinear_tf=True, token_pattern=r"(?u)\b\w+\b")
        vec_c = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 6), min_df=3, max_features=320000, sublinear_tf=True)

        X_tr = hstack([vec_w.fit_transform(tr_w.iloc[tr_idx]), vec_c.fit_transform(tr_c.iloc[tr_idx])]).tocsr()
        X_oof = hstack([vec_w.transform(tr_w.iloc[va_idx]), vec_c.transform(tr_c.iloc[va_idx])]).tocsr()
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

        oof_k_v4 = 0.35 * svc_bal.predict_proba(X_oof) + 0.25 * svc_pow.predict_proba(X_oof) + 0.20 * sgd_log.predict_proba(X_oof) + 0.20 * lr_c3.predict_proba(X_oof)
        test_k_v4 = 0.35 * svc_bal.predict_proba(X_te) + 0.25 * svc_pow.predict_proba(X_te) + 0.20 * sgd_log.predict_proba(X_te) + 0.20 * lr_c3.predict_proba(X_te)
        oof_k_nb, test_k_nb = fit_predict_nbsvm_ovr(X_tr, y_tr_k, X_oof, X_te, alpha=0.5, C=1.2)

        oof_v4[va_idx] = oof_k_v4
        oof_nb[va_idx] = oof_k_nb
        test_v4_list.append(test_k_v4)
        test_nb_list.append(test_k_nb)
        print(f"65k Fold {k} | v4_oof_F1={f1_score(y_va_k, oof_k_v4.argmax(1), average='macro'):.5f} | nb_oof_F1={f1_score(y_va_k, oof_k_nb.argmax(1), average='macro'):.5f} | {time.time()-tk:.1f}s", flush=True)

    eps = 1e-6
    def geo(lst):
        g = np.exp(np.mean([np.log(np.clip(x, eps, 1.0)) for x in lst], axis=0))
        return (g / g.sum(axis=1, keepdims=True)).astype(np.float32)

    oof_v4_f1 = f1_score(y_all, oof_v4.argmax(1), average="macro")
    oof_nb_f1 = f1_score(y_all, oof_nb.argmax(1), average="macro")
    print(f"\n=== 65k Classical-V4 OOF MacroF1={oof_v4_f1:.5f} | NBSVM OOF MacroF1={oof_nb_f1:.5f} | total={time.time()-t0:.1f}s ===")

    np.save(ART_DIR / "oof_probs_classical_v4_65k_5f.npy", oof_v4)
    np.save(ART_DIR / "test_probs_classical_v4_65k_5f.npy", geo(test_v4_list))
    np.save(ART_DIR / "oof_probs_nbsvm_65k_5f.npy", oof_nb)
    np.save(ART_DIR / "test_probs_nbsvm_65k_5f.npy", geo(test_nb_list))
    (ART_DIR / "metrics_classical_65k.json").write_text(
        json.dumps({"v4_65k_oof_f1": round(float(oof_v4_f1), 5), "nbsvm_65k_oof_f1": round(float(oof_nb_f1), 5)}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
