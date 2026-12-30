import os
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, RidgeClassifier, SGDClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion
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
ALEF_RE = re.compile(r"[إأآٱا]")
URL_RE = re.compile(r"https?://\S+|www\.\S+")
EXTRA_PUNCT_RE = re.compile(r"([!?.؟،])\1+")
PUNCT_SPACING_RE = re.compile(r"([!?؟،:;()])")
ALLOWED_CHARS_RE = re.compile(r"[^\w\s\u0600-\u06FFa-zA-Z0-9٠-٩.,!?؟،:;/()\-+%]")
MULTI_SPACE_RE = re.compile(r"\s+")
INDIAN_TO_ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")

GENERAL_STOPWORDS = {
    "من", "في", "على", "الى", "إلى", "عن", "مع", "هذا", "هذه", "ذلك", "تلك",
    "الذي", "التي", "الذين", "ما", "ماذا", "هل", "كيف", "لماذا", "متى", "أين",
    "انا", "أنا", "نحن", "هو", "هي", "هم", "هن", "كان", "كانت", "يكون", "تكون",
    "قد", "لقد", "او", "أو", "ثم", "بل", "حتى", "إذا", "اذا", "ان", "إن", "كل", "بعض",
}
STOPWORDS_NORM = {
    ALEF_RE.sub("ا", w).replace("ة", "ه").replace("ى", "ي") for w in GENERAL_STOPWORDS
}


def preprocess_for_tfidf(text: str, remove_stopwords: bool = True) -> str:
    if not isinstance(text, str):
        return ""
    text = URL_RE.sub(" ", text).replace("\r", " ").replace("\n", " ")
    text = DIACRITICS_RE.sub("", text)
    text = TATWEEL_RE.sub("", text)
    text = ALEF_RE.sub("ا", text).replace("ة", "ه").replace("ى", "ي")
    text = text.translate(INDIAN_TO_ARABIC_DIGITS).lower()
    text = EXTRA_PUNCT_RE.sub(r"\1", text)
    text = ALLOWED_CHARS_RE.sub(" ", text)
    text = PUNCT_SPACING_RE.sub(r" \1 ", text)
    if remove_stopwords:
        text = " ".join(w for w in text.split() if w not in STOPWORDS_NORM)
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


def main():
    t0 = time.time()
    train_df, val_df, test_df, sample_sub_df, id2l = load_data()

    # Keep word-clean (no stopwords) and char-clean (with stopwords for word boundary context)
    X_tr_word = train_df["question"].astype(str).apply(lambda s: preprocess_for_tfidf(s, remove_stopwords=True))
    X_va_word = val_df["question"].astype(str).apply(lambda s: preprocess_for_tfidf(s, remove_stopwords=True))
    X_te_word = test_df["question"].astype(str).apply(lambda s: preprocess_for_tfidf(s, remove_stopwords=True))

    y_tr = train_df["label_id"].values
    y_va = val_df["label_id"].values

    print("Vectorizing Word (1,3) + Char_wb (2,6)...")
    features = FeatureUnion([
        (
            "word",
            TfidfVectorizer(
                ngram_range=(1, 3),
                min_df=2,
                max_features=200000,
                sublinear_tf=True,
                token_pattern=r"(?u)\b\w+\b",
            ),
        ),
        (
            "char",
            TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(2, 6),
                min_df=4,
                max_features=300000,
                sublinear_tf=True,
            ),
        ),
    ])

    X_tr_vec = features.fit_transform(X_tr_word)
    X_va_vec = features.transform(X_va_word)
    X_te_vec = features.transform(X_te_word)
    print(f"Rich TF-IDF shapes: train={X_tr_vec.shape}, val={X_va_vec.shape} ({time.time()-t0:.1f}s)")

    counts = np.bincount(y_tr)
    sqrt_weights = {i: float((len(y_tr) / (len(counts) * counts[i])) ** 0.5) for i in range(len(counts))}
    pow35_weights = {i: float((len(y_tr) / (len(counts) * counts[i])) ** 0.35) for i in range(len(counts))}

    configs = [
        ("v2_logreg_sqrt_c3", LogisticRegression(C=3.0, max_iter=1000, class_weight=sqrt_weights, random_state=42)),
        ("v2_sgd_logloss_sqrt", SGDClassifier(loss="log_loss", alpha=5e-6, max_iter=120, class_weight=sqrt_weights, random_state=42)),
        ("v2_sgd_huber_sqrt", SGDClassifier(loss="modified_huber", alpha=1e-5, max_iter=120, class_weight=sqrt_weights, random_state=42)),
        ("v2_svc_c035_pow35", CalibratedClassifierCV(LinearSVC(C=0.35, class_weight=pow35_weights, random_state=42), cv=5, method="sigmoid")),
        ("v2_svc_c035_bal", CalibratedClassifierCV(LinearSVC(C=0.35, class_weight="balanced", random_state=42), cv=5, method="sigmoid")),
        ("v2_comp_nb_a025", ComplementNB(alpha=0.25)),
    ]

    probs_val, probs_test = {}, {}
    results = []
    for name, clf in configs:
        t1 = time.time()
        clf.fit(X_tr_vec, y_tr)
        vp = clf.predict_proba(X_va_vec)
        tp = clf.predict_proba(X_te_vec)
        preds = vp.argmax(axis=1)
        acc = accuracy_score(y_va, preds)
        mf1 = f1_score(y_va, preds, average="macro")
        print(f"{name:22s} | Acc={acc:.5f} | MacroF1={mf1:.5f} | {time.time()-t1:.1f}s", flush=True)
        probs_val[name] = vp
        probs_test[name] = tp
        results.append({"model": name, "accuracy": round(acc, 5), "macro_f1": round(mf1, 5)})

    # Ensemble of top diverse v2 models
    ens_val = (
        0.35 * probs_val["v2_svc_c035_bal"]
        + 0.25 * probs_val["v2_svc_c035_pow35"]
        + 0.25 * probs_val["v2_sgd_logloss_sqrt"]
        + 0.15 * probs_val["v2_logreg_sqrt_c3"]
    )
    ens_test = (
        0.35 * probs_test["v2_svc_c035_bal"]
        + 0.25 * probs_test["v2_svc_c035_pow35"]
        + 0.25 * probs_test["v2_sgd_logloss_sqrt"]
        + 0.15 * probs_test["v2_logreg_sqrt_c3"]
    )
    ens_preds = ens_val.argmax(axis=1)
    print(f"\n{'classical_v2_ens':22s} | Acc={accuracy_score(y_va, ens_preds):.5f} | MacroF1={f1_score(y_va, ens_preds, average='macro'):.5f}")

    np.save(ART_DIR / "val_probs_classical_v2.npy", ens_val.astype(np.float32))
    np.save(ART_DIR / "test_probs_classical_v2.npy", ens_test.astype(np.float32))
    (ART_DIR / "classical_v2_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
