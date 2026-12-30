import json
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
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


def save_submission(test_df, sample_sub_df, pred_ids, path: Path):
    sub = pd.DataFrame({"id": test_df["id"].astype(int), "category": pred_ids.astype(int)})
    assert list(sub.columns) == list(sample_sub_df.columns)
    assert len(sub) == len(sample_sub_df)
    assert (sub["id"].values == sample_sub_df["id"].values).all()
    assert sub["category"].between(0, 9).all()
    sub.to_csv(path, index=False)
    print(f"Saved valid submission -> {path}")


def main():
    t_start = time.time()
    train_df, val_df, test_df, sample_sub_df, id2l = load_data()

    print("Preprocessing texts...")
    X_tr_clean = train_df["question"].astype(str).apply(lambda s: preprocess_for_tfidf(s, remove_stopwords=True))
    X_va_clean = val_df["question"].astype(str).apply(lambda s: preprocess_for_tfidf(s, remove_stopwords=True))
    X_te_clean = test_df["question"].astype(str).apply(lambda s: preprocess_for_tfidf(s, remove_stopwords=True))

    y_tr = train_df["label_id"].values
    y_va = val_df["label_id"].values

    # Build strong Word + Char_wb FeatureUnion
    print("Vectorizing Word (1,2) + Char_wb (3,5)...")
    t0 = time.time()
    features = FeatureUnion([
        (
            "word",
            TfidfVectorizer(
                ngram_range=(1, 2),
                min_df=2,
                max_features=120000,
                sublinear_tf=True,
                token_pattern=r"(?u)\b\w+\b",  # keep single-char tokens/digits too
            ),
        ),
        (
            "char",
            TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                min_df=5,
                max_features=150000,
                sublinear_tf=True,
            ),
        ),
    ])

    X_tr_vec = features.fit_transform(X_tr_clean)
    X_va_vec = features.transform(X_va_clean)
    X_te_vec = features.transform(X_te_clean)
    print(f"TF-IDF shapes: train={X_tr_vec.shape}, val={X_va_vec.shape} ({time.time()-t0:.1f}s)")

    # Mild sqrt class weights vs balanced vs unweighted
    counts = np.bincount(y_tr)
    sqrt_weights = {i: float((len(y_tr) / (len(counts) * counts[i])) ** 0.5) for i in range(len(counts))}

    results = []
    probs_dict_val = {}
    probs_dict_test = {}

    configs = [
        ("logreg_bal_c1", LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=42)),
        ("logreg_bal_c2", LogisticRegression(C=2.0, max_iter=1000, class_weight="balanced", random_state=42)),
        ("logreg_sqrt_c2", LogisticRegression(C=2.0, max_iter=1000, class_weight=sqrt_weights, random_state=42)),
        ("logreg_none_c2", LogisticRegression(C=2.0, max_iter=1000, class_weight=None, random_state=42)),
        ("sgd_logloss_sqrt", SGDClassifier(loss="log_loss", alpha=1e-5, max_iter=100, class_weight=sqrt_weights, random_state=42)),
        ("comp_nb_a03", ComplementNB(alpha=0.3)),
        ("svc_sqrt_cal", CalibratedClassifierCV(LinearSVC(C=0.4, class_weight=sqrt_weights, random_state=42), cv=3, method="sigmoid")),
        ("svc_bal_cal", CalibratedClassifierCV(LinearSVC(C=0.4, class_weight="balanced", random_state=42), cv=3, method="sigmoid")),
    ]

    for name, clf in configs:
        t1 = time.time()
        clf.fit(X_tr_vec, y_tr)
        val_p = clf.predict_proba(X_va_vec)
        test_p = clf.predict_proba(X_te_vec)
        preds = val_p.argmax(axis=1)
        acc = accuracy_score(y_va, preds)
        mf1 = f1_score(y_va, preds, average="macro")
        wf1 = f1_score(y_va, preds, average="weighted")
        print(f"{name:22s} | Acc={acc:.4f} | MacroF1={mf1:.4f} | WtF1={wf1:.4f} | {time.time()-t1:.1f}s")
        results.append({"model": name, "accuracy": round(acc, 5), "macro_f1": round(mf1, 5), "weighted_f1": round(wf1, 5)})
        probs_dict_val[name] = val_p
        probs_dict_test[name] = test_p

    # Classical Ensemble: combine top diverse classical families (LogReg + Calibrated LinearSVC + ComplementNB)
    ens_val = 0.45 * probs_dict_val["svc_sqrt_cal"] + 0.40 * probs_dict_val["logreg_sqrt_c2"] + 0.15 * probs_dict_val["comp_nb_a03"]
    ens_test = 0.45 * probs_dict_test["svc_sqrt_cal"] + 0.40 * probs_dict_test["logreg_sqrt_c2"] + 0.15 * probs_dict_test["comp_nb_a03"]
    ens_preds = ens_val.argmax(axis=1)
    ens_acc = accuracy_score(y_va, ens_preds)
    ens_mf1 = f1_score(y_va, ens_preds, average="macro")
    ens_wf1 = f1_score(y_va, ens_preds, average="weighted")
    print(f"\n{'classical_ensemble':22s} | Acc={ens_acc:.4f} | MacroF1={ens_mf1:.4f} | WtF1={ens_wf1:.4f}")
    results.append({"model": "classical_ensemble", "accuracy": round(ens_acc, 5), "macro_f1": round(ens_mf1, 5), "weighted_f1": round(ens_wf1, 5)})

    print("\n=== Classification Report: classical_ensemble ===")
    target_names = [id2l[i] for i in range(10)]
    print(classification_report(y_va, ens_preds, target_names=target_names, digits=4))

    # Save artifacts for later Transformer blending
    np.save(ART_DIR / "val_probs_classical.npy", ens_val.astype(np.float32))
    np.save(ART_DIR / "test_probs_classical.npy", ens_test.astype(np.float32))
    np.save(ART_DIR / "val_probs_svc.npy", probs_dict_val["svc_sqrt_cal"].astype(np.float32))
    np.save(ART_DIR / "test_probs_svc.npy", probs_dict_test["svc_sqrt_cal"].astype(np.float32))
    (ART_DIR / "classical_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    # Save first Kaggle numerical submission
    save_submission(test_df, sample_sub_df, ens_test.argmax(axis=1), SUB_DIR / "sub_01_tfidf_word_char.csv")
    print(f"Total classical runtime: {time.time()-t_start:.1f}s")


if __name__ == "__main__":
    main()
