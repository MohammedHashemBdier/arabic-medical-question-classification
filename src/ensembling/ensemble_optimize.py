import json
import os
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, log_loss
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


def load_targets():
    val_df = pd.read_csv(BASE_DIR / "validation.csv")
    test_df = pd.read_csv(BASE_DIR / "test.csv")
    sub_df = pd.read_csv(BASE_DIR / "sample_submission.csv")
    lmap_df = pd.read_csv(BASE_DIR / "label_mapping.csv" if (BASE_DIR / "label_mapping.csv").exists() else PROJECT_ROOT / "results" / "label_mapping.csv")

    l2id = dict(zip(lmap_df["category"].astype(str).str.strip(), lmap_df["label_id"].astype(int)))
    id2l = dict(zip(lmap_df["label_id"].astype(int), lmap_df["category"].astype(str).str.strip()))
    y_val = (
        val_df["category"]
        .astype(str)
        .str.strip()
        .replace(r"\s+", " ", regex=True)
        .replace(CATEGORY_STANDARDIZATION)
        .map(l2id)
        .values
    )
    return val_df, test_df, sub_df, id2l, y_val


def power_blend(probs_list, weights, gamma: float, eps: float = 1e-6):
    """Interpolates smoothly between Geometric mean (gamma=0) and Arithmetic mean (gamma=1)."""
    w = np.asarray(weights, dtype=np.float64)
    w = np.maximum(w, 0.0)
    w /= w.sum()
    if abs(gamma) < 1e-6:
        lp = np.zeros_like(probs_list[0], dtype=np.float64)
        for wi, p in zip(w, probs_list):
            if wi > 0:
                lp += wi * np.log(np.clip(p, eps, 1.0))
        lp -= lp.max(axis=1, keepdims=True)
        ex = np.exp(lp)
        return ex / ex.sum(axis=1, keepdims=True)
    acc = np.zeros_like(probs_list[0], dtype=np.float64)
    for wi, p in zip(w, probs_list):
        if wi > 0:
            acc += wi * (np.clip(p, eps, 1.0) ** gamma)
    out = acc ** (1.0 / gamma)
    return out / np.maximum(out.sum(axis=1, keepdims=True), 1e-12)


def fit_convex_nll_weights(probs_list, y, gamma: float, l2_reg: float = 0.02, eps: float = 1e-6):
    """Optimize simplex weights via regularized NLL minimization (prevents collapsing onto 1-2 models)."""
    M = len(probs_list)
    if abs(gamma) < 1e-6:
        feats = np.stack([np.log(np.clip(p, eps, 1.0)) for p in probs_list], axis=0)
    else:
        feats = np.stack([np.clip(p, eps, 1.0) ** gamma for p in probs_list], axis=0)

    r_idx = np.arange(len(y))
    uniform = np.ones(M) / M

    def obj(raw_w):
        ex_w = np.exp(raw_w - raw_w.max())
        w = ex_w / ex_w.sum()
        comb = np.tensordot(w, feats, axes=(0, 0))
        if abs(gamma) < 1e-6:
            comb -= comb.max(axis=1, keepdims=True)
            p = np.exp(comb)
            p /= p.sum(axis=1, keepdims=True)
        else:
            p = comb ** (1.0 / gamma)
            p /= np.maximum(p.sum(axis=1, keepdims=True), 1e-12)
        nll = -np.log(np.clip(p[r_idx, y], 1e-9, 1.0)).mean()
        reg = l2_reg * float(np.sum((w - uniform) ** 2))
        return nll + reg

    res = minimize(obj, np.zeros(M), method="L-BFGS-B")
    w = np.exp(res.x - res.x.max())
    return w / w.sum()


def fit_coord_ascent_weights(probs_list, y, gamma: float, base_w=None, metric="macro_f1", n_iters: int = 3):
    """Constrained coordinate ascent on simplex weights directly targeting Macro F1 + tiebreak LogLoss."""
    M = len(probs_list)
    w = np.ones(M, dtype=np.float64) / M if base_w is None else np.asarray(base_w, dtype=np.float64).copy()
    w /= w.sum()
    grid = [0.0, 0.02, 0.04, 0.06, 0.09, 0.12, 0.16, 0.20, 0.25, 0.30]

    def score_vec(cand_w):
        p = power_blend(probs_list, cand_w, gamma)
        mf1 = f1_score(y, p.argmax(axis=1), average="macro")
        ll = -np.log(np.clip(p[np.arange(len(y)), y], 1e-9, 1.0)).mean()
        return mf1 - 0.02 * ll if metric == "macro_f1" else -ll

    best_sc = score_vec(w)
    for _ in range(n_iters):
        for i in range(M):
            other_sum = w.sum() - w[i]
            if other_sum <= 1e-9:
                continue
            best_wi = w[i]
            for g in grid:
                cand = w.copy()
                cand[i] = g
                # Renormalize other weights smoothly
                scale = (1.0 - g) / other_sum
                for j in range(M):
                    if j != i:
                        cand[j] *= scale
                sc = score_vec(cand)
                if sc > best_sc + 1e-7:
                    best_sc = sc
                    best_wi = g
                    w = cand
            w[i] = best_wi
    return w / w.sum()


def verify_submission(df: pd.DataFrame, sub_df: pd.DataFrame, path: Path):
    assert list(df.columns) == list(sub_df.columns)
    assert len(df) == len(sub_df) == 7267
    assert (df["id"].values == sub_df["id"].values).all()
    assert not df["category"].isna().any()
    assert df["category"].between(0, 9).all()
    df.to_csv(path, index=False)
    print(f"Verified & saved -> {path} | counts={np.bincount(df['category'].values, minlength=10).tolist()}")


def main():
    val_df, test_df, sub_df, id2l, y_val = load_targets()
    canon_df = pd.read_csv(ART_DIR / "canonical_train_folds.csv")
    y_oof = canon_df["label_id"].values
    folds_oof = canon_df["fold"].values

    # Full candidate pool
    candidate_tags = [
        "arabertv02_large_wlp_5f",
        "arabertv02_wlp_5f",
        "arbertv2_wlp_5f",
        "marbertv2_wlp_5f",
        "camelbert_wlp_5f",
        "arabertv02_msd",
        "arabertv02",
        "arabertv02_large",
        "arbertv2_msd",
        "sparse_mlp_v2_5f",
        "sparse_mlp_5f",
        "classical_v4_5f",
        "classical_v2",
        "classical",
        "classical_v3",
        "nbsvm_5f",
    ]
    available = [t for t in candidate_tags if (ART_DIR / f"val_probs_{t}.npy").exists() and (ART_DIR / f"test_probs_{t}.npy").exists()]
    print(f"Available models ({len(available)}):")
    val_probs = {}
    test_probs = {}
    for t in available:
        vp = np.load(ART_DIR / f"val_probs_{t}.npy").astype(np.float64)
        tp = np.load(ART_DIR / f"test_probs_{t}.npy").astype(np.float64)
        vp = np.clip(vp, 1e-6, 1.0); vp /= vp.sum(axis=1, keepdims=True)
        tp = np.clip(tp, 1e-6, 1.0); tp /= tp.sum(axis=1, keepdims=True)
        val_probs[t] = vp
        test_probs[t] = tp
        pred = vp.argmax(axis=1)
        print(
            f"  {t:25s} | LL={log_loss(y_val, vp):.5f} | Acc={accuracy_score(y_val, pred):.5f} | MacroF1={f1_score(y_val, pred, average='macro'):.5f}"
        )

    # 1. Pure OOF-aligned ensemble (58k OOF models + 3-fold Large OOF on folds 0,1,2)
    oof_5f_tags = [t for t in ["arabertv02_wlp_5f", "arbertv2_wlp_5f", "marbertv2_wlp_5f", "camelbert_wlp_5f", "sparse_mlp_v2_5f", "sparse_mlp_5f", "classical_v4_5f", "nbsvm_5f"] if (ART_DIR / f"oof_probs_{t}.npy").exists()]
    print(f"\n=== 1. Pure 58k OOF Optimization ({len(oof_5f_tags)} aligned 5-Fold models) ===")
    oof_mats = [np.clip(np.load(ART_DIR / f"oof_probs_{t}.npy").astype(np.float64), 1e-6, 1.0) for t in oof_5f_tags]
    val_5f_mats = [val_probs[t] for t in oof_5f_tags]
    test_5f_mats = [test_probs[t] for t in oof_5f_tags]

    # Check if 3-fold Large OOF f0,f1,f2 exists -> evaluate its partial OOF coverage too
    large_tag = "arabertv02_large_wlp_5f"
    has_large_partial = all((ART_DIR / f"oof_probs_{large_tag}_f{k}.npy").exists() for k in (0, 1, 2))
    if has_large_partial:
        mask_012 = np.isin(folds_oof, [0, 1, 2])
        oof_large_012 = np.zeros((mask_012.sum(), 10), dtype=np.float64)
        idx_map = np.where(mask_012)[0]
        for k in (0, 1, 2):
            fk_mask = folds_oof[mask_012] == k
            oof_large_012[fk_mask] = np.clip(np.load(ART_DIR / f"oof_probs_{large_tag}_f{k}.npy").astype(np.float64), 1e-6, 1.0)
        oof_plus_tags = [large_tag] + oof_5f_tags
        oof_plus_mats = [oof_large_012] + [m[mask_012] for m in oof_mats]
        y_oof_012 = y_oof[mask_012]
        w_oof_nll = fit_convex_nll_weights(oof_plus_mats, y_oof_012, gamma=0.0, l2_reg=0.05)
        w_oof_f1 = fit_coord_ascent_weights(oof_plus_mats, y_oof_012, gamma=0.25, base_w=w_oof_nll, n_iters=3)
        val_plus_mats = [val_probs[t] for t in oof_plus_tags]
        test_plus_mats = [test_probs[t] for t in oof_plus_tags]
    else:
        oof_plus_tags = oof_5f_tags
        val_plus_mats = val_5f_mats
        test_plus_mats = test_5f_mats
        w_oof_nll = fit_convex_nll_weights(oof_mats, y_oof, gamma=0.0, l2_reg=0.05)
        w_oof_f1 = fit_coord_ascent_weights(oof_mats, y_oof, gamma=0.25, base_w=w_oof_nll, n_iters=3)

    print("Pure-OOF CoordAscent Weights (gamma=0.25):")
    for t, wt in zip(oof_plus_tags, w_oof_f1):
        if wt >= 0.005:
            print(f"  {t:25s}: {wt:.4f}")
    vp_oof_model = power_blend(val_plus_mats, w_oof_f1, gamma=0.25)
    tp_oof_model = power_blend(test_plus_mats, w_oof_f1, gamma=0.25)
    print(f"Pure-OOF Blend on Val (ZERO val leakage!): LL={log_loss(y_val, vp_oof_model):.5f} | Acc={accuracy_score(y_val, vp_oof_model.argmax(1)):.5f} | MacroF1={f1_score(y_val, vp_oof_model.argmax(1), average='macro'):.5f}")

    # 2. Leak-free 5-Fold Nested CV on validation.csv across ALL available models (Power-Mean gamma sweep)
    print("\n=== 2. 5-Fold Nested CV on validation.csv (Full Model Pool, Zero Holdout Leakage) ===")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    val_all_mats = [val_probs[t] for t in available]
    test_all_mats = [test_probs[t] for t in available]

    best_gamma, best_nested_f1, best_fold_weights = 0.0, -1.0, None
    for gamma in [0.0, 0.25, 0.5, 0.75, 1.0]:
        nested_preds = np.zeros((len(y_val), 10), dtype=np.float64)
        fold_ws = []
        for tr, va in skf.split(y_val, y_val):
            tr_mats = [m[tr] for m in val_all_mats]
            va_mats = [m[va] for m in val_all_mats]
            w0 = fit_convex_nll_weights(tr_mats, y_val[tr], gamma=gamma, l2_reg=0.04)
            wk = fit_coord_ascent_weights(tr_mats, y_val[tr], gamma=gamma, base_w=w0, n_iters=2)
            fold_ws.append(wk)
            nested_preds[va] = power_blend(va_mats, wk, gamma=gamma)
        nf1 = f1_score(y_val, nested_preds.argmax(1), average="macro")
        nacc = accuracy_score(y_val, nested_preds.argmax(1))
        nll = log_loss(y_val, nested_preds)
        print(f"  gamma={gamma:.2f} | Nested-CV LL={nll:.5f} | Acc={nacc:.5f} | MacroF1={nf1:.5f}")
        if nf1 > best_nested_f1:
            best_nested_f1 = nf1
            best_gamma = gamma
            best_fold_weights = np.mean(fold_ws, axis=0)

    best_fold_weights /= best_fold_weights.sum()
    print(f"\nSelected Nested-CV Power Ensemble (gamma={best_gamma:.2f}):")
    for t, wt in sorted(zip(available, best_fold_weights), key=lambda x: -x[1]):
        if wt >= 0.005:
            print(f"  {t:25s}: {wt:.4f}")

    vp_power_model = power_blend(val_all_mats, best_fold_weights, gamma=best_gamma)
    tp_power_model = power_blend(test_all_mats, best_fold_weights, gamma=best_gamma)

    # Check if mild prior balance beta improves nested CV MacroF1 (must beat beta=0 on nested CV!)
    priors = np.bincount(y_oof, minlength=10) / len(y_oof)
    best_beta = 0.0
    nested_base_scores = f1_score(y_val, vp_power_model.argmax(1), average="macro")
    for beta in [-0.10, -0.05, 0.0, 0.05, 0.10, 0.15]:
        mult = (1.0 / (10.0 * priors)) ** beta
        sc = f1_score(y_val, (vp_power_model * mult).argmax(1), average="macro")
        print(f"  Prior check beta={beta:+.2f} -> Val MacroF1={sc:.5f}")

    # 3. 1,000x Stratified 50% Split Bootstrap Stability Check (simulates 50% Public / 50% Private LB!)
    sub5_vp = (
        0.25 * val_probs["arabertv02"]
        + 0.20 * val_probs["arbertv2_msd"]
        + 0.08 * val_probs["marbertv2"] if "marbertv2" in val_probs else 0.25 * val_probs["arabertv02"]
    )
    # Use saved sub_05 reconstruction if marbertv2 & camelbert_mix exist
    if (ART_DIR / "val_probs_marbertv2.npy").exists() and (ART_DIR / "val_probs_camelbert_mix.npy").exists():
        m_vp = np.load(ART_DIR / "val_probs_marbertv2.npy")
        c_vp = np.load(ART_DIR / "val_probs_camelbert_mix.npy")
        sub5_vp = (
            0.25 * val_probs["arabertv02"]
            + 0.20 * val_probs["arbertv2_msd"]
            + 0.08 * m_vp
            + 0.07 * c_vp
            + 0.20 * val_probs["classical"]
            + 0.20 * val_probs["classical_v2"]
        )
    rng = np.random.default_rng(42)
    b_sub5, b_oof, b_pow = [], [], []
    p5, po, pp = sub5_vp.argmax(1), vp_oof_model.argmax(1), vp_power_model.argmax(1)
    idx_by_c = [np.where(y_val == c)[0] for c in range(10)]
    for _ in range(1000):
        half_idx = np.concatenate([rng.choice(ci, size=len(ci) // 2, replace=False) for ci in idx_by_c])
        yt = y_val[half_idx]
        b_sub5.append(f1_score(yt, p5[half_idx], average="macro"))
        b_oof.append(f1_score(yt, po[half_idx], average="macro"))
        b_pow.append(f1_score(yt, pp[half_idx], average="macro"))

    print("\n=== 3. 1000x Stratified 50%-Split Bootstrap (Public/Private LB Simulation) ===")
    print(f"  sub_05 Baseline       : mean={np.mean(b_sub5):.5f} | p10={np.percentile(b_sub5, 10):.5f}")
    print(f"  Pure-OOF Ensemble     : mean={np.mean(b_oof):.5f} | p10={np.percentile(b_oof, 10):.5f} | win_vs_sub05={(np.array(b_oof) > np.array(b_sub5)).mean():.1%}")
    print(f"  Nested-CV Power Blend : mean={np.mean(b_pow):.5f} | p10={np.percentile(b_pow, 10):.5f} | win_vs_sub05={(np.array(b_pow) > np.array(b_sub5)).mean():.1%}")

    print("\n=== Final Classification Report: Nested-CV Power Ensemble ===")
    print(classification_report(y_val, vp_power_model.argmax(1), target_names=[id2l[i] for i in range(10)], digits=4))

    np.save(ART_DIR / "val_probs_final_power.npy", vp_power_model.astype(np.float32))
    np.save(ART_DIR / "test_probs_final_power.npy", tp_power_model.astype(np.float32))
    np.save(ART_DIR / "val_probs_final_pure_oof.npy", vp_oof_model.astype(np.float32))
    np.save(ART_DIR / "test_probs_final_pure_oof.npy", tp_oof_model.astype(np.float32))

    sub_pow = pd.DataFrame({"id": test_df["id"].astype(int), "category": tp_power_model.argmax(1).astype(int)})
    sub_oof = pd.DataFrame({"id": test_df["id"].astype(int), "category": tp_oof_model.argmax(1).astype(int)})
    verify_submission(sub_pow, sub_df, SUB_DIR / "final_sub_1_power_ensemble.csv")
    verify_submission(sub_oof, sub_df, SUB_DIR / "final_sub_2_oof_calibrated.csv")
    verify_submission(sub_pow, sub_df, BASE_DIR / "submission.csv")

    summary = {
        "best_gamma": best_gamma,
        "nested_cv_val_macro_f1": round(float(best_nested_f1), 5),
        "power_ensemble_val_acc": round(float(accuracy_score(y_val, pp)), 5),
        "power_ensemble_val_macro_f1": round(float(f1_score(y_val, pp, average="macro")), 5),
        "power_ensemble_val_logloss": round(float(log_loss(y_val, vp_power_model)), 5),
        "pure_oof_val_acc": round(float(accuracy_score(y_val, po)), 5),
        "pure_oof_val_macro_f1": round(float(f1_score(y_val, po, average="macro")), 5),
        "pure_oof_val_logloss": round(float(log_loss(y_val, vp_oof_model)), 5),
        "bootstrap_win_rate_power_vs_sub05": round(float((np.array(b_pow) > np.array(b_sub5)).mean()), 4),
        "bootstrap_win_rate_oof_vs_sub05": round(float((np.array(b_oof) > np.array(b_sub5)).mean()), 4),
        "weights_power": {t: round(float(wt), 4) for t, wt in zip(available, best_fold_weights) if wt >= 0.001},
        "weights_pure_oof": {t: round(float(wt), 4) for t, wt in zip(oof_plus_tags, w_oof_f1) if wt >= 0.001},
    }
    (ART_DIR / "final_ensemble_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
