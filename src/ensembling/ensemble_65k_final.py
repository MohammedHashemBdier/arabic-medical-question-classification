import os
import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
_default_data = PROJECT_ROOT / "data"
BASE_DIR = Path(os.environ.get("NLP_DATA_DIR", _default_data if (_default_data / "train.csv").exists() or (_default_data / "test.csv").exists() else PROJECT_ROOT))
ART_DIR = Path(os.environ.get("NLP_ART_DIR", PROJECT_ROOT / "artifacts"))
SUB_DIR = Path(os.environ.get("NLP_SUB_DIR", PROJECT_ROOT / "submissions"))
CKPT_DIR = Path(os.environ.get("NLP_CKPT_DIR", PROJECT_ROOT / "checkpoints"))
ART_DIR.mkdir(parents=True, exist_ok=True)
SUB_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)


def power_blend(probs_list, weights, gamma: float, eps: float = 1e-6):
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


def verify_and_save(test_df, sample_sub_df, pred_ids, path: Path):
    df = pd.DataFrame({"id": test_df["id"].astype(int), "category": pred_ids.astype(int)})
    assert list(df.columns) == list(sample_sub_df.columns)
    assert len(df) == len(sample_sub_df) == 7267
    assert (df["id"].values == sample_sub_df["id"].values).all()
    assert not df["category"].isna().any()
    assert df["category"].between(0, 9).all()
    df.to_csv(path, index=False)
    cnts = np.bincount(df["category"].values, minlength=10).tolist()
    print(f"[VERIFIED] {path.name:32s} | counts={cnts}")
    return cnts


def main():
    test_df = pd.read_csv(BASE_DIR / "test.csv")
    sample_sub_df = pd.read_csv(BASE_DIR / "sample_submission.csv")

    # 1) Pure 58k-OOF Learned Geometric Mean (gamma=0.0, zero validation overfitting!) upgraded to 65k
    weights_oof_geo_65k = {
        "arabertv02_wlp_65k": 0.065,
        "arabertv02_wlp_65k_s2": 0.060,
        "arabertv02_dapt_wlp_5f": 0.223,
        "arbertv2_wlp_65k": 0.132,
        "marbertv2_wlp_65k": 0.131,
        "camelbert_wlp_65k": 0.064,
        "sparse_mlp_v2_65k_5f": 0.079,
        "sparse_mlp_5f": 0.049,
        "classical_v4_65k_5f": 0.102,
        "nbsvm_65k_5f": 0.079,
        "subword_5f": 0.016,
    }

    # 2) Balanced sub_05-core (unweighted transformers + 40% classical) for 50/50 hybrid with OOF-Geo 65k
    weights_sub05_core = {
        "arabertv02": 0.25,
        "arbertv2_msd": 0.20,
        "marbertv2": 0.08,
        "camelbert_mix": 0.07,
        "classical": 0.20,
        "classical_v2": 0.20,
    }

    def run_recipe(w_dict, gamma: float):
        used = {}
        mats, wts = [], []
        for tag, wt in w_dict.items():
            p_path = ART_DIR / f"test_probs_{tag}.npy"
            if p_path.exists():
                tp = np.clip(np.load(p_path).astype(np.float64), 1e-6, 1.0)
                tp /= tp.sum(axis=1, keepdims=True)
                mats.append(tp)
                wts.append(wt)
                used[tag] = wt
            else:
                print(f"[SKIP missing] {tag}")
        tot = sum(wts)
        used = {k: round(v / tot, 4) for k, v in used.items()}
        return power_blend(mats, wts, gamma=gamma), used

    p_power, used_power = run_recipe(weights_oof_geo_65k, gamma=0.00)
    p_sub05_core, used_sub05 = run_recipe(weights_sub05_core, gamma=1.00)
    p_arith = 0.50 * p_power + 0.50 * p_sub05_core

    pred_pow = p_power.argmax(axis=1)
    pred_ari = p_arith.argmax(axis=1)

    cnt_pow = verify_and_save(test_df, sample_sub_df, pred_pow, SUB_DIR / "final_sub_65k_v1_power.csv")
    cnt_ari = verify_and_save(test_df, sample_sub_df, pred_ari, SUB_DIR / "final_sub_65k_v2_balanced.csv")
    verify_and_save(test_df, sample_sub_df, pred_ari, BASE_DIR / "submission.csv")

    s5 = pd.read_csv(SUB_DIR / "sub_05_5model_blend.csv")["category"].values
    print(f"Agreement geo65k vs hybrid  : {(pred_pow == pred_ari).mean():.4f} (diffs={(pred_pow != pred_ari).sum()})")
    print(f"Agreement geo65k vs sub_05  : {(pred_pow == s5).mean():.4f} (diffs={(pred_pow != s5).sum()})")
    print(f"Agreement hybrid vs sub_05  : {(pred_ari == s5).mean():.4f} (diffs={(pred_ari != s5).sum()})")

    summary = {
        "final_sub_65k_v1_power": {"method": "OOF-Learned GeoMean 65k (gamma=0.0)", "weights": used_power, "counts": cnt_pow},
        "final_sub_65k_v2_balanced": {"method": "0.50*OOF_Geo_65k + 0.50*sub05_core", "core_weights": used_sub05, "counts": cnt_ari},
        "agree_geo65k_vs_hybrid": round(float((pred_pow == pred_ari).mean()), 4),
        "agree_geo65k_vs_sub05": round(float((pred_pow == s5).mean()), 4),
        "agree_hybrid_vs_sub05": round(float((pred_ari == s5).mean()), 4),
    }
    (ART_DIR / "final_ensemble_65k_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
