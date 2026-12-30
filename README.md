<div align="center">

<img src="./assets/cover_thumbnail.png" alt="Arabic Medical Question Classification — Multi-Family NLP Ensemble" width="100%" />

<br /><br />

# Arabic Medical Question Classification

**Multi-Family Clinical NLP Pipeline — Domain-Adaptive Arabic Transformers, Hybrid Sparse Neural Networks & OOF-Learned Ensembling**

<p>
  <img src="https://img.shields.io/badge/Python-3.10%2B-00263E?style=for-the-badge&logo=python&logoColor=D28B5C" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/PyTorch-2.2%2B-00263E?style=for-the-badge&logo=pytorch&logoColor=D28B5C" alt="PyTorch" />
  <img src="https://img.shields.io/badge/HuggingFace-Transformers-00263E?style=for-the-badge&logo=huggingface&logoColor=D28B5C" alt="HuggingFace Transformers" />
  <img src="https://img.shields.io/badge/scikit--learn-TF--IDF_%26_NB--SVM-00263E?style=for-the-badge&logo=scikitlearn&logoColor=D28B5C" alt="Scikit-Learn" />
</p>

<p>
  <img src="https://img.shields.io/badge/Kaggle_Public_LB-0.88527_Macro_F1-D28B5C?style=for-the-badge&logoColor=00263E" alt="Kaggle Public LB 0.88527" />
  <img src="https://img.shields.io/badge/Validation-89.68%25_Acc_%7C_0.8783_F1-00263E?style=for-the-badge&logoColor=FFFFFF" alt="Validation 89.68% Acc" />
  <img src="https://img.shields.io/badge/Dataset-72%2C669_Arabic_Q%26As-00263E?style=for-the-badge&logoColor=FFFFFF" alt="72,669 Arabic Q&As" />
  <img src="https://img.shields.io/badge/License-MIT-00263E?style=for-the-badge&logoColor=D28B5C" alt="MIT License" />
</p>

</div>

---

## Overview

This repository implements an end-to-end, leakage-free **Arabic Clinical NLP classification system** built for the **Arabic Medical Question Classification (FITE — NLP 2026)** competition on **72,669 real-world Altibbi patient questions** spanning **10 medical specialties** (from Ophthalmology and Pediatrics to imbalanced clinical specialties such as Hematology and Respiratory Medicine).

Rather than relying on a single fine-tuned Transformer, we engineered **22+ distinct models across 3 orthogonal model families** — Classical Sparse Linear Models (`Word/Char/Subword TF-IDF` & `NB-SVM`), a custom **Wide & Deep Hybrid Sparse Neural Network** augmented with **18 explicit medical domain features**, and **Domain-Adaptive Arabic Transformers** (`AraBERTv02`, `AraBERTv02-Large`, `ARBERTv2`, `MARBERTv2`, `CAMeLBERT-Mix`, and `mDeBERTa-v3`) upgraded with **Weighted Layer Pooling (WLP4)**, **Attention + Mean + CLS Fusion**, **5× Multi-Sample Dropout**, and **Layer-wise Learning Rate Decay (LLRD)**.

Combining these diverse representations via **Out-of-Fold (OOF) Geometric & Power-Mean Ensembling** lifted performance from a **`0.8262`** baseline to **`0.8783` Validation Macro F1 (`89.68%` Accuracy, `0.3429` LogLoss)** and **`0.88527` Macro F1 on the Kaggle Public Leaderboard**.

---

## Key Engineering Highlights

- **+5.91% Macro F1 Leap Over Baseline:** Progressed systematically from raw TF-IDF (`0.8183`) and normalized Baseline (`0.8262`) to **`0.8783` Val Macro F1** (`train`-only) and **`0.88527` Kaggle Public LB** (`65k OOF-GeoMean`).
- **True Architectural Diversity (3 Model Families):** Cross-family **Error Jaccard** between non-Transformer families and AraBERT sits at `0.4729–0.5272`, resolving **223–239 unique Transformer misclassifications** on the validation set.
- **Custom Sparse Neural Architecture Beats `mDeBERTa-v3`:** `WideDeepHybridSparseNet v2` (`nn.EmbeddingBag` over 540k TF-IDF features + `token_drop=0.22` + 18 explicit medical cues + Residual Blocks + 5× MSD) reached **`0.8564` Macro F1**, outperforming `mDeBERTa-v3-base` (`0.8512`) while training in a fraction of the compute.
- **Clinical Tokenizer & `[UNK]` Forensics:** Identified `209` Arabic Presentation Form rows (`\uFB50-\uFEFF`), `177` Persian/Urdu character rows, and `325` blood-pressure notation rows (`120/80`) producing `[UNK]` tokens in Arabic BERT vocabularies; automated Unicode normalization + `/` → `-` substitution raised blood-pressure row accuracy from **`91.08%` to `91.69%`**.
- **Domain-Adaptive Pretraining (DAPT-MLM):** Unsupervised Masked Language Modeling strictly on `58,101` cleaned training questions lifted `AraBERTv02` 5-fold OOF Macro F1 to **`0.86967`** (`0.87150` LB) and earned the **highest single blend weight (`0.223`)** in the final 65k ensemble.
- **Strict Zero-Leakage Integrity:** Confirmed train/test distribution parity via Adversarial Validation (`AUC = 0.5095`) and **explicitly excluded the sequential `id` column** after auditing a `99.97%` synthetic ID-ordering leak — guaranteeing 100% text-grounded generalization.

---

## System Architecture

```text
                    Raw Arabic Patient Question (72,669 Altibbi Q&As)
                                           │
                                           ▼
        ┌─────────────────────────────────────────────────────────────────────┐
        │   Data Quality & Clinical Normalization Layer                       │
        │   • 14 misspelled raw labels → 10 canonical specialties             │
        │   • NFKC + Persian/Urdu map + Presentation Forms + Auto [UNK] Fix   │
        │   • Blood pressure '/' → '-' & '&' → ' و ' • Preserves Negations    │
        │   • Preserves English clinical terms (TSH, HbA1c, CBC, IgE)         │
        └──────────────────┬───────────────────────┬──────────────────────────┘
                           │                       │
         ┌─────────────────┴───────┐               │               ┌───────────────────────────┐
         ▼                         ▼               ▼               ▼                           │
┌────────────────────┐   ┌───────────────────────────────┐   ┌───────────────────────────────────┐
│ FAMILY 01          │   │ FAMILY 02                     │   │ FAMILY 03                         │
│ Classical Sparse   │   │ WideDeepHybridSparseNet v2    │   │ Arabic & Multilingual BERTs       │
│ • Word (1-3) +     │   │ • 540k TF-IDF EmbeddingBag    │   │ • AraBERTv02 (Base/Large/DAPT)    │
│   Char_wb (2-6)    │   │ • Stochastic TokenDrop (0.22) │   │ • ARBERTv2, MARBERTv2, CAMeLBERT  │
│ • NB-SVM (5-Fold)  │   │ • 18 Medical Domain Features  │   │ • Last-4 Weighted Layer Pool      │
│ • WordPiece TF-IDF │   │   (BP x/y, Latin labs, %, age)│   │ • [CLS] + Mean + AttnPool + 5xMSD │
│   (0.8531 Val F1)  │   │ • 2x ResBlocks (0.8564 Val F1)│   │ • LLRD 0.92 + bf16 (0.8682 Val F1)│
└─────────┬──────────┘   └───────────────┬───────────────┘   └─────────────────┬─────────────────┘
          │                              │                                     │
          └──────────────────────────────▼─────────────────────────────────────┘
                   ┌──────────────────────────────────────────────────┐
                   │   OOF-Learned Power-Mean / GeoMean Ensembling    │
                   │   • Nested-CV Power-Mean (γ = 0.25) → 0.8783 Val │
                   │   • 58k OOF-GeoMean mapped to 65k Refits         │
                   │   • 98.4% Win Rate (1,000x Bootstrap vs 5-Model) │
                   └─────────────────────────┬────────────────────────┘
                                             ▼
                    Calibrated 10-Specialty Clinical Routing (0.88527 LB)
```

---

## Dataset, Data Quality & Preprocessing Ablation

| Split | Raw Rows | Clean Rows | Notes |
| :--- | :---: | :---: | :--- |
| **Train** (`train.csv`) | `58,135` | `58,101` | 34 empty/corrupted duplicates removed; 14 raw misspelled labels unified to 10 canonical IDs |
| **Validation** (`validation.csv`) | `7,267` | `7,267` | Untouched holdout benchmark (`train`-only evaluation) |
| **Full Refit** (`train + val`) | `65,402` | `65,355` | Stratified 5-Fold refit used strictly for final 65k Kaggle test predictions |
| **Test** (`test.csv`) | `7,267` | `7,267` | Competition evaluation set (Adversarial Validation `AUC = 0.5095`) |

### Controlled Arabic Preprocessing Ablation (Baseline TF-IDF + LR)

We evaluated 8 controlled text-cleaning configurations on `validation.csv` rather than applying blind boilerplate cleaning:

| Experiment | Val Macro F1 | Key Takeaway |
| :--- | :---: | :--- |
| Raw Text (No Cleaning) | `0.8183` | High vocabulary fragmentation (`99,200` tokens) |
| **Selected Normalization** (Alef/Ya/Ta + Diacritics + Tatweel removal) | **`0.8262`** | **+0.79% F1** & **-12.36% vocab** (`86,936` tokens) |
| Aggressive Stopword Removal | `0.8252` | Hurts accuracy by stripping clinical negations (*لا، لم، ليس، بدون*) |
| Stripping English / Latin Characters | `0.8234` | Hurts Endocrinology (`25.1%` Latin terms) & Hematology (`18.8%`) |

### Domain Feature Discovery (Used in `WideDeepHybridSparseNet v2`)

Exploratory analysis uncovered strong structural signals orthogonal to bag-of-words tokens:
- **Blood pressure ratios (`x/y`):** Present in **`20.3%`** of Hypertension questions vs `<1.5%` in most other specialties.
- **English/Latin lab terms (`TSH`, `HbA1c`, `CBC`, `RBC`):** Present in **`25.1%`** of Endocrinology and **`18.8%`** of Hematology questions.
- **Percentage markers (`%`):** Concentrated in **`3.4%`** of Hematology questions (hemoglobin/hematocrit ratios).

---

## Benchmarks & Results

<div align="center">
  <img src="./assets/model_comparison.png" alt="Validation Macro F1 and LogLoss Comparison Across 24 Evaluated Systems" width="100%" />
</div>

### 1. Validation Benchmarks (`train`-only, Untouched 7,267-Row Holdout)

| Stage / Model | Family | Val Accuracy | Val Macro F1 | Val LogLoss |
| :--- | :--- | :---: | :---: | :---: |
| `baseline_tfidf_lr` (TF-IDF + Logistic Regression) | Baseline | `85.11%` | `0.82620` | — |
| `subword_5f` (AraBERT + ARBERT WordPiece TF-IDF, 5-Fold) | Classical | `86.53%` | `0.84231` | `0.45599` |
| `nbsvm_5f` (Wang & Manning NB-SVM, 5-Fold) | Classical | `87.16%` | `0.84675` | `0.44864` |
| `mdeberta_v3_msd` (mDeBERTa-v3-base Mean+CLS+MSD) | Multilingual | `87.35%` | `0.85121` | `0.41155` |
| `classical_v4_5f` (Word 1-3 + Char_wb 2-6, 5-Fold) | Classical | `87.23%` | `0.85306` | `0.42889` |
| `sparse_mlp_5f` (WideDeepSparseNet v1, 5-Fold) | Sparse NN | `87.33%` | `0.85339` | `0.42510` |
| `sparse_mlp_v2_5f` (**WideDeepHybridSparseNet v2 + 18 Domain**, 5-Fold) | Sparse NN | `87.62%` | `0.85640` | `0.40622` |
| `camelbert_wlp_5f` (CAMeLBERT-Mix WLP4+Attn+LLRD, 5-Fold) | Arabic BERT | `87.71%` | `0.85737` | `0.39189` |
| `marbertv2_wlp_5f` (MARBERTv2 WLP4+Attn+LLRD, 5-Fold) | Arabic BERT | `87.95%` | `0.85843` | `0.38951` |
| `arabertv02_dapt_wlp_5f` (AraBERTv02 DAPT-MLM WLP4, 5-Fold) | Arabic BERT | `88.44%` | `0.86285` *(OOF `0.86967`)* | `0.36490` |
| `arabertv02_wlp_5f` (AraBERTv02-base WLP4+Attn+LLRD, 5-Fold) | Arabic BERT | `88.69%` | `0.86533` *(OOF `0.86751`)* | `0.36627` |
| `arabertv02_large_wlp_5f` (AraBERTv02-Large WLP4+Attn+LLRD, 3-Fold) | Arabic Large | `88.68%` | `0.86581` | **`0.36430`** |
| `arabertv02_msd` (AraBERTv02-base Mean+CLS+MSD) | Arabic BERT | `88.79%` | `0.86705` | `0.37442` |
| `arbertv2_wlp_5f` (**ARBERTv2 WLP4+Attn+LLRD**, 5-Fold) | Arabic BERT | `88.73%` | **`0.86821`** | `0.37255` |
| **`final_power_ensemble`** (**Nested-CV Power-Mean γ=0.25, 15 Models**) | **3-Family Ensemble** | **`89.68%`** | **`0.87828`** *(Nested-CV `0.87804`)* | **`0.34291`** |

### 2. Verified Kaggle Public Leaderboard Progression

| Submission | Strategy | Public LB Macro F1 |
| :--- | :--- | :---: |
| `sub_01_tfidf_word_char.csv` | Classical TF-IDF Word + Char Only | `0.84986` |
| `sub_marbertv2_wlp_5f.csv` | Single Family: MARBERTv2 WLP4 (5-Fold) | `0.87110` |
| `sub_arabertv02_dapt_wlp_5f.csv` | Single Family: AraBERTv02 DAPT-MLM WLP4 (5-Fold) | `0.87150` |
| `sub_camelbert_wlp_5f.csv` | Single Family: CAMeLBERT-Mix WLP4 (5-Fold) | `0.87307` |
| `final_sub_1_power_ensemble.csv` | Nested-CV Power-Mean (`train`-only, γ=0.25) | `0.88276` |
| `sub_08_8model_log_blend.csv` | 8-Model Log-Probability Blend (`train`-only) | `0.88422` |
| `final_sub_65k_v2_balanced.csv` | 50/50 Hybrid (`OOF-GeoMean 65k` + `5-Model Core`) | `0.88484` |
| `sub_05_5model_blend.csv` | 5-Model Core Blend (`train`-only) | `0.88504` |
| **`final_sub_65k_v1_power.csv`** | **OOF-Learned GeoMean 65k (11 Models, 3 Families, γ=0.0)** | **`0.88527`** |

> Full machine-readable benchmark logs and exact ensemble weights are preserved in [`results/metrics_summary.json`](./results/metrics_summary.json), [`results/final_ensemble_summary.json`](./results/final_ensemble_summary.json), and [`results/final_ensemble_65k_summary.json`](./results/final_ensemble_65k_summary.json).

---

## Per-Specialty Performance & Error Analysis

<div align="center">
  <img src="./assets/confusion_matrix_ensemble.png" alt="Normalized Confusion Matrix — Power-Mean Ensemble" width="84%" />
</div>

### Specialty-Level Lift (Baseline → Power-Mean Ensemble)

| ID | Medical Specialty | Arabic Label | Support | Baseline F1 | Ensemble F1 | Gain |
| :-: | :--- | :--- | :---: | :---: | :---: | :---: |
| `0` | Ophthalmology | أمراض العيون | `998` | `0.9329` | **`0.9587`** | `+2.58%` |
| `1` | Dermatology | الأمراض الجلدية | `996` | `0.8733` | **`0.9133`** | `+4.00%` |
| `2` | General Medicine | الطب العام | `995` | `0.7027` | **`0.7867`** | **`+8.40%`** |
| `3` | Gynecology | أمراض نسائية | `994` | `0.9096` | **`0.9471`** | `+3.75%` |
| `4` | Endocrinology | أمراض الغدد الصماء | `932` | `0.8229` | **`0.8794`** | `+5.65%` |
| `5` | Pediatrics | أمراض الأطفال | `999` | `0.8962` | **`0.9353`** | `+3.91%` |
| `6` | Hypertension | ارتفاع ضغط الدم | `500` | `0.8273` | **`0.8764`** | `+4.91%` |
| `7` | Dental Health | صحة الأسنان | `409` | `0.9390` | **`0.9633`** | `+2.43%` |
| `8` | Hematology | أمراض الدم | `242` | `0.6275` | **`0.7155`** | **`+8.80%`** |
| `9` | Respiratory | أمراض الجهاز التنفسي | `202` | `0.7332` | **`0.8070`** | **`+7.38%`** |

### Scientific Rigor & Documented Negative Results

We deliberately kept track of methods that looked promising on secondary metrics but degraded Macro F1 or risked overfitting:
- **80-Feature Logistic Regression Stacker:** Lowered Val LogLoss to `0.3280` but dropped Macro F1 to `0.87269` due to minority-class calibration suppression — **rejected**.
- **Prior-Matching Post-Processing:** Reduced Macro F1 to `0.87319` (`-0.51%`) — **rejected**.
- **65k In-Sample Validation Trap:** Flagged and rejected `0.95876` "validation" scores on 65k refits (since `validation.csv` is inside the 65k training folds); all 65k ensemble weights were strictly learned on **clean 58k Out-of-Fold predictions** before mapping to 65k test probabilities.
- **1,000× Bootstrap Verification:** On 1,000 random 50% validation sub-splits, `final_power_ensemble` outperformed the strong 5-model blend (`sub_05`) in **`98.4%`** of trials.

---

## Project Structure

```text
arabic-medical-question-classification/
├── README.md
├── LICENSE
├── .gitignore
├── requirements.txt
├── assets/
│   ├── cover_thumbnail.png                           # Official MHB 1280x720@2x project cover
│   ├── model_comparison.png                          # 24-system Macro F1 & LogLoss benchmark chart
│   └── confusion_matrix_ensemble.png                 # Normalized 10-specialty confusion matrix
├── data/
│   └── README.md                                     # Dataset download & placement instructions
├── notebooks/
│   └── arabic_medical_question_classification.ipynb  # Complete EDA, ablation, evaluation & error analysis
├── results/
│   ├── label_mapping.csv                             # 10 canonical medical specialty IDs
│   ├── metrics_summary.json                          # Consolidated validation & Kaggle LB metrics
│   ├── final_ensemble_summary.json                   # Nested-CV Power-Mean weights & bootstrap stats
│   └── final_ensemble_65k_summary.json               # Final 65k OOF-GeoMean & Hybrid blend weights
└── src/
    ├── classical/
    │   ├── train_classical_v1.py                     # Word (1-2) + Char_wb (3-5) TF-IDF baselines
    │   ├── train_classical_v2.py                     # Word (1-3) + Char_wb (2-6) multi-classifier blend
    │   ├── train_classical_v3.py                     # Ridge + SGD + Calibrated SVC variants
    │   ├── train_classical_oof.py                    # 5-Fold OOF Classical + Wang & Manning NB-SVM
    │   ├── train_classical_v4_oof.py                 # Best 5-Fold Classical (0.8531 Val)
    │   ├── train_classical_65k.py                    # Full 65k 5-Fold Classical & NB-SVM refit
    │   └── train_subword_tfidf.py                    # AraBERT + ARBERT WordPiece subword TF-IDF
    ├── neural/
    │   ├── train_sparse_mlp.py                       # WideDeepSparseNet v1 (EmbeddingBag MLP)
    │   └── train_sparse_mlp_v2.py                    # WideDeepHybridSparseNet v2 + 18 Domain Features
    ├── transformers/
    │   ├── dapt_mlm.py                               # Domain-Adaptive MLM on 58k medical questions
    │   ├── train_transformer_v1.py                   # Mean+CLS+MSD Arabic BERT / mDeBERTa-v3 trainer
    │   └── train_transformer_v2.py                   # WLP4 + AttnPool + 5x MSD + LLRD + Auto [UNK] Fix
    └── ensembling/
        ├── ensemble_optimize.py                      # Nested-CV Power-Mean & 1000x Bootstrap suite
        └── ensemble_65k_final.py                     # Final 65k OOF-GeoMean submission generator
```

---

## Quick Start & Reproducibility

### 1. Environment Setup

```bash
git clone https://github.com/MohammedHashemBdier/arabic-medical-question-classification.git
cd arabic-medical-question-classification

python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Place Competition Data

Download the Altibbi Kaggle dataset (`train.csv`, `validation.csv`, `test.csv`, `sample_submission.csv`) into `./data/` (or set `NLP_DATA_DIR=/path/to/data`). See [`data/README.md`](./data/README.md).

### 3. Run Training Pipelines (Modular)

All scripts resolve paths portably relative to the repository root (and honor `NLP_DATA_DIR`, `NLP_ART_DIR`, `NLP_CKPT_DIR`, `NLP_SUB_DIR`, and `HF_HOME`):

```bash
# Family 1 — Classical Sparse Models (5-Fold OOF + NB-SVM + WordPiece TF-IDF)
python src/classical/train_classical_oof.py
python src/classical/train_classical_v4_oof.py
python src/classical/train_subword_tfidf.py

# Family 2 — Custom Wide & Deep Hybrid Sparse Neural Network (+18 Medical Domain Features)
python src/neural/train_sparse_mlp_v2.py

# Family 3 — Optional Unsupervised DAPT-MLM + WLP4 Arabic Transformers (5-Fold)
python src/transformers/dapt_mlm.py --model_name aubmindlab/bert-base-arabertv02 --out_name arabertv02_dapt_mlm --epochs 3
python src/transformers/train_transformer_v2.py --model_name UBC-NLP/ARBERTv2 --tag arbertv2_wlp_5f --folds 5 --epochs 4
python src/transformers/train_transformer_v2.py --model_name aubmindlab/bert-base-arabertv02 --tag arabertv02_wlp_5f --folds 5 --epochs 4
python src/transformers/train_transformer_v2.py --model_name UBC-NLP/MARBERTv2 --tag marbertv2_wlp_5f --folds 5 --epochs 4
python src/transformers/train_transformer_v2.py --model_name CAMeL-Lab/bert-base-arabic-camelbert-mix --tag camelbert_wlp_5f --folds 5 --epochs 4

# Stage 4 — Nested-CV Power-Mean Ensemble & Final 65k OOF-GeoMean Submission
python src/ensembling/ensemble_optimize.py
python src/ensembling/ensemble_65k_final.py
```

Or explore the full interactive walkthrough, ablations, and diagnostics in [`notebooks/arabic_medical_question_classification.ipynb`](./notebooks/arabic_medical_question_classification.ipynb).

---

## Team & Attribution

Engineered at the **Faculty of Information Technology Engineering (FITE), AI & NLP Department — Damascus University**:

- **Mohammed Hashem Bdier** — Pipeline Architecture, Transformer WLP4/DAPT, Sparse Hybrid NN, Ensembling & Repository Engineering ([GitHub](https://github.com/MohammedHashemBdier) · [LinkedIn](https://www.linkedin.com/in/mohammed-hashem-bdier/))
- **Ahmed Khaled Tello** — EDA, Preprocessing Ablations & Collaborative Experimentation
- **Madeh Maad** — Data Quality Auditing, Error Analysis & Collaborative Experimentation

---

## License

Released under the [MIT License](./LICENSE).

<div align="center">
  <sub>Engineered with precision by <strong>Mohammed Hashem Bdier</strong> • Applied AI &amp; Arabic NLP Engineering</sub>
</div>
