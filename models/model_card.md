# Model Card — Restaurant Cuisine Classifier (Cognifyz Task 3)

## Overview
- **Package Version:** `0.1.0`
- **Selected Model Family:** `logistic_regression`
- **Artifact Path:** `models/cuisine_classifier.joblib` (SHA-256: `336a6a5760f961acc239c941fa76467098946f362ebf36175457ee06a464772a`)
- **Training Data:** `data/raw/Dataset.csv` (SHA-256: `a6dd60a62021bf7e227a7998eb242b40e11b1919c0eb7d4039b1893c541bf33d`)
- **Training Split Used for Packaged Artifact:** Strict-protocol training fold (`7,634` rows; `1,908` unseen-chain test rows held out so test-set reproduction can be verified directly after reload).
- **Score Calibration Status:** Uncalibrated balanced-class softmax scores (`is_calibrated = false`). Post-hoc sigmoid/isotonic calibration degraded strict-CV Macro-F1 (`0.4402` -> `0.3753` / `0.3724`) by re-imposing majority-class priors.

## Target Classes (16 Frozen Labels)
`American`, `Bakery`, `Cafe`, `Chinese`, `Continental`, `Desserts`, `Fast Food`, `Ice Cream`, `Italian`, `Mithai`, `Mughlai`, `North Indian`, `Other`, `Pizza`, `South Indian`, `Street Food`

## Hyperparameters
```json
{
  "features__preprocess__name_tfidf__min_df": 2,
  "features__preprocess__name_tfidf__max_features": 10000,
  "features__preprocess__name_tfidf__analyzer": "char",
  "features__preprocess__city_ohe__min_frequency": 25,
  "clf__class_weight": "balanced",
  "clf__C": 8.0
}
```

## Verified Held-Out Evaluation Metrics

| Protocol | Macro-F1 (95% CI) | Accuracy | Balanced Acc | Weighted-F1 | Top-3 Acc | Macro-F1 (Excl. Other) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Strict Split (Headline, n=1,908)** | `0.4963` ([0.4686, 0.5198]) | `0.5425` | `0.5169` | `0.5438` | `0.8118` | `0.5253` |
| **Standard Split (Random 80/20, n=1,909)** | `0.5857` ([0.5594, 0.6091]) | `0.6082` | `0.6156` | `0.6150` | `0.8497` | `0.6106` |
| **Majority Floor Baseline (Strict)** | `0.0299` ([0.0284, 0.0313]) | `0.3139` | `0.0625` | `0.1500` | `0.3669` | `0.0363` |

- **Chain-Memorisation Gap (Standard - Strict):** `+8.94` Macro-F1 points (`+6.57` accuracy points).

## Library & Runtime Versions
- Python: `3.12.9` (Windows-11-10.0.26300-SP0)
- scikit-learn: `1.9.1`
- pandas: `3.1.2`
- numpy: `2.5.5`
- joblib: `1.6.0`

## Intended Use, Limitations & Biases
- Predicts the **first-listed primary cuisine** across 15 major categories plus `Other`. Multi-cuisine venues list multiple labels where ordering can be arbitrary.
- Top-3 candidates indicate competing primary-cuisine hypotheses, not three separate dishes guaranteed on a venue's menu.
- Strongest on self-describing names (`Bakery`, `Ice Cream`, `Pizza`, `Cafe`); weakest on `Desserts` (`0.0800` F1) and `Italian` (`0.2338` F1).
- Training data is **90.6% India-based**; Macro-F1 across present classes drops from `0.4577` (India) to `0.2347` (non-India). Not validated for international production use.
