# CuisineIQ — Restaurant Cuisine Classification (Cognifyz ML Internship, Task 3)

[![Task 3 CI](https://github.com/subornoroychowdhury7-afk/task-3/actions/workflows/ci.yml/badge.svg)](https://github.com/subornoroychowdhury7-afk/task-3/actions/workflows/ci.yml)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://task003.streamlit.app/)

**Intelligent Cuisine Prediction Powered by Machine Learning**

- **Live Web Application:** [https://task003.streamlit.app/](https://task003.streamlit.app/)
- **Continuous Integration:** [Task 3 CI (`ci.yml`)](https://github.com/subornoroychowdhury7-afk/task-3/actions/workflows/ci.yml)

An end-to-end, leakage-protected machine learning classification system and multi-page **Streamlit** web application (`CuisineIQ`) that predicts a restaurant's **primary (first-listed) cuisine** from directory metadata and restaurant names (`data/raw/Dataset.csv`), backed by automated validation, SHA-256 artifact integrity verification, probability calibration analysis, geographic bias audits, and comprehensive tests.

---

## Application Features (`CuisineIQ`)

- **Home (`app.py`):** Executive overview, verified offline strict-test KPIs, target-scope explanations, and quick navigation.
- **Individual Prediction (`pages/1_Individual_Prediction.py`):** Interactive single-restaurant form with presets, range/type validation, optional missing-field handling, top-K primary-cuisine scores (explicitly labelled as uncalibrated balanced model scores), interactive ranking bar chart, grounded n-gram clues, and geographic/uncertainty warnings.
- **Batch CSV Scoring (`pages/2_Batch_Prediction.py`):** Transient in-memory CSV uploader (`<= 2 MB`, `<= 2,000` rows) with row-level error isolation, sample CSV template download, predicted cuisine distribution chart, and separate CSV exports for successful predictions and validation failures.
- **Model Performance (`pages/3_Model_Performance.py`):** Offline strict vs. random-split leakage comparison, majority floor baseline, candidate model comparison (`LogisticRegression`, `LightGBM`, `RandomForest`), feature ablations, vocabulary sensitivity ($K \in \{10, 15, 20\}$), and group-aware probability calibration audit.
- **Model Insights & Bias (`pages/4_Model_Insights.py`):** Per-cuisine F1/precision/recall breakdown, interactive 16x16 confusion matrix, top-10 confused pairs, India vs. non-India & country-by-country evaluation, single- vs. multi-cuisine ambiguity slices, grouped permutation importance, and learned character n-grams.
- **About Project (`pages/5_About_Project.py`):** Full methodology, security integrity notes, limitations, technology stack, and Cognifyz Technologies Task 3 attribution.

---

## Key Results Summary (Offline Evaluation Benchmarks)

All metrics below are computed directly by `src/cuisine_clf/` and persisted under `reports/metrics/`. **Macro-F1** is our primary metric because raw accuracy hides minority-class collapse under a 31.36% `North Indian` majority skew.

| Protocol | Model | Macro-F1 (95% Bootstrap CI) | Accuracy | Balanced Acc | Weighted-F1 | Top-3 Acc | Macro-F1 (Excl. Other) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Strict Split (Headline, n=1,908)** | Balanced Logistic Regression (`C=8.0`) | **`0.4963`** (`[0.4686, 0.5198]`) | **`0.5425`** | `0.5169` | `0.5438` | **`0.8118`** | `0.5253` |
| **Strict Split — No Location** | Balanced Logistic Regression (`C=8.0`) | `0.4866` (`[0.4567, 0.5104]`) | `0.5299` | `0.5047` | `0.5313` | `0.7930` | `0.5139` |
| **Strict Majority Floor** | `DummyClassifier(most_frequent)` | `0.0299` (`[0.0284, 0.0313]`) | `0.3139` | `0.0625` | `0.1500` | `0.3669` | `0.0363` |
| **Standard Random 80/20 (n=1,909)** | Balanced Logistic Regression (`C=8.0`) | `0.5857` (`[0.5594, 0.6091]`) | `0.6082` | `0.6156` | `0.6150` | `0.8497` | `0.6106` |

- **Chain-Memorisation Leakage Gap (`Standard - Strict`):** **`+8.94` Macro-F1 points** (`+6.57` accuracy points) with non-overlapping 95% confidence intervals. Under a standard random 80/20 split, `27.50%` (`525 / 1,909`) of test restaurants belong to chains present in training, where a naive chain-name lookup alone scores `85.71%`.
- **5-Fold Strict Grouped CV Model Selection (`n = 7,634` training rows):**
  - `LogisticRegression` (Balanced, `C=8.0`, `char` n-grams `(2,4)`): **`0.4316`** (`±0.0408`) Macro-F1 — selected for both highest CV Macro-F1 and simplicity.
  - `LGBMClassifier` (Balanced): `0.4221` (`±0.0416`) Macro-F1.
  - `RandomForestClassifier` (`balanced_subsample`): `0.4021` (`±0.0444`) Macro-F1.
- **Probability Calibration Audit (Strict Training 5-Fold OOF Only):**
  - Uncalibrated Balanced LR achieves `log_loss = 1.5872`, `multiclass_brier_sum = 0.6602` (`0.0413` mean per class), `top1_ece = 0.0617`, and `OOF Macro-F1 = 0.4402`.
  - Group-aware Platt sigmoid and isotonic calibration shrink scores back toward the 31.4% majority class (`log_loss = 1.5457 / 1.5863`), **worsening top-1 ECE (`0.1054 / 0.0806`) and dropping Macro-F1 to `0.3753 / 0.3724`**. Therefore, the balanced Logistic Regression model is retained and all outputs are explicitly labelled as **uncalibrated model scores**.

---

## Core Design Decisions & Limitations

1. **Unlabelled rows (`Cuisines = NaN`):** Excluded the `9` unlabelled US rows from training, cross-validation, and testing (`9,542` labelled rows retained). Never imputed ground-truth labels.
2. **Primary-cuisine target convention:** Target = first-listed cuisine from `Cuisines` (Top-15 derived strictly from `strict_train` + `"Other"` = `16` classes). Only `35.57%` of labelled restaurants list one cuisine; Top-3 outputs reflect three competing primary-cuisine candidates, not three guaranteed menu items.
3. **Chain-grouped split proxy:** Held out Fold 0 (`1,908` rows) via `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` grouped by normalised `Restaurant Name` with trailing `" - branch"` and `"(branch)"` suffixes stripped (`build_chain_group_key`, never used as a feature). Name normalisation is a proxy for parent-brand identity rather than an authoritative corporate registry.
4. **Geographic skew (`90.59%` India):** Non-India test rows (`n=184`, 9 classes present) achieve `0.5761` raw accuracy but collapse to **`0.2347` Macro-F1** (vs. `0.4577` inside India). **Not validated for international production deployment.**
5. **Name signal & confusion patterns:** Shuffling `Restaurant Name` drops Strict Test Macro-F1 by `0.3728` (vs. `0.1150` Price & Cost, `0.0954` Location). Self-describing categories (`Bakery` `0.7605`, `Ice Cream` `0.7576`, `Pizza` `0.7568`, `Cafe` `0.7016`) perform strongly, while `Desserts` (`0.0800`, 37% predicted as `Bakery`) and `Mughlai` (`0.2586`, 44% predicted as `North Indian`) reflect overlapping culinary labels.

---

## Local Setup & Execution

### 1. Streamlit App Only (Lightweight Deployment Environment)
```powershell
git clone https://github.com/subornoroychowdhury7-afk/task-3.git
cd task-3
python -m venv .venv
.\.venv\Scripts\activate      # On macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# Launch the CuisineIQ Streamlit application
streamlit run app.py
```

### 2. Full Development, Training, Notebook & Testing Environment
```powershell
pip install -r requirements-dev.txt

# Run complete pytest suite (ML, CSV, security, consistency & Streamlit AppTests)
pytest -v

# Run CLI inference demo on 5 hand-crafted restaurants
python -m cuisine_clf.predict --demo

# Re-execute full training/evaluation notebook top-to-bottom
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1200 notebooks/Task3_Cuisine_Classification.ipynb
```

### 3. Google Colab / Anaconda
- **Anaconda:** `conda env create -f docs/environment.yml && conda activate cuisine-clf && pip install --no-deps -e .`
- **Google Colab:** Open `notebooks/Task3_Cuisine_Classification.ipynb` in Colab; Cell 1 clones the repo and installs dependencies with a `files.upload()` fallback if `data/raw/Dataset.csv` is missing.

---

## Required Dependencies

- **Streamlit Runtime (`requirements.txt`):** `streamlit==1.68.0`, `plotly==7.2.0`, `numpy==2.5.5`, `pandas==3.1.2`, `scipy==1.18.1`, `scikit-learn==1.9.1`, `joblib==1.6.0`, `Pillow==13.0.0`, and `.` (`cuisine_clf`). Training-only and dev packages (`lightgbm`, `xgboost`, `matplotlib`, `seaborn`, `jupyter`, `pytest`, `python-pptx`, `pymupdf`) are separated into `requirements-dev.txt`.
- **System Packages:** No extra Debian/Ubuntu OS packages required (`packages.txt` is omitted so Streamlit Community Cloud skips `apt-get`).

---

## Deploying to Streamlit Community Cloud

> **Live Deployment:** Deployed on Streamlit Community Cloud at [https://task003.streamlit.app/](https://task003.streamlit.app/). To redeploy or host your own fork cleanly:

1. Push the committed `main` branch to `https://github.com/subornoroychowdhury7-afk/task-3`.
2. Sign in to [share.streamlit.io](https://share.streamlit.io/) with your GitHub account and click **Create app**.
3. Configure the deployment settings:
   - **Repository:** `subornoroychowdhury7-afk/task-3`
   - **Branch:** `main`
   - **Main file path:** `app.py`
   - **Python version (Advanced settings):** `3.12`
4. Leave **Secrets** empty (no API keys or credentials are used).
5. Click **Deploy** — Streamlit Cloud will install `requirements.txt` (including `cuisine_clf` via `.`) and launch `app.py` using `.streamlit/config.toml`.

---

## Troubleshooting

- **`Model metadata file is missing` or `Checksum mismatch`:** Ensure both `models/cuisine_classifier.joblib` and `models/model_metadata.json` are present and unmodified. Never replace `cuisine_classifier.joblib` without regenerating `model_metadata.json` via `python -m cuisine_clf.predict --package`.
- **`scikit-learn` / `numpy` deserialization error:** The packaged model was serialized with `scikit-learn==1.9.1`, `numpy==2.5.5`, and `joblib==1.6.0`. Install pinned versions from `requirements.txt` in a clean virtual environment rather than mixing global site-packages.
- **`ModuleNotFoundError: No module named 'cuisine_clf'`:** Run from the repository root (`cd task-3`), install with `pip install -r requirements.txt` (which installs `.`), or ensure `src/` exists alongside `app.py`.
- **Batch CSV upload rejected:** Files must be valid UTF-8 or Latin-1 `.csv`, under `2 MB` and `2,000` rows, and contain at least one recognised restaurant feature column (e.g., `Restaurant Name`, `City`, `Country Code`, `Price range`).

---

## Repository Structure

```text
task-3/
├── app.py                                            # CuisineIQ Streamlit landing page
├── pages/
│   ├── 1_Individual_Prediction.py                    # Single restaurant prediction & clues
│   ├── 2_Batch_Prediction.py                         # CSV batch validation, scoring & export
│   ├── 3_Model_Performance.py                        # Benchmarks, CV, ablations & calibration
│   ├── 4_Model_Insights.py                           # Per-cuisine, confusion, bias & n-grams
│   └── 5_About_Project.py                            # Architecture, methodology & security
├── utils/
│   ├── app_helpers.py                                # Paths, report loaders, disclaimers & CSS
│   ├── input_validation.py                           # Single-form & row-safe batch CSV checks
│   ├── model_loader.py                               # Checksum-verified cached model loader
│   └── visualization.py                              # Colour-blind-safe Plotly visualizations
├── src/cuisine_clf/
│   ├── data.py                                       # Audit, chain key, frozen vocab & splits
│   ├── features.py                                   # Custom sklearn transformers & cleaner
│   ├── modeling.py                                   # Grouped CV tuning & ablations
│   ├── evaluate.py                                   # Evaluation, bootstrap CIs & plots
│   ├── diagnostics.py                                # Calibration & country-level diagnostics
│   ├── predict.py                                    # Validated top-K inference & packaging
│   └── optional_extensions.py                        # Optional Phase 9 MLP & multi-label checks
├── models/
│   ├── cuisine_classifier.joblib                     # Packaged strict-train Pipeline
│   ├── model_metadata.json                           # Artifact SHA-256, schema & build versions
│   └── model_card.md                                 # Model card & calibration notice
├── .github/workflows/ci.yml                          # GitHub Actions CI & runtime smoke test
├── .streamlit/config.toml                            # Light theme & 5 MB upload ceiling
├── requirements.txt                                  # Lean Streamlit runtime dependencies
├── requirements-dev.txt                              # Full training/notebook/QA dependencies
├── pyproject.toml                                    # Package metadata & pytest config
├── data/raw/Dataset.csv                              # Untouched raw dataset (9,551 rows)
├── docs/                                             # Brief PDF, project plan & environment.yml
├── notebooks/Task3_Cuisine_Classification.ipynb      # Fully executed analysis notebook
├── reports/                                          # Presentation PPTX, figures & metrics JSON/CSV
└── tests/                                            # Automated ML, CSV, security & AppTest suite
```
