# Restaurant Cuisine Classification — Cognifyz Technologies ML Internship (Task 3)

A reproducible, leakage-protected machine learning project that classifies restaurants by their primary cuisine using directory metadata and restaurant names (`data/raw/Dataset.csv`), accompanied by a per-cuisine error analysis, quantified bias diagnostics, packaged inference pipeline, and non-technical presentation deck.

---

## Key Results Summary

All metrics below are computed directly by `src/cuisine_clf/` and persisted under `reports/metrics/`. **Macro-F1** is our headline metric because raw accuracy hides minority-class collapse under a 31.36% `North Indian` majority skew.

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

---

## Core Design Decisions

1. **Unlabelled rows (`Cuisines = NaN`):** Excluded the `9` unlabelled US rows from training, cross-validation, and testing (`9,542` labelled rows retained). Never imputed ground-truth labels.
2. **Target definition:** First-listed cuisine from `Cuisines`. Derived the Top-15 cuisines once from `strict_train`, froze the vocabulary, and mapped all remaining tail cuisines to `"Other"` (`16` classes total), reusing this identical label space across CV, Strict test, and Standard split. Sensitivity checks also cover Top-10 (`11` classes) and Top-20 (`21` classes).
3. **Leakage-safe splitting:** Held out Fold 0 (`1,908` rows) via `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` grouped by normalised `Restaurant Name` with trailing `" - branch"` and `"(branch)"` suffixes removed (`build_chain_group_key`, never used as a feature). All inner CV tuning (`StratifiedGroupKFold`) ran exclusively on `strict_train`.
4. **Disguised missingness & preprocessing:** Converted `Latitude = 0` / `Longitude = 0`, `Aggregate rating = 0` (`"Not rated"` 1-to-1), and `Average Cost for two <= 0` into `NaN` + binary indicator flags; normalised cost relative to training per-country medians + `log1p`; applied `log1p` to `Votes`; dropped 8 redundant/identifier/corrupted columns; and built character n-grams `(2, 4)` over raw `Restaurant Name` inside a single picklable `Pipeline`.

---

## Notable Findings & Limitations

- **Name text carries the primary signal:** Shuffling `Restaurant Name` drops Strict Test Macro-F1 by `0.3728`, far ahead of `Price & Country-Rel Cost` (`0.1150`) and `Location` (`0.0954`).
- **Easiest vs. hardest cuisines:** Self-describing venues (`Bakery` `0.7605`, `Ice Cream` `0.7576`, `Pizza` `0.7568`, `Cafe` `0.7016`) perform strongly; small or overlapping categories (`Desserts` `0.0800`, `Italian` `0.2338`, `Mughlai` `0.2586`) struggle (`37%` of `Desserts` test rows are predicted as `Bakery`; `44%` of `Mughlai` as `North Indian`).
- **Multi-cuisine label ambiguity:** Single-cuisine restaurants (`n=716`) score `0.6592` accuracy (`0.5616` Macro-F1), whereas multi-cuisine restaurants (`n=1,192`) drop to `0.4723` accuracy — yet `72.82%` of multi-cuisine predictions match *any* cuisine listed on that restaurant's menu string (`70.23%` overall).
- **Geographic skew (`90.59%` India):** Non-India test rows (`n=184`, only 9 classes present) achieve `0.5761` raw accuracy but collapse to **`0.2347` Macro-F1** (vs. `0.4577` inside India).

---

## How to Run

### 1. Local Virtual Environment (`venv`)
```powershell
git clone https://github.com/subornoroychowdhury7-afk/task-3.git
cd task-3
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
pip install --no-deps -e .

# Run full test suite
pytest -v

# Run top-3 predictions on 5 hand-crafted restaurants
python -m cuisine_clf.predict --demo

# Execute notebook top-to-bottom
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1200 notebooks/Task3_Cuisine_Classification.ipynb
```

### 2. Anaconda / Conda
```bash
conda env create -f environment.yml
conda activate cuisine-clf
pip install --no-deps -e .
pytest -v
```

### 3. Google Colab
Open `notebooks/Task3_Cuisine_Classification.ipynb` in Google Colab. Cell 1 automatically detects Colab, clones the repository, installs `requirements.txt`, and installs the local `cuisine_clf` package (with a `files.upload()` fallback if `data/raw/Dataset.csv` is absent).

---

## Repository Structure

```text
task-3/
├── README.md
├── pyproject.toml
├── requirements.txt
├── environment.yml
├── data/raw/Dataset.csv                              # Untouched raw dataset (9,551 rows)
├── docs/
│   ├── Machine_Learning.pdf                          # Cognifyz internship brief (Task 3 on p. 8)
│   └── PROJECT_PLAN.md                               # Phase schedule and design log
├── models/
│   ├── cuisine_classifier.joblib                     # Packaged strict-train Pipeline
│   └── model_card.md                                 # Fingerprint, library versions, metrics
├── notebooks/
│   └── Task3_Cuisine_Classification.ipynb            # Fully executed notebook (Steps a-e + demo)
├── reports/
│   ├── Cuisine_Classification_Presentation.pptx      # Non-technical 16:9 slide deck + appendix
│   ├── LINKEDIN_POST.md                              # Draft LinkedIn caption & 60-90s video script
│   ├── figures/                                      # Colour-blind-safe PNGs (>= 200 DPI)
│   └── metrics/                                      # Verified JSON/CSV artifacts
├── src/cuisine_clf/
│   ├── data.py                                       # Audit, chain group key, frozen vocabularies, splits
│   ├── features.py                                   # Custom sklearn transformers & ColumnTransformer
│   ├── modeling.py                                   # Baselines, grouped CV tuning, ablations
│   ├── evaluate.py                                   # Test scoring, bootstrap CIs, slices, interpretability
│   └── predict.py                                    # Packaging, model card, top-3 inference API/CLI
└── tests/                                            # pytest suite (splits, transformers, packaging, QA)
```
