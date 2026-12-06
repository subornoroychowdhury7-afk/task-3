# Project Plan — Task 3: Restaurant Cuisine Classification

**Internship Program:** Cognifyz Technologies — Machine Learning (Task 3)  
**Repository:** `https://github.com/subornoroychowdhury7-afk/task-3`  
**Random Seed:** `42`

## Key Design Decisions

1. **Unlabelled rows:** Exclude rows where `Cuisines` is missing (`NaN`, expected 9 US rows) from training, cross-validation, and testing. Never impute or invent labels.
2. **Target definition:** First-listed cuisine from `Cuisines`. Derive the top-15 most frequent first-listed cuisines (plus top-10 and top-20 sensitivity sets) once from the strict-protocol training split, freeze the vocabulary, and map all other cuisines to `"Other"` (16 total classes). Reuse the frozen vocabulary identically across CV folds, the strict test set, and the standard split.
3. **Splits & Leakage Protection:**
   - **Strict split (headline):** `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` holding out Fold 0 (~20%) grouped by a normalised `Restaurant Name` chain key (lowercased, trailing `" - branch"` and `"(branch)"` suffixes removed, punctuation stripped, whitespace collapsed). Use this group key solely for splitting, never as a model feature.
   - **Standard split (comparison):** Stratified random 80/20 split (`random_state=42`).
   - All tuning and model selection occur exclusively on strict training CV; test sets are evaluated once at the end.
4. **Preprocessing & Feature Engineering:** Convert disguised zeros in coordinates, rating, and cost into `NaN` plus missingness flags; normalise cost by training per-country medians and apply `log1p`; apply `log1p` to `Votes`; one-hot encode `Country Code` and grouped rare `City`; evaluate `Locality` frequency encoding vs. dropping via strict-CV ablation; extract TF-IDF character n-grams `(2, 4)` from raw `Restaurant Name`; drop identifier, redundant, constant, corrupted, and near-empty columns.
5. **Models & Selection:** Compare `DummyClassifier`, `LogisticRegression`, `RandomForestClassifier`, and `LGBMClassifier` with and without class weighting, tuned via `RandomizedSearchCV` on strict grouped CV using **Macro-F1** (headline metric).
6. **Optional Extensions (Phase 9):** PyTorch MLP comparison and multi-label (`OneVsRestClassifier`) stretch run only after Phase 8 QA passes; core deliverables do not depend on them.

## Phase Schedule & Estimated Effort

| Phase | Scope & Deliverables | Est. Effort |
| :--- | :--- | :--- |
| Phase 0 | Repo init (`main`), raw data/PDF copy, `.venv`, pinned `requirements.txt` & `environment.yml`, scaffold | ~30 min |
| Phase 1 | Data audit module (`data.py`), reproduce dataset profile, EDA figures & `audit_summary.json` | ~45 min |
| Phase 2 | Target construction (frozen vocabularies), chain group key, strict & standard splits + assertions | ~30 min |
| Phase 3 | Custom sklearn transformers (`features.py`), pipeline assembly, unit tests | ~45 min |
| Phase 4 | Baselines, candidate tuning, class-weighting check, feature & locality ablations, sensitivity check | ~60 min |
| Phase 5 | Final once-only test evaluation, bootstrap CIs, slice/bias diagnostics, interpretability, executed notebook | ~45 min |
| Phase 6 | Save `cuisine_classifier.joblib`, `model_card.md`, `predict.py` top-3 inference & demos | ~30 min |
| Phase 7 | Build non-technical 16:9 `.pptx` from `reports/metrics/` + render and visually inspect every slide | ~45 min |
| Phase 8 | `README.md`, optional `LINKEDIN_POST.md`, metric-consistency checker, full `pytest` & notebook determinism QA | ~45 min |
| Phase 9 (Optional) | Guarded PyTorch MLP comparison & multi-label (`OneVsRest`) stretch after Phase 8 QA passes | ~30 min |
