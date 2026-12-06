"""Model training, strict grouped CV comparison, tuning, and ablations."""

from __future__ import annotations

import joblib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    top_k_accuracy_score,
)
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline

from cuisine_clf.data import (
    DEFAULT_RAW_DATA_PATH,
    OTHER_CLASS_LABEL,
    RANDOM_STATE,
    SplitDatasetBundle,
    build_splits_and_targets,
    load_raw_dataset,
)
from cuisine_clf.features import FeatureSetMode, build_feature_preprocessor


def build_estimator(
    model_family: str,
    class_weight: str | None = "balanced",
    n_jobs: int = 1,
    random_state: int = RANDOM_STATE,
    **kwargs: Any,
) -> Any:
    """Instantiate one of the candidate classifiers with deterministic seeding."""
    if model_family == "dummy":
        return DummyClassifier(strategy="most_frequent")
    if model_family == "logistic_regression":
        params: dict[str, Any] = {
            "C": 1.0,
            "max_iter": 1000,
            "class_weight": class_weight,
            "random_state": random_state,
        }
        # LogisticRegression in scikit-learn >= 1.8 deprecates n_jobs; ignore n_jobs here.
        kwargs_clean = {k: v for k, v in kwargs.items() if k != "n_jobs"}
        params.update(kwargs_clean)
        return LogisticRegression(**params)
    if model_family == "random_forest":
        rf_weight = "balanced_subsample" if class_weight == "balanced" else class_weight
        params = {
            "n_estimators": 250,
            "max_depth": None,
            "min_samples_leaf": 2,
            "max_features": "sqrt",
            "class_weight": rf_weight,
            "n_jobs": n_jobs,
            "random_state": random_state,
        }
        params.update(kwargs)
        return RandomForestClassifier(**params)
    if model_family == "lightgbm":
        params = {
            "n_estimators": 150,
            "learning_rate": 0.08,
            "num_leaves": 31,
            "colsample_bytree": 0.4,
            "subsample": 0.8,
            "subsample_freq": 1,
            "min_child_samples": 15,
            "class_weight": class_weight,
            "n_jobs": n_jobs,
            "deterministic": True,
            "random_state": random_state,
            "verbose": -1,
        }
        params.update(kwargs)
        return LGBMClassifier(**params)
    raise ValueError(f"Unsupported model_family={model_family!r}")


def build_full_pipeline(
    model_family: str,
    feature_set: FeatureSetMode = "full",
    include_locality: bool = True,
    class_weight: str | None = "balanced",
    city_min_frequency: int = 15,
    country_min_frequency: int = 10,
    tfidf_analyzer: str = "char_wb",
    tfidf_ngram_range: tuple[int, int] = (2, 4),
    tfidf_min_df: int = 3,
    tfidf_max_features: int = 8000,
    clf_n_jobs: int = 1,
    random_state: int = RANDOM_STATE,
    **clf_kwargs: Any,
) -> Pipeline:
    """Combine preprocessing and classifier into a single leak-free Pipeline."""
    preprocessor = build_feature_preprocessor(
        feature_set=feature_set,
        include_locality=include_locality,
        scale_numeric=True,
        city_min_frequency=city_min_frequency,
        country_min_frequency=country_min_frequency,
        tfidf_analyzer=tfidf_analyzer,  # type: ignore[arg-type]
        tfidf_ngram_range=tfidf_ngram_range,
        tfidf_min_df=tfidf_min_df,
        tfidf_max_features=tfidf_max_features,
    )
    clf = build_estimator(
        model_family=model_family,
        class_weight=class_weight,
        n_jobs=clf_n_jobs,
        random_state=random_state,
        **clf_kwargs,
    )
    return Pipeline([("features", preprocessor), ("clf", clf)])


def _score_predictions(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None,
    classes: np.ndarray | None,
    other_label: str = OTHER_CLASS_LABEL,
) -> dict[str, float]:
    """Compute core classification metrics both with and without the 'Other' bucket."""
    y_true_arr = np.asarray(y_true)
    metrics: dict[str, float] = {
        "accuracy": float(accuracy_score(y_true_arr, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true_arr, y_pred)),
        "macro_precision": float(precision_score(y_true_arr, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true_arr, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true_arr, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true_arr, y_pred, average="weighted", zero_division=0)),
    }
    if y_proba is not None and classes is not None and len(classes) >= 3:
        metrics["top_3_accuracy"] = float(
            top_k_accuracy_score(y_true_arr, y_proba, k=3, labels=classes)
        )
    else:
        metrics["top_3_accuracy"] = np.nan

    named_mask = y_true_arr != other_label
    if np.any(named_mask):
        named_labels = sorted(set(y_true_arr[named_mask]))
        metrics["accuracy_without_other"] = float(
            accuracy_score(y_true_arr[named_mask], y_pred[named_mask])
        )
        metrics["macro_f1_without_other"] = float(
            f1_score(
                y_true_arr[named_mask],
                y_pred[named_mask],
                labels=named_labels,
                average="macro",
                zero_division=0,
            )
        )
    return metrics


def _fit_eval_single_fold(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    itr: np.ndarray,
    ival: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, float]:
    """Fit and score a cloned pipeline on one CV fold (helper for parallel CV)."""
    est = clone(pipeline)
    t0 = time.perf_counter()
    est.fit(X_train.iloc[itr], y_train.iloc[itr])
    fit_dt = time.perf_counter() - t0
    preds = est.predict(X_train.iloc[ival])
    proba = est.predict_proba(X_train.iloc[ival]) if hasattr(est, "predict_proba") else None
    est_classes = getattr(est, "classes_", None)
    return ival, preds, proba, est_classes, fit_dt


def evaluate_on_grouped_cv(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv_folds: list[tuple[np.ndarray, np.ndarray]],
    n_jobs_folds: int = 5,
) -> dict[str, Any]:
    """Evaluate an estimator pipeline across fixed grouped CV folds without leakage."""
    # Force inner tree estimator to single-thread when folds run in parallel to avoid contention.
    pipe_run = clone(pipeline)
    if n_jobs_folds != 1 and "clf__n_jobs" in pipe_run.get_params():
        clf_step = pipe_run.named_steps.get("clf")
        if not isinstance(clf_step, LogisticRegression):
            pipe_run.set_params(clf__n_jobs=1)

    fold_outputs = joblib.Parallel(n_jobs=min(n_jobs_folds, len(cv_folds)))(
        joblib.delayed(_fit_eval_single_fold)(pipe_run, X_train, y_train, itr, ival)
        for itr, ival in cv_folds
    )

    fold_metrics: list[dict[str, float]] = []
    oof_pred = np.empty(len(X_train), dtype=object)
    classes_ref: np.ndarray | None = None
    oof_proba: np.ndarray | None = None
    total_fit_time = 0.0

    for ival, preds, proba, est_classes, fit_dt in fold_outputs:
        total_fit_time += float(fit_dt)
        oof_pred[ival] = preds

        if proba is not None and est_classes is not None:
            est_classes_arr = np.asarray(est_classes)
            if classes_ref is None:
                classes_ref = est_classes_arr
                oof_proba = np.zeros((len(X_train), len(classes_ref)), dtype="float64")
            col_order = [int(np.where(est_classes_arr == c)[0][0]) for c in classes_ref]
            aligned_proba = proba[:, col_order]
            oof_proba[ival] = aligned_proba
            fm = _score_predictions(y_train.iloc[ival], preds, aligned_proba, classes_ref)
        else:
            fm = _score_predictions(y_train.iloc[ival], preds, None, None)
        fold_metrics.append(fm)

    fold_df = pd.DataFrame(fold_metrics)
    oof_summary = _score_predictions(y_train, oof_pred, oof_proba, classes_ref)

    return {
        "cv_macro_f1_mean": round(float(fold_df["macro_f1"].mean()), 4),
        "cv_macro_f1_std": round(float(fold_df["macro_f1"].std(ddof=1)), 4),
        "cv_accuracy_mean": round(float(fold_df["accuracy"].mean()), 4),
        "cv_accuracy_std": round(float(fold_df["accuracy"].std(ddof=1)), 4),
        "cv_balanced_acc_mean": round(float(fold_df["balanced_accuracy"].mean()), 4),
        "cv_weighted_f1_mean": round(float(fold_df["weighted_f1"].mean()), 4),
        "cv_top3_acc_mean": round(float(fold_df["top_3_accuracy"].mean()), 4),
        "oof_macro_f1_without_other": round(oof_summary["macro_f1_without_other"], 4),
        "oof_accuracy_without_other": round(oof_summary["accuracy_without_other"], 4),
        "total_fit_seconds": round(total_fit_time, 2),
    }


def run_baseline_and_weighting_comparison(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv_folds: list[tuple[np.ndarray, np.ndarray]],
) -> pd.DataFrame:
    """Compare majority baseline and weighted vs. unweighted candidate families on grouped CV."""
    specs = [
        ("Dummy (Most Frequent)", "dummy", None),
        ("Logistic Regression (Unweighted)", "logistic_regression", None),
        ("Logistic Regression (Balanced)", "logistic_regression", "balanced"),
        ("Random Forest (Unweighted)", "random_forest", None),
        ("Random Forest (Balanced Subsample)", "random_forest", "balanced"),
        ("LightGBM (Unweighted)", "lightgbm", None),
        ("LightGBM (Balanced)", "lightgbm", "balanced"),
    ]
    rows: list[dict[str, Any]] = []
    for label, family, weight in specs:
        extra_kwargs: dict[str, Any] = {}
        if family == "lightgbm":
            # Keep baseline LightGBM crisp on CPU while preserving all 16-class gradient trees.
            extra_kwargs = {"n_estimators": 120, "colsample_bytree": 0.4}
        pipe = build_full_pipeline(
            model_family=family,
            feature_set="full",
            include_locality=True,
            class_weight=weight,
            clf_n_jobs=1,
            **extra_kwargs,
        )
        res = evaluate_on_grouped_cv(pipe, X_train, y_train, cv_folds, n_jobs_folds=5)
        rows.append(
            {
                "model": label,
                "model_family": family,
                "class_weight": str(weight),
                **res,
            }
        )
    return pd.DataFrame(rows).sort_values("cv_macro_f1_mean", ascending=False).reset_index(drop=True)


def run_locality_ablation(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv_folds: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[pd.DataFrame, bool]:
    """Determine via strict grouped CV whether Locality frequency encoding improves Macro-F1."""
    rows: list[dict[str, Any]] = []
    for feature_set in ("structured_location", "full"):
        for family in ("logistic_regression", "random_forest"):
            for include_loc in (False, True):
                pipe = build_full_pipeline(
                    model_family=family,
                    feature_set=feature_set,  # type: ignore[arg-type]
                    include_locality=include_loc,
                    class_weight="balanced",
                    clf_n_jobs=-1 if family == "random_forest" else 1,
                )
                res = evaluate_on_grouped_cv(pipe, X_train, y_train, cv_folds)
                rows.append(
                    {
                        "feature_set": feature_set,
                        "model_family": family,
                        "include_locality": include_loc,
                        **res,
                    }
                )
    df_ablation = pd.DataFrame(rows)
    full_scores = df_ablation.loc[df_ablation["feature_set"] == "full"]
    mean_with = float(full_scores.loc[full_scores["include_locality"], "cv_macro_f1_mean"].mean())
    mean_without = float(full_scores.loc[~full_scores["include_locality"], "cv_macro_f1_mean"].mean())
    # Keep Locality only if it helps (or matches without hurting) on the full pipeline.
    use_locality = mean_with >= mean_without
    return df_ablation, use_locality


def tune_candidate_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv_folds: list[tuple[np.ndarray, np.ndarray]],
    include_locality: bool,
    n_jobs_cv: int = 5,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run RandomizedSearchCV for LR, Random Forest, and LightGBM on strict grouped CV."""
    search_specs: list[tuple[str, int, Pipeline, dict[str, list[Any]]]] = [
        (
            "logistic_regression",
            10,
            build_full_pipeline(
                model_family="logistic_regression",
                feature_set="full",
                include_locality=include_locality,
                clf_n_jobs=1,
            ),
            {
                "clf__C": [1.0, 2.0, 4.0, 8.0],
                "clf__class_weight": ["balanced"],
                "features__preprocess__name_tfidf__analyzer": ["char", "char_wb"],
                "features__preprocess__name_tfidf__min_df": [2, 3, 5],
                "features__preprocess__name_tfidf__max_features": [6000, 10000, 15000],
                "features__preprocess__city_ohe__min_frequency": [10, 15, 25],
            },
        ),
        (
            "random_forest",
            6,
            build_full_pipeline(
                model_family="random_forest",
                feature_set="full",
                include_locality=include_locality,
                clf_n_jobs=1,
            ),
            {
                "clf__n_estimators": [200],
                "clf__max_depth": [None, 50],
                "clf__min_samples_leaf": [1, 2, 4],
                "clf__max_features": ["sqrt", 0.03],
                "clf__class_weight": ["balanced_subsample"],
                "features__preprocess__name_tfidf__max_features": [5000, 8000],
            },
        ),
        (
            "lightgbm",
            4,
            build_full_pipeline(
                model_family="lightgbm",
                feature_set="full",
                include_locality=include_locality,
                clf_n_jobs=1,
            ),
            {
                "clf__n_estimators": [120],
                "clf__learning_rate": [0.05, 0.08],
                "clf__num_leaves": [15, 31],
                "clf__colsample_bytree": [0.3, 0.5],
                "clf__min_child_samples": [10, 20],
                "clf__class_weight": ["balanced"],
                "features__preprocess__name_tfidf__max_features": [5000, 8000],
            },
        ),
    ]

    all_rows: list[dict[str, Any]] = []
    best_by_family: dict[str, dict[str, Any]] = {}

    for family, n_iter, pipe, param_dist in search_specs:
        t0 = time.perf_counter()
        search = RandomizedSearchCV(
            estimator=pipe,
            param_distributions=param_dist,
            n_iter=n_iter,
            scoring={
                "macro_f1": "f1_macro",
                "accuracy": "accuracy",
                "balanced_accuracy": "balanced_accuracy",
            },
            refit="macro_f1",
            cv=cv_folds,
            n_jobs=n_jobs_cv,
            random_state=random_state,
            return_train_score=False,
        )
        search.fit(X_train, y_train)
        elapsed = time.perf_counter() - t0

        cv_res = pd.DataFrame(search.cv_results_)
        # Re-evaluate the best pipeline with the shared grouped CV evaluator so every
        # table (selection summary, feature ablation, sensitivity) uses identical scoring.
        best_oof = evaluate_on_grouped_cv(
            search.best_estimator_, X_train, y_train, cv_folds, n_jobs_folds=5
        )

        best_by_family[family] = {
            "model_family": family,
            "best_params": {k: v for k, v in search.best_params_.items()},
            "cv_macro_f1_mean": best_oof["cv_macro_f1_mean"],
            "cv_macro_f1_std": best_oof["cv_macro_f1_std"],
            "cv_accuracy_mean": best_oof["cv_accuracy_mean"],
            "cv_balanced_acc_mean": best_oof["cv_balanced_acc_mean"],
            "oof_macro_f1_without_other": best_oof["oof_macro_f1_without_other"],
            "oof_accuracy_without_other": best_oof["oof_accuracy_without_other"],
            "search_seconds": round(elapsed, 2),
        }

        for row_idx in range(len(cv_res)):
            all_rows.append(
                {
                    "model_family": family,
                    "rank": int(cv_res.loc[row_idx, "rank_test_macro_f1"]),
                    "mean_macro_f1": round(float(cv_res.loc[row_idx, "mean_test_macro_f1"]), 4),
                    "std_macro_f1": round(float(cv_res.loc[row_idx, "std_test_macro_f1"]), 4),
                    "mean_accuracy": round(float(cv_res.loc[row_idx, "mean_test_accuracy"]), 4),
                    "mean_balanced_acc": round(float(cv_res.loc[row_idx, "mean_test_balanced_accuracy"]), 4),
                    "params_json": json.dumps(cv_res.loc[row_idx, "params"], sort_keys=True),
                }
            )

    # Select winning model by CV Macro-F1; prefer simpler model on near-ties (<= 0.003).
    simplicity_rank = {"logistic_regression": 0, "random_forest": 1, "lightgbm": 2}
    top_f1 = max(item["cv_macro_f1_mean"] for item in best_by_family.values())
    near_top = [
        item for item in best_by_family.values() if (top_f1 - item["cv_macro_f1_mean"]) <= 0.003
    ]
    winner = min(
        near_top,
        key=lambda item: (simplicity_rank[item["model_family"]], -item["cv_macro_f1_mean"]),
    )

    selection_summary = {
        "include_locality": include_locality,
        "selection_rule": "Highest strict-CV macro-F1; prefer simpler model if within 0.003",
        "selected_model_family": winner["model_family"],
        "selected_best_params": winner["best_params"],
        "selected_cv_macro_f1": winner["cv_macro_f1_mean"],
        "selected_cv_accuracy": winner["cv_accuracy_mean"],
        "candidates": best_by_family,
    }
    tuning_df = (
        pd.DataFrame(all_rows)
        .sort_values(["mean_macro_f1", "model_family"], ascending=[False, True])
        .reset_index(drop=True)
    )
    return tuning_df, selection_summary


def build_pipeline_from_selection(
    selection_summary: dict[str, Any],
    model_family: str | None = None,
    feature_set: FeatureSetMode = "full",
    clf_n_jobs: int = 1,
) -> Pipeline:
    """Reconstruct an unfitted Pipeline from saved selection_summary hyperparameters."""
    fam = model_family or str(selection_summary["selected_model_family"])
    if model_family is None:
        raw_params = dict(selection_summary["selected_best_params"])
    else:
        raw_params = dict(selection_summary["candidates"][fam]["best_params"])

    include_locality = bool(selection_summary.get("include_locality", True))
    pipe = build_full_pipeline(
        model_family=fam,
        feature_set=feature_set,
        include_locality=include_locality,
        clf_n_jobs=clf_n_jobs,
    )

    # Only apply preprocessor parameters applicable to the requested feature_set.
    valid_params = pipe.get_params()
    applicable = {k: v for k, v in raw_params.items() if k in valid_params}
    pipe.set_params(**applicable)
    return pipe


def run_feature_ablation(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv_folds: list[tuple[np.ndarray, np.ndarray]],
    selection_summary: dict[str, Any],
) -> pd.DataFrame:
    """Measure incremental value of structured, location, and Restaurant Name TF-IDF features."""
    rows: list[dict[str, Any]] = []
    selected_fam = str(selection_summary["selected_model_family"])
    families_to_test = [selected_fam] if selected_fam == "random_forest" else [selected_fam, "random_forest"]

    for fam in families_to_test:
        for feature_set in ("structured", "structured_location", "full"):
            pipe = build_pipeline_from_selection(
                selection_summary=selection_summary,
                model_family=fam,
                feature_set=feature_set,  # type: ignore[arg-type]
                clf_n_jobs=-1 if fam == "random_forest" else 1,
            )
            res = evaluate_on_grouped_cv(pipe, X_train, y_train, cv_folds)
            rows.append(
                {
                    "model_family": fam,
                    "feature_set": feature_set,
                    **res,
                }
            )
    return pd.DataFrame(rows)


def run_vocab_sensitivity(
    bundle: SplitDatasetBundle,
    selection_summary: dict[str, Any],
) -> pd.DataFrame:
    """Compare strict-CV performance across frozen Top-10, Top-15, and Top-20 vocabularies."""
    X_train = bundle.X.iloc[bundle.strict_train_idx].reset_index(drop=True)
    targets = {
        10: bundle.y_11.iloc[bundle.strict_train_idx].reset_index(drop=True),
        15: bundle.y_16.iloc[bundle.strict_train_idx].reset_index(drop=True),
        20: bundle.y_21.iloc[bundle.strict_train_idx].reset_index(drop=True),
    }

    rows: list[dict[str, Any]] = []
    for k, y_k in targets.items():
        pipe = build_pipeline_from_selection(selection_summary=selection_summary, feature_set="full")
        res = evaluate_on_grouped_cv(pipe, X_train, y_k, bundle.inner_cv_folds)
        rows.append(
            {
                "top_k_cuisines": k,
                "total_classes_including_other": k + 1,
                **res,
            }
        )
    return pd.DataFrame(rows)


def run_phase4_experiments(
    data_path: str | Path = DEFAULT_RAW_DATA_PATH,
    metrics_dir: str | Path = Path("reports/metrics"),
) -> dict[str, Any]:
    """Run all Phase 4 CV baselines, tuning, ablations, and sensitivity checks."""
    metrics_path = Path(metrics_dir)
    metrics_path.mkdir(parents=True, exist_ok=True)

    df, _ = load_raw_dataset(data_path)
    bundle = build_splits_and_targets(df)
    X_train = bundle.X.iloc[bundle.strict_train_idx].reset_index(drop=True)
    y_train = bundle.y_16.iloc[bundle.strict_train_idx].reset_index(drop=True)

    cv_comparison_df = run_baseline_and_weighting_comparison(
        X_train, y_train, bundle.inner_cv_folds
    )
    cv_comparison_df.to_csv(metrics_path / "cv_model_comparison.csv", index=False)

    locality_df, use_locality = run_locality_ablation(X_train, y_train, bundle.inner_cv_folds)
    locality_df.to_csv(metrics_path / "cv_locality_ablation.csv", index=False)

    tuning_df, selection_summary = tune_candidate_models(
        X_train, y_train, bundle.inner_cv_folds, include_locality=use_locality
    )
    tuning_df.to_csv(metrics_path / "cv_tuning_results.csv", index=False)
    with (metrics_path / "model_selection_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(selection_summary, fh, indent=2)

    feature_ablation_df = run_feature_ablation(
        X_train, y_train, bundle.inner_cv_folds, selection_summary
    )
    feature_ablation_df.to_csv(metrics_path / "cv_feature_ablation.csv", index=False)

    sensitivity_df = run_vocab_sensitivity(bundle, selection_summary)
    sensitivity_df.to_csv(metrics_path / "cv_vocab_sensitivity.csv", index=False)

    return {
        "selection_summary": selection_summary,
        "cv_comparison": cv_comparison_df.to_dict(orient="records"),
        "locality_ablation": locality_df.to_dict(orient="records"),
        "feature_ablation": feature_ablation_df.to_dict(orient="records"),
        "vocab_sensitivity": sensitivity_df.to_dict(orient="records"),
    }


if __name__ == "__main__":
    t_start = time.perf_counter()
    results = run_phase4_experiments()
    elapsed = time.perf_counter() - t_start
    print(f"Phase 4 completed in {elapsed:.1f}s")
    print(json.dumps(results["selection_summary"], indent=2))
