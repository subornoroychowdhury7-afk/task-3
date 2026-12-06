"""Optional Phase 9 extensions: Multi-label One-vs-Rest stretch and guarded PyTorch MLP."""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, hamming_loss, jaccard_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, MultiLabelBinarizer

from cuisine_clf.data import (
    DEFAULT_RAW_DATA_PATH,
    RANDOM_STATE,
    SplitDatasetBundle,
    build_splits_and_targets,
    load_raw_dataset,
)
from cuisine_clf.evaluate import compute_full_test_metrics
from cuisine_clf.features import build_feature_preprocessor


def _parse_cuisine_lists(series: pd.Series) -> list[list[str]]:
    return [
        [part.strip() for part in str(val).split(",") if part.strip()]
        for val in series.tolist()
    ]


def run_multilabel_stretch(
    bundle: SplitDatasetBundle,
    top_k: int = 20,
    selection_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Train and evaluate a MultiLabelBinarizer + OneVsRestClassifier over top individual cuisines."""
    train_lists = _parse_cuisine_lists(bundle.raw_cuisines.iloc[bundle.strict_train_idx])
    test_lists = _parse_cuisine_lists(bundle.raw_cuisines.iloc[bundle.strict_test_idx])

    counts = Counter(item for row in train_lists for item in row)
    frozen_individual = [
        name for name, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
    ]

    mlb = MultiLabelBinarizer(classes=frozen_individual)
    Y_tr = mlb.fit_transform([[c for c in row if c in counts and c in frozen_individual] for row in train_lists])
    Y_te = mlb.transform([[c for c in row if c in frozen_individual] for row in test_lists])

    best_params = (selection_summary or {}).get("selected_best_params", {})
    preprocessor = build_feature_preprocessor(
        feature_set="full",
        include_locality=False,
        scale_numeric=True,
        city_min_frequency=int(best_params.get("features__preprocess__city_ohe__min_frequency", 25)),
        tfidf_analyzer=best_params.get("features__preprocess__name_tfidf__analyzer", "char"),
        tfidf_min_df=int(best_params.get("features__preprocess__name_tfidf__min_df", 2)),
        tfidf_max_features=int(best_params.get("features__preprocess__name_tfidf__max_features", 10000)),
    )

    clf = OneVsRestClassifier(
        LogisticRegression(C=4.0, class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE),
        n_jobs=4,
    )
    pipe = Pipeline([("features", preprocessor), ("clf", clf)])

    t0 = time.perf_counter()
    pipe.fit(bundle.X.iloc[bundle.strict_train_idx], Y_tr)
    fit_sec = time.perf_counter() - t0
    Y_pred = pipe.predict(bundle.X.iloc[bundle.strict_test_idx])

    return {
        "n_labels": len(frozen_individual),
        "frozen_individual_cuisines": frozen_individual,
        "strict_test_rows": int(len(Y_te)),
        "strict_test_rows_with_at_least_one_label": int((Y_te.sum(axis=1) > 0).sum()),
        "micro_f1": round(float(f1_score(Y_te, Y_pred, average="micro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(Y_te, Y_pred, average="macro", zero_division=0)), 4),
        "samples_f1": round(float(f1_score(Y_te, Y_pred, average="samples", zero_division=0)), 4),
        "hamming_loss": round(float(hamming_loss(Y_te, Y_pred)), 4),
        "jaccard_samples": round(float(jaccard_score(Y_te, Y_pred, average="samples", zero_division=0)), 4),
        "jaccard_macro": round(float(jaccard_score(Y_te, Y_pred, average="macro", zero_division=0)), 4),
        "fit_seconds": round(fit_sec, 2),
    }


def run_optional_pytorch_mlp(
    bundle: SplitDatasetBundle,
    selection_summary: dict[str, Any] | None = None,
    max_epochs: int = 20,
    batch_size: int = 128,
) -> dict[str, Any]:
    """Compare a compact PyTorch MLP on identical features/splits; skips cleanly without torch."""
    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset
    except ImportError as exc:
        return {
            "available": False,
            "reason": f"PyTorch not installed in this environment ({exc})",
        }

    torch.manual_seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)

    best_params = (selection_summary or {}).get("selected_best_params", {})
    preprocessor = build_feature_preprocessor(
        feature_set="full",
        include_locality=False,
        scale_numeric=True,
        city_min_frequency=int(best_params.get("features__preprocess__city_ohe__min_frequency", 25)),
        tfidf_analyzer=best_params.get("features__preprocess__name_tfidf__analyzer", "char"),
        tfidf_min_df=int(best_params.get("features__preprocess__name_tfidf__min_df", 2)),
        tfidf_max_features=int(best_params.get("features__preprocess__name_tfidf__max_features", 10000)),
    )

    X_tr_df = bundle.X.iloc[bundle.strict_train_idx].reset_index(drop=True)
    y_tr_series = bundle.y_16.iloc[bundle.strict_train_idx].reset_index(drop=True)
    X_te_df = bundle.X.iloc[bundle.strict_test_idx].reset_index(drop=True)
    y_te_series = bundle.y_16.iloc[bundle.strict_test_idx].reset_index(drop=True)

    le = LabelEncoder()
    y_tr_all = le.fit_transform(y_tr_series)
    y_te_all = le.transform(y_te_series)
    classes = np.asarray(le.classes_)

    class _CuisineMLP(nn.Module):
        def __init__(self, in_dim: int, n_classes: int) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(in_dim, 128),
                nn.ReLU(),
                nn.Dropout(0.35),
                nn.Linear(128, n_classes),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x)

    def _to_dense_tensor(mat: Any) -> torch.Tensor:
        arr = mat.toarray() if hasattr(mat, "toarray") else np.asarray(mat)
        return torch.tensor(arr, dtype=torch.float32)

    def _train_model(X_fit_mat: Any, y_fit_arr: np.ndarray, epochs: int) -> _CuisineMLP:
        # Balanced inverse-frequency class weights matching classical balanced models.
        counts = np.bincount(y_fit_arr, minlength=len(classes)).astype("float32")
        weights = len(y_fit_arr) / (len(classes) * np.maximum(counts, 1.0))
        weight_tensor = torch.tensor(weights, dtype=torch.float32)

        x_t = _to_dense_tensor(X_fit_mat)
        y_t = torch.tensor(y_fit_arr, dtype=torch.long)
        loader = DataLoader(TensorDataset(x_t, y_t), batch_size=batch_size, shuffle=True)

        model = _CuisineMLP(x_t.shape[1], len(classes))
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
        loss_fn = nn.CrossEntropyLoss(weight=weight_tensor)

        model.train()
        for _ in range(epochs):
            for bx, by in loader:
                opt.zero_grad()
                logits = model(bx)
                loss = loss_fn(logits, by)
                loss.backward()
                opt.step()
        return model

    # Pick optimal epoch count on chain-grouped inner Fold 0 validation only.
    itr, ival = bundle.inner_cv_folds[0]
    pre_val = build_feature_preprocessor(
        feature_set="full",
        include_locality=False,
        scale_numeric=True,
        city_min_frequency=int(best_params.get("features__preprocess__city_ohe__min_frequency", 25)),
        tfidf_analyzer=best_params.get("features__preprocess__name_tfidf__analyzer", "char"),
        tfidf_min_df=int(best_params.get("features__preprocess__name_tfidf__min_df", 2)),
        tfidf_max_features=int(best_params.get("features__preprocess__name_tfidf__max_features", 10000)),
    )
    X_inner_tr = pre_val.fit_transform(X_tr_df.iloc[itr])
    X_inner_val = _to_dense_tensor(pre_val.transform(X_tr_df.iloc[ival]))
    y_inner_tr = y_tr_all[itr]
    y_inner_val = y_tr_all[ival]

    # Train one pass up to max_epochs tracking validation macro-F1 at checkpoints.
    counts_in = np.bincount(y_inner_tr, minlength=len(classes)).astype("float32")
    w_in = torch.tensor(len(y_inner_tr) / (len(classes) * np.maximum(counts_in, 1.0)), dtype=torch.float32)
    x_in_t = _to_dense_tensor(X_inner_tr)
    y_in_t = torch.tensor(y_inner_tr, dtype=torch.long)
    loader_in = DataLoader(TensorDataset(x_in_t, y_in_t), batch_size=batch_size, shuffle=True)

    probe = _CuisineMLP(x_in_t.shape[1], len(classes))
    opt_p = torch.optim.AdamW(probe.parameters(), lr=1e-3, weight_decay=1e-3)
    loss_p = nn.CrossEntropyLoss(weight=w_in)

    best_epoch = 8
    best_val_f1 = -1.0
    for ep in range(1, max_epochs + 1):
        probe.train()
        for bx, by in loader_in:
            opt_p.zero_grad()
            loss = loss_p(probe(bx), by)
            loss.backward()
            opt_p.step()
        probe.eval()
        with torch.no_grad():
            val_preds = probe(X_inner_val).argmax(dim=1).numpy()
        val_f1 = float(f1_score(y_inner_val, val_preds, average="macro", zero_division=0))
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = ep

    # Fit final MLP on full strict_train for `best_epoch` epochs and score strict_test once.
    t0 = time.perf_counter()
    X_full_tr = preprocessor.fit_transform(X_tr_df)
    X_full_te = _to_dense_tensor(preprocessor.transform(X_te_df))
    torch.manual_seed(RANDOM_STATE)
    final_mlp = _train_model(X_full_tr, y_tr_all, epochs=best_epoch)
    fit_sec = time.perf_counter() - t0

    final_mlp.eval()
    with torch.no_grad():
        logits_te = final_mlp(X_full_te)
        proba_te = torch.softmax(logits_te, dim=1).numpy()
    pred_idx = np.argmax(proba_te, axis=1)
    y_pred_labels = classes[pred_idx]

    metrics = compute_full_test_metrics(
        y_true=y_te_series,
        y_pred=y_pred_labels,
        y_proba=proba_te,
        classes=classes,
        n_bootstrap=1000,
    )
    return {
        "available": True,
        "torch_version": torch.__version__,
        "architecture": "Linear(in, 128) -> ReLU -> Dropout(0.35) -> Linear(128, 16)",
        "selected_epochs": int(best_epoch),
        "inner_val_macro_f1": round(best_val_f1, 4),
        "fit_seconds": round(fit_sec, 2),
        "strict_test_metrics": metrics,
    }


def run_phase9_optional(
    data_path: str | Path = DEFAULT_RAW_DATA_PATH,
    metrics_dir: str | Path = Path("reports/metrics"),
) -> dict[str, Any]:
    """Execute optional Phase 9 experiments and save standalone JSON without altering core metrics."""
    metrics_path = Path(metrics_dir)
    with (metrics_path / "model_selection_summary.json").open("r", encoding="utf-8") as fh:
        selection_summary = json.load(fh)

    df, _ = load_raw_dataset(data_path)
    bundle = build_splits_and_targets(df)

    multilabel = run_multilabel_stretch(bundle, top_k=20, selection_summary=selection_summary)
    mlp = run_optional_pytorch_mlp(bundle, selection_summary=selection_summary)

    out = {
        "multilabel_top20_ovr": multilabel,
        "pytorch_mlp_comparison": mlp,
    }
    with (metrics_path / "optional_phase9_results.json").open("w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    return out


if __name__ == "__main__":
    print(json.dumps(run_phase9_optional(), indent=2))
