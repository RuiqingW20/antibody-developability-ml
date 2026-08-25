from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DEFAULT_TARGETS = ["HAC", "HIC", "PR_CHO", "PR_Ova", "AC-SINS_pH7.4"]
DEFAULT_PCA_COMPONENTS = [8, 16, 32, 64, 96, 128]
DEFAULT_RIDGE_ALPHAS = [0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]
DEFAULT_FOLD_COLUMN = "hierarchical_cluster_fold"


def _safe_filename(target: str) -> str:
    return (
        target.replace(" ", "_")
        .replace("%", "pct")
        .replace("/", "_")
        .replace("-", "_")
        .replace(".", "_")
    )


def _valid_pca_components(
    requested: Iterable[int], n_samples: int, n_features: int
) -> list[int]:
    max_valid = min(n_samples - 1, n_features)
    valid = [int(n) for n in requested if int(n) <= max_valid]
    return valid or [max(1, min(8, max_valid))]


def load_embedding_matrix(path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = np.load(path, allow_pickle=True)
    ids = data["antibody_id"].astype(str)
    matrix = np.concatenate(
        [data["vh_embedding"], data["vl_embedding"]], axis=1
    ).astype(np.float32, copy=False)
    if not np.isfinite(matrix).all():
        raise ValueError("Embedding matrix contains NaN or infinite values.")
    return ids, matrix


def train_target(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    pca_components: Iterable[int],
    ridge_alphas: Iterable[float],
    n_jobs: int = -1,
) -> GridSearchCV:
    unique_groups = np.unique(groups)
    if len(unique_groups) < 2:
        raise ValueError("At least two hierarchical groups are required for CV.")

    cv = GroupKFold(n_splits=len(unique_groups))
    smallest_train = min(
        len(train_idx) for train_idx, _ in cv.split(X, y, groups=groups)
    )
    valid_pca = _valid_pca_components(
        pca_components, n_samples=smallest_train, n_features=X.shape[1]
    )

    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("pca", PCA(random_state=42)),
            ("ridge", Ridge(solver="lsqr", max_iter=10000)),
        ]
    )

    search = GridSearchCV(
        pipeline,
        param_grid={
            "pca__n_components": valid_pca,
            "ridge__alpha": list(ridge_alphas),
        },
        scoring="neg_mean_absolute_error",
        cv=cv,
        n_jobs=n_jobs,
        refit=True,
        error_score="raise",
    )
    search.fit(X, y, groups=groups)
    return search


def train_and_save(
    data_path: Path,
    embedding_path: Path,
    artifact_dir: Path,
    targets: Iterable[str] = DEFAULT_TARGETS,
    fold_column: str = DEFAULT_FOLD_COLUMN,
    encoder_name: str = "facebook/esm2_t30_150M_UR50D",
    model_version: str = "0.1.0",
    n_jobs: int = -1,
) -> dict:
    df = pd.read_parquet(data_path)
    ids, X = load_embedding_matrix(embedding_path)
    dataframe_ids = df["antibody_id"].astype(str).to_numpy()
    if not np.array_equal(ids, dataframe_ids):
        raise ValueError("Embedding IDs do not match GDPa1 dataframe IDs/order.")

    artifact_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "model_version": model_version,
        "encoder": encoder_name,
        "pooling": "mean_residue_embedding",
        "feature_layout": "concat(VH,VL)",
        "embedding_dim": int(X.shape[1]),
        "fold_column": fold_column,
        "selection_metric": "neg_mean_absolute_error",
        "targets": {},
    }

    for target in targets:
        if target not in df.columns:
            raise KeyError(f"Target not found in dataset: {target}")

        mask = df[target].notna().to_numpy()
        y = df.loc[mask, target].to_numpy(dtype=float)
        groups = df.loc[mask, fold_column].to_numpy()
        search = train_target(
            X[mask],
            y,
            groups,
            pca_components=DEFAULT_PCA_COMPONENTS,
            ridge_alphas=DEFAULT_RIDGE_ALPHAS,
            n_jobs=n_jobs,
        )

        filename = f"{_safe_filename(target)}.joblib"
        joblib.dump(search.best_estimator_, artifact_dir / filename)
        manifest["targets"][target] = {
            "artifact": filename,
            "n_training_samples": int(mask.sum()),
            "pca_components": int(search.best_params_["pca__n_components"]),
            "ridge_alpha": float(search.best_params_["ridge__alpha"]),
            "cv_mae": float(-search.best_score_),
        }
        print(
            f"{target:18s} n={mask.sum():3d} "
            f"PCA={search.best_params_['pca__n_components']:3d} "
            f"alpha={search.best_params_['ridge__alpha']:8g} "
            f"CV_MAE={-search.best_score_:.4f}"
        )

    with (artifact_dir / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest
