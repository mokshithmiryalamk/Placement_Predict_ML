"""Minimal model-export adapter reproducing the original LightGBM classifier."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import joblib
import lightgbm
import numpy as np
import pandas as pd
import sklearn
from lightgbm import LGBMClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "src" / "data" / "raw_placement_data.csv"
ARTIFACTS_DIR = ROOT / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "lgbm_placement_model.joblib"
METADATA_PATH = ARTIFACTS_DIR / "model_metadata.json"

FEATURES = [
    "branch",
    "college_tier",
    "cgpa",
    "backlogs",
    "coding_skill_score",
    "communication_skill_score",
    "internships_count",
    "projects_count",
]
TARGET = "placement_status"
MODEL_VERSION = "LightGBM_Classifier_v1"
SCHEMA_VERSION = "1.0.0"


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest for a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def get_git_commit(root: Path) -> str:
    """Return current git HEAD SHA or 'unknown'."""
    try:
        return subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def load_and_preprocess(data_path: Path = DATA_PATH):
    """Reproduce exact preprocessing from src/models/xgb_lgbm.py."""
    df = pd.read_csv(data_path)
    df.columns = df.columns.str.strip()
    df = df[FEATURES + [TARGET]].dropna()

    if not pd.api.types.is_numeric_dtype(df["college_tier"]):
        df["college_tier"] = (
            df["college_tier"].astype(str).str.extract(r"(\d+)").astype(float)
        )

    branch_categories = sorted(df["branch"].astype(str).unique().tolist())
    X = pd.get_dummies(df[FEATURES], columns=["branch"], dtype=float)

    y_raw = df[TARGET]
    if not pd.api.types.is_numeric_dtype(y_raw):
        labels = sorted(y_raw.astype(str).unique())
        if len(labels) != 2:
            raise ValueError("placement_status must be binary")
        target_mapping = {labels[0]: 0, labels[1]: 1}
        y = y_raw.astype(str).map(target_mapping)
    else:
        target_mapping = {"0": 0, "1": 1}
        y = y_raw

    return X, y, branch_categories, target_mapping


def export_model() -> dict:
    """Train the exact LightGBM model, verify parity, and serialize artifacts."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    X_df, y_df, branch_categories, target_mapping = load_and_preprocess(DATA_PATH)
    encoded_feature_order = list(X_df.columns)

    Xtr, Xte, ytr, yte = train_test_split(
        X_df, y_df, test_size=0.2, stratify=y_df, random_state=42
    )

    Xtr_np = np.ascontiguousarray(Xtr.values, dtype=np.float64)
    ytr_np = np.ascontiguousarray(ytr.values, dtype=np.float64).ravel()
    Xte_np = np.ascontiguousarray(Xte.values, dtype=np.float64)
    yte_np = np.ascontiguousarray(yte.values, dtype=np.int64).ravel()

    hyperparams = {
        "n_estimators": 200,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "random_state": 42,
        "verbosity": -1,
        "force_col_wise": True,
        "n_jobs": 1,
    }
    lgb = LGBMClassifier(**hyperparams)
    lgb.fit(Xtr_np, ytr_np)

    preds = lgb.predict(Xte_np)
    probs = lgb.predict_proba(Xte_np)

    # Verify serialization round-trip parity
    joblib.dump(lgb, MODEL_PATH, compress=3)
    loaded_lgb = joblib.load(MODEL_PATH)
    loaded_preds = loaded_lgb.predict(Xte_np)
    loaded_probs = loaded_lgb.predict_proba(Xte_np)

    preds_exact = bool(np.array_equal(preds, loaded_preds))
    probs_max_diff = float(np.max(np.abs(probs - loaded_probs)))
    if not preds_exact or probs_max_diff > 1e-12:
        raise RuntimeError(
            f"Serialization parity check failed: preds_exact={preds_exact}, "
            f"probs_max_diff={probs_max_diff}"
        )

    pos_class_idx = int(list(lgb.classes_).index(1))
    majority_baseline = float(max(np.mean(yte_np == 1), np.mean(yte_np == 0)))

    metrics = {
        "held_out_accuracy": round(float(accuracy_score(yte_np, preds)), 6),
        "held_out_precision": round(float(precision_score(yte_np, preds, zero_division=0)), 6),
        "held_out_recall": round(float(recall_score(yte_np, preds, zero_division=0)), 6),
        "held_out_f1": round(float(f1_score(yte_np, preds, zero_division=0)), 6),
        "held_out_roc_auc": round(float(roc_auc_score(yte_np, probs[:, pos_class_idx])), 6),
        "held_out_majority_baseline_accuracy": round(majority_baseline, 6),
        "train_samples": int(len(Xtr_np)),
        "test_samples": int(len(Xte_np)),
    }

    metadata = {
        "model_version": MODEL_VERSION,
        "schema_version": SCHEMA_VERSION,
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": get_git_commit(ROOT),
        "dataset_path": "src/data/raw_placement_data.csv",
        "dataset_sha256": sha256_file(DATA_PATH),
        "input_features": FEATURES,
        "encoded_feature_order": encoded_feature_order,
        "branch_categories": branch_categories,
        "college_tier_range": [1, 3],
        "target_column": TARGET,
        "target_mapping": target_mapping,
        "model_classes": [int(c) for c in lgb.classes_],
        "positive_class_index": pos_class_idx,
        "hyperparameters": hyperparams,
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "lightgbm": lightgbm.__version__,
            "joblib": joblib.__version__,
        },
        "evaluation_metrics": metrics,
        "serialization_parity": {
            "predictions_exact_match": preds_exact,
            "probabilities_max_abs_diff": probs_max_diff,
        },
        "artifact_filename": MODEL_PATH.name,
        "artifact_size_bytes": MODEL_PATH.stat().st_size,
        "artifact_sha256": sha256_file(MODEL_PATH),
    }

    with METADATA_PATH.open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)

    return metadata


if __name__ == "__main__":
    meta = export_model()
    print(json.dumps(meta, indent=2))
