"""Model artifact loading, feature encoding, and LightGBM inference."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from src.api.schemas import PredictionRequest

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = ROOT / "artifacts" / "lgbm_placement_model.joblib"
DEFAULT_METADATA_PATH = ROOT / "artifacts" / "model_metadata.json"

NUMERIC_FEATURE_FIELDS = {
    "college_tier",
    "cgpa",
    "backlogs",
    "coding_skill_score",
    "communication_skill_score",
    "internships_count",
    "projects_count",
}


class ModelNotReadyError(RuntimeError):
    """Raised when inference is requested before a valid model is loaded."""


class PlacementPredictor:
    """Loads trusted LightGBM artifacts and performs stateless predictions."""

    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL_PATH,
        metadata_path: Path = DEFAULT_METADATA_PATH,
    ) -> None:
        self.model_path = model_path
        self.metadata_path = metadata_path
        self.model: Any = None
        self.metadata: dict[str, Any] = {}
        self.encoded_feature_order: list[str] = []
        self.class_to_index: dict[int, int] = {}
        self.model_version: str | None = None
        self.schema_version: str = "1.0.0"

    @property
    def is_ready(self) -> bool:
        """Return True only when both model and metadata are validly loaded."""
        return (
            self.model is not None
            and bool(self.encoded_feature_order)
            and 0 in self.class_to_index
            and 1 in self.class_to_index
        )

    def load(self) -> None:
        """Load serialized model and metadata from trusted repository paths."""
        if not self.model_path.exists() or not self.metadata_path.exists():
            self.reset()
            return

        try:
            with self.metadata_path.open("r", encoding="utf-8") as fh:
                metadata = json.load(fh)
            model = joblib.load(self.model_path)

            encoded_order = list(metadata["encoded_feature_order"])
            if hasattr(model, "n_features_in_") and len(encoded_order) != int(
                model.n_features_in_
            ):
                raise ValueError(
                    "Metadata encoded_feature_order length does not match model features."
                )
            classes = [int(c) for c in model.classes_]
            class_to_index = {cls_val: idx for idx, cls_val in enumerate(classes)}
            if 0 not in class_to_index or 1 not in class_to_index:
                raise ValueError("Loaded model classes do not contain binary 0 and 1.")

            self.model = model
            self.metadata = metadata
            self.encoded_feature_order = encoded_order
            self.class_to_index = class_to_index
            self.model_version = str(metadata["model_version"])
            self.schema_version = str(metadata.get("schema_version", "1.0.0"))
        except Exception:
            self.reset()

    def reset(self) -> None:
        """Clear loaded model state."""
        self.model = None
        self.metadata = {}
        self.encoded_feature_order = []
        self.class_to_index = {}
        self.model_version = None

    def encode_features(self, payload: PredictionRequest) -> np.ndarray:
        """Build a contiguous float64 (1, 13) array in exact trained column order."""
        if not self.is_ready:
            raise ModelNotReadyError("Prediction model is not loaded.")

        raw = payload.model_dump()
        row: list[float] = []
        branch_col = f"branch_{raw['branch']}"

        for col in self.encoded_feature_order:
            if col in NUMERIC_FEATURE_FIELDS:
                row.append(float(raw[col]))
            elif col.startswith("branch_"):
                row.append(1.0 if col == branch_col else 0.0)
            else:
                raise ValueError(f"Unexpected encoded feature column: {col}")

        return np.ascontiguousarray([row], dtype=np.float64)

    def predict(self, payload: PredictionRequest) -> dict[str, Any]:
        """Run LightGBM inference and return verified class and probability values."""
        if not self.is_ready:
            raise ModelNotReadyError("Prediction model is not loaded.")

        features = self.encode_features(payload)
        probs = self.model.predict_proba(features)[0]
        raw_pred = int(self.model.predict(features)[0])

        pred_idx = self.class_to_index[raw_pred]
        placed_idx = self.class_to_index[1]

        return {
            "status": "success",
            "model_version": self.model_version,
            "predicted_class": raw_pred,
            "predicted_label": "Placed" if raw_pred == 1 else "Not Placed",
            "class_probability": round(float(probs[pred_idx]), 6),
            "placement_probability": round(float(probs[placed_idx]), 6),
            "schema_version": self.schema_version,
        }
