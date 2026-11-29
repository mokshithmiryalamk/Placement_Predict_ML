"""Automated tests for FastAPI inference, validation, parity, and presets."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.api.inference import DEFAULT_METADATA_PATH, DEFAULT_MODEL_PATH, PlacementPredictor
from src.api.main import create_app
from src.api.schemas import PredictionRequest

# Exact presets extracted from frontend/js/prediction-studio.js
FRONTEND_PRESETS = {
    "high": {
        "branch": "CSE",
        "college_tier": 1,
        "cgpa": 8.65,
        "backlogs": 0,
        "coding_skill_score": 88,
        "communication_skill_score": 82,
        "internships_count": 3,
        "projects_count": 5,
    },
    "balanced": {
        "branch": "IT",
        "college_tier": 2,
        "cgpa": 7.45,
        "backlogs": 1,
        "coding_skill_score": 65,
        "communication_skill_score": 68,
        "internships_count": 1,
        "projects_count": 2,
    },
    "atRisk": {
        "branch": "Mechanical",
        "college_tier": 3,
        "cgpa": 6.20,
        "backlogs": 3,
        "coding_skill_score": 42,
        "communication_skill_score": 50,
        "internships_count": 0,
        "projects_count": 1,
    },
}


@pytest.fixture(scope="module")
def client() -> TestClient:
    """TestClient backed by the real serialized LightGBM artifacts."""
    app = create_app()
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="module")
def direct_model():
    return joblib.load(DEFAULT_MODEL_PATH)


@pytest.fixture(scope="module")
def metadata() -> dict:
    with DEFAULT_METADATA_PATH.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def test_health_ready(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "healthy"
    assert body["model_loaded"] is True
    assert body["model_version"] == "LightGBM_Classifier_v1"


def test_health_and_predict_when_model_missing(tmp_path: Path) -> None:
    missing_predictor = PlacementPredictor(
        model_path=tmp_path / "missing.joblib",
        metadata_path=tmp_path / "missing.json",
    )
    app = create_app(predictor=missing_predictor)
    with TestClient(app) as unready_client:
        health = unready_client.get("/health")
        assert health.status_code == 503
        assert health.json() == {
            "status": "degraded",
            "model_loaded": False,
            "model_version": None,
        }

        pred = unready_client.post("/api/v1/predict", json=FRONTEND_PRESETS["balanced"])
        assert pred.status_code == 503
        assert pred.json() == {"detail": "Prediction model is currently unavailable."}


def test_encoded_feature_order_and_contiguous_dtype(metadata: dict) -> None:
    expected_order = [
        "college_tier",
        "cgpa",
        "backlogs",
        "coding_skill_score",
        "communication_skill_score",
        "internships_count",
        "projects_count",
        "branch_CSE",
        "branch_Civil",
        "branch_ECE",
        "branch_EEE",
        "branch_IT",
        "branch_Mechanical",
    ]
    assert metadata["encoded_feature_order"] == expected_order

    predictor = PlacementPredictor()
    predictor.load()
    req = PredictionRequest(**FRONTEND_PRESETS["high"])
    arr = predictor.encode_features(req)
    assert arr.shape == (1, 13)
    assert arr.dtype == np.float64
    assert arr.flags["C_CONTIGUOUS"] is True
    assert arr[0, 7] == 1.0
    assert sum(arr[0, 7:]) == 1.0


@pytest.mark.parametrize(
    "branch", ["CSE", "IT", "ECE", "EEE", "Mechanical", "Civil"]
)
def test_all_supported_branches_and_parity(
    client: TestClient, direct_model, branch: str
) -> None:
    payload = dict(FRONTEND_PRESETS["balanced"], branch=branch)
    resp = client.post("/api/v1/predict", json=payload)
    assert resp.status_code == 200
    body = resp.json()

    assert body["status"] == "success"
    assert body["model_version"] == "LightGBM_Classifier_v1"
    assert body["schema_version"] == "1.0.0"
    assert body["predicted_class"] in (0, 1)
    assert body["predicted_label"] == (
        "Placed" if body["predicted_class"] == 1 else "Not Placed"
    )
    assert 0.0 <= body["class_probability"] <= 1.0
    assert 0.0 <= body["placement_probability"] <= 1.0

    arr = client.app.state.predictor.encode_features(PredictionRequest(**payload))
    direct_class = int(direct_model.predict(arr)[0])
    direct_probs = direct_model.predict_proba(arr)[0]
    classes = [int(c) for c in direct_model.classes_]
    placed_idx = classes.index(1)
    pred_idx = classes.index(direct_class)

    assert body["predicted_class"] == direct_class
    assert abs(body["placement_probability"] - float(direct_probs[placed_idx])) < 1e-5
    assert abs(body["class_probability"] - float(direct_probs[pred_idx])) < 1e-5


@pytest.mark.parametrize("preset_name", ["high", "balanced", "atRisk"])
def test_frontend_presets_match_direct_model(
    client: TestClient, direct_model, preset_name: str
) -> None:
    payload = FRONTEND_PRESETS[preset_name]
    resp = client.post("/api/v1/predict", json=payload)
    assert resp.status_code == 200
    body = resp.json()

    arr = client.app.state.predictor.encode_features(PredictionRequest(**payload))
    direct_class = int(direct_model.predict(arr)[0])
    direct_prob = float(
        direct_model.predict_proba(arr)[0][list(direct_model.classes_).index(direct_class)]
    )

    assert body["predicted_class"] == direct_class
    assert abs(body["class_probability"] - direct_prob) < 1e-5


@pytest.mark.parametrize(
    "boundary_payload",
    [
        {
            "branch": "Civil",
            "college_tier": 1,
            "cgpa": 5.0,
            "backlogs": 0,
            "coding_skill_score": 0,
            "communication_skill_score": 0,
            "internships_count": 0,
            "projects_count": 0,
        },
        {
            "branch": "EEE",
            "college_tier": 3,
            "cgpa": 10.0,
            "backlogs": 5,
            "coding_skill_score": 100,
            "communication_skill_score": 100,
            "internships_count": 8,
            "projects_count": 9,
        },
    ],
)
def test_boundary_inputs(client: TestClient, boundary_payload: dict) -> None:
    resp = client.post("/api/v1/predict", json=boundary_payload)
    assert resp.status_code == 200
    assert resp.json()["status"] == "success"


@pytest.mark.parametrize(
    "invalid_payload",
    [
        {k: v for k, v in FRONTEND_PRESETS["balanced"].items() if k != "cgpa"},
        dict(FRONTEND_PRESETS["balanced"], branch="BioTech"),
        dict(FRONTEND_PRESETS["balanced"], cgpa=4.99),
        dict(FRONTEND_PRESETS["balanced"], cgpa=10.01),
        dict(FRONTEND_PRESETS["balanced"], backlogs=-1),
        dict(FRONTEND_PRESETS["balanced"], backlogs=6),
        dict(FRONTEND_PRESETS["balanced"], college_tier=0),
        dict(FRONTEND_PRESETS["balanced"], college_tier=4),
        dict(FRONTEND_PRESETS["balanced"], coding_skill_score=101),
        dict(FRONTEND_PRESETS["balanced"], communication_skill_score=-5),
        dict(FRONTEND_PRESETS["balanced"], internships_count=9),
        dict(FRONTEND_PRESETS["balanced"], projects_count=10),
        dict(FRONTEND_PRESETS["balanced"], backlogs=1.5),
        dict(FRONTEND_PRESETS["balanced"], college_tier=1.5),
        dict(FRONTEND_PRESETS["balanced"], internships_count=2.5),
        dict(FRONTEND_PRESETS["balanced"], projects_count=1.2),
        dict(FRONTEND_PRESETS["balanced"], unexpected="value"),
        dict(FRONTEND_PRESETS["balanced"], cgpa="not-a-number"),
    ],
)
def test_invalid_inputs_rejected(client: TestClient, invalid_payload: dict) -> None:
    resp = client.post("/api/v1/predict", json=invalid_payload)
    assert resp.status_code == 422


def test_nonfinite_float_rejected(client: TestClient) -> None:
    raw_json = (
        '{"branch":"CSE","college_tier":1,"cgpa":NaN,"backlogs":0,'
        '"coding_skill_score":80,"communication_skill_score":80,'
        '"internships_count":1,"projects_count":2}'
    )
    resp = client.post(
        "/api/v1/predict",
        content=raw_json,
        headers={"Content-Type": "application/json"},
    )
    assert resp.status_code == 422


def test_safe_error_response_no_leak() -> None:
    class BrokenPredictor(PlacementPredictor):
        is_ready = True
        model_version = "Broken_v1"

        def predict(self, payload: PredictionRequest) -> dict:
            raise RuntimeError("secret C:\\internal\\path\\leak")

    app = create_app(predictor=BrokenPredictor())
    with TestClient(app, raise_server_exceptions=False) as err_client:
        resp = err_client.post("/api/v1/predict", json=FRONTEND_PRESETS["high"])
        assert resp.status_code == 500
        assert resp.json() == {"detail": "Internal server error during request processing."}
        assert "secret" not in resp.text
        assert "internal" not in resp.text


def test_health_degraded_when_metadata_corrupted(tmp_path: Path) -> None:
    bad_meta = tmp_path / "bad_metadata.json"
    bad_meta.write_text(
        '{"encoded_feature_order": ["cgpa"], "model_version": "bad"}',
        encoding="utf-8",
    )
    bad_predictor = PlacementPredictor(
        model_path=DEFAULT_MODEL_PATH,
        metadata_path=bad_meta,
    )
    app = create_app(predictor=bad_predictor)
    with TestClient(app) as bad_client:
        health = bad_client.get("/health")
        assert health.status_code == 503
        assert health.json()["status"] == "degraded"
        assert health.json()["model_loaded"] is False


def test_cors_allows_local_frontend_origin(client: TestClient) -> None:
    resp = client.options(
        "/api/v1/predict",
        headers={
            "Origin": "http://127.0.0.1:5500",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert resp.status_code == 200
    assert resp.headers.get("access-control-allow-origin") == "http://127.0.0.1:5500"


def test_health_degraded_when_feature_order_swapped(tmp_path: Path, metadata: dict) -> None:
    swapped = list(metadata["encoded_feature_order"])
    swapped[0], swapped[1] = swapped[1], swapped[0]
    bad_meta = tmp_path / "swapped_meta.json"
    bad_meta.write_text(
        json.dumps(dict(metadata, encoded_feature_order=swapped)),
        encoding="utf-8",
    )
    predictor = PlacementPredictor(model_path=DEFAULT_MODEL_PATH, metadata_path=bad_meta)
    app = create_app(predictor=predictor)
    with TestClient(app) as c:
        health = c.get("/health")
        assert health.status_code == 503
        assert health.json()["model_loaded"] is False


def test_health_degraded_when_feature_duplicated(tmp_path: Path, metadata: dict) -> None:
    dup = list(metadata["encoded_feature_order"])
    dup[-1] = dup[0]
    bad_meta = tmp_path / "dup_meta.json"
    bad_meta.write_text(
        json.dumps(dict(metadata, encoded_feature_order=dup)),
        encoding="utf-8",
    )
    predictor = PlacementPredictor(model_path=DEFAULT_MODEL_PATH, metadata_path=bad_meta)
    app = create_app(predictor=predictor)
    with TestClient(app) as c:
        health = c.get("/health")
        assert health.status_code == 503
        assert health.json()["model_loaded"] is False


def test_health_degraded_when_artifact_hash_tampered(tmp_path: Path, metadata: dict) -> None:
    bad_meta = tmp_path / "tampered_meta.json"
    bad_meta.write_text(
        json.dumps(dict(metadata, artifact_sha256="0" * 64)),
        encoding="utf-8",
    )
    predictor = PlacementPredictor(model_path=DEFAULT_MODEL_PATH, metadata_path=bad_meta)
    app = create_app(predictor=predictor)
    with TestClient(app) as c:
        health = c.get("/health")
        assert health.status_code == 503
        assert health.json()["model_loaded"] is False


def test_oversized_payload_rejected(client: TestClient) -> None:
    huge_branch = "CSE" + (" " * 17000)
    raw = json.dumps(dict(FRONTEND_PRESETS["high"], branch=huge_branch))
    resp = client.post(
        "/api/v1/predict",
        content=raw,
        headers={"Content-Type": "application/json"},
    )
    assert resp.status_code == 413
