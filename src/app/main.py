from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from gdpa1.predictor import DevelopabilityPredictor

ARTIFACT_DIR = Path("artifacts/v0.1.0")
MANIFEST_PATH = ARTIFACT_DIR / "manifest.json"

if not MANIFEST_PATH.exists():
    raise RuntimeError(
        f"Model manifest not found at {MANIFEST_PATH}. "
        "Run src/train_final.py or copy the v0.1.0 artifacts into artifacts/."
    )

with MANIFEST_PATH.open("r", encoding="utf-8") as f:
    manifest = json.load(f)

MODEL_VERSION = manifest.get("model_version", "unknown")
predictor = DevelopabilityPredictor(artifact_dir=ARTIFACT_DIR)

app = FastAPI(
    title="GDPa1 Antibody Developability API",
    description="ESM2 representation-based antibody developability inference service.",
    version=MODEL_VERSION,
)


class PredictRequest(BaseModel):
    vh_sequence: str = Field(..., min_length=1)
    vl_sequence: str = Field(..., min_length=1)


class AntibodyInput(PredictRequest):
    antibody_id: str = Field(..., min_length=1)


class BatchPredictRequest(BaseModel):
    antibodies: list[AntibodyInput] = Field(..., min_length=1)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "model_version": MODEL_VERSION,
        "encoder": manifest.get("encoder", "unknown"),
        "targets": list(manifest.get("targets", {}).keys()),
    }


@app.post("/predict")
def predict(request: PredictRequest) -> dict:
    try:
        result = predictor.predict(
            [request.vh_sequence],
            [request.vl_sequence],
        )[0]
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "model_version": MODEL_VERSION,
        "predictions": result,
    }


@app.post("/predict/batch")
def predict_batch(request: BatchPredictRequest) -> dict:
    try:
        vh_sequences = [item.vh_sequence for item in request.antibodies]
        vl_sequences = [item.vl_sequence for item in request.antibodies]
        results = predictor.predict(vh_sequences, vl_sequences)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "model_version": MODEL_VERSION,
        "count": len(results),
        "results": [
            {
                "antibody_id": item.antibody_id,
                "predictions": result,
            }
            for item, result in zip(request.antibodies, results)
        ],
    }
