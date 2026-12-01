"""Prediction routes with bounded, typed inputs."""
from fastapi import APIRouter, HTTPException, Request

from api.model_manager import ModelUnavailable, PredictionFailed
from api.schemas import (
    BatchPredictionResponse,
    BatchRequest,
    ErrorResponse,
    PredictionRequest,
    SinglePredictionResponse,
)

router = APIRouter(tags=["Predictions"])
ERRORS = {
    503: {"model": ErrorResponse, "description": "Selected model could not be loaded",
          "content": {"application/json": {"example": {"detail": "Selected model is unavailable"}}}},
    500: {"model": ErrorResponse, "description": "Prediction failed",
          "content": {"application/json": {"example": {"detail": "Prediction failed"}}}},
}
SCORES_DESCRIPTION = ("Scores are uncalibrated model outputs: DistilBERT softmax scores or logistic "
                      "regression predict_proba outputs. Do not interpret them as calibrated confidence.")


def run_prediction(request: Request, model: str, texts: list[str]) -> tuple[list[dict], float]:
    try:
        return request.app.state.manager.predict(model, texts)
    except ModelUnavailable as exc:
        raise HTTPException(status_code=503, detail="Selected model is unavailable") from exc
    except PredictionFailed as exc:
        raise HTTPException(status_code=500, detail="Prediction failed") from exc


@router.post("/predict", response_model=SinglePredictionResponse, responses=ERRORS,
             summary="Classify one post", description=SCORES_DESCRIPTION)
def predict(payload: PredictionRequest, request: Request) -> dict:
    predictions, elapsed = run_prediction(request, payload.model, [payload.text])
    return {**predictions[0], "inference_duration_ms": elapsed}


@router.post("/predict/batch", response_model=BatchPredictionResponse, responses=ERRORS,
             summary="Classify a batch in input order", description=SCORES_DESCRIPTION)
def predict_many(payload: BatchRequest, request: Request) -> dict:
    predictions, elapsed = run_prediction(request, payload.model, payload.texts)
    return {"model": payload.model, "predictions": predictions, "inference_duration_ms": elapsed}
