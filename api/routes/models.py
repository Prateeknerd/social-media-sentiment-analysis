"""Health and model inventory routes."""
from fastapi import APIRouter, HTTPException, Request

from api.comparison import ComparisonUnavailable, load_comparison
from api.logging_config import get_logger
from api.schemas import ComparisonResponse, ErrorResponse, HealthResponse, ModelsResponse

router = APIRouter(tags=["Models"])
logger = get_logger()


@router.get("/health", response_model=HealthResponse, summary="Check server and model readiness")
def health(request: Request) -> dict:
    statuses = request.app.state.manager.statuses()
    return {"status": "ok", "default_model_ready": any(s["default"] and s["loaded"] for s in statuses),
            "all_models_ready": all(s["loaded"] for s in statuses), "models": statuses}


@router.get("/models", response_model=ModelsResponse, summary="List model availability and load status")
def models(request: Request) -> dict:
    return {"models": request.app.state.manager.statuses()}


@router.get("/models/compare", response_model=ComparisonResponse,
    responses={503: {"model": ErrorResponse, "description": "Saved comparison reports are unavailable",
        "content": {"application/json": {"example": {"detail": "Saved comparison reports are unavailable"}}}}},
    summary="Read frozen evaluation metrics and the existing latency benchmark")
def compare(request: Request) -> dict:
    try:
        return load_comparison(request.app.state.settings)
    except ComparisonUnavailable as exc:
        logger.error("comparison_unavailable", extra={"error_type": type(exc.__cause__).__name__})
        raise HTTPException(status_code=503, detail="Saved comparison reports are unavailable") from exc
