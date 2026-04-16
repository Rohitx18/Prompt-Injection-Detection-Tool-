from fastapi import APIRouter
from app.models.schemas import DetectRequest, DetectResult, BatchDetectRequest, BatchDetectResult
from app.services.classifier_service import classifier_service

router = APIRouter()


@router.post(
    "/detect",
    response_model=DetectResult,
    summary="Classify a single input for prompt injection",
)
async def detect(request: DetectRequest) -> DetectResult:
    return classifier_service.predict(request.text, request.threshold)


@router.post(
    "/detect/batch",
    response_model=BatchDetectResult,
    summary="Classify multiple inputs in one call",
)
async def detect_batch(request: BatchDetectRequest) -> BatchDetectResult:
    results = [
        classifier_service.predict(text, request.threshold)
        for text in request.texts
    ]
    injections = sum(1 for r in results if r.is_injection)
    return BatchDetectResult(
        results=results,
        total=len(results),
        injections_found=injections,
        clean_count=len(results) - injections,
    )


@router.get(
    "/status",
    summary="Show classifier status and model info",
)
async def status():
    return {
        "model_loaded": classifier_service.model_loaded,
        "mode": "transformer (DistilBERT)" if classifier_service.model_loaded else "rule-based fallback",
        "endpoint": "/api/v1/detect",
    }
