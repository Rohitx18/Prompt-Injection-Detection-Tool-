from fastapi import APIRouter, BackgroundTasks
from app.models.schemas import TrainRequest, TrainResult
import asyncio

router = APIRouter()
_training_status = {"running": False, "last_result": None}


def _run_training(req: TrainRequest):
    from training.trainer import train
    _training_status["running"] = True
    try:
        result = train(
            epochs=req.epochs,
            lr=req.learning_rate,
            batch_size=req.batch_size,
            max_samples=req.max_samples,
        )
        _training_status["last_result"] = result
    finally:
        _training_status["running"] = False


@router.post(
    "/start",
    response_model=dict,
    summary="Start model training in the background",
)
async def start_training(req: TrainRequest, background_tasks: BackgroundTasks):
    if _training_status["running"]:
        return {"status": "already_running", "message": "Training is already in progress."}
    background_tasks.add_task(_run_training, req)
    return {"status": "started", "message": "Training started in background. Check /train/status."}


@router.get("/status", summary="Check training status and last result")
async def training_status():
    return {
        "running": _training_status["running"],
        "last_result": _training_status["last_result"],
    }
