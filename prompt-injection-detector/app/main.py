from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.routers import detect, train, health
import uvicorn

app = FastAPI(
    title="Prompt Injection Detection API",
    description="A REST API that classifies user inputs for adversarial prompt injection attempts using a fine-tuned transformer.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router, prefix="/health", tags=["Health"])
app.include_router(detect.router, prefix="/api/v1", tags=["Detection"])
app.include_router(train.router, prefix="/api/v1/train", tags=["Training"])

if __name__ == "__main__":
    uvicorn.run("app.main:app", host="0.0.0.0", port=8001, reload=True)
