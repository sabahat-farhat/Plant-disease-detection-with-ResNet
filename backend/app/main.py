from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.predict import router as predict_router
from app.core.config import settings
from app.services.model import get_model


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load model once at startup so the first request isn't slow
    get_model()
    yield


app = FastAPI(
    title="Plant Disease Detection API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(predict_router)


@app.get("/health")
def health():
    return {"status": "ok"}
