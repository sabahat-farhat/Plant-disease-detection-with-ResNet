"""
Concept — Image Upload API:
  FastAPI handles multipart/form-data via UploadFile. The client sends the
  image as binary bytes (same as an HTML <input type="file">). We read those
  bytes, wrap them in a BytesIO stream, open as a PIL Image, and hand off to
  the model. Never touch the filesystem — the image lives only in memory.
"""

from __future__ import annotations

from io import BytesIO

from fastapi import APIRouter, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from app.core.config import settings
from app.services.model import get_model

router = APIRouter(prefix="/predict", tags=["predict"])

_ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp"}


@router.post("/")
async def predict(file: UploadFile):
    if file.content_type not in _ALLOWED_TYPES:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type '{file.content_type}'. Upload JPEG, PNG, or WebP.",
        )

    data = await file.read()
    if len(data) > 10 * 1024 * 1024:          # 10 MB guard
        raise HTTPException(status_code=413, detail="File too large (max 10 MB).")

    try:
        image = Image.open(BytesIO(data))
    except UnidentifiedImageError:
        raise HTTPException(status_code=422, detail="Could not decode image.")

    model = get_model()
    result = model.predict(image, top_k=settings.top_k)
    return result
