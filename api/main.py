"""
REST service for GANomaly using FastAPI.

Run:
    uvicorn api.main:app --reload
Then:
    curl -X POST "http://127.0.0.1:8000/predict?threshold=0.3&score_min=0.0&score_max=1.0" \
         -F "file=@image.jpg"
"""
import shutil
import tempfile
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException

from src.inference import predict_image

app = FastAPI(title="GANomaly Image Anomaly Detection API", version="1.0.0")


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/predict")
async def predict(
    threshold: float, score_min: float, score_max: float, file: UploadFile = File(...)
) -> dict:
    if file.content_type not in {"image/jpeg", "image/png", "image/bmp"}:
        raise HTTPException(status_code=400, detail="File must be an image (jpg/png/bmp)")

    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(file.filename).suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        result = predict_image(tmp_path, threshold=threshold, score_min=score_min, score_max=score_max)
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    return result
