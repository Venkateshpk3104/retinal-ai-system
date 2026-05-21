from __future__ import annotations

from base64 import b64encode
from io import BytesIO
from pathlib import Path
from typing import Any
import os
import sys

import cv2
import tensorflow as tf
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
APP_DIR = ROOT_DIR / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from gradcam import make_gradcam_heatmap, overlay_heatmap  # noqa: E402
from utils import preprocess_image, predict_retina  # noqa: E402
from backend.rag.rag_pipeline import answer_question, generate_medical_report  # noqa: E402

MODEL_PATH = ROOT_DIR / "models" / "efficientnet_model.h5"
FRONTEND_DIST_DIR = ROOT_DIR / "frontend" / "dist"

app = FastAPI(title="Retina AI API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class RagQueryRequest(BaseModel):
    query: str = Field(..., min_length=3)
    top_k: int = Field(default=3, ge=1, le=10)


class ReportRequest(BaseModel):
    prediction: str = Field(..., min_length=1)
    confidence: float = Field(..., ge=0, le=100)
    query: str | None = None
    top_k: int = Field(default=3, ge=1, le=10)


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=3)
    top_k: int = Field(default=3, ge=1, le=10)


def load_ai_model() -> tf.keras.Model:
    return tf.keras.models.load_model(MODEL_PATH)


# Load model lazily to avoid large memory usage at import/startup time.
# The model will be loaded on the first /predict call.
model: tf.keras.Model | None = None


def _encode_image(image_array) -> str:
    success, buffer = cv2.imencode(".png", cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR))
    if not success:
        raise HTTPException(status_code=500, detail="Failed to encode image")
    return b64encode(buffer).decode()


@app.get("/")
def home() -> dict[str, str]:
    index_file = FRONTEND_DIST_DIR / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return {"message": "Retina AI Backend Running"}


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> dict[str, Any]:
    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Empty file uploaded")

    original_img, img_array = preprocess_image(BytesIO(contents))
    # Ensure model is loaded (lazy load)
    global model
    if model is None:
        model = load_ai_model()

    label, confidence = predict_retina(model, img_array)
    heatmap = make_gradcam_heatmap(img_array, model)
    heatmap_img, overlay_img = overlay_heatmap(heatmap, original_img)

    return {
        "label": label,
        "confidence": round(float(confidence) * 100, 2),
        "heatmap": _encode_image(heatmap_img),
        "overlay": _encode_image(overlay_img),
    }


@app.post("/rag/query")
def rag_query(request: QueryRequest) -> dict[str, Any]:
    result = answer_question(request.query, top_k=request.top_k)
    return result


@app.post("/rag/generate_report")
def rag_generate_report(request: ReportRequest) -> dict[str, Any]:
    report_payload = generate_medical_report(
        prediction=request.prediction,
        confidence=request.confidence,
        query=request.query,
        top_k=request.top_k,
    )
    return report_payload


if FRONTEND_DIST_DIR.exists():
    app.mount("/", StaticFiles(directory=FRONTEND_DIST_DIR, html=True), name="frontend")


if __name__ == "__main__":
    import uvicorn

    # Optional: start ngrok tunnel if NGROK_AUTH_TOKEN is provided in environment
    ngrok_url = None
    try:
        from pyngrok import ngrok

        NGROK_AUTH_TOKEN = os.getenv("NGROK_AUTH_TOKEN")
        if NGROK_AUTH_TOKEN:
            ngrok.set_auth_token(NGROK_AUTH_TOKEN)
            # Open a tunnel on port 8000
            tunnel = ngrok.connect(8000, bind_tls=True)
            ngrok_url = tunnel.public_url
            print(f"ngrok tunnel established at: {ngrok_url}")
    except Exception:
        # pyngrok not installed or failed to start; continue without ngrok
        pass

    print("Starting Uvicorn on http://127.0.0.1:8000")
    if ngrok_url:
        print(f"Public URL: {ngrok_url}")

    uvicorn.run("backend.api:app", host="127.0.0.1", port=8000, reload=True)
