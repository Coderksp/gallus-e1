"""API: takes a photo of droppings, returns possible signs and next steps."""
import io
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, ImageOps, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT / "models" / "model.onnx"))
ADVICE = json.loads((ROOT / "api" / "advice.json").read_text(encoding="utf-8"))

# Must match the order and preprocessing in ml/train.py.
CLASSES = ["cocci", "healthy", "ncd", "salmo"]
SIZE = 224
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Below this score the app says "not sure". A placeholder until it is tuned.
MIN_CONFIDENCE = 0.7
MAX_BYTES = 10 * 1024 * 1024

app = FastAPI(title="Gallus E-1")


@lru_cache(maxsize=1)
def load_model():
    import onnxruntime

    return onnxruntime.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])


def prepare(data):
    """Turn image bytes into the array the model expects."""
    image = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    image = image.resize((SIZE, SIZE), Image.Resampling.BILINEAR)
    pixels = (np.asarray(image, dtype=np.float32) / 255 - MEAN) / STD
    return pixels.transpose(2, 0, 1)[None]


def predict(batch):
    """Return the probability of each class."""
    session = load_model()
    logits = session.run(None, {session.get_inputs()[0].name: batch})[0][0]
    exp = np.exp(logits - logits.max())
    return exp / exp.sum()


def advice_for(result, language="en"):
    """Advice for a result, in English or a translation from advice.json."""
    if language == "en":
        return ADVICE["results"][result]
    translated = ADVICE.get("translations", {}).get(language, {}).get("results", {})
    return translated.get(result, ADVICE["results"][result])


@app.get("/")
def home():
    return FileResponse(ROOT / "web" / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": MODEL_PATH.exists()}


@app.post("/predict")
def predict_image(file: UploadFile = File(...)):
    if not MODEL_PATH.exists():
        raise HTTPException(503, "No trained model yet. See 'Train the model' in the README.")
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Photo is too large. The limit is 10 MB.")
    try:
        batch = prepare(data)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise HTTPException(400, "Could not read that file as a photo.")

    scores = predict(batch)
    best = int(scores.argmax())
    confidence = float(scores[best])
    result = CLASSES[best] if confidence >= MIN_CONFIDENCE else "unsure"
    return {
        "result": result,
        "confidence": round(confidence, 3),
        "scores": {name: round(float(s), 3) for name, s in zip(CLASSES, scores)},
        "advice": advice_for(result),
        "advice_ta": advice_for(result, "ta"),
        "vet_reviewed": ADVICE["vet_reviewed"],
    }
