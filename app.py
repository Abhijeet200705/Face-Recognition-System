import json
import logging
import os
from pathlib import Path
from typing import Any

import cv2
import h5py
import numpy as np
import tensorflow as tf
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles


ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT / "web"
MODEL_PATH = Path(os.environ.get("MODEL_PATH", ROOT / "final_model.h5"))
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
MAX_IMAGE_DIMENSION = 4096
logger = logging.getLogger(__name__)

app = FastAPI(title="Face / Found", version="1.0.0")
app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")
model: Any = None
face_cascade: Any = None
class_names: list[str] = []


def _module_for_class(class_name: str) -> str:
    if class_name in {"Sequential", "Functional", "Model", "DTypePolicy"}:
        return "keras"
    if class_name.endswith("Initializer"):
        return "keras.initializers"
    if class_name.endswith("Regularizer"):
        return "keras.regularizers"
    if class_name.endswith("Constraint"):
        return "keras.constraints"
    return "keras.layers"


def _normalize_keras_config(value: Any) -> None:
    if isinstance(value, dict):
        value.pop("quantization_config", None)
        name = value.get("class_name")
        if name and not value.get("module"):
            value["module"] = _module_for_class(name)
        for child in value.values():
            _normalize_keras_config(child)
    elif isinstance(value, list):
        for child in value:
            _normalize_keras_config(child)


def _load_compatible_model(path: Path) -> Any:
    with h5py.File(path, "r") as model_file:
        raw_config = model_file.attrs.get("model_config")
    if raw_config is None:
        raise ValueError(f"{path} does not contain a Keras model configuration")
    if isinstance(raw_config, bytes):
        raw_config = raw_config.decode("utf-8")
    config = json.loads(raw_config)
    _normalize_keras_config(config)
    loaded_model = tf.keras.models.model_from_json(json.dumps(config))
    loaded_model.load_weights(str(path))
    return loaded_model


def _create_face_cascade() -> Any:
    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    if cascade.empty():
        raise RuntimeError("OpenCV could not load its frontal-face detector")
    return cascade


def _recognize_frame(
    frame: np.ndarray, detector: Any, loaded_model: Any, names: list[str]
) -> dict[str, Any]:
    height, width = frame.shape[:2]
    if max(height, width) > MAX_IMAGE_DIMENSION:
        raise ValueError("Image dimensions must not exceed 4096 px")

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    detected = detector.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
    )
    faces = []
    for x, y, w, h in detected:
        face = gray[y : y + h, x : x + w]
        prepared = cv2.equalizeHist(cv2.resize(face, (100, 100)))
        batch = prepared.reshape(1, 100, 100, 1).astype(np.float32) / 255.0
        scores = loaded_model.predict(batch, verbose=0)[0]
        index = int(np.argmax(scores))
        faces.append(
            {
                "name": names[index],
                "match_score": round(float(scores[index]), 4),
                "box": {"x": int(x), "y": int(y), "width": int(w), "height": int(h)},
            }
        )
    return {"faces": faces, "image": {"width": width, "height": height}}


@app.on_event("startup")
def load_runtime() -> None:
    global class_names, face_cascade, model

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

    model = _load_compatible_model(MODEL_PATH)
    labels = os.environ.get("FACE_LABELS", "Person 1,Person 2")
    class_names = [name.strip() for name in labels.split(",") if name.strip()]
    if len(class_names) != int(model.output_shape[-1]):
        raise ValueError(
            "FACE_LABELS must contain one comma-separated name for each model output "
            f"(expected {model.output_shape[-1]}, got {len(class_names)})"
        )
    if tuple(model.input_shape[1:]) != (100, 100, 1):
        raise ValueError(f"Expected model input (100, 100, 1), got {model.input_shape}")

    face_cascade = _create_face_cascade()


@app.get("/")
def home() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ready" if model is not None and face_cascade is not None else "loading",
        "model": MODEL_PATH.name,
    }


@app.post("/api/recognize")
async def recognize(request: Request) -> dict[str, Any]:
    if model is None or face_cascade is None:
        raise HTTPException(status_code=503, detail="Recognition model is not ready")
    content_type = request.headers.get("content-type", "").split(";", 1)[0].lower()
    if not content_type.startswith("image/"):
        raise HTTPException(status_code=415, detail="Upload an image file")

    content_length = request.headers.get("content-length")
    if content_length:
        try:
            if int(content_length) > MAX_UPLOAD_BYTES:
                raise HTTPException(status_code=413, detail="Image must be 5 MB or smaller")
        except ValueError as error:
            raise HTTPException(status_code=400, detail="Invalid Content-Length header") from error

    raw = bytearray()
    async for chunk in request.stream():
        raw.extend(chunk)
        if len(raw) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Image must be 5 MB or smaller")
    if not raw:
        raise HTTPException(status_code=400, detail="The uploaded image is empty")

    frame = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="This image could not be decoded")
    try:
        result = _recognize_frame(frame, face_cascade, model, class_names)
    except ValueError as error:
        raise HTTPException(status_code=413, detail=str(error)) from error
    logger.info("Processed an image: %d face(s) detected", len(result["faces"]))
    return result


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", "8000")))
