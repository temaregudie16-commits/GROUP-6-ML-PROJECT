"""
Group 06 — Handwritten Digit Canvas Recognizer
Flask Web Application Backend

University: Injibara University
Department: Software Engineering
Course:     Machine Learning
Instructor: Wanos Guade Wolle
"""

from __future__ import annotations

import base64
import csv
import io
import json
import os
import platform
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
from flask import Flask, jsonify, render_template, request, send_from_directory
from PIL import Image, UnidentifiedImageError
from scipy.ndimage import center_of_mass, shift

# Suppress verbose TensorFlow INFO logs
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

try:
    import tensorflow as tf
except ImportError as exc:  # pragma: no cover
    raise RuntimeError(
        "TensorFlow is required to load the trained Keras model. "
        "Install dependencies with: pip install -r app/requirements.txt"
    ) from exc

# Resolve project paths relative to this file
APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
MODEL_PATH = PROJECT_ROOT / "model" / "best_model.keras"
METADATA_PATH = PROJECT_ROOT / "model" / "model_metadata.json"
COMPARISON_CSV_PATH = PROJECT_ROOT / "evaluation" / "model_comparison.csv"

APP_STARTED_AT = time.time()
MAX_IMAGE_BYTES = 5 * 1024 * 1024  # 5 MB payload guard
DATA_URL_PATTERN = re.compile(r"^data:image/(?:png|jpeg|jpg|webp);base64,", re.IGNORECASE)

app = Flask(
    __name__,
    template_folder=str(APP_DIR / "templates"),
    static_folder=str(APP_DIR / "static"),
)
app.config["MAX_CONTENT_LENGTH"] = 70 * 1024 * 1024

# Global runtime state loaded once at startup
model: tf.keras.Model | None = None
model_metadata: dict[str, Any] | None = None
model_load_error: str | None = None


def load_artifacts() -> None:
    """Load the trained Keras model and its metadata from disk."""
    global model, model_metadata, model_load_error

    model = None
    model_metadata = None
    model_load_error = None

    if METADATA_PATH.is_file():
        try:
            with METADATA_PATH.open("r", encoding="utf-8") as f:
                model_metadata = json.load(f)
        except Exception as exc:
            print(f"[WARN] Failed to parse metadata at {METADATA_PATH}: {exc}")

    if not MODEL_PATH.is_file():
        model_load_error = (
            f"Trained model file not found at {MODEL_PATH}. "
            "Run the training notebook to generate model/best_model.keras."
        )
        print(f"[ERROR] {model_load_error}")
        return

    try:
        model = tf.keras.models.load_model(MODEL_PATH, compile=False)
        # Warm up once with a zero tensor so first user request is fast
        input_shape = tuple(dim if dim is not None else 1 for dim in model.input_shape)
        dummy = np.zeros(input_shape, dtype=np.float32)
        _ = model.predict(dummy, verbose=0)
        print(f"[INFO] Loaded model from {MODEL_PATH} with input shape {model.input_shape}")
    except Exception as exc:
        model_load_error = f"Failed to load trained model: {exc}"
        print(f"[ERROR] {model_load_error}")


def load_comparison_rows() -> list[dict[str, str]]:
    """Read evaluation/model_comparison.csv dynamically (never hardcoded)."""
    if not COMPARISON_CSV_PATH.is_file():
        return []
    try:
        with COMPARISON_CSV_PATH.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            return list(reader)
    except Exception as exc:
        print(f"[WARN] Could not read {COMPARISON_CSV_PATH}: {exc}")
        return []


def decode_base64_image(raw_image: str) -> Image.Image:
    """Decode a PNG/JPEG data URL or raw base64 string into a PIL Image."""
    if not isinstance(raw_image, str) or not raw_image.strip():
        raise ValueError("Image data must be a non-empty base64 string.")

    cleaned = DATA_URL_PATTERN.sub("", raw_image.strip())
    if len(cleaned) > MAX_IMAGE_BYTES * 4 // 3 + 16:
        raise ValueError("Image payload exceeds maximum allowed size (5 MB).")

    try:
        image_bytes = base64.b64decode(cleaned, validate=True)
    except Exception as exc:
        raise ValueError("Invalid base64 image encoding.") from exc

    if len(image_bytes) == 0:
        raise ValueError("Decoded image payload is empty.")
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise ValueError("Image size exceeds maximum allowed limit (5 MB).")

    try:
        # Check image dimensions before fully decoding pixel data.
        with Image.open(io.BytesIO(image_bytes)) as image:
            width, height = image.size
            max_dimension = 4096
            max_pixels = 4096 * 4096
            if width <= 0 or height <= 0:
                raise ValueError("Invalid image dimensions.")
            if width > max_dimension or height > max_dimension:
                raise ValueError(
                    "Image dimensions are too large. Maximum dimension is 4096 pixels."
                )
            if width * height > max_pixels:
                raise ValueError(
                    "Image contains too many pixels. Maximum is 16 megapixels."
                )
            image.load()
            return image.copy()
    except ValueError:
        raise
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Uploaded data is not a valid or safe image.") from exc


def preprocess_canvas_image(image: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    """
    Preprocess a user-drawn canvas image to match the official MNIST format:
      1. Composite transparency onto black background and convert to grayscale.
      2. Invert automatically only if background appears bright (black-on-white input).
      3. Remove faint noise pixels below threshold.
      4. Crop tightly to the digit bounding box.
      5. Resize preserving aspect ratio so the longest side is 20 pixels.
      6. Place inside a 28x28 frame and center by pixel center of mass.
      7. Normalize pixel values to float32 in [0.0, 1.0].

    Returns:
        normalized_28x28: float32 array of shape (28, 28) in [0, 1]
        preview_uint8:    uint8 array of shape (28, 28) in [0, 255]
    """
    # Composite RGBA/LA/P images onto a solid black background
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (0, 0, 0, 255))
        gray_img = Image.alpha_composite(background, rgba).convert("L")
    else:
        gray_img = image.convert("L")

    arr = np.asarray(gray_img, dtype=np.float32)

    # Check border brightness: MNIST has white digits (high value) on black background (0)
    border_pixels = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
    if float(np.mean(border_pixels)) > 127.0:
        arr = 255.0 - arr

    # Remove faint anti-aliasing / compression background noise
    arr[arr < 15.0] = 0.0

    # Ensure there is meaningful ink on the canvas
    active_coords = np.argwhere(arr > 20.0)
    if active_coords.size == 0 or len(active_coords) < 5:
        raise ValueError("The canvas appears blank. Please draw a digit (0–9) first.")

    # Bounding-box crop
    y_min, x_min = active_coords.min(axis=0)
    y_max, x_max = active_coords.max(axis=0)
    cropped = arr[y_min : y_max + 1, x_min : x_max + 1]

    # Guard against degenerate zero-size crop
    h, w = cropped.shape
    if h == 0 or w == 0:
        raise ValueError("Could not detect a drawn digit. Please try drawing again.")

    # Resize longest side to 20 pixels while preserving aspect ratio (MNIST convention)
    target_box = 20
    if h > w:
        new_h = target_box
        new_w = max(1, int(round(w * (target_box / h))))
    else:
        new_w = target_box
        new_h = max(1, int(round(h * (target_box / w))))

    cropped_pil = Image.fromarray(np.clip(cropped, 0, 255).astype(np.uint8), mode="L")
    resized_pil = cropped_pil.resize((new_w, new_h), Image.Resampling.LANCZOS)
    resized = np.asarray(resized_pil, dtype=np.float32)

    # Center inside a 28x28 canvas
    canvas_28 = np.zeros((28, 28), dtype=np.float32)
    y_offset = (28 - new_h) // 2
    x_offset = (28 - new_w) // 2
    canvas_28[y_offset : y_offset + new_h, x_offset : x_offset + new_w] = resized

    # Shift so the pixel center of mass aligns with (13.5, 13.5) — exact center of 28x28
    total_mass = float(np.sum(canvas_28))
    if total_mass > 0.0:
        cy, cx = center_of_mass(canvas_28)
        shift_y = 13.5 - cy
        shift_x = 13.5 - cx
        # Clamp extreme shifts for safety
        shift_y = float(np.clip(shift_y, -4.0, 4.0))
        shift_x = float(np.clip(shift_x, -4.0, 4.0))
        canvas_28 = shift(canvas_28, shift=(shift_y, shift_x), order=1, mode="constant", cval=0.0)

    canvas_28 = np.clip(canvas_28, 0.0, 255.0)

    preview_uint8 = np.clip(np.round(canvas_28), 0, 255).astype(np.uint8)
    normalized_28x28 = (canvas_28 / 255.0).astype(np.float32)
    return normalized_28x28, preview_uint8


def encode_preview_png(gray_uint8: np.ndarray) -> str:
    """Encode the 28x28 preprocessed uint8 image as a base64 PNG data URL."""
    img = Image.fromarray(gray_uint8, mode="L")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def prepare_model_input(normalized_28x28: np.ndarray, keras_model: tf.keras.Model) -> np.ndarray:
    """Reshape the normalized 28x28 array to match the loaded model's expected input shape."""
    input_shape = keras_model.input_shape
    if len(input_shape) == 4:
        # CNN input: (batch, 28, 28, 1)
        return normalized_28x28.reshape(1, 28, 28, 1)
    if len(input_shape) == 3:
        # (batch, 28, 28)
        return normalized_28x28.reshape(1, 28, 28)
    if len(input_shape) == 2 and input_shape[1] == 784:
        # ANN/MLP flattened input: (batch, 784)
        return normalized_28x28.reshape(1, 784)
    raise ValueError(f"Unsupported model input shape: {input_shape}")


# Load model on module import so WSGI servers and direct `python app.py` both work
load_artifacts()


@app.route("/")
def index():
    comparison_rows = load_comparison_rows()
    return render_template(
        "index.html",
        metadata=model_metadata,
        model_loaded=model is not None,
        comparison_rows=comparison_rows,
    )


@app.route("/media/evaluation/<path:filename>")
def project_media(filename: str):
    """Serve evaluation images only; do not expose model or project files."""
    return send_from_directory(PROJECT_ROOT / "evaluation", filename)


@app.route("/health")
def health():
    return jsonify(
        {
            "status": "ok" if model is not None else "degraded",
            "model_loaded": model is not None,
            "error": model_load_error,
            "uptime_seconds": round(time.time() - APP_STARTED_AT, 1),
            "python_version": platform.python_version(),
            "tensorflow_version": getattr(tf, "__version__", "unknown"),
            "model_input_shape": list(model.input_shape) if model is not None else None,
            "model_parameters": int(model.count_params()) if model is not None else None,
        }
    )


@app.route("/api/model-info")
def api_model_info():
    return jsonify(
        {
            "model_loaded": model is not None,
            "metadata": model_metadata,
            "comparison": load_comparison_rows(),
            "error": model_load_error,
        }
    )


@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return (
            jsonify(
                {
                    "error": model_load_error
                    or "Model is not loaded on the server. Train and save the model first."
                }
            ),
            503,
        )

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or "image" not in payload:
        return jsonify({"error": "Invalid JSON request. Expected field 'image'."}), 400

    try:
        pil_image = decode_base64_image(payload["image"])
        normalized_28x28, preview_uint8 = preprocess_canvas_image(pil_image)
        model_input = prepare_model_input(normalized_28x28, model)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Failed to preprocess image: {exc}"}), 500

    try:
        start = time.perf_counter()
        raw_probs = model.predict(model_input, verbose=0)[0]
        elapsed_ms = (time.perf_counter() - start) * 1000.0
    except Exception as exc:
        return jsonify({"error": f"Model inference failed: {exc}"}), 500

    probs = np.asarray(raw_probs, dtype=np.float64)
    if probs.shape[0] != 10 or not np.all(np.isfinite(probs)):
        return jsonify({"error": "Model returned invalid probability outputs."}), 500

    # Ensure valid probability simplex in case of minor floating-point drift
    prob_sum = float(np.sum(probs))
    if prob_sum > 0:
        probs = probs / prob_sum

    predicted_digit = int(np.argmax(probs))
    confidence = float(probs[predicted_digit])

    top_indices = np.argsort(probs)[::-1][:3]
    top3 = [
        {"digit": int(idx), "probability": round(float(probs[idx]), 6)}
        for idx in top_indices
    ]

    return jsonify(
        {
            "predicted_digit": predicted_digit,
            "confidence": round(confidence, 6),
            "probabilities": [round(float(p), 6) for p in probs],
            "top3": top3,
            "inference_time_ms": round(elapsed_ms, 3),
            "model_name": model_metadata.get("model_name") if model_metadata else "Keras Model",
            "preprocessed_preview": encode_preview_png(preview_uint8),
        }
    )



@app.route("/api/inspect-image", methods=["POST"])
def api_inspect_image():
    """Return safe visual diagnostics while using the unchanged production preprocessing."""
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or "image" not in payload:
        return jsonify({"error": "Invalid JSON request. Expected field 'image'."}), 400
    try:
        source = decode_base64_image(payload["image"])
        normalized, preview = preprocess_canvas_image(source)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    if source.mode in ("RGBA", "LA") or (source.mode == "P" and "transparency" in source.info):
        rgba = source.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (0, 0, 0, 255))
        gray = Image.alpha_composite(background, rgba).convert("L")
    else:
        gray = source.convert("L")
    gray_arr = np.asarray(gray, dtype=np.float32)
    border = np.concatenate([gray_arr[0, :], gray_arr[-1, :], gray_arr[:, 0], gray_arr[:, -1]])
    if float(np.mean(border)) > 127.0:
        gray_arr = 255.0 - gray_arr
    gray_arr[gray_arr < 15.0] = 0.0
    active = np.argwhere(gray_arr > 20.0)
    bounds = None
    if active.size:
        y0, x0 = active.min(axis=0)
        y1, x1 = active.max(axis=0)
        bounds = {"x": int(x0), "y": int(y0), "width": int(x1-x0+1), "height": int(y1-y0+1)}
    gray_buf = io.BytesIO()
    gray.save(gray_buf, format="PNG")
    gray_url = "data:image/png;base64," + base64.b64encode(gray_buf.getvalue()).decode("ascii")
    return jsonify({
        "original_width": int(source.width),
        "original_height": int(source.height),
        "original_mode": source.mode,
        "grayscale_preview": gray_url,
        "model_input_preview": encode_preview_png(preview),
        "model_input_shape": [28, 28, 1],
        "bounding_box": bounds,
        "normalized_min": float(np.min(normalized)),
        "normalized_max": float(np.max(normalized)),
        "normalization": "float32 in [0, 1]",
    })


@app.route("/api/batch-predict", methods=["POST"])
def api_batch_predict():
    """Run up to ten images through the exact same trained model and preprocessing path."""
    if model is None:
        return jsonify({"error": model_load_error or "Model is not loaded."}), 503
    payload = request.get_json(silent=True)
    images = payload.get("images") if isinstance(payload, dict) else None
    if not isinstance(images, list) or not images:
        return jsonify({"error": "Provide a non-empty 'images' array."}), 400
    if len(images) > 10:
        return jsonify({"error": "Batch limit is 10 images per request."}), 400

    results = []
    for index, raw_image in enumerate(images):
        try:
            pil_image = decode_base64_image(raw_image)
            normalized, preview = preprocess_canvas_image(pil_image)
            model_input = prepare_model_input(normalized, model)
            started = time.perf_counter()
            probs = np.asarray(model.predict(model_input, verbose=0)[0], dtype=np.float64)
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            if probs.shape[0] != 10 or not np.all(np.isfinite(probs)):
                raise ValueError("Model returned invalid probability outputs.")
            total = float(np.sum(probs))
            if total <= 0:
                raise ValueError("Model returned an invalid probability distribution.")
            probs /= total
            digit = int(np.argmax(probs))
            top_indices = np.argsort(probs)[::-1][:3]
            results.append({
                "index": index,
                "status": "success",
                "predicted_digit": digit,
                "confidence": round(float(probs[digit]), 6),
                "probabilities": [round(float(value), 6) for value in probs],
                "top3": [{"digit": int(i), "probability": round(float(probs[i]), 6)} for i in top_indices],
                "inference_time_ms": round(elapsed_ms, 3),
                "model_name": model_metadata.get("model_name") if model_metadata else "CNN",
                "preprocessed_preview": encode_preview_png(preview),
            })
        except ValueError as exc:
            results.append({"index": index, "status": "error", "error": str(exc)})
        except Exception:
            app.logger.exception("Batch prediction failed for image %s", index)
            results.append({"index": index, "status": "error", "error": "Prediction failed for this image."})
    return jsonify({"count": len(results), "results": results})


@app.route("/api/contact", methods=["POST"])
def api_contact():
    """Validate and store a contact message locally as a JSON Lines record."""
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "A JSON request body is required."}), 400

    name = str(payload.get("name", "")).strip()
    email = str(payload.get("email", "")).strip()
    subject = str(payload.get("subject", "")).strip()
    message = str(payload.get("message", "")).strip()

    if not name or len(name) > 100:
        return jsonify({"error": "Name is required and must be 100 characters or fewer."}), 400
    if not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", email) or len(email) > 254:
        return jsonify({"error": "Please provide a valid email address."}), 400
    if not subject or len(subject) > 160:
        return jsonify({"error": "Subject is required and must be 160 characters or fewer."}), 400
    if not message or len(message) > 5000:
        return jsonify({"error": "Message is required and must be 5,000 characters or fewer."}), 400

    record = {
        "name": name,
        "email": email,
        "subject": subject,
        "message": message,
        "received_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    try:
        message_dir = PROJECT_ROOT / "instance"
        message_dir.mkdir(parents=True, exist_ok=True)
        with (message_dir / "contact_messages.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError:
        app.logger.exception("Could not save contact message")
        return jsonify({"error": "The message could not be saved. Please try again later."}), 500

    return jsonify({"message": "Your message was received successfully."}), 201


@app.errorhandler(413)
def request_too_large(_err):
    return jsonify({"error": "Request payload is too large (maximum 70 MB). Each image is limited to 5 MB."}), 413


if __name__ == "__main__":
    host = os.environ.get("FLASK_HOST", "127.0.0.1")
    port = int(os.environ.get("FLASK_PORT", "5000"))
    debug = os.environ.get("FLASK_DEBUG", "false").lower() in ("1", "true", "yes")
    print(f"[INFO] Starting Handwritten Digit Canvas Recognizer at http://{host}:{port}")
    app.run(host=host, port=port, debug=debug)
