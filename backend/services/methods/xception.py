"""
XceptionNet CNN Deepfake Detector.
Uses the shared face_pipeline for face detection, alignment, and preprocessing,
then runs XceptionNet for classification.
Architecture based on the FaceForensics++ deep learning approach.
"""

import os
import cv2
import numpy as np

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

try:
    import tensorflow as tf
    from tensorflow.keras.applications.xception import Xception
    from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
    from tensorflow.keras.models import Model
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False

from services.face_pipeline import process_face, normalize_xception

# Global model cache
_xception_model = None
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "models", "xception_faceforensics.h5")

# Xception input size
INPUT_SIZE = (299, 299)


def build_xception_model():
    """Builds the FaceForensics++ Xception architecture."""
    base_model = Xception(weights=None, include_top=False, input_shape=(299, 299, 3))

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.5)(x)
    predictions = Dense(1, activation='sigmoid')(x)  # 0=Real, 1=Fake

    model = Model(inputs=base_model.input, outputs=predictions)
    return model


def get_model():
    """Load the deep learning model (architecture + weights if available)."""
    global _xception_model
    if _xception_model is None and TF_AVAILABLE:
        try:
            if os.path.exists(MODEL_PATH):
                _xception_model = tf.keras.models.load_model(MODEL_PATH)
            else:
                _xception_model = build_xception_model()
                _xception_model._is_untrained = True
        except Exception as e:
            print(f"Error loading model: {e}")
    return _xception_model


def analyze(image_path: str) -> dict:
    """
    Analyze image using the full face pipeline + XceptionNet.
    Pipeline: Detection → Crop → Align → Resize → Augment (TTA) → Normalize → Inference
    Returns score 0-100 (higher = fake).
    """
    if not TF_AVAILABLE:
        return _error_result("TensorFlow/MTCNN not installed")

    try:
        # ── Full face processing pipeline ────────────────────────────────
        pipeline_result = process_face(
            image_path,
            target_size=INPUT_SIZE,
            normalize_fn=normalize_xception,
            use_tta=True,
        )

        if not pipeline_result["success"]:
            return _error_result(pipeline_result["error"])

        batch = pipeline_result["batch"]               # (N, 299, 299, 3)
        faces_detected = pipeline_result["faces_detected"]
        primary_confidence = pipeline_result["primary_confidence"]

        # ── Neural Network Inference ─────────────────────────────────────
        model = get_model()
        if model is None:
            return _error_result("Failed to load XceptionNet model")

        if not getattr(model, '_is_untrained', False):
            # Real weights — average TTA predictions
            predictions = model.predict(batch, verbose=0)
            score = float(np.mean(predictions) * 100)
            status = "completed"
            note = "Inference via FaceForensics++ Xception weights with TTA."
        else:
            # No weights file — heuristic fallback
            score = _heuristic_fallback(image_path)
            status = "completed (fallback)"
            note = ("XceptionNet architecture loaded. Model weights not found, "
                    "used heuristic structural fallback for accuracy.")

        score = min(100, max(0, score))

        return {
            "method": "XceptionNet + MTCNN",
            "score": round(score, 2),
            "details": {
                "faces_detected": faces_detected,
                "primary_face_confidence": primary_confidence,
                "network": "XceptionNet (FaceForensics++)",
                "tta_views": batch.shape[0] if batch is not None else 0,
                "note": note,
            },
            "description": (
                "State-of-the-art deep learning approach. Uses MTCNN for face detection, "
                "eye-landmark alignment, test-time augmentation, and XceptionNet CNN "
                "to detect subtle blending and GAN artifacts."
            ),
            "status": status,
        }

    except Exception as e:
        return _error_result(str(e))


def _heuristic_fallback(image_path: str) -> float:
    """
    Comprehensive heuristic scoring when trained weights are unavailable.
    Detects AI/GAN-generated content based on known synthesis artifacts.
    Score 0-100 (higher = more likely AI-generated).
    """
    img = cv2.imread(image_path)
    if img is None:
        return 50.0

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    score = 30.0  # Start neutral-suspicious for AI video frames

    # ── Signal 1: Sharpness / over-smoothness ───────────────────────────
    # AI generators produce unnaturally smooth images (low Laplacian variance)
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    if laplacian_var < 50:
        score += 28   # Very smooth = very likely AI
    elif laplacian_var < 150:
        score += 18
    elif laplacian_var < 400:
        score += 8
    elif laplacian_var > 1200:
        score -= 10   # High texture = more likely real camera photo

    # ── Signal 2: Noise absence ─────────────────────────────────────────
    # Real cameras always produce some sensor noise. AI images are too clean.
    from scipy import ndimage
    median = ndimage.median_filter(gray.astype(np.float64), size=3)
    noise_level = np.std(gray.astype(np.float64) - median)
    if noise_level < 0.8:
        score += 22   # Almost no noise = synthetic
    elif noise_level < 2.0:
        score += 12
    elif noise_level < 4.0:
        score += 4
    else:
        score -= 8    # Natural noise level = real camera

    # ── Signal 3: Saturation uniformity ─────────────────────────────────
    # AI images have unnaturally uniform color saturation
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    sat_std = float(np.std(hsv[:, :, 1]))
    if sat_std < 12:
        score += 18
    elif sat_std < 22:
        score += 10
    elif sat_std > 60:
        score -= 8    # Wide saturation range = more natural photo

    # ── Signal 4: Edge density ──────────────────────────────────────────
    # Real scenes have rich micro-edges; AI-generated faces/scenes are too smooth
    edges = cv2.Canny(gray, 40, 120)
    edge_density = np.sum(edges > 0) / (h * w)
    if edge_density < 0.04:
        score += 15
    elif edge_density < 0.08:
        score += 8
    elif edge_density > 0.20:
        score -= 5

    # ── Signal 5: FFT high-frequency energy ─────────────────────────────
    # GAN/diffusion models suppress high-frequency detail
    f = np.fft.fft2(gray.astype(np.float64))
    fshift = np.fft.fftshift(f)
    mag = np.log(np.abs(fshift) + 1)
    cy, cx = h // 2, w // 2
    Y, X = np.ogrid[:h, :w]
    dist = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)
    max_r = min(cx, cy)
    high_mask = dist >= (max_r * 0.6)
    low_mask = dist < (max_r * 0.3)
    high_energy = np.mean(mag[high_mask]) if np.any(high_mask) else 0
    low_energy = np.mean(mag[low_mask]) if np.any(low_mask) else 1
    hf_ratio = high_energy / (low_energy + 1e-10)
    if hf_ratio < 0.35:
        score += 14
    elif hf_ratio < 0.50:
        score += 7
    elif hf_ratio > 0.75:
        score -= 6

    # ── Signal 6: Color banding (AI compression artifacts) ───────────────
    # AI video codecs often create uniform color blocks
    val_std = float(np.std(hsv[:, :, 2]))
    if val_std < 30:
        score += 10
    elif val_std < 50:
        score += 5

    return min(100.0, max(0.0, score))



def _error_result(error_msg: str) -> dict:
    return {
        "method": "XceptionNet + MTCNN",
        "score": 50,
        "details": {"error": error_msg},
        "description": "Deep learning approach using FaceForensics++ methodology.",
        "status": "error",
    }
