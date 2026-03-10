"""
Face Processing Pipeline — Unified face detection, alignment, and preprocessing.

Pipeline stages:
  1. Face Detection (MTCNN with Haar-cascade fallback)
  2. Face Cropping (bounding box + configurable margin)
  3. Face Alignment (rotate to make eyes horizontal using MTCNN landmarks)
  4. Image Resizing (to model-specific input size)
  5. Data Augmentation (test-time augmentation for robust inference)
  6. Normalization (model-specific pixel scaling)
"""

import os
import cv2
import math
import numpy as np

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

try:
    from mtcnn import MTCNN
    MTCNN_AVAILABLE = True
except ImportError:
    MTCNN_AVAILABLE = False

# ── Singleton MTCNN detector ─────────────────────────────────────────────────

_mtcnn_detector = None


def _get_mtcnn():
    """Return a cached MTCNN detector instance."""
    global _mtcnn_detector
    if _mtcnn_detector is None and MTCNN_AVAILABLE:
        _mtcnn_detector = MTCNN()
    return _mtcnn_detector


# ══════════════════════════════════════════════════════════════════════════════
# STAGE 1 — Face Detection
# ══════════════════════════════════════════════════════════════════════════════

def detect_faces(img_rgb: np.ndarray) -> list:
    """
    Detect faces using MTCNN (preferred) with Haar-cascade fallback.
    Returns a list of dicts: {box, confidence, keypoints} sorted by area desc.
    """
    # Try MTCNN first
    detector = _get_mtcnn()
    if detector is not None:
        try:
            faces = detector.detect_faces(img_rgb)
            if faces:
                faces = sorted(
                    faces,
                    key=lambda f: f['box'][2] * f['box'][3],
                    reverse=True,
                )
                return faces
        except Exception:
            pass  # Fall through to Haar cascade

    # Fallback: Haar cascade
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    if not os.path.exists(cascade_path):
        return []

    cascade = cv2.CascadeClassifier(cascade_path)
    rects = cascade.detectMultiScale(gray, 1.1, 5, minSize=(30, 30))
    if len(rects) == 0:
        return []

    faces = []
    for (x, y, w, h) in sorted(rects, key=lambda r: r[2] * r[3], reverse=True):
        faces.append({
            "box": [int(x), int(y), int(w), int(h)],
            "confidence": 0.90,
            "keypoints": {},           # Haar doesn't provide landmarks
        })
    return faces


# ══════════════════════════════════════════════════════════════════════════════
# STAGE 2 — Face Cropping
# ══════════════════════════════════════════════════════════════════════════════

def crop_face(img_rgb: np.ndarray, face: dict, margin: float = 0.2) -> np.ndarray:
    """
    Crop the face region from the image with an extra margin around the bbox.
    """
    x, y, w, h = face["box"]
    img_h, img_w = img_rgb.shape[:2]

    margin_x = int(w * margin)
    margin_y = int(h * margin)

    x1 = max(0, x - margin_x)
    y1 = max(0, y - margin_y)
    x2 = min(img_w, x + w + margin_x)
    y2 = min(img_h, y + h + margin_y)

    crop = img_rgb[y1:y2, x1:x2]
    return crop


# ══════════════════════════════════════════════════════════════════════════════
# STAGE 3 — Face Alignment
# ══════════════════════════════════════════════════════════════════════════════

def align_face(face_crop: np.ndarray, keypoints: dict) -> np.ndarray:
    """
    Rotate the cropped face so that the line between the eyes is horizontal.
    Falls back to returning the original crop when landmarks are unavailable.
    """
    left_eye = keypoints.get("left_eye")
    right_eye = keypoints.get("right_eye")

    if left_eye is None or right_eye is None:
        return face_crop  # No landmarks → skip alignment

    # Compute angle between the two eyes
    dx = right_eye[0] - left_eye[0]
    dy = right_eye[1] - left_eye[1]
    angle = math.degrees(math.atan2(dy, dx))

    h, w = face_crop.shape[:2]
    center = (w // 2, h // 2)

    rotation_matrix = cv2.getRotationMatrix2D(center, angle, scale=1.0)
    aligned = cv2.warpAffine(
        face_crop, rotation_matrix, (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return aligned


# ══════════════════════════════════════════════════════════════════════════════
# STAGE 4 — Image Resizing
# ══════════════════════════════════════════════════════════════════════════════

def resize_face(face: np.ndarray, target_size: tuple = (299, 299)) -> np.ndarray:
    """Resize the face crop to the required model input dimensions."""
    return cv2.resize(face, target_size, interpolation=cv2.INTER_LINEAR)


# ══════════════════════════════════════════════════════════════════════════════
# STAGE 5 — Data Augmentation (Test-Time Augmentation)
# ══════════════════════════════════════════════════════════════════════════════

def augment_for_tta(face: np.ndarray) -> list:
    """
    Generate augmented copies for Test-Time Augmentation (TTA).
    Returns the original + augmented views so predictions can be averaged.

    Augmentation applied at inference time:
    - Original image
    - Horizontal flip
    - Slight brightness increase (+15)
    - Slight brightness decrease (-15)
    """
    augmented = [face.copy()]

    # Horizontal flip
    augmented.append(cv2.flip(face, 1))

    # Brightness variations
    bright = cv2.convertScaleAbs(face, alpha=1.0, beta=15)
    dark = cv2.convertScaleAbs(face, alpha=1.0, beta=-15)
    augmented.append(bright)
    augmented.append(dark)

    return augmented


# ══════════════════════════════════════════════════════════════════════════════
# STAGE 6 — Normalization
# ══════════════════════════════════════════════════════════════════════════════

def normalize_xception(images: list) -> np.ndarray:
    """
    Normalize for XceptionNet: scale pixels to [-1, 1].
    Input images should be uint8 RGB arrays.
    """
    batch = np.stack(images, axis=0).astype(np.float32)
    batch = batch / 127.5 - 1.0
    return batch


def normalize_efficientnet(images: list) -> np.ndarray:
    """
    Normalize for EfficientNet: keep as float32 in [0, 255] range.
    TF's EfficientNet includes a built-in Rescaling layer that handles
    the conversion internally, so we just cast to float32.
    """
    batch = np.stack(images, axis=0).astype(np.float32)
    return batch


# ══════════════════════════════════════════════════════════════════════════════
# FULL PIPELINE — Convenience entry point
# ══════════════════════════════════════════════════════════════════════════════

def process_face(
    image_path: str,
    target_size: tuple = (299, 299),
    normalize_fn=None,
    use_tta: bool = True,
) -> dict:
    """
    Run the complete face-processing pipeline on an image.

    Returns:
        dict with keys:
        - "faces_detected": int
        - "primary_confidence": float
        - "batch": np.ndarray ready for model inference (N, H, W, 3)
        - "success": bool
        - "error": str | None
    """
    # Load image
    img = cv2.imread(image_path)
    if img is None:
        return {"success": False, "error": "Failed to load image", "batch": None,
                "faces_detected": 0, "primary_confidence": 0.0}

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Stage 1: Face Detection
    faces = detect_faces(img_rgb)
    if not faces:
        return {"success": False, "error": "No faces detected", "batch": None,
                "faces_detected": 0, "primary_confidence": 0.0}

    primary = faces[0]

    # Stage 2: Face Cropping
    face_crop = crop_face(img_rgb, primary)
    if face_crop.size == 0:
        return {"success": False, "error": "Invalid face crop", "batch": None,
                "faces_detected": len(faces), "primary_confidence": float(primary.get("confidence", 0))}

    # Stage 3: Face Alignment
    keypoints = primary.get("keypoints", {})
    aligned = align_face(face_crop, keypoints)

    # Stage 4: Image Resizing
    resized = resize_face(aligned, target_size)

    # Stage 5: Data Augmentation (TTA)
    if use_tta:
        views = augment_for_tta(resized)
    else:
        views = [resized]

    # Stage 6: Normalization
    if normalize_fn is not None:
        batch = normalize_fn(views)
    else:
        # Default: scale to [0, 1]
        batch = np.stack(views, axis=0).astype(np.float32) / 255.0

    return {
        "success": True,
        "error": None,
        "batch": batch,
        "faces_detected": len(faces),
        "primary_confidence": round(float(primary.get("confidence", 0)), 4),
    }
