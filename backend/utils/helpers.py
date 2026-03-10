"""
Utility helpers for file handling.
"""

import os
import uuid
import tempfile
from PIL import Image


TEMP_DIR = os.path.join(tempfile.gettempdir(), "deepfake_ai")
os.makedirs(TEMP_DIR, exist_ok=True)

ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".webm", ".mkv", ".avi", ".mov"}


def save_upload(file_bytes: bytes, filename: str) -> str:
    """Save uploaded file to temp directory and return path."""
    ext = os.path.splitext(filename)[1].lower()
    unique_name = f"{uuid.uuid4()}{ext}"
    file_path = os.path.join(TEMP_DIR, unique_name)
    
    with open(file_path, "wb") as f:
        f.write(file_bytes)
    
    return file_path


def get_media_type(filename: str) -> str:
    """Determine if file is image or video based on extension."""
    ext = os.path.splitext(filename)[1].lower()
    if ext in ALLOWED_IMAGE_EXTENSIONS:
        return "image"
    elif ext in ALLOWED_VIDEO_EXTENSIONS:
        return "video"
    return "unknown"


def ensure_jpeg(image_path: str) -> str:
    """Convert image to JPEG if needed (for ELA analysis)."""
    ext = os.path.splitext(image_path)[1].lower()
    if ext in [".jpg", ".jpeg"]:
        return image_path
    
    try:
        img = Image.open(image_path).convert("RGB")
        jpeg_path = os.path.splitext(image_path)[0] + ".jpg"
        img.save(jpeg_path, "JPEG", quality=95)
        return jpeg_path
    except:
        return image_path


def cleanup(path: str):
    """Remove a file if it exists."""
    try:
        if path and os.path.exists(path):
            os.remove(path)
    except:
        pass
