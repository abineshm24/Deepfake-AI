"""
Vision Transformer (ViT) Detection Method using HuggingFace Transformers.
This method uses a pre-trained deepfake classification model that automatically
downloads its weights on the first run, providing genuine ML-based detection.
"""

import os
import io
import time
from PIL import Image

# Lazy import so we don't crash at startup if transformers isn't ready
_classifier = None
_load_error = None

# We use a popular, highly-downloaded ViT classification model for deepfake detection
MODEL_NAME = "dima806/deepfake_vs_real_image_detection"


def _get_classifier():
    """Lazy load the HuggingFace pipeline."""
    global _classifier, _load_error
    if _classifier is not None:
        return _classifier
    if _load_error is not None:
        return None

    try:
        from transformers import pipeline
        # This will auto-download the model to ~/.cache/huggingface on first run
        _classifier = pipeline("image-classification", model=MODEL_NAME)
        return _classifier
    except Exception as e:
        import traceback
        _load_error = f"Failed to load ViT model: {str(e)}\n{traceback.format_exc()}"
        return None


def analyze(image_path: str) -> dict:
    """
    Analyze image using HuggingFace Vision Transformer (ViT).
    Returns score 0-100 (higher = fake).
    """
    start_time = time.time()
    
    if not os.path.exists(image_path):
        return _error_result("Image file not found")

    classifier = _get_classifier()
    if classifier is None:
        return _error_result(f"Model initialization failed. Error: {_load_error}")

    try:
        # Load image via PIL (transformers pipeline expects PIL images)
        img = Image.open(image_path).convert("RGB")
        
        # Run inference
        results = classifier(img)
        
        # results is a list of dicts like: [{'label': 'fake', 'score': 0.99}, {'label': 'real', 'score': 0.01}]
        # We need to extract the 'fake' score (or 'deepfake', etc.)
        fake_score = 0.5  # default
        
        for res in results:
            label = res['label'].lower()
            if 'fake' in label:
                fake_score = res['score']
                break
        else:
            # If the model labels are different, we check for 'real' and invert
            for res in results:
                label = res['label'].lower()
                if 'real' in label or 'original' in label:
                    fake_score = 1.0 - res['score']
                    break
                    
        # Convert to 0-100 scale
        final_score = float(fake_score * 100.0)
        
        elapsed = round(time.time() - start_time, 2)
        
        return {
            "method": "Vision Transformer (ViT)",
            "score": round(final_score, 2),
            "status": "completed",
            "description": "Zero-shot ML classification using pre-trained HuggingFace ViT model.",
            "details": {
                "model": MODEL_NAME,
                "confidence": round(results[0]['score'] * 100, 2),
                "top_label": results[0]['label'],
                "processing_time_sec": elapsed
            }
        }
        
    except Exception as e:
        return _error_result(f"Inference failed: {str(e)}")


def _error_result(error_msg: str) -> dict:
    return {
        "method": "Vision Transformer (ViT)",
        "score": 50,  # Neutral baseline
        "status": "error",
        "description": "Vision Transformer analysis failed.",
        "details": {"error": error_msg}
    }
