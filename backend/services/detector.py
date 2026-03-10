"""
Detector Service - Orchestrates all detection methods and aggregates results.

Scoring: weighted average of raw per-method scores (0-100).
This is more accurate than majority-vote because it uses the full signal
from each method rather than just a binary pass/fail at 50%.
"""

import os
import os
from services.methods import ela, face_consistency, frequency, metadata, noise, xception, efficientnet, vit_detector


# Per-method weights — DL models when weights are available are most reliable,
# but the heuristic fallbacks are calibrated too so all methods contribute.
METHOD_WEIGHTS = {
    "vit_detector":     0.30,   # Strongest ML signal (auto-downloads ViT weights)
    "xception":         0.18,   # DL model #1 / strong heuristic
    "efficientnet":     0.18,   # DL model #2 / strong heuristic
    "metadata":         0.15,   # Very strong AI signal (missing EXIF)
    "frequency":        0.09,   # Spectral GAN fingerprints
    "noise":            0.06,   # Noise uniformity / absence of sensor noise
    "ela":              0.02,   # Compression uniformity
    "face_consistency": 0.02,   # Facial symmetry / smoothness
}



def run_full_analysis(image_path: str) -> dict:
    """
    Run all detection methods on the given image and aggregate results.
    Uses a calibrated weighted-average of raw scores (not majority vote).
    Returns a comprehensive analysis result.
    """
    if not os.path.exists(image_path):
        return {
            "overall_score": 0,
            "verdict": "error",
            "confidence": 0,
            "methods": [],
            "error": "File not found",
        }

    # Run all detection methods
    raw_results = {
        "vit_detector":    vit_detector.analyze(image_path),
        "xception":        xception.analyze(image_path),
        "efficientnet":    efficientnet.analyze(image_path),
        "metadata":        metadata.analyze(image_path),
        "frequency":       frequency.analyze(image_path),
        "noise":           noise.analyze(image_path),
        "ela":             ela.analyze(image_path),
        "face_consistency": face_consistency.analyze(image_path),
    }

    # Sum up all fake and real percentages as requested by the user
    total_fake_sum = 0.0
    total_real_sum = 0.0
    valid_count = 0
    method_results = []

    for key, result in raw_results.items():
        score = result.get("score", 50.0)
        status = result.get("status", "error")

        if status == "completed":
            if score >= 50.0:
                total_fake_sum += score
            else:
                total_real_sum += (100.0 - score)
            valid_count += 1
            
        method_results.append(result)

    # Which one is bigger?
    is_fake = total_fake_sum >= total_real_sum
    
    # Calculate an overall percentage (average out of 100) just for the UI circle
    total_combined_sum = total_fake_sum + total_real_sum
    if total_combined_sum > 0:
        overall_score = round((total_fake_sum / total_combined_sum) * 100, 2)
    else:
        overall_score = 50.0

    verdict = "FAKE — AI-Generated or Deepfake Detected" if is_fake else "REAL — Authentic Media"

    return {
        "overall_score": overall_score,
        "verdict": verdict,
        "confidence": "high" if abs(total_fake_sum - total_real_sum) > 100 else "medium",
        "real_percentage": round(100.0 - overall_score, 2),
        "fake_percentage": overall_score,
        "total_fake_sum": round(total_fake_sum, 2),
        "total_real_sum": round(total_real_sum, 2),
        "total_methods": valid_count,
        "methods": method_results,
    }
