"""
ELA (Error Level Analysis) - Detects JPEG re-compression artifacts.
AI-generated images often show very UNIFORM ELA patterns (too perfect),
while edited/manipulated images show inconsistent compression levels.
"""

import io
import numpy as np
from PIL import Image


def analyze(image_path: str) -> dict:
    """
    Perform Error Level Analysis on an image.
    Returns a score 0-100 (higher = more likely manipulated/AI).
    """
    try:
        original = Image.open(image_path).convert("RGB")
        
        # Re-save at known quality
        buffer = io.BytesIO()
        original.save(buffer, "JPEG", quality=90)
        buffer.seek(0)
        resaved = Image.open(buffer).convert("RGB")
        
        orig_array = np.array(original, dtype=np.float64)
        resaved_array = np.array(resaved, dtype=np.float64)
        
        diff = np.abs(orig_array - resaved_array)
        
        # === Key metrics ===
        mean_diff = np.mean(diff)
        std_diff = np.std(diff)
        max_diff = np.max(diff)
        
        # Block-level analysis
        h, w = diff.shape[:2]
        block_size = max(min(h, w) // 10, 8)
        
        block_means = []
        for i in range(0, h - block_size, block_size):
            for j in range(0, w - block_size, block_size):
                block = diff[i:i+block_size, j:j+block_size]
                block_means.append(np.mean(block))
        
        if not block_means:
            block_means = [mean_diff]
        
        block_variance = np.var(block_means)
        block_cv = np.std(block_means) / (np.mean(block_means) + 1e-10)
        
        score = 0
        
        # 1. VERY UNIFORM ELA = AI-generated (too perfect compression)
        # Real photos have varied ELA, AI images are suspiciously uniform
        if block_cv < 0.3:
            score += 35  # Suspiciously uniform = likely AI
        elif block_cv < 0.5:
            score += 20
        
        # 2. Very low mean difference = image never went through real camera JPEG pipeline
        if mean_diff < 3.0:
            score += 25  # Too clean = likely synthetic
        elif mean_diff < 5.0:
            score += 15
        
        # 3. Low standard deviation = uniform compression = synthetic
        if std_diff < 3.0:
            score += 20
        elif std_diff < 5.0:
            score += 10
        
        # 4. High block variance = splicing/editing detected
        if block_variance > 50:
            score += 20
        elif block_variance > 20:
            score += 10
        
        score = min(100, max(0, score))
        
        return {
            "method": "Error Level Analysis (ELA)",
            "score": round(score, 2),
            "details": {
                "mean_difference": round(mean_diff, 4),
                "std_difference": round(std_diff, 4),
                "max_difference": round(float(max_diff), 4),
                "block_variance": round(float(block_variance), 4),
                "block_cv": round(float(block_cv), 4),
            },
            "description": "Analyzes JPEG compression artifacts. AI-generated images show suspiciously uniform compression, while manipulated images show inconsistencies.",
            "status": "completed"
        }
        
    except Exception as e:
        return {
            "method": "Error Level Analysis (ELA)",
            "score": 50,
            "details": {"error": str(e)},
            "description": "Analyzes JPEG compression artifacts.",
            "status": "error"
        }
