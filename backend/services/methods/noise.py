"""
Noise Pattern Analysis - Detects AI-typical noise characteristics.
AI-generated images have unnaturally clean/uniform noise patterns.
Real photos have natural sensor noise that varies with ISO, lighting, etc.
"""

import numpy as np
from PIL import Image
from scipy import ndimage


def analyze(image_path: str) -> dict:
    """
    Analyze noise patterns across the image for AI-generation signs.
    Returns a score 0-100 (higher = more likely fake).
    """
    try:
        img = Image.open(image_path).convert("RGB")
        img_array = np.array(img, dtype=np.float64)
        
        h, w = img_array.shape[:2]
        
        # 1. Extract noise residual using median filter
        noise_residuals = []
        for channel in range(3):
            channel_data = img_array[:, :, channel]
            median_filtered = ndimage.median_filter(channel_data, size=3)
            noise = channel_data - median_filtered
            noise_residuals.append(noise)
        
        noise_combined = np.stack(noise_residuals, axis=-1)
        
        # 2. Overall noise statistics
        noise_magnitude = np.abs(noise_combined)
        overall_noise_mean = np.mean(noise_magnitude)
        overall_noise_std = np.std(noise_magnitude)
        
        # 3. Block-level noise analysis
        block_size = max(min(h, w) // 8, 16)
        block_variances = []
        block_means = []
        
        for i in range(0, h - block_size, block_size):
            for j in range(0, w - block_size, block_size):
                block = noise_magnitude[i:i+block_size, j:j+block_size]
                block_variances.append(np.var(block))
                block_means.append(np.mean(block))
        
        if not block_variances:
            return _error_result("Image too small for noise analysis")
        
        # Coefficient of variation of block noise
        noise_cv = np.std(block_means) / (np.mean(block_means) + 1e-10)
        
        # 4. How many blocks have extremely low noise (AI-clean patches)
        very_low_noise = sum(1 for m in block_means if m < 0.5)
        low_noise_ratio = very_low_noise / len(block_means)
        
        # 5. Noise distribution shape (real sensor noise is ~Gaussian)
        all_noise = noise_combined.flatten()
        noise_std = np.std(all_noise)
        if noise_std > 0:
            kurtosis = np.mean(((all_noise - np.mean(all_noise)) / noise_std) ** 4) - 3
        else:
            kurtosis = 0
        
        # 6. Channel noise consistency (AI images often have same noise per channel)
        channel_stds = [np.std(noise_residuals[c]) for c in range(3)]
        channel_std_cv = np.std(channel_stds) / (np.mean(channel_stds) + 1e-10)
        
        # === Score calculation ===
        score = 0
        
        # Very low noise = AI-generated (real cameras always have some noise)
        if overall_noise_mean < 0.8:
            score += 35  # Unnaturally clean
        elif overall_noise_mean < 1.5:
            score += 25
        elif overall_noise_mean < 2.5:
            score += 15
        
        # Too uniform noise across blocks = AI
        if noise_cv < 0.2:
            score += 20  # Suspiciously uniform noise
        elif noise_cv < 0.4:
            score += 10
        
        # Many clean patches = AI smoothing
        if low_noise_ratio > 0.5:
            score += 15
        elif low_noise_ratio > 0.3:
            score += 8
        
        # Non-Gaussian noise (high kurtosis) = synthetic
        if abs(kurtosis) > 5:
            score += 15
        elif abs(kurtosis) > 2:
            score += 8
        
        # Very consistent channel noise = AI (real cameras have channel-specific noise)
        if channel_std_cv < 0.05:
            score += 15
        elif channel_std_cv < 0.1:
            score += 8
        
        score = min(100, max(0, score))
        
        return {
            "method": "Noise Pattern Analysis",
            "score": round(score, 2),
            "details": {
                "overall_noise_mean": round(float(overall_noise_mean), 4),
                "noise_cv": round(float(noise_cv), 4),
                "low_noise_block_ratio": round(low_noise_ratio, 4),
                "kurtosis": round(float(kurtosis), 4),
                "channel_noise_cv": round(float(channel_std_cv), 4),
            },
            "description": "Analyzes noise residuals. AI images have unnaturally clean, uniform noise patterns compared to real camera sensor noise.",
            "status": "completed"
        }
        
    except Exception as e:
        return _error_result(str(e))


def _error_result(error_msg: str) -> dict:
    return {
        "method": "Noise Pattern Analysis",
        "score": 50,
        "details": {"error": error_msg},
        "description": "Analyzes noise pattern consistency.",
        "status": "error"
    }
