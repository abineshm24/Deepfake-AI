"""
Frequency Domain Analysis (FFT) - Detects spectral anomalies.
AI/GAN-generated images have characteristic frequency patterns:
- Missing high-frequency details (too smooth)
- Periodic spectral peaks (GAN grid artifacts)
- Unnatural fall-off in frequency distribution
"""

import numpy as np
from PIL import Image


def analyze(image_path: str) -> dict:
    """
    Perform frequency domain analysis using FFT.
    Returns a score 0-100 (higher = more likely fake).
    """
    try:
        img = Image.open(image_path).convert("L")  # Grayscale
        img_array = np.array(img, dtype=np.float64)
        
        h, w = img_array.shape
        
        # 1. FFT Analysis
        f_transform = np.fft.fft2(img_array)
        f_shift = np.fft.fftshift(f_transform)
        magnitude = np.abs(f_shift)
        magnitude_log = np.log(magnitude + 1)
        
        # 2. Radial frequency band analysis
        center_y, center_x = h // 2, w // 2
        Y, X = np.ogrid[:h, :w]
        dist = np.sqrt((X - center_x)**2 + (Y - center_y)**2)
        max_radius = min(center_x, center_y)
        
        # Split into 5 frequency bands
        bands = []
        for i in range(5):
            r_low = max_radius * (i / 5)
            r_high = max_radius * ((i + 1) / 5)
            mask = (dist >= r_low) & (dist < r_high)
            if np.any(mask):
                bands.append(np.mean(magnitude_log[mask]))
            else:
                bands.append(0)
        
        total = sum(bands) + 1e-10
        band_ratios = [b / total for b in bands]
        
        # 3. High-frequency energy ratio
        high_freq_ratio = band_ratios[3] + band_ratios[4]
        mid_freq_ratio = band_ratios[1] + band_ratios[2]
        
        # 4. Spectral flatness (how uniform is the spectrum)
        mag_flat = magnitude_log.flatten()
        mag_flat = mag_flat[mag_flat > 0]
        if len(mag_flat) > 0:
            geometric_mean = np.exp(np.mean(np.log(mag_flat + 1e-10)))
            arithmetic_mean = np.mean(mag_flat)
            spectral_flatness = geometric_mean / (arithmetic_mean + 1e-10)
        else:
            spectral_flatness = 0
        
        # 5. Check for spectral peaks (GAN fingerprints)
        mean_mag = np.mean(mag_flat)
        std_mag = np.std(mag_flat)
        peaks = np.sum(mag_flat > (mean_mag + 2.5 * std_mag))
        peak_ratio = peaks / (len(mag_flat) + 1e-10)
        
        # 6. Frequency fall-off rate (natural images follow ~1/f pattern)
        if len(bands) >= 3 and bands[0] > 0:
            falloff_ratio = bands[-1] / (bands[0] + 1e-10)
        else:
            falloff_ratio = 0
        
        # === Score calculation ===
        score = 0
        
        # AI images often lack high-frequency detail
        if high_freq_ratio < 0.25:
            score += 30  # Missing high freq = AI
        elif high_freq_ratio < 0.30:
            score += 20
        elif high_freq_ratio < 0.35:
            score += 10
        
        # High spectral flatness = unnatural uniformity
        if spectral_flatness > 0.7:
            score += 20
        elif spectral_flatness > 0.5:
            score += 12
        
        # Too many spectral peaks = GAN artifacts
        if peak_ratio > 0.02:
            score += 20
        elif peak_ratio > 0.01:
            score += 10
        
        # Steep frequency fall-off = AI smoothing
        if falloff_ratio < 0.1:
            score += 15
        elif falloff_ratio < 0.2:
            score += 8
        
        # Unusual mid-frequency energy
        if mid_freq_ratio > 0.45:
            score += 15
        
        score = min(100, max(0, score))
        
        return {
            "method": "Frequency Domain Analysis",
            "score": round(score, 2),
            "details": {
                "high_freq_ratio": round(high_freq_ratio, 4),
                "mid_freq_ratio": round(mid_freq_ratio, 4),
                "spectral_flatness": round(float(spectral_flatness), 4),
                "peak_ratio": round(peak_ratio, 6),
                "falloff_ratio": round(float(falloff_ratio), 4),
                "band_ratios": [round(r, 4) for r in band_ratios],
            },
            "description": "Examines the frequency spectrum using FFT. AI images lack high-frequency details and show unnatural spectral patterns.",
            "status": "completed"
        }
        
    except Exception as e:
        return {
            "method": "Frequency Domain Analysis",
            "score": 50,
            "details": {"error": str(e)},
            "description": "Examines the image in the frequency domain (FFT).",
            "status": "error"
        }
