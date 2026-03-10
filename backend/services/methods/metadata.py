"""
Metadata Analysis - Examines EXIF and image properties for AI traces.
AI-generated images almost ALWAYS lack proper camera EXIF metadata.
This is one of the strongest signals for AI detection.
"""

from PIL import Image
from PIL.ExifTags import TAGS


# Known editing/AI software signatures
SUSPICIOUS_SOFTWARE = [
    "photoshop", "gimp", "aftereffects", "premiere",
    "davinci", "faceapp", "faceswap", "deepfake",
    "stable diffusion", "midjourney", "dall-e", "dalle",
    "artbreeder", "runway", "synthesia", "reface",
    "comfyui", "automatic1111", "invoke", "novelai",
    "leonardo", "playground", "ideogram", "flux",
    "adobe firefly", "copilot", "gemini", "chatgpt",
    "sora", "kling", "pika", "gen-2", "gen-3",
    "adobe", "lightroom", "capture one", "affinity",
    "pixlr", "canva", "fotor", "snapseed",
    "remini", "lensa", "prisma", "kling ai"
]


def analyze(image_path: str) -> dict:
    """
    Analyze image metadata/EXIF for signs of AI generation.
    Returns a score 0-100 (higher = more likely fake).
    """
    try:
        img = Image.open(image_path)
        
        exif_data = {}
        raw_exif = img.getexif()
        
        if raw_exif:
            for tag_id, value in raw_exif.items():
                tag = TAGS.get(tag_id, tag_id)
                try:
                    exif_data[str(tag)] = str(value)
                except:
                    pass
        
        score = 0
        findings = []
        
        # 1. NO EXIF at all = VERY strong AI signal (most important check)
        if not raw_exif or len(exif_data) == 0:
            score += 45
            findings.append("⚠️ No EXIF metadata — strong indicator of AI-generated content")
        else:
            # 2. Has EXIF but no camera info = suspicious
            has_camera = any(k in exif_data for k in ["Make", "Model", "LensModel", "LensMake"])
            has_original_date = "DateTimeOriginal" in exif_data
            has_gps = any("GPS" in str(k) for k in exif_data.keys())
            has_exposure = any(k in exif_data for k in ["ExposureTime", "FNumber", "ISOSpeedRatings", "FocalLength"])
            
            if not has_camera:
                score += 30
                findings.append("⚠️ No camera manufacturer/model in metadata")
            
            if not has_original_date:
                score += 10
                findings.append("No original capture date found")
            
            if not has_exposure:
                score += 10
                findings.append("No exposure/camera settings found")
            
            if has_camera and has_original_date and has_exposure:
                score -= 15  # Strong indicators of a real photo
                findings.append("✓ Camera metadata looks authentic")
            
            if has_gps:
                score -= 10  # GPS data = very likely real
                findings.append("✓ GPS location data present")
            
            # 3. Check for editing software
            software = exif_data.get("Software", "").lower()
            processing_software = exif_data.get("ProcessingSoftware", "").lower()
            
            for sw in SUSPICIOUS_SOFTWARE:
                if sw in software or sw in processing_software:
                    score += 20
                    findings.append(f"⚠️ AI/editing software detected: {software or processing_software}")
                    break
        
        # 4. Image dimensions — AI images often use specific resolutions
        width, height = img.size
        ai_resolutions = [
            (512, 512), (768, 768), (1024, 1024), (2048, 2048),
            (512, 768), (768, 512), (1024, 768), (768, 1024),
            (1024, 1536), (1536, 1024), (896, 1152), (1152, 896),
            (1280, 720), (720, 1280),
        ]
        
        for ai_w, ai_h in ai_resolutions:
            if width == ai_w and height == ai_h:
                score += 15
                findings.append(f"⚠️ Resolution {width}×{height} is common for AI-generated images")
                break
        
        # 5. Perfect power-of-2 or common AI aspect ratios
        if width > 0 and height > 0:
            ratio = max(width, height) / min(width, height)
            is_power_of_2 = (width & (width - 1) == 0) and (height & (height - 1) == 0)
            if is_power_of_2 and width >= 512:
                score += 10
                findings.append(f"Dimensions are power-of-2 ({width}×{height})")
        
        # 6. Format check
        fmt = img.format
        if fmt == "PNG" and not raw_exif:
            score += 5  # PNG without metadata = likely downloaded/generated
        
        if not findings:
            findings.append("Metadata analysis inconclusive")
        
        score = min(100, max(0, score))
        
        return {
            "method": "Metadata Analysis",
            "score": round(score, 2),
            "details": {
                "exif_fields_count": len(exif_data),
                "has_camera_info": any(k in exif_data for k in ["Make", "Model"]),
                "has_gps": any("GPS" in str(k) for k in exif_data.keys()),
                "image_size": f"{width}×{height}",
                "format": fmt or "unknown",
                "findings": findings
            },
            "description": "Examines EXIF metadata. AI images almost always lack camera information, GPS, and exposure settings.",
            "status": "completed"
        }
        
    except Exception as e:
        return {
            "method": "Metadata Analysis",
            "score": 50,
            "details": {"error": str(e)},
            "description": "Examines EXIF metadata for AI-generation indicators.",
            "status": "error"
        }
