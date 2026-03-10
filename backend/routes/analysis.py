"""
Analysis Routes - File upload and URL analysis endpoints.
"""

from fastapi import APIRouter, UploadFile, File, HTTPException
from pydantic import BaseModel
from services.detector import run_full_analysis
from services.media_processor import download_from_url, extract_frames, cleanup_temp_files
from utils.helpers import save_upload, get_media_type, cleanup
import numpy as np

router = APIRouter(prefix="/api/analyze", tags=["analysis"])


class UrlRequest(BaseModel):
    url: str


def _get_verdict(fake_percentage: float) -> tuple:
    """Get consistent verdict and confidence from a percentage score."""
    if fake_percentage >= 50:
        return "FAKE — AI-Generated or Deepfake Detected", "high" if fake_percentage >= 70 else "medium"
    else:
        return "REAL — Authentic Media", "high" if fake_percentage <= 30 else "medium"


def _analyze_video_frames(frames: list) -> dict:
    """
    Analyze video frames and aggregate results.
    Uses a weighted combination of avg + high-percentile scores,
    so consistently suspicious frames flag the video even if a few look clean.
    """
    frame_results = []
    for frame_path in frames:
        frame_result = run_full_analysis(frame_path)
        frame_results.append(frame_result)

    all_fake_sums = [r.get("total_fake_sum", 0.0) for r in frame_results]
    all_real_sums = [r.get("total_real_sum", 0.0) for r in frame_results]

    avg_fake_sum = round(float(np.mean(all_fake_sums)), 2)
    avg_real_sum = round(float(np.mean(all_real_sums)), 2)

    is_fake = avg_fake_sum >= avg_real_sum
    
    # Keep the overall score synced with average fake percentage for the main circle (0-100)
    all_scores = [r.get("overall_score", 50.0) for r in frame_results]
    combined_score = round(float(np.mean(all_scores)), 2)

    # Aggregate per-method scores: use 80th percentile across frames per method
    method_count = len(frame_results[0]["methods"]) if frame_results else 0
    aggregated_methods = []

    for method_idx in range(method_count):
        method_scores = [r["methods"][method_idx]["score"]
                         for r in frame_results if method_idx < len(r["methods"])]
        sorted_m = sorted(method_scores)
        p80_m_idx = int(len(sorted_m) * 0.8)
        method_combined = round(float(sorted_m[min(p80_m_idx, len(sorted_m) - 1)]), 2)

        base_method = frame_results[0]["methods"][method_idx]
        aggregated_methods.append({
            "method": base_method["method"],
            "score": method_combined,
            "description": base_method["description"],
            "details": base_method.get("details", {}),
            "status": base_method.get("status", "completed"),
        })

    verdict = "FAKE — AI-Generated or Deepfake Detected" if is_fake else "REAL — Authentic Media"
    confidence = "high" if abs(avg_fake_sum - avg_real_sum) > 100 else "medium"

    return {
        "overall_score": combined_score,
        "verdict": verdict,
        "confidence": confidence,
        "real_percentage": round(100.0 - combined_score, 2),
        "fake_percentage": combined_score,
        "total_fake_sum": avg_fake_sum,
        "total_real_sum": avg_real_sum,
        "methods": aggregated_methods,
    }


@router.post("/upload")
async def analyze_upload(file: UploadFile = File(...)):
    """Analyze an uploaded image or video for deepfake indicators."""
    
    media_type = get_media_type(file.filename)
    if media_type == "unknown":
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Please upload an image (JPG, PNG, WebP) or video (MP4, WebM, MOV)."
        )
    
    contents = await file.read()
    file_path = save_upload(contents, file.filename)
    temp_files = [file_path]
    
    try:
        if media_type == "image":
            result = run_full_analysis(file_path)
            result["media_type"] = "image"
            result["filename"] = file.filename
        else:
            # Video: extract frames and analyze
            frames = extract_frames(file_path, max_frames=15)
            temp_files.extend(frames)
            
            if not frames:
                raise HTTPException(status_code=400, detail="Could not extract frames from video")
            
            result = _analyze_video_frames(frames)
            result["media_type"] = "video"
            result["filename"] = file.filename
            result["frames_analyzed"] = len(frames)
        
        return result
        
    finally:
        for f in temp_files:
            cleanup(f)


@router.post("/url")
async def analyze_url(req: UrlRequest):
    """Download media from URL and analyze for deepfake indicators."""
    
    url = req.url.strip()
    if not url:
        raise HTTPException(status_code=400, detail="URL is required")
    
    download_result = download_from_url(url)
    
    if not download_result["success"]:
        raise HTTPException(
            status_code=400,
            detail=f"Failed to download media: {download_result.get('error', 'Unknown error')}"
        )
    
    file_path = download_result["path"]
    media_type = download_result["type"]
    temp_files = [file_path]
    
    try:
        if media_type == "image":
            result = run_full_analysis(file_path)
            result["media_type"] = "image"
            result["source_url"] = url
        else:
            # Video: extract frames and analyze
            frames = extract_frames(file_path, max_frames=15)
            temp_files.extend(frames)
            
            if not frames:
                raise HTTPException(status_code=400, detail="Could not extract frames from downloaded video")
            
            result = _analyze_video_frames(frames)
            result["media_type"] = "video"
            result["source_url"] = url
            result["frames_analyzed"] = len(frames)
        
        return result
        
    finally:
        for f in temp_files:
            cleanup(f)
