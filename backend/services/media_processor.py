"""
Media Processor - Downloads media from URLs and extracts frames from videos.
Supports YouTube Shorts, Instagram Reels, and direct media URLs.
"""

import os
import tempfile
import subprocess
import cv2
import uuid


TEMP_DIR = os.path.join(tempfile.gettempdir(), "deepfake_ai")
os.makedirs(TEMP_DIR, exist_ok=True)


def download_from_url(url: str) -> dict:
    """
    Download media from a URL using yt-dlp.
    Returns path to downloaded file and media type.
    """
    try:
        output_id = str(uuid.uuid4())[:8]
        output_path = os.path.join(TEMP_DIR, f"download_{output_id}.%(ext)s")
        
        cmd = [
            "yt-dlp",
            "--no-playlist",
            "--max-filesize", "50M",
            "-o", output_path,
            "--format", "best[ext=mp4]/best",
            url
        ]
        
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=120
        )
        
        if result.returncode != 0:
            # Try as direct download
            cmd_direct = [
                "yt-dlp",
                "--no-playlist",
                "-o", output_path,
                url
            ]
            result = subprocess.run(
                cmd_direct,
                capture_output=True,
                text=True,
                timeout=120
            )
        
        # Find the downloaded file
        for f in os.listdir(TEMP_DIR):
            if f.startswith(f"download_{output_id}"):
                file_path = os.path.join(TEMP_DIR, f)
                ext = os.path.splitext(f)[1].lower()
                
                if ext in [".mp4", ".webm", ".mkv", ".avi", ".mov"]:
                    return {"path": file_path, "type": "video", "success": True}
                else:
                    return {"path": file_path, "type": "image", "success": True}
        
        return {"path": None, "type": None, "success": False, "error": "Download completed but file not found"}
        
    except subprocess.TimeoutExpired:
        return {"path": None, "type": None, "success": False, "error": "Download timed out (>120s)"}
    except FileNotFoundError:
        return {"path": None, "type": None, "success": False, "error": "yt-dlp not installed. Install with: pip install yt-dlp"}
    except Exception as e:
        return {"path": None, "type": None, "success": False, "error": str(e)}


def extract_frames(video_path: str, max_frames: int = 5) -> list:
    """
    Extract key frames from a video for analysis.
    Returns list of paths to extracted frame images.
    """
    frames = []
    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return frames
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            return frames
        
        # Select evenly-spaced frames
        frame_indices = [int(i * total_frames / max_frames) for i in range(max_frames)]
        
        for idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret:
                frame_id = str(uuid.uuid4())[:8]
                frame_path = os.path.join(TEMP_DIR, f"frame_{frame_id}.png")
                cv2.imwrite(frame_path, frame)
                frames.append(frame_path)
        
        cap.release()
        
    except Exception:
        pass
    
    return frames


def cleanup_temp_files(paths: list):
    """Remove temporary files."""
    for path in paths:
        try:
            if path and os.path.exists(path):
                os.remove(path)
        except Exception:
            pass
