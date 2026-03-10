"""
Face Consistency Analysis - Detects unnatural face properties.
AI-generated faces often have: too-perfect symmetry, unnaturally smooth skin,
inconsistent lighting, and subtle artifacts around eyes/teeth/hair.
Uses MTCNN from the shared face_pipeline for reliable face detection.
"""

import cv2
import numpy as np
import os

from services.face_pipeline import detect_faces


def analyze(image_path: str) -> dict:
    """
    Analyze face consistency in an image.
    Uses MTCNN for face detection, then checks symmetry, skin, edges, color.
    Returns a score 0-100 (higher = more likely fake).
    """
    try:
        img = cv2.imread(image_path)
        if img is None:
            return _error_result("Could not read image")

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Face detection via MTCNN (with Haar fallback inside pipeline)
        detected = detect_faces(img_rgb)

        # Convert pipeline results to (x, y, w, h) tuples for scoring
        faces = []
        for f in detected:
            bx, by, bw, bh = f["box"]
            faces.append((max(0, bx), max(0, by), bw, bh))

        if len(faces) == 0:
            # No faces — run general image analysis instead
            return _analyze_no_face(img, gray)
        
        face_scores = []
        face_details = []
        
        for (x, y, fw, fh) in faces:
            face_roi = gray[y:y+fh, x:x+fw]
            face_color = img[y:y+fh, x:x+fw]
            
            score = 0
            
            # 1. Symmetry analysis — AI faces are often TOO symmetrical
            left_half = face_roi[:, :fw//2]
            right_half = cv2.flip(face_roi[:, fw//2:], 1)
            min_w = min(left_half.shape[1], right_half.shape[1])
            left_half = left_half[:, :min_w]
            right_half = right_half[:, :min_w]
            symmetry_diff = np.mean(np.abs(left_half.astype(float) - right_half.astype(float)))
            
            # Too perfect symmetry = AI
            if symmetry_diff < 10:
                score += 30
            elif symmetry_diff < 15:
                score += 20
            elif symmetry_diff < 20:
                score += 10
            
            # 2. Skin smoothness — AI faces are unnaturally smooth
            laplacian_var = cv2.Laplacian(face_roi, cv2.CV_64F).var()
            if laplacian_var < 50:
                score += 25  # Very smooth = likely AI
            elif laplacian_var < 150:
                score += 15
            elif laplacian_var < 300:
                score += 8
            
            # 3. Edge analysis — AI faces have fewer natural micro-edges
            edges = cv2.Canny(face_roi, 50, 150)
            edge_density = np.sum(edges > 0) / (fw * fh)
            if edge_density < 0.04:
                score += 20  # Too few edges = too smooth = AI
            elif edge_density < 0.08:
                score += 12
            
            # 4. Color uniformity — AI faces have suspiciously smooth color gradients
            face_hsv = cv2.cvtColor(face_color, cv2.COLOR_BGR2HSV)
            sat_std = np.std(face_hsv[:, :, 1])
            val_std = np.std(face_hsv[:, :, 2])
            
            if sat_std < 15:
                score += 15
            if val_std < 25:
                score += 10
            
            score = min(100, max(0, score))
            face_scores.append(score)
            
            face_details.append({
                "symmetry_diff": round(symmetry_diff, 2),
                "laplacian_variance": round(laplacian_var, 2),
                "edge_density": round(edge_density, 4),
                "saturation_std": round(float(sat_std), 2),
                "value_std": round(float(val_std), 2)
            })
        
        avg_score = np.mean(face_scores)
        
        return {
            "method": "Face Consistency Analysis",
            "score": round(avg_score, 2),
            "details": {
                "faces_detected": len(faces),
                "per_face_analysis": face_details
            },
            "description": "Checks facial symmetry, skin smoothness, edge patterns, and color consistency. AI faces are often too perfect.",
            "status": "completed"
        }
        
    except Exception as e:
        return _error_result(str(e))


def _analyze_no_face(img, gray):
    """When no face is detected, analyze general image properties."""
    h, w = gray.shape
    score = 0
    
    # General smoothness check
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    if laplacian_var < 100:
        score += 30
    elif laplacian_var < 300:
        score += 15
    
    # Edge density
    edges = cv2.Canny(gray, 50, 150)
    edge_density = np.sum(edges > 0) / (h * w)
    if edge_density < 0.05:
        score += 20
    elif edge_density < 0.10:
        score += 10
    
    # Color analysis
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    sat_std = np.std(hsv[:, :, 1])
    if sat_std < 20:
        score += 15
    
    score = min(100, max(0, score))
    
    return {
        "method": "Face Consistency Analysis",
        "score": round(score, 2),
        "details": {
            "faces_detected": 0,
            "laplacian_variance": round(laplacian_var, 2),
            "edge_density": round(edge_density, 4),
            "note": "No faces found — analyzed general image smoothness"
        },
        "description": "No faces detected. Analyzed general image smoothness and texture patterns for AI-generation signs.",
        "status": "completed"
    }


def _error_result(error_msg: str) -> dict:
    return {
        "method": "Face Consistency Analysis",
        "score": 50,
        "details": {"error": error_msg},
        "description": "Checks facial geometry, symmetry, and proportions.",
        "status": "error"
    }
