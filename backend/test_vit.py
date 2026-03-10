"""Verification test for the Vision Transformer ML deepfake detector."""
import sys
sys.path.insert(0, ".")

import tempfile, os
import numpy as np
from PIL import Image

print("=" * 60)
print("TESTING HUGGINGFACE VIT DEEPFAKE DETECTOR")
print("=" * 60)

# Create a test image (random noise often categorizes as fake but let's test)
w, h = 384, 384
img_array = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
test_path = os.path.join(tempfile.gettempdir(), "test_vit.jpg")
Image.fromarray(img_array).save(test_path)

print("\n[1] Testing vit_detector module directly...")
print("    (This will download the ~350MB model weights if first run)")
from services.methods import vit_detector
r = vit_detector.analyze(test_path)

print("-" * 40)
print(f"Method: {r['method']}")
print(f"Score: {r['score']}")
print(f"Status: {r['status']}")
print(f"Details: {r['details']}")
print("-" * 40)

if r['status'] == 'completed':
    print("\n[2] Testing Full Detector Aggregation (with ViT priority)...")
    from services.detector import run_full_analysis
    full = run_full_analysis(test_path)
    
    print("-" * 40)
    print(f"Overall Score: {full['overall_score']}")
    print(f"Verdict: {full['verdict']} ({full['confidence']})")
    print(f"Methods count: {len(full['methods'])}")
    for m in full['methods']:
        print(f"  {m['method']:30s} -> Score: {m.get('score', 0):6.2f}")
    print("-" * 40)

# Cleanup
os.remove(test_path)

print("\nDONE!")
