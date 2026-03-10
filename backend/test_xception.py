import sys
sys.path.insert(0, ".")
from services.methods import xception
import tempfile
import os
import numpy as np
from PIL import Image

# Create synthetic dummy image for testing
w, h = 512, 512
img_array = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
test_path = os.path.join(tempfile.gettempdir(), "test_xception.jpg")
Image.fromarray(img_array).save(test_path)

print("Starting Xception Test...")
res = xception.analyze(test_path)
print("Result:")
for k, v in res.items():
    print(f"  {k}: {v}")

print("\nTesting full orchestrator...")
from services.detector import run_full_analysis
full_res = run_full_analysis(test_path)
print(f"Overall Score: {full_res['overall_score']}")
print(f"Verdict: {full_res['verdict']}")

os.remove(test_path)
