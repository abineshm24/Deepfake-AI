import sys
from transformers import pipeline
from PIL import Image
import numpy as np

try:
    classifier = pipeline("image-classification", model="dima806/deepfake_vs_real_image_detection")
    img = Image.fromarray(np.random.randint(0, 255, (380, 380, 3), dtype=np.uint8))
    res = classifier(img)
    print("RAW RESULTS:", res)
except Exception as e:
    import traceback
    traceback.print_exc()
