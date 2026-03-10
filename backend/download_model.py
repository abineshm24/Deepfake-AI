import os
import time

print("=" * 60)
print("PRE-DOWNLOADING VISION TRANSFORMER (ViT) MODEL")
print("=" * 60)
print("This will download a ~350MB model locally to your computer.")
print("You only ever have to do this once. It will make your analysis fast!")
print("NOTE: The 'Unauthenticated requests' warning is completely normal.\n")

start = time.time()
try:
    from transformers import pipeline
    # Downloads the model to your huggingface cache
    model = pipeline("image-classification", model="dima806/deepfake_vs_real_image_detection")
    elapsed = round(time.time() - start, 1)
    print(f"\n✅ SUCCESS! Model downloaded and cached in {elapsed} seconds.")
    print("You can now start your backend with: uvicorn main:app --reload")
except Exception as e:
    print(f"\n❌ ERROR downloading model: {e}")
