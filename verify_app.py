
import sys
import os
from PIL import Image

# Add app folder to path or run from root
sys.path.append(os.getcwd())

try:
    from app.app import predict, CLASSES
    print("App imported successfully.")
except ImportError as e:
    print(f"Failed to import app: {e}")
    sys.exit(1)

# Create a dummy image
img = Image.new('RGB', (224, 224), color='red')

# Test prediction
print("Testing prediction...")
try:
    result = predict(img)
    print(f"Prediction result: {result}")
    
    if isinstance(result, dict) and len(result) == 3:
        print("Prediction format correct.")
    else:
        print("Prediction format incorrect.")
except Exception as e:
    print(f"Prediction failed: {e}")
    sys.exit(1)
