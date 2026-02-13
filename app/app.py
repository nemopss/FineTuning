import os
import gradio as gr
import onnxruntime as ort
import numpy as np
from PIL import Image

# Configuration
# This should match the training config
# We look for the model in typical output locations
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "outputs", "exp_efficientnet", "model.onnx")

CLASSES = ["cat", "dog", "hamster"] # Alphabetical order is standard for ImageFolder
CLASSES.sort()

def preprocess(image):
    # Resize to 224x224
    image = image.convert("RGB") # Ensure 3 channels
    image = image.resize((224, 224))
    
    # Convert to numpy and normalize
    # Mean: [0.485, 0.456, 0.406], Std: [0.229, 0.224, 0.225]
    img_data = np.array(image).astype(np.float32) / 255.0
    
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    
    img_data = (img_data - mean) / std
    
    # Transpose to (C, H, W)
    img_data = np.transpose(img_data, (2, 0, 1))
    
    # Add batch dimension
    img_data = np.expand_dims(img_data, axis=0).astype(np.float32)
    
    return img_data

def predict(image):
    if image is None:
        return None
        
    try:
        # Preprocess
        input_data = preprocess(image)
        
        # Load model lazily
        if not hasattr(predict, "ort_session"):
            # Common paths to try
            paths_to_try = [
                MODEL_PATH,
                os.path.join(BASE_DIR, "outputs", "exp_resnet", "model.onnx"),
                "outputs/exp_efficientnet/model.onnx",
                "outputs/exp_resnet/model.onnx",
                "model.onnx"
            ]
            
            found_path = None
            for p in paths_to_try:
                if os.path.exists(p):
                    found_path = p
                    break
            
            if not found_path:
                return f"Model not found. Please run training first. Searched: {paths_to_try}"
                
            predict.ort_session = ort.InferenceSession(found_path)

        # Inference
        onnx_inputs = {predict.ort_session.get_inputs()[0].name: input_data}
        onnx_outputs = predict.ort_session.run(None, onnx_inputs)
        
        # Postprocess
        scores = onnx_outputs[0][0]
        # Softmax
        e_x = np.exp(scores - np.max(scores))
        softmax_scores = e_x / e_x.sum()
        
        # Return dict of {label: score}
        result = {CLASSES[i]: float(softmax_scores[i]) for i in range(len(CLASSES))}
        return result
        
    except Exception as e:
        return f"Error during prediction: {str(e)}"

# Create interface
iface = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", sources=["upload"], label="Upload Pet Image"),
    outputs=gr.Label(num_top_classes=3, label="Predictions"),
    title="Pet Classifier: Cat, Dog, Hamster",
    description="Upload an image to classify it as Cat, Dog, or Hamster."
)

if __name__ == "__main__":
    iface.launch(share=True)
