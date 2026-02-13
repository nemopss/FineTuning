import gradio as gr
import numpy as np

def predict(img):
    return {"pizza": 0.9, "sushi": 0.1}

iface = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil"),
    outputs=gr.Label(),
)

if __name__ == "__main__":
    iface.launch(share=True)
