import gradio as gr
import numpy as np
from PIL import Image

def predict(img):
    return "pizza: 0.9, sushi: 0.1"

with gr.Blocks() as demo:
    gr.Markdown("## Food Classifier")
    with gr.Row():
        inp = gr.Image(type="pil")
        out = gr.Textbox()
    btn = gr.Button("Classify")
    btn.click(fn=predict, inputs=inp, outputs=out)

if __name__ == "__main__":
    demo.launch(share=True)
