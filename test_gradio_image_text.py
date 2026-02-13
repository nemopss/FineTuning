import gradio as gr

def predict(img):
    return "pizza: 0.9, sushi: 0.1"

iface = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil"),
    outputs="text",
)

if __name__ == "__main__":
    iface.launch(share=True)
