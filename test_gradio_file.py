import gradio as gr

def predict(file_obj):
    return f"File uploaded: {file_obj.name}"

iface = gr.Interface(
    fn=predict,
    inputs=gr.File(),
    outputs="text",
)

if __name__ == "__main__":
    iface.launch(share=True)
