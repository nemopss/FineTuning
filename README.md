# Fine-Tuning timm Models

This project demonstrates fine-tuning pretrained `timm` models on a custom dataset of 3 classes: Cat, Dog, and Hamster.

## Project Structure

- `data/`: Contains raw images and dataset description.
- `experiments/`: Jupyter notebooks and training scripts.
- `app/`: Local Gradio/Streamlit application for inference.
- `requirements.txt`: Python dependencies.

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Collect data:
   ```bash
   python collect_data.py
   ```

3. Run experiments:
   Open `experiments/notebook.ipynb` in Jupyter Lab.

4. Train final model:
   ```bash
   python experiments/train.py
   ```

5. Run the app:
   ```bash
   python app/app.py
   ```
