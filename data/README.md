# Dataset Description

## Overview
This dataset contains images of three pet classes:
- Cat
- Dog
- Hamster

Each class has at least 30 images collected from the web.

## Structure
- `raw/`: Contains subdirectories for each class with raw images.
- `processed/`: (Optional) Preprocessed images if any.

## Preprocessing
Images are resized and normalized during the training pipeline as specified in `experiments/train.py`.
