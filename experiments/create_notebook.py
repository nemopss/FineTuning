import json
import os

notebook_content = {
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# Fine-Tuning timm Models\n",
    "\n",
    "This notebook demonstrates the process of fine-tuning models on the Cat, Dog, and Hamster dataset."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "import sys\n",
    "import os\n",
    "sys.path.append(os.path.abspath('..'))\n",
    "\n",
    "from experiments.train import TrainingConfig, main as train_main\n\n",
    "%load_ext autoreload\n",
    "%autoreload 2"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Configuration and Training\n",
    "We can run the training main function which now trains multiple models and saves results."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "train_main()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Evaluation\n",
    "Visualize the results for the models."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "from IPython.display import Image, display\n",
    "print(\"EfficientNet Results:\")\n",
    "display(Image(filename='outputs/exp_efficientnet/learning_curves.png'))\n",
    "display(Image(filename='outputs/exp_efficientnet/confusion_matrix.png'))\n",
    "\n",
    "print(\"\\nResNet Results:\")\n",
    "display(Image(filename='outputs/exp_resnet/learning_curves.png'))\n",
    "display(Image(filename='outputs/exp_resnet/confusion_matrix.png'))"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.8.5"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 4
}

with open("experiments/notebook.ipynb", "w") as f:
    json.dump(notebook_content, f, indent=1)
