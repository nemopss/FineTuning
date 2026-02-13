
import os
import random
import time
import copy
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, List

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import timm
import onnx
import onnxruntime
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# Reproducibility
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

@dataclass
class TrainingConfig:
    # Model
    model_name: str = "efficientnet_b0"
    num_classes: int = 3
    pretrained: bool = True
    freeze_backbone: bool = True
    
    # Data
    data_dir: str = "data/raw"
    batch_size: int = 32
    valid_split: float = 0.2
    image_size: int = 224
    
    # Training
    epochs: int = 15
    learning_rate: float = 0.001
    optimizer: str = "Adam" # or SGD
    scheduler: str = "StepLR" # or ReduceLROnPlateau
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = 42
    
    # Output
    output_dir: str = "./outputs"
    experiment_name: str = "exp_001"

    def __post_init__(self):
        self.output_dir = Path(self.output_dir) / self.experiment_name
        self.output_dir.mkdir(parents=True, exist_ok=True)

def get_transforms(cfg: TrainingConfig):
    # Data Augmentation based on timm recommendations or standard practice
    train_transforms = transforms.Compose([
        transforms.Resize((cfg.image_size, cfg.image_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transforms = transforms.Compose([
        transforms.Resize((cfg.image_size, cfg.image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    return train_transforms, val_transforms

class TransformedSubset(torch.utils.data.Dataset):
    def __init__(self, subset, transform=None):
        self.subset = subset
        self.transform = transform
        
    def __getitem__(self, index):
        x, y = self.subset[index]
        if self.transform:
            x = self.transform(x)
        return x, y
    
    def __len__(self):
        return len(self.subset)

def load_data(cfg: TrainingConfig):
    train_tf, val_tf = get_transforms(cfg)
    
    # We must access original dataset to get raw image. 
    # ImageFolder returns transformed image if transform is passed to it.
    # So we should init ImageFolder WITHOUT transform, then apply in subset.
    
    full_dataset_raw = datasets.ImageFolder(root=cfg.data_dir) # No transform
    
    # Split
    total_size = len(full_dataset_raw)
    val_size = int(total_size * cfg.valid_split)
    train_size = total_size - val_size
    
    train_subset, val_subset = torch.utils.data.random_split(
        full_dataset_raw, [train_size, val_size], generator=torch.Generator().manual_seed(cfg.seed)
    )
    
    train_loader = DataLoader(
        TransformedSubset(train_subset, train_tf), 
        batch_size=cfg.batch_size, 
        shuffle=True,
        num_workers=0
    )
    val_loader = DataLoader(
        TransformedSubset(val_subset, val_tf), 
        batch_size=cfg.batch_size, 
        shuffle=False,
        num_workers=0
    )
    
    return train_loader, val_loader, full_dataset_raw.classes

def train_model(cfg: TrainingConfig, model, train_loader, val_loader, criterion, optimizer, scheduler, num_epochs=25):
    since = time.time()

    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0
    
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}

    for epoch in range(num_epochs):
        print(f'Epoch {epoch}/{num_epochs - 1}')
        print('-' * 10)

        # Each epoch has a training and validation phase
        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()  # Set model to training mode
                loader = train_loader
            else:
                model.eval()   # Set model to evaluate mode
                loader = val_loader

            running_loss = 0.0
            running_corrects = 0

            # Iterate over data.
            for inputs, labels in loader:
                inputs = inputs.to(cfg.device)
                labels = labels.to(cfg.device)

                # zero the parameter gradients
                optimizer.zero_grad()

                # forward
                # track history if only in train
                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    # backward + optimize only if in training phase
                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                # statistics
                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)
            
            if phase == 'train' and scheduler:
                scheduler.step()

            epoch_loss = running_loss / len(loader.dataset)
            epoch_acc = running_corrects.double() / len(loader.dataset)

            print(f'{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')
            
            history[f'{phase}_loss'].append(epoch_loss)
            history[f'{phase}_acc'].append(epoch_acc.item())

            # deep copy the model
            if phase == 'val' and epoch_acc > best_acc:
                best_acc = epoch_acc
                best_model_wts = copy.deepcopy(model.state_dict())

        print()

    time_elapsed = time.time() - since
    print(f'Training complete in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s')
    print(f'Best val Acc: {best_acc:4f}')

    # load best model weights
    model.load_state_dict(best_model_wts)
    return model, history

def export_onnx(model, cfg: TrainingConfig):
    model.eval()
    dummy_input = torch.randn(1, 3, cfg.image_size, cfg.image_size, device=cfg.device)
    onnx_path = cfg.output_dir / "model.onnx"
    
    torch.onnx.export(
        model, 
        dummy_input, 
        onnx_path, 
        export_params=True,
        opset_version=12,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}}
    )
    print(f"Model exported to {onnx_path}")
    return onnx_path

def run_experiment(model_name: str, experiment_name: str):
    cfg = TrainingConfig(model_name=model_name, experiment_name=experiment_name)
    set_seed(cfg.seed)
    
    print(f"\n{'='*20}")
    print(f"Starting experiment: {experiment_name} with {model_name}")
    print(f"{'='*20}\n")
    print(f"Config: {cfg}")
    
    train_loader, val_loader, class_names = load_data(cfg)
    cfg.num_classes = len(class_names)
    print(f"Classes: {class_names}")
    
    # Create model
    print(f"Creating model: {cfg.model_name}")
    model = timm.create_model(cfg.model_name, pretrained=cfg.pretrained, num_classes=cfg.num_classes)
    
    if cfg.freeze_backbone:
        # Freeze all parameters
        for param in model.parameters():
            param.requires_grad = False
        # Unfreeze head
        # timm models usually have 'classifier', 'fc', or 'head'
        # get_classifier() is a safe way to get the last layer
        for param in model.get_classifier().parameters():
            param.requires_grad = True
            
    model = model.to(cfg.device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=cfg.learning_rate)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)
    
    best_model, history = train_model(cfg, model, train_loader, val_loader, criterion, optimizer, scheduler, num_epochs=cfg.epochs)
    
    # Save best PyTorch model
    torch.save(best_model.state_dict(), cfg.output_dir / "best_model.pth")
    
    # Export ONNX
    export_onnx(best_model, cfg)
    
    # Evaluate on validation set for Confusion Matrix
    print("Generating Confusion Matrix...")
    best_model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs = inputs.to(cfg.device)
            outputs = best_model(inputs)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
    
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 8))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(cmap=plt.cm.Blues)
    plt.title(f'Confusion Matrix: {cfg.model_name}')
    plt.savefig(cfg.output_dir / "confusion_matrix.png")
    plt.close()
    
    # Plot learning curves
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Val Loss')
    plt.legend()
    plt.title(f'Loss: {model_name}')
    
    plt.subplot(1, 2, 2)
    plt.plot(history['train_acc'], label='Train Acc')
    plt.plot(history['val_acc'], label='Val Acc')
    plt.legend()
    plt.title(f'Accuracy: {model_name}')
    
    plt.savefig(cfg.output_dir / "learning_curves.png")
    plt.close()
    print(f"Experiment {experiment_name} completed. Results saved to {cfg.output_dir}")

def main():
    # Requirement: at least two models from different families
    models_to_train = [
        ("efficientnet_b0", "exp_efficientnet"),
        ("resnet18", "exp_resnet")
    ]
    
    for model_name, exp_name in models_to_train:
        run_experiment(model_name, exp_name)

if __name__ == "__main__":
    main()
