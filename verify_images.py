
import os
from pathlib import Path
from PIL import Image
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')

def verify_images(data_dir):
    data_dir = Path(data_dir)
    exts = ['.jpg', '.jpeg', '.png', '.webp']
    
    for class_dir in data_dir.iterdir():
        if not class_dir.is_dir(): continue
        
        logging.info(f"Verifying {class_dir.name}...")
        for img_path in class_dir.iterdir():
            if img_path.suffix.lower() not in exts: continue
            
            try:
                with Image.open(img_path) as img:
                    img.verify() # Check for corruption
            except Exception as e:
                logging.warning(f"Corrupt image found and removed: {img_path} ({e})")
                img_path.unlink()

if __name__ == "__main__":
    verify_images("data/raw")
