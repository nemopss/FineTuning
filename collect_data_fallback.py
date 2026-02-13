import os
import time
import requests
import hashlib # to check for duplicates if possible, or just ignore for now
from pathlib import Path

# Configuration
CLASSES = ["cat", "dog", "hamster"]
IMAGES_PER_CLASS = 100
OUTPUT_DIR = Path("data/raw")

def download_image(url, save_path):
    try:
        # LoremFlickr redirects, so allow_redirects=True is default
        response = requests.get(url, timeout=10)
        if response.status_code == 200:
            with open(save_path, 'wb') as f:
                f.write(response.content)
            return True
    except Exception as e:
        print(f"Error: {e}")
    return False

def main():
    if not OUTPUT_DIR.exists():
        OUTPUT_DIR.mkdir(parents=True)

    for class_name in CLASSES:
        print(f"Collecting images for {class_name}...")
        class_dir = OUTPUT_DIR / class_name
        class_dir.mkdir(exist_ok=True)
        
        existing_images = len(list(class_dir.glob("*")))
        needed = IMAGES_PER_CLASS - existing_images
        
        if needed <= 0:
            print(f"  Already have {existing_images} images for {class_name}, skipping.")
            continue
            
        print(f"  Need {needed} more images.")
        
        count = existing_images
        failures = 0
        
        while count < IMAGES_PER_CLASS:
            # Use random parameters to bust cache if needed, but LoremFlickr usually gives random
            # Just hitting the URL is enough.
            # Adding 'random' query param might help
            url = f"https://loremflickr.com/320/240/{class_name}/all?random={count}"
            
            filename = f"{class_name}_{count}_fallback.jpg"
            save_path = class_dir / filename
            
            if download_image(url, save_path):
                print(f"  Downloaded {filename}")
                count += 1
                failures = 0
            else:
                print(f"  Failed to download from {url}")
                failures += 1
            
            if failures > 10:
                print("Too many failures, skipping class.")
                break
                
            time.sleep(0.2) # Be polite but faster

if __name__ == "__main__":
    main()
