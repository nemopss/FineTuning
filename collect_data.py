import os
import time
import requests
import sys
import logging
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Add current directory to path to pick up locally installed packages
sys.path.append(os.getcwd())

try:
    from duckduckgo_search import DDGS
except ImportError:
    logging.error("Could not import duckduckgo_search. Please ensure it is installed.")
    sys.exit(1)

# Configuration
CLASSES = ["cat", "dog", "hamster"]
IMAGES_PER_CLASS = 100
OUTPUT_DIR = Path("data/raw")

def download_image(url, save_path):
    try:
        response = requests.get(url, timeout=5)
        if response.status_code == 200:
            with open(save_path, 'wb') as f:
                f.write(response.content)
            return True
    except Exception as e:
        # specific errors can be logged if needed, but for bulk download we often ignore
        pass
    return False

def main():
    if not OUTPUT_DIR.exists():
        OUTPUT_DIR.mkdir(parents=True)

    ddgs = DDGS()

    for class_name in CLASSES:
        logging.info(f"Starting collection for {class_name}...")
        class_dir = OUTPUT_DIR / class_name
        class_dir.mkdir(exist_ok=True)
        
        existing_images = len(list(class_dir.glob("*")))
        if existing_images >= IMAGES_PER_CLASS:
            logging.info(f"  Already have {existing_images} images for {class_name}, skipping.")
            continue

        try:
            # Search for images
            results = ddgs.images(
                keywords=class_name,
                max_results=150, # Request more
            )
            
            count = existing_images
            for i, result in enumerate(results):
                if count >= IMAGES_PER_CLASS:
                    break
                
                url = result.get('image')
                if not url: continue
                
                # Simple extension check/guess
                ext = "jpg"
                if ".png" in url.lower(): ext = "png"
                elif ".jpeg" in url.lower(): ext = "jpeg"
                elif ".webp" in url.lower(): ext = "webp"
                
                filename = f"{class_name}_{count}.{ext}"
                save_path = class_dir / filename
                
                if save_path.exists():
                    count += 1
                    continue

                if download_image(url, save_path):
                    logging.info(f"  Downloaded {filename}")
                    count += 1
                else:
                    logging.warning(f"  Failed to download {url}")
                
                time.sleep(0.1)
            
            logging.info(f"Finished collecting images for {class_name}. Total: {count}")
            # Sleep to avoid rate limits between classes
            logging.info("Sleeping for 15 seconds to respect rate limits...")
            time.sleep(15)

        except Exception as e:
            logging.error(f"Error searching for {class_name}: {e}")
            logging.info("Sleeping for 15 seconds due to error...")
            time.sleep(15)

if __name__ == "__main__":
    main()
