"""
Unsplash Dataset Downloader
Downloads Unsplash Lite dataset (25k images) with keywords.
Commercial use allowed.
Applies light optimization to oversized images.
"""

import os
import csv
import asyncio
import aiohttp
import aiofiles
import zipfile
import urllib.request
from pathlib import Path
from tqdm.asyncio import tqdm_asyncio
from tqdm import tqdm
from PIL import Image
from io import BytesIO

# Config
DATASET_URL = "https://unsplash.com/data/lite/latest"
DATA_DIR = "unsplash_data"
IMAGES_DIR = "unsplash_images"
MAX_CONCURRENT = 20
TIMEOUT = 30
IMAGE_WIDTH = 640  # Unsplash allows size params in URL

# Image optimization settings
MAX_DIMENSION = 1280
MAX_FILE_SIZE = 500 * 1024  # 500KB
JPEG_QUALITY = 85


def optimize_image(content: bytes) -> bytes:
    """
    Light optimization: only resize if too large.
    Preserves original if already reasonable size.
    """
    if len(content) <= MAX_FILE_SIZE:
        return content
    
    try:
        img = Image.open(BytesIO(content))
        
        if img.mode in ('RGBA', 'P'):
            img = img.convert('RGB')
        
        width, height = img.size
        if width > MAX_DIMENSION or height > MAX_DIMENSION:
            ratio = min(MAX_DIMENSION / width, MAX_DIMENSION / height)
            new_size = (int(width * ratio), int(height * ratio))
            img = img.resize(new_size, Image.LANCZOS)
        
        output = BytesIO()
        img.save(output, format='JPEG', quality=JPEG_QUALITY, optimize=True)
        result = output.getvalue()
        
        return result if len(result) < len(content) else content
    
    except Exception:
        return content


def download_dataset():
    """Download and extract Unsplash Lite dataset."""
    os.makedirs(DATA_DIR, exist_ok=True)
    zip_path = os.path.join(DATA_DIR, "unsplash-lite.zip")
    
    if os.path.exists(os.path.join(DATA_DIR, "photos.tsv000")):
        print("Dataset already extracted")
        return
    
    if not os.path.exists(zip_path):
        print(f"Downloading Unsplash Lite dataset...")
        print(f"(You may need to download manually from {DATASET_URL})")
        print(f"Save as: {zip_path}")
        
        # Try direct download (may require browser/login)
        try:
            urllib.request.urlretrieve(DATASET_URL, zip_path)
        except Exception as e:
            print(f"\nAutomatic download failed: {e}")
            print(f"\nManual steps:")
            print(f"1. Go to https://unsplash.com/data")
            print(f"2. Download 'Lite' dataset")
            print(f"3. Save to {zip_path}")
            print(f"4. Run this script again")
            return False
    
    print("Extracting dataset...")
    with zipfile.ZipFile(zip_path, 'r') as z:
        z.extractall(DATA_DIR)
    print("Done")
    return True


def load_photos_and_keywords() -> list[dict]:
    """Load photo metadata and keywords."""
    photos_file = os.path.join(DATA_DIR, "photos.csv000")
    keywords_file = os.path.join(DATA_DIR, "keywords.csv000")
    
    # Load photos (tab-separated despite .csv extension)
    photos = {}
    print(f"Loading photos...")
    with open(photos_file, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f, delimiter='\t')
        for row in reader:
            photos[row['photo_id']] = {
                'photo_id': row['photo_id'],
                'url': row['photo_image_url'],
                'description': row.get('photo_description', '') or '',
                'ai_description': row.get('ai_description', '') or '',
                'keywords': []
            }
    print(f"  Loaded {len(photos)} photos")
    
    # Load keywords (tab-separated)
    print(f"Loading keywords...")
    with open(keywords_file, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f, delimiter='\t')
        for row in reader:
            photo_id = row['photo_id']
            if photo_id in photos:
                keyword = row.get('keyword', '')
                if keyword:
                    photos[photo_id]['keywords'].append(keyword)
    
    # Filter to photos with keywords
    result = [p for p in photos.values() if p['keywords']]
    print(f"  Photos with keywords: {len(result)}")
    return result


async def download_image(
    session: aiohttp.ClientSession,
    photo: dict,
    semaphore: asyncio.Semaphore,
) -> tuple[str, str, str]:
    """Download single image. Returns (photo_id, status, error)."""
    
    photo_id = photo['photo_id']
    filepath = Path(IMAGES_DIR) / f"{photo_id}.jpg"
    
    if filepath.exists():
        return (photo_id, "skipped", "")
    
    # Unsplash URL with size parameter
    url = f"{photo['url']}?w={IMAGE_WIDTH}"
    
    async with semaphore:
        try:
            async with session.get(url, timeout=aiohttp.ClientTimeout(total=TIMEOUT)) as resp:
                if resp.status == 200:
                    content = await resp.read()
                    content = optimize_image(content)
                    async with aiofiles.open(filepath, 'wb') as f:
                        await f.write(content)
                    return (photo_id, "downloaded", "")
                elif resp.status in (404, 403):
                    return (photo_id, "not_found", "")
                else:
                    return (photo_id, "error", f"HTTP {resp.status}")
        except asyncio.TimeoutError:
            return (photo_id, "error", "timeout")
        except Exception as e:
            return (photo_id, "error", str(e)[:50])


async def download_all_images(photos: list[dict]):
    """Download all images concurrently."""
    Path(IMAGES_DIR).mkdir(exist_ok=True)
    
    semaphore = asyncio.Semaphore(MAX_CONCURRENT)
    
    downloaded = 0
    skipped = 0
    not_found = 0
    errors = []
    
    connector = aiohttp.TCPConnector(limit=MAX_CONCURRENT)
    async with aiohttp.ClientSession(connector=connector) as session:
        tasks = [download_image(session, p, semaphore) for p in photos]
        results = await tqdm_asyncio.gather(*tasks, desc="Downloading")
        
        for photo_id, status, error in results:
            if status == "downloaded":
                downloaded += 1
            elif status == "skipped":
                skipped += 1
            elif status == "not_found":
                not_found += 1
            else:
                errors.append((photo_id, error))
    
    print(f"\nDownloaded: {downloaded}")
    print(f"Skipped: {skipped}")
    print(f"Not found: {not_found}")
    print(f"Errors: {len(errors)}")


def save_metadata(photos: list[dict]):
    """Save photo metadata for indexing."""
    output_file = os.path.join(DATA_DIR, "unsplash_metadata.csv")
    
    with open(output_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['photo_id', 'keywords', 'description', 'ai_description'])
        
        for p in photos:
            writer.writerow([
                p['photo_id'],
                '|'.join(p['keywords']),
                p.get('description', ''),
                p.get('ai_description', '')
            ])
    
    print(f"Saved metadata to {output_file}")


def main():
    print("=== Unsplash Dataset Downloader ===\n")
    
    # Step 1: Download dataset
    print("Step 1: Download dataset")
    if not download_dataset():
        return
    
    # Step 2: Load photos and keywords
    print("\nStep 2: Load metadata")
    photos = load_photos_and_keywords()
    
    # Step 3: Save metadata
    print("\nStep 3: Save metadata")
    save_metadata(photos)
    
    # Step 4: Download images
    print(f"\nStep 4: Download {len(photos)} images")
    asyncio.run(download_all_images(photos))
    
    print("\n=== Done ===")
    print(f"Images: {IMAGES_DIR}/")
    print(f"Metadata: {DATA_DIR}/unsplash_metadata.csv")


if __name__ == "__main__":
    main()
