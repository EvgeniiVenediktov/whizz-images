"""
Open Images Dataset - Image Downloader
Downloads images from selected_images.csv (output of selector script).
Uses CVDF hosting for reliable downloads.
"""

import os
import csv
import asyncio
import aiohttp
import aiofiles
from pathlib import Path
from tqdm.asyncio import tqdm_asyncio
from urllib.parse import urlparse

INPUT_FILE = "selected_images.csv"
OUTPUT_DIR = "images"
MAX_CONCURRENT = 20
TIMEOUT = 30

# CVDF S3 bucket base URL (more reliable than original Flickr URLs)
CVDF_BASE = "https://s3.amazonaws.com/open-images-dataset/train"


async def download_image(
    session: aiohttp.ClientSession,
    image_id: str,
    label_name: str,
    semaphore: asyncio.Semaphore,
) -> tuple[str, str, str]:
    """Download a single image. Returns (image_id, status, error_msg).
    
    Status is one of: 'downloaded', 'skipped', 'not_found', 'error'
    """
    
    label_dir = Path(OUTPUT_DIR) / label_name.replace("/", "_").replace(" ", "_")
    label_dir.mkdir(parents=True, exist_ok=True)
    
    filepath = label_dir / f"{image_id}.jpg"
    
    # Skip if already downloaded
    if filepath.exists():
        return (image_id, "skipped", "")
    
    url = f"{CVDF_BASE}/{image_id}.jpg"
    
    async with semaphore:
        try:
            async with session.get(url, timeout=aiohttp.ClientTimeout(total=TIMEOUT)) as resp:
                if resp.status == 200:
                    content = await resp.read()
                    async with aiofiles.open(filepath, "wb") as f:
                        await f.write(content)
                    return (image_id, "downloaded", "")
                elif resp.status in (404, 403):
                    # Image doesn't exist or is inaccessible - skip silently
                    return (image_id, "not_found", "")
                else:
                    return (image_id, "error", f"HTTP {resp.status}")
        except asyncio.TimeoutError:
            return (image_id, "error", "timeout")
        except Exception as e:
            return (image_id, "error", str(e)[:50])


async def main():
    print("\n=== Open Images Downloader ===\n")
    
    # Load selected images
    if not os.path.exists(INPUT_FILE):
        print(f"Error: {INPUT_FILE} not found. Run the selector script first.")
        return
    
    print(f"Loading {INPUT_FILE}...")
    tasks = []
    with open(INPUT_FILE, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            tasks.append((row["image_id"], row["label_name"]))
    
    print(f"Found {len(tasks)} images to download\n")
    
    # Create output directory
    Path(OUTPUT_DIR).mkdir(exist_ok=True)
    
    # Download with concurrency limit
    semaphore = asyncio.Semaphore(MAX_CONCURRENT)
    
    succeeded = 0
    skipped = 0
    not_found = 0
    failed = []
    
    connector = aiohttp.TCPConnector(limit=MAX_CONCURRENT, limit_per_host=MAX_CONCURRENT)
    async with aiohttp.ClientSession(connector=connector) as session:
        coroutines = [
            download_image(session, img_id, label, semaphore)
            for img_id, label in tasks
        ]
        
        results = await tqdm_asyncio.gather(*coroutines, desc="Downloading")
        
        for img_id, status, error in results:
            if status == "downloaded":
                succeeded += 1
            elif status == "skipped":
                skipped += 1
            elif status == "not_found":
                not_found += 1
            else:
                failed.append((img_id, error))
    
    # Summary
    print(f"\n=== Summary ===")
    print(f"Downloaded: {succeeded}")
    print(f"Skipped (already exists): {skipped}")
    print(f"Not found (missing from source): {not_found}")
    print(f"Failed (errors): {len(failed)}")
    
    if failed:
        print(f"\nFailed downloads saved to failed_downloads.csv")
        with open("failed_downloads.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["image_id", "error"])
            writer.writerows(failed)
    
    print(f"\nImages saved to: {OUTPUT_DIR}/")


if __name__ == "__main__":
    asyncio.run(main())
