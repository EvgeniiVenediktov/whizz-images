"""
Open Images Dataset - Best Image Selector
Selects the top N most centered/prominent images per label.
"""

import os
import csv
import urllib.request
from collections import defaultdict
from dataclasses import dataclass
from tqdm import tqdm

# URLs for Open Images annotations (V6 boxes is latest, V7 for class names)
URLS = {
    "boxes": "https://storage.googleapis.com/openimages/v6/oidv6-train-annotations-bbox.csv",
    "class_names": "https://storage.googleapis.com/openimages/v7/oidv7-class-descriptions-boxable.csv",
    "image_ids": "https://storage.googleapis.com/openimages/2018_04/train/train-images-boxable-with-rotation.csv",
}

DATA_DIR = "open_images_data"
OUTPUT_FILE = "selected_images.csv"
DEFAULT_IMAGES_PER_LABEL = 15

# Categories to exclude
EXCLUDED_CATEGORIES = {
    "Bathtub",
    "Brassiere",
    "Miniskirt",
    "Swimwear",
}


@dataclass
class BoxAnnotation:
    image_id: str
    label_id: str
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    confidence: float
    is_group: bool

    @property
    def area_fraction(self) -> float:
        """Fraction of image covered by this box (0-1)."""
        return (self.x_max - self.x_min) * (self.y_max - self.y_min)

    @property
    def center_x(self) -> float:
        return (self.x_min + self.x_max) / 2

    @property
    def center_y(self) -> float:
        return (self.y_min + self.y_max) / 2

    @property
    def centeredness(self) -> float:
        """How close to image center (0-1, higher is better)."""
        dist = ((self.center_x - 0.5) ** 2 + (self.center_y - 0.5) ** 2) ** 0.5
        max_dist = 0.707  # corner distance
        return 1 - (dist / max_dist)

    def score(self) -> float:
        """Combined score: prominence + centeredness, penalize groups."""
        if self.is_group:
            return 0
        # Ideal area: 15-95% of image
        area = self.area_fraction
        if area < 0.05:
            area_score = area / 0.05 * 0.5
        elif area < 0.15:
            area_score = 0.5 + (area - 0.05) / 0.10 * 0.5
        elif area <= 0.95:
            area_score = 1.0
        else:
            area_score = max(0, 1 - (area - 0.95) / 0.05)
        
        return (area_score * 0.6) + (self.centeredness * 0.4)


def download_file(url: str, filename: str) -> str:
    """Download a file if it doesn't exist, with progress bar."""
    os.makedirs(DATA_DIR, exist_ok=True)
    filepath = os.path.join(DATA_DIR, filename)
    
    if os.path.exists(filepath):
        print(f"  Already exists: {filename}")
        return filepath
    
    print(f"  Downloading: {filename}...")
    
    # Get file size for progress bar
    response = urllib.request.urlopen(url)
    total_size = int(response.headers.get('content-length', 0))
    
    with tqdm(total=total_size, unit='B', unit_scale=True, desc=f"    {filename}") as pbar:
        def reporthook(block_num, block_size, total_size):
            pbar.update(block_size)
        urllib.request.urlretrieve(url, filepath, reporthook=reporthook)
    
    return filepath


def load_class_names(filepath: str) -> dict[str, str]:
    """Load label_id -> human readable name mapping, excluding banned categories."""
    names = {}
    with open(filepath, "r") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) >= 2:
                label_id, display_name = row[0], row[1]
                if display_name not in EXCLUDED_CATEGORIES:
                    names[label_id] = display_name
    print(f"  Loaded {len(names)} class names (excluded {len(EXCLUDED_CATEGORIES)})")
    return names


def load_image_urls(filepath: str) -> dict[str, str]:
    """Load image_id -> original_url mapping."""
    urls = {}
    with open(filepath, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            urls[row["ImageID"]] = row.get("OriginalURL", "")
    print(f"  Loaded {len(urls)} image URLs")
    return urls


def process_boxes(filepath: str, valid_labels: set[str]) -> dict[str, list[BoxAnnotation]]:
    """Load and group box annotations by label, filtering to valid labels only."""
    boxes_by_label = defaultdict(list)
    
    # Count lines for progress bar
    print("  Counting lines...")
    with open(filepath, "r") as f:
        total_lines = sum(1 for _ in f) - 1  # subtract header
    
    print("  Processing bounding boxes...")
    with open(filepath, "r") as f:
        reader = csv.DictReader(f)
        for row in tqdm(reader, total=total_lines, desc="    Boxes"):
            label_id = row["LabelName"]
            if label_id not in valid_labels:
                continue
            box = BoxAnnotation(
                image_id=row["ImageID"],
                label_id=label_id,
                x_min=float(row["XMin"]),
                x_max=float(row["XMax"]),
                y_min=float(row["YMin"]),
                y_max=float(row["YMax"]),
                confidence=float(row.get("Confidence", 1)),
                is_group=row.get("IsGroupOf", "0") == "1",
            )
            boxes_by_label[label_id].append(box)
    
    print(f"  Total: {sum(len(v) for v in boxes_by_label.values())} boxes across {len(boxes_by_label)} labels")
    return boxes_by_label


def select_best_images(
    boxes_by_label: dict[str, list[BoxAnnotation]],
    n_per_label: int
) -> dict[str, list[tuple[str, float]]]:
    """Select top N images per label based on score."""
    selected = {}
    
    for label_id, boxes in tqdm(boxes_by_label.items(), desc="    Selecting"):
        # Score each unique image (best box per image)
        image_scores = defaultdict(float)
        for box in boxes:
            score = box.score()
            if score > image_scores[box.image_id]:
                image_scores[box.image_id] = score
        
        # Sort and take top N
        ranked = sorted(image_scores.items(), key=lambda x: -x[1])
        selected[label_id] = ranked[:n_per_label]
    
    return selected


def save_results(
    selected: dict[str, list[tuple[str, float]]],
    class_names: dict[str, str],
    image_urls: dict[str, str],
    output_path: str
):
    """Save selected images to CSV."""
    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["label_id", "label_name", "image_id", "score", "url"])
        
        total = 0
        for label_id, images in sorted(selected.items()):
            label_name = class_names.get(label_id, label_id)
            for image_id, score in images:
                url = image_urls.get(image_id, "")
                writer.writerow([label_id, label_name, image_id, f"{score:.3f}", url])
                total += 1
    
    print(f"\nSaved {total} images to {output_path}")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Select best images from Open Images dataset")
    parser.add_argument("-n", "--num-images", type=int, default=DEFAULT_IMAGES_PER_LABEL,
                        help=f"Number of images per category (default: {DEFAULT_IMAGES_PER_LABEL})")
    args = parser.parse_args()
    
    images_per_label = args.num_images
    
    print("\n=== Open Images Best Image Selector ===\n")
    
    # Step 1: Download annotation files
    print("Step 1: Downloading annotation files...")
    boxes_file = download_file(URLS["boxes"], "train-annotations-bbox.csv")
    class_file = download_file(URLS["class_names"], "class-descriptions.csv")
    images_file = download_file(URLS["image_ids"], "train-images.csv")
    
    # Step 2: Load metadata
    print("\nStep 2: Loading metadata...")
    class_names = load_class_names(class_file)
    image_urls = load_image_urls(images_file)
    
    # Step 3: Process bounding boxes
    print("\nStep 3: Processing bounding boxes...")
    valid_labels = set(class_names.keys())
    boxes_by_label = process_boxes(boxes_file, valid_labels)
    
    # Step 4: Select best images
    print(f"\nStep 4: Selecting top {images_per_label} images per label...")
    selected = select_best_images(boxes_by_label, images_per_label)
    
    # Step 5: Save results
    print("\nStep 5: Saving results...")
    save_results(selected, class_names, image_urls, OUTPUT_FILE)
    
    # Summary
    unique_images = set()
    for images in selected.values():
        unique_images.update(img_id for img_id, _ in images)
    
    print(f"\n=== Summary ===")
    print(f"Labels: {len(selected)}")
    print(f"Images per label: {images_per_label}")
    print(f"Total unique images: {len(unique_images)}")
    print(f"Output: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
