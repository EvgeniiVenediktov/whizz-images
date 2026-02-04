# Image Search Engine

Multilingual semantic image search using Elasticsearch and sentence embeddings.

## Datasets

Two image sources are supported:

| Dataset | Images | Categories | Commercial use |
|---------|--------|------------|----------------|
| **Open Images** | ~600 categories, configurable per category | Fixed categories (objects, animals, etc.) | ✅ Yes |
| **Unsplash Lite** | 25,000 photos | Dynamic keywords | ✅ Yes |

**Open Images**: We filter the full dataset to select only the best images per category based on object centeredness and size. You can configure how many images per category (default: 15, you can use 80+).

**Unsplash**: High-quality photos with keywords, descriptions, and AI-generated captions.

## Supported Languages

Search works in 50+ languages including:
- English, Russian, Spanish, German, French, Chinese, Japanese, Korean, Portuguese, Italian, Dutch, Polish, Turkish, Arabic, Hindi

<details>
<summary>Full list</summary>
<br>
ar (Arabic), bg (Bulgarian), ca (Catalan), cs (Czech), da (Danish), de (German), el (Greek), en (English), es (Spanish), et (Estonian), fa (Persian), fi (Finnish), fr (French), fr-ca (Canadian French), gl (Galician), gu (Gujarati), he (Hebrew), hi (Hindi), hr (Croatian), hu (Hungarian), hy (Armenian), id (Indonesian), it (Italian), ja (Japanese), ka (Georgian), ko (Korean), ku (Kurdish), lt (Lithuanian), lv (Latvian), mk (Macedonian), mn (Mongolian), mr (Marathi), ms (Malay), my (Burmese), nb (Norwegian Bokmål), nl (Dutch), pl (Polish), pt (Portuguese), pt-br (Brazilian Portuguese), ro (Romanian), ru (Russian), sk (Slovak), sl (Slovenian), sq (Albanian), sr (Serbian), sv (Swedish), th (Thai), tr (Turkish), uk (Ukrainian), ur (Urdu), vi (Vietnamese), zh-cn (Simplified Chinese), zh-tw (Traditional Chinese).
</details>

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Start Elasticsearch

```bash
docker run -d --name elasticsearch \
  -p 9200:9200 \
  -e "discovery.type=single-node" \
  -e "xpack.security.enabled=false" \
  -e "ES_JAVA_OPTS=-Xms512m -Xmx512m" \
  elasticsearch:8.11.0
```

Verify (~30 sec to start):

```bash
curl http://localhost:9200
```

### 3. Download datasets

**Open Images** (downloads ~2GB annotations, then images):

```bash
# Select best images per category
python open_images_selector.py -n 80  # 80 images per category

# Download selected images
python open_images_downloader.py
```

**Unsplash** (optional):

```bash
python unsplash_downloader.py
```

Note: May require manual download from https://unsplash.com/data (Lite dataset). Extract to `unsplash_data/`.

### 4. Image processing

During download, images are automatically optimized:
- Images over 500KB are resized (max 1280px)
- JPEG quality 85 for resized images
- Original kept if already optimized

### 5. Synonyms

`synonyms.json` contains 5-15 synonyms per category for better search:

```json
{
  "Couch": ["sofa", "settee", "loveseat", "divan", "sectional"],
  "Car": ["automobile", "vehicle", "auto", "sedan", "motor car"]
}
```

Synonyms are loaded into Elasticsearch for query expansion.

### 6. Index images

```bash
python image_search_setup.py
```

Indexes both Open Images (`images/`) and Unsplash (`unsplash_images/`).

### 7. Run server

```bash
uvicorn search_api:app --reload --port 8000
```

### 8. Use

Open `search_frontend.html` or call API:

```bash
curl "http://localhost:8000/search?q=sofa"
curl "http://localhost:8000/search?q=диван"
```

## API

| Endpoint | Description |
|----------|-------------|
| `GET /search?q=...&size=20&mode=hybrid` | Search images |
| `GET /suggest?q=...` | Autocomplete |
| `GET /categories` | List categories |
| `GET /image/{id}` | Image details |

**Search modes:**
- `hybrid` (default) — keyword + semantic search
- `text` — keyword search with synonym expansion
- `semantic` — vector similarity only

## Project Structure

```
├── open_images_selector.py   # Select best images from Open Images
├── open_images_downloader.py # Download Open Images
├── unsplash_downloader.py    # Download Unsplash dataset
├── image_search_setup.py     # Index images into Elasticsearch
├── search_api.py             # FastAPI server
├── search_frontend.html      # Web UI
├── synonyms.json             # Category synonyms
├── requirements.txt          # Python dependencies
├── images/                   # Open Images by category
│   ├── Couch/
│   ├── Car/
│   └── ...
└── unsplash_images/          # Unsplash photos
```
