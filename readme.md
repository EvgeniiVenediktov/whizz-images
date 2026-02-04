# Image Search Engine

Multilingual image search using Elasticsearch + semantic embeddings. Supports 50+ languages.

## Setup

### 1. Install dependencies

```bash
pip install elasticsearch sentence-transformers fastapi uvicorn tqdm aiohttp aiofiles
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

### 3. Download images from Open Images

```bash
# Select best images (downloads ~2GB of annotations first)
python open_images_selector.py -n 15  # 15 images per category

# Download images
python open_images_downloader.py
```

### 4. Index images

```bash
python image_search_setup.py
```

### 5. Run server

```bash
uvicorn search_api:app --reload --port 8000
```

### 6. Use

Open `search_frontend.html` or call API:

```bash
curl "http://localhost:8000/search?q=sofa"
```

## API

| Endpoint | Description |
|----------|-------------|
| `GET /search?q=...&size=20&mode=hybrid` | Search |
| `GET /suggest?q=...` | Autocomplete |
| `GET /categories` | List categories |
| `GET /image/{id}` | Image details |

Modes: `hybrid` (default), `text`, `semantic`
