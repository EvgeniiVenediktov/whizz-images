"""
Image Search Engine Setup
Indexes both Open Images and Unsplash datasets into Elasticsearch.
"""

import json
import os
import csv
from pathlib import Path
from elasticsearch import Elasticsearch, helpers
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

# Configuration
ES_HOST = "http://localhost:9200"
INDEX_NAME = "images"
SYNONYMS_FILE = "synonyms.json"

# Open Images
OPEN_IMAGES_DIR = "images"

# Unsplash
UNSPLASH_IMAGES_DIR = "unsplash_images"
UNSPLASH_METADATA = "unsplash_data/unsplash_metadata.csv"

# Multilingual model
EMBEDDING_MODEL = "paraphrase-multilingual-mpnet-base-v2"


def load_synonyms() -> dict[str, list[str]]:
    """Load synonyms file."""
    if os.path.exists(SYNONYMS_FILE):
        with open(SYNONYMS_FILE) as f:
            return json.load(f)
    print(f"Warning: {SYNONYMS_FILE} not found")
    return {}


def build_synonym_filter(synonyms: dict[str, list[str]]) -> list[str]:
    """Convert synonyms dict to Elasticsearch synonym format."""
    rules = []
    for category, syns in synonyms.items():
        canonical = category.replace("_", " ").lower()
        all_terms = [canonical] + [s.lower() for s in syns]
        rule = f"{', '.join(all_terms)} => {canonical}"
        rules.append(rule)
    return rules


def create_index(es: Elasticsearch, synonyms: dict[str, list[str]]):
    """Create Elasticsearch index with synonym filter and dense vector."""
    
    synonym_rules = build_synonym_filter(synonyms)
    
    settings = {
        "analysis": {
            "filter": {
                "synonym_filter": {
                    "type": "synonym",
                    "synonyms": synonym_rules,
                    "lenient": True
                },
                "english_stemmer": {
                    "type": "stemmer",
                    "language": "english"
                }
            },
            "analyzer": {
                "synonym_analyzer": {
                    "tokenizer": "standard",
                    "filter": ["lowercase", "synonym_filter", "english_stemmer"]
                },
                "standard_analyzer": {
                    "tokenizer": "standard",
                    "filter": ["lowercase", "english_stemmer"]
                }
            }
        }
    }
    
    mappings = {
        "properties": {
            "image_id": {"type": "keyword"},
            "filename": {"type": "keyword"},
            "path": {"type": "keyword"},
            "category": {
                "type": "text",
                "analyzer": "synonym_analyzer",
                "search_analyzer": "synonym_analyzer",
                "fields": {"raw": {"type": "keyword"}}
            },
            "search_terms": {
                "type": "text",
                "analyzer": "standard_analyzer"
            },
            "embedding": {
                "type": "dense_vector",
                "dims": 768,
                "index": True,
                "similarity": "cosine"
            },
            "source": {"type": "keyword"}
        }
    }
    
    if es.indices.exists(index=INDEX_NAME):
        es.indices.delete(index=INDEX_NAME)
        print(f"Deleted existing index: {INDEX_NAME}")
    
    es.indices.create(index=INDEX_NAME, settings=settings, mappings=mappings)
    print(f"Created index: {INDEX_NAME}")


def generate_embedding(model: SentenceTransformer, text: str) -> list[float]:
    """Generate embedding for text."""
    return model.encode(text, normalize_embeddings=True).tolist()


def index_open_images(es: Elasticsearch, synonyms: dict[str, list[str]], model: SentenceTransformer):
    """Index Open Images dataset."""
    print("\nIndexing Open Images...")
    
    if not os.path.exists(OPEN_IMAGES_DIR):
        print(f"  Directory not found: {OPEN_IMAGES_DIR}")
        return 0
    
    docs = []
    images_path = Path(OPEN_IMAGES_DIR)
    
    categories = [d for d in images_path.iterdir() if d.is_dir()]
    print(f"  Found {len(categories)} categories")
    
    for category_dir in tqdm(categories, desc="  Processing categories"):
        category = category_dir.name.replace("_", " ")
        category_key = category_dir.name
        syns = synonyms.get(category_key, [])
        search_terms = " ".join([category] + syns)
        embedding = generate_embedding(model, search_terms)
        
        for img_file in category_dir.glob("*.jpg"):
            docs.append({
                "_index": INDEX_NAME,
                "_id": f"oi_{img_file.stem}",
                "_source": {
                    "image_id": img_file.stem,
                    "filename": img_file.name,
                    "path": str(img_file),
                    "category": category,
                    "search_terms": search_terms,
                    "embedding": embedding,
                    "source": "open_images"
                }
            })
    
    if docs:
        print(f"  Indexing {len(docs)} images...")
        success, errors = helpers.bulk(es, docs, chunk_size=500, raise_on_error=False)
        print(f"  Indexed {success} images")
        return success
    else:
        print("  No images found")
        return 0


def index_unsplash(es: Elasticsearch, model: SentenceTransformer):
    """Index Unsplash dataset."""
    print("\nIndexing Unsplash...")
    
    if not os.path.exists(UNSPLASH_METADATA):
        print(f"  Metadata not found: {UNSPLASH_METADATA}")
        return 0
    
    if not os.path.exists(UNSPLASH_IMAGES_DIR):
        print(f"  Images directory not found: {UNSPLASH_IMAGES_DIR}")
        return 0
    
    # Count total rows for progress bar
    with open(UNSPLASH_METADATA, 'r', encoding='utf-8') as f:
        total = sum(1 for _ in f) - 1
    
    docs = []
    skipped = 0
    
    with open(UNSPLASH_METADATA, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        
        for row in tqdm(reader, total=total, desc="  Processing photos"):
            photo_id = row['photo_id']
            img_path = Path(UNSPLASH_IMAGES_DIR) / f"{photo_id}.jpg"
            
            if not img_path.exists():
                skipped += 1
                continue
            
            keywords = row['keywords'].split('|') if row.get('keywords') else []
            description = row.get('description', '') or ''
            ai_description = row.get('ai_description', '') or ''
            
            search_terms = " ".join(keywords + [description, ai_description])
            search_terms = " ".join(search_terms.split())
            
            if not search_terms.strip():
                skipped += 1
                continue
            
            category = keywords[0] if keywords else "uncategorized"
            embedding = generate_embedding(model, search_terms)
            
            docs.append({
                "_index": INDEX_NAME,
                "_id": f"us_{photo_id}",
                "_source": {
                    "image_id": photo_id,
                    "filename": img_path.name,
                    "path": str(img_path),
                    "category": category,
                    "search_terms": search_terms,
                    "embedding": embedding,
                    "source": "unsplash"
                }
            })
    
    print(f"  Prepared {len(docs)} docs, skipped {skipped}")
    
    if docs:
        print(f"  Indexing {len(docs)} images...")
        success, errors = helpers.bulk(es, docs, chunk_size=500, raise_on_error=False)
        print(f"  Indexed {success} images")
        return success
    else:
        print("  No images to index")
        return 0


def main():
    print("=== Image Search Engine Setup ===\n")
    
    # Connect to Elasticsearch
    try:
        es = Elasticsearch(
            ES_HOST,
            verify_certs=False,
            ssl_show_warn=False,
            request_timeout=30
        )
        info = es.info()
        print(f"Connected to Elasticsearch {info['version']['number']}")
    except Exception as e:
        print(f"Cannot connect to Elasticsearch at {ES_HOST}")
        print(f"Error: {e}")
        return
    
    # Load synonyms
    print("\nLoading synonyms...")
    synonyms = load_synonyms()
    print(f"Loaded {len(synonyms)} categories")
    
    # Create index
    print("\nCreating index...")
    create_index(es, synonyms)
    
    # Load embedding model
    print("\nLoading embedding model...")
    model = SentenceTransformer(EMBEDDING_MODEL)
    print(f"Loaded {EMBEDDING_MODEL}")
    
    # Index both sources
    oi_count = index_open_images(es, synonyms, model)
    us_count = index_unsplash(es, model)
    
    print(f"\n=== Done ===")
    print(f"Open Images: {oi_count}")
    print(f"Unsplash: {us_count}")
    print(f"Total: {oi_count + us_count}")


if __name__ == "__main__":
    main()
