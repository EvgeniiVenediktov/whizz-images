"""
Image Search Engine Setup
Uses Elasticsearch with synonyms + semantic embeddings for hybrid search.
"""

import json
import os
from pathlib import Path
from elasticsearch import Elasticsearch, helpers
from sentence_transformers import SentenceTransformer

# Configuration
ES_HOST = "http://localhost:9200"
INDEX_NAME = "images"
IMAGES_DIR = "images"
SYNONYMS_FILES = ["synonyms_part1.json", "synonyms_part2.json"]
# Multilingual model - supports 50+ languages including EN, RU, ES, DE
EMBEDDING_MODEL = "paraphrase-multilingual-mpnet-base-v2"  # 768 dims


def load_synonyms() -> dict[str, list[str]]:
    """Load and merge synonym files."""
    synonyms = {}
    for f in SYNONYMS_FILES:
        if os.path.exists(f):
            with open(f) as file:
                synonyms.update(json.load(file))
    return synonyms


def build_synonym_filter(synonyms: dict[str, list[str]]) -> list[str]:
    """
    Convert synonyms dict to Elasticsearch synonym format.
    Format: "synonym1, synonym2, synonym3 => canonical_name"
    """
    rules = []
    for category, syns in synonyms.items():
        # Normalize category name
        canonical = category.replace("_", " ").lower()
        # All synonyms point to canonical + keep original
        all_terms = [canonical] + [s.lower() for s in syns]
        # Elasticsearch format: comma-separated terms => canonical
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
                    "filter": [
                        "lowercase",
                        "synonym_filter",
                        "english_stemmer"
                    ]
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
            # Core fields
            "image_id": {"type": "keyword"},
            "filename": {"type": "keyword"},
            "path": {"type": "keyword"},
            
            # Category - searchable with synonyms
            "category": {
                "type": "text",
                "analyzer": "synonym_analyzer",
                "search_analyzer": "synonym_analyzer",
                "fields": {
                    "raw": {"type": "keyword"}
                }
            },
            
            # All searchable terms (category + synonyms combined)
            "search_terms": {
                "type": "text",
                "analyzer": "standard_analyzer"
            },
            
            # Dense vector for semantic search (multilingual)
            "embedding": {
                "type": "dense_vector",
                "dims": 768,
                "index": True,
                "similarity": "cosine"
            },
            
            # Metadata
            "score": {"type": "float"},  # Selection score from downloader
            "created_at": {"type": "date"}
        }
    }
    
    # Delete if exists
    if es.indices.exists(index=INDEX_NAME):
        es.indices.delete(index=INDEX_NAME)
        print(f"Deleted existing index: {INDEX_NAME}")
    
    es.indices.create(index=INDEX_NAME, settings=settings, mappings=mappings)
    print(f"Created index: {INDEX_NAME}")


def generate_embedding(model: SentenceTransformer, text: str) -> list[float]:
    """Generate embedding for text."""
    return model.encode(text, normalize_embeddings=True).tolist()


def index_images(es: Elasticsearch, synonyms: dict[str, list[str]], model: SentenceTransformer):
    """Index all images from the images directory."""
    
    def generate_docs():
        images_path = Path(IMAGES_DIR)
        
        for category_dir in images_path.iterdir():
            if not category_dir.is_dir():
                continue
            
            # Get category name and synonyms
            category = category_dir.name.replace("_", " ")
            category_key = category_dir.name
            syns = synonyms.get(category_key, [])
            
            # Combine all search terms
            search_terms = " ".join([category] + syns)
            
            # Generate embedding for category + synonyms
            embedding = generate_embedding(model, search_terms)
            
            for img_file in category_dir.glob("*.jpg"):
                yield {
                    "_index": INDEX_NAME,
                    "_id": img_file.stem,
                    "_source": {
                        "image_id": img_file.stem,
                        "filename": img_file.name,
                        "path": str(img_file),
                        "category": category,
                        "search_terms": search_terms,
                        "embedding": embedding,
                    }
                }
    
    # Bulk index
    success, errors = helpers.bulk(es, generate_docs(), chunk_size=500, raise_on_error=False)
    print(f"Indexed {success} images, {len(errors) if errors else 0} errors")


def search_images(
    es: Elasticsearch,
    model: SentenceTransformer,
    query: str,
    size: int = 20,
    hybrid: bool = True
) -> list[dict]:
    """
    Search images using hybrid approach:
    - BM25 text search with synonyms
    - Semantic vector search
    - Combined scoring
    """
    
    if hybrid:
        # Generate query embedding
        query_embedding = generate_embedding(model, query)
        
        # Hybrid query: combine text + vector
        search_query = {
            "size": size,
            "query": {
                "bool": {
                    "should": [
                        # Text search with synonyms (boosted)
                        {
                            "multi_match": {
                                "query": query,
                                "fields": ["category^3", "search_terms"],
                                "type": "best_fields",
                                "boost": 1.5
                            }
                        },
                        # Semantic search
                        {
                            "script_score": {
                                "query": {"match_all": {}},
                                "script": {
                                    "source": "cosineSimilarity(params.query_vector, 'embedding') + 1.0",
                                    "params": {"query_vector": query_embedding}
                                },
                                "boost": 1.0
                            }
                        }
                    ]
                }
            }
        }
    else:
        # Text-only search
        search_query = {
            "size": size,
            "query": {
                "multi_match": {
                    "query": query,
                    "fields": ["category^3", "search_terms"],
                    "type": "best_fields"
                }
            }
        }
    
    results = es.search(index=INDEX_NAME, body=search_query)
    
    return [
        {
            "image_id": hit["_source"]["image_id"],
            "category": hit["_source"]["category"],
            "path": hit["_source"]["path"],
            "score": hit["_score"]
        }
        for hit in results["hits"]["hits"]
    ]


def main():
    print("=== Image Search Engine Setup ===\n")
    
    # Connect to Elasticsearch
    es = Elasticsearch(ES_HOST)
    if not es.ping():
        print(f"Cannot connect to Elasticsearch at {ES_HOST}")
        print("Start it with: docker run -d -p 9200:9200 -e 'discovery.type=single-node' elasticsearch:8.11.0")
        return
    print("Connected to Elasticsearch")
    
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
    
    # Index images
    print("\nIndexing images...")
    index_images(es, synonyms, model)
    
    print("\n=== Setup Complete ===")
    print("\nTest searches:")
    
    # Test searches
    test_queries = ["sofa", "kitty", "automobile", "spectacles", "fridge"]
    for q in test_queries:
        results = search_images(es, model, q, size=3)
        print(f"\n'{q}' -> {[r['category'] for r in results]}")


if __name__ == "__main__":
    main()
