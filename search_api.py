"""
FastAPI Search Server
Provides REST API for image search.
"""
import os
from fastapi import FastAPI, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from elasticsearch import Elasticsearch
from sentence_transformers import SentenceTransformer
from pydantic import BaseModel
from pathlib import Path

# Config
ES_HOST = "http://localhost:9200"
INDEX_NAME = "images"
OPEN_IMAGES_DIR = "images"
UNSPLASH_IMAGES_DIR = "unsplash_images"
# Multilingual model - supports 50+ languages including EN, RU, ES, DE
EMBEDDING_MODEL = "paraphrase-multilingual-mpnet-base-v2"

# Initialize
app = FastAPI(title="Image Search API", version="1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve images statically (only mount if directories exist)
if os.path.exists(OPEN_IMAGES_DIR):
    app.mount("/images/open_images", StaticFiles(directory=OPEN_IMAGES_DIR), name="open_images")
if os.path.exists(UNSPLASH_IMAGES_DIR):
    app.mount("/images/unsplash", StaticFiles(directory=UNSPLASH_IMAGES_DIR), name="unsplash")

# Global instances (loaded on startup)
es: Elasticsearch = None
model: SentenceTransformer = None


class SearchResult(BaseModel):
    image_id: str
    category: str
    path: str
    url: str
    score: float
    source: str


class SearchResponse(BaseModel):
    query: str
    total: int
    results: list[SearchResult]


@app.on_event("startup")
async def startup():
    global es, model
    es = Elasticsearch(ES_HOST)
    model = SentenceTransformer(EMBEDDING_MODEL)
    print("Loaded Elasticsearch and embedding model")


@app.get("/search", response_model=SearchResponse)
async def search(
    q: str = Query(..., description="Search query"),
    size: int = Query(20, ge=1, le=100, description="Number of results"),
    mode: str = Query("hybrid", regex="^(hybrid|text|semantic)$", description="Search mode")
):
    """
    Search images by query.
    
    Modes:
    - hybrid: combines text (with synonyms) + semantic search (default, best)
    - text: BM25 text search with synonym expansion only
    - semantic: vector similarity search only
    """
    
    query_embedding = model.encode(q, normalize_embeddings=True).tolist()
    
    if mode == "hybrid":
        search_body = {
            "size": size,
            "query": {
                "bool": {
                    "should": [
                        {
                            "multi_match": {
                                "query": q,
                                "fields": ["category^3", "search_terms"],
                                "type": "best_fields",
                                "boost": 1.5
                            }
                        },
                        {
                            "script_score": {
                                "query": {"match_all": {}},
                                "script": {
                                    "source": "cosineSimilarity(params.qv, 'embedding') + 1.0",
                                    "params": {"qv": query_embedding}
                                },
                                "boost": 1.0
                            }
                        }
                    ]
                }
            }
        }
    elif mode == "text":
        search_body = {
            "size": size,
            "query": {
                "multi_match": {
                    "query": q,
                    "fields": ["category^3", "search_terms"],
                    "type": "best_fields"
                }
            }
        }
    else:  # semantic
        search_body = {
            "size": size,
            "knn": {
                "field": "embedding",
                "query_vector": query_embedding,
                "k": size,
                "num_candidates": size * 2
            }
        }
    
    response = es.search(index=INDEX_NAME, body=search_body)
    
    results = []
    for hit in response["hits"]["hits"]:
        src = hit["_source"]
        source = src.get("source", "open_images")
        
        # Build URL based on source
        if source == "unsplash":
            url = f"/images/unsplash/{src['filename']}"
        else:
            url = f"/images/open_images/{src['path'].replace('images/', '')}"
        
        results.append(SearchResult(
            image_id=src["image_id"],
            category=src["category"],
            path=src["path"],
            url=url,
            score=hit["_score"],
            source=source
        ))
    
    return SearchResponse(
        query=q,
        total=response["hits"]["total"]["value"],
        results=results
    )


@app.get("/categories")
async def list_categories():
    """List all available categories with image counts."""
    response = es.search(
        index=INDEX_NAME,
        body={
            "size": 0,
            "aggs": {
                "categories": {
                    "terms": {
                        "field": "category.raw",
                        "size": 1000
                    }
                }
            }
        }
    )
    
    return {
        "total_categories": len(response["aggregations"]["categories"]["buckets"]),
        "categories": [
            {"name": b["key"], "count": b["doc_count"]}
            for b in response["aggregations"]["categories"]["buckets"]
        ]
    }


@app.get("/suggest")
async def suggest(
    q: str = Query(..., min_length=1, description="Partial query"),
    size: int = Query(10, ge=1, le=50)
):
    """Autocomplete suggestions based on categories and synonyms."""
    response = es.search(
        index=INDEX_NAME,
        body={
            "size": 0,
            "query": {
                "multi_match": {
                    "query": q,
                    "fields": ["category", "search_terms"],
                    "type": "phrase_prefix"
                }
            },
            "aggs": {
                "suggestions": {
                    "terms": {
                        "field": "category.raw",
                        "size": size
                    }
                }
            }
        }
    )
    
    return {
        "query": q,
        "suggestions": [b["key"] for b in response["aggregations"]["suggestions"]["buckets"]]
    }


@app.get("/image/{image_id}")
async def get_image_info(image_id: str):
    """Get detailed info about a specific image."""
    try:
        response = es.get(index=INDEX_NAME, id=image_id)
        src = response["_source"]
        return {
            "image_id": src["image_id"],
            "category": src["category"],
            "path": src["path"],
            "url": f"/images/{src['path'].replace('images/', '')}",
            "search_terms": src["search_terms"].split()
        }
    except:
        return {"error": "Image not found"}


# Run with: uvicorn search_api:app --reload --port 8000
