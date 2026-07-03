import os
import time
import logging
from typing import Dict, Any, List, Optional
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field
import httpx
from pymongo import MongoClient
from prometheus_client import Counter, Histogram, make_asgi_app

# Set up logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("llm-gateway")

# Environment Variables
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "mistral")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
CACHE_SIMILARITY_THRESHOLD = float(os.getenv("CACHE_SIMILARITY_THRESHOLD", "0.85"))

# Initialize FastAPI App
app = FastAPI(
    title="Hybrid-Cloud LLM Gateway",
    description="Production-grade intelligent gateway with semantic caching and observability.",
    version="1.0.0"
)

# ---------------------------------------------------------------------------
# Prometheus Metrics
# ---------------------------------------------------------------------------
# Latency histogram for LLM (Ollama) generation requests
LLM_REQUEST_LATENCY = Histogram(
    "llm_request_latency_seconds",
    "Latency of LLM inference requests in seconds",
    ["model", "status"]
)

# Counter for Cache Hits vs Misses
CACHE_HITS = Counter(
    "llm_gateway_cache_hits_total",
    "Total number of cache queries and their outcomes",
    ["outcome"]  # "hit" or "miss"
)

# Counter for Token Consumption (Prompt & Completion)
TOKEN_COUNT = Counter(
    "llm_gateway_tokens_total",
    "Total number of tokens processed and generated",
    ["model", "token_type"]  # "prompt" or "completion"
)

# Mount Prometheus metrics endpoint as ASGI app (accessible at /metrics)
metrics_app = make_asgi_app()
app.mount("/metrics", metrics_app)

# ---------------------------------------------------------------------------
# Client Initializations
# ---------------------------------------------------------------------------
# MongoDB client with a 3-second connection timeout
try:
    mongo_client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=3000)
    db = mongo_client["llm_gateway_db"]
    cache_collection = db["semantic_cache"]
    # Create indexes for exact prompt matching and general query speed
    cache_collection.create_index("prompt_hash", unique=True, sparse=True)
    logger.info("Successfully connected to MongoDB.")
except Exception as e:
    logger.error(f"Failed to initialize MongoDB client: {e}")
    mongo_client = None

# HTTPX Async Client for Ollama
async_client = httpx.AsyncClient(timeout=60.0)

# ---------------------------------------------------------------------------
# Helper Vector Mathematics (for semantic similarity without heavy libraries)
# ---------------------------------------------------------------------------
def cosine_similarity(v1: List[float], v2: List[float]) -> float:
    """Calculates the cosine similarity between two float vectors."""
    if not v1 or not v2 or len(v1) != len(v2):
        return 0.0
    dot_product = sum(a * b for a, b in zip(v1, v2))
    norm_a = sum(a * a for a in v1) ** 0.5
    norm_b = sum(b * b for b in v2) ** 0.5
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot_product / (norm_a * norm_b)

# ---------------------------------------------------------------------------
# API Request & Response Schemas
# ---------------------------------------------------------------------------
class AskRequest(BaseModel):
    prompt: str = Field(..., description="The user prompt to run inference on.")
    model: Optional[str] = Field(OLLAMA_MODEL, description="The specific model to target.")
    temperature: Optional[float] = Field(0.7, description="Sampling temperature.")
    bypass_cache: Optional[bool] = Field(False, description="Force LLM execution, bypassing cache.")
    timeout_seconds: Optional[float] = Field(45.0, description="HTTP timeout for Ollama requests.")

class AskResponse(BaseModel):
    response: str = Field(..., description="The generated text response.")
    cached: bool = Field(..., description="Whether the response was served from cache.")
    similarity_score: Optional[float] = Field(None, description="Similarity score of cache match (if cached).")
    latency_seconds: float = Field(..., description="Time taken to process the request.")
    tokens_used: Dict[str, int] = Field(..., description="Token usage summary.")

# ---------------------------------------------------------------------------
# Semantic Cache Engine
# ---------------------------------------------------------------------------
async def get_embedding(text: str) -> Optional[List[float]]:
    """Calls Ollama embedding API to get vector representation of prompt."""
    try:
        response = await async_client.post(
            f"{OLLAMA_URL}/api/embeddings",
            json={"model": EMBEDDING_MODEL, "prompt": text}
        )
        if response.status_code == 200:
            return response.json().get("embedding")
        else:
            logger.warning(f"Ollama embedding API returned status {response.status_code}")
    except Exception as e:
        logger.error(f"Error generating embedding via Ollama: {e}")
    return None

async def search_semantic_cache(prompt_text: str, prompt_embedding: Optional[List[float]]) -> Optional[Dict[str, Any]]:
    """Searches MongoDB cache using cosine similarity over pre-saved embeddings."""
    if not mongo_client:
        return None

    # Step 1: Attempt exact match first for O(1) retrieval speed
    import hashlib
    prompt_hash = hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()
    exact_match = cache_collection.find_one({"prompt_hash": prompt_hash})
    if exact_match:
        logger.info("Semantic Cache: Exact match hit via SHA256 hash.")
        return {
            "response": exact_match["response"],
            "similarity_score": 1.0,
            "prompt_tokens": exact_match.get("prompt_tokens", 0),
            "completion_tokens": exact_match.get("completion_tokens", 0)
        }

    # Step 2: Semantic check via vector distance if we have the embedding
    if not prompt_embedding:
        return None

    try:
        # In a larger enterprise setup, we would use a vector index or Atlas Vector Search.
        # For a localized Host OS / K8s setup, we can fetch recent/relevant cache entries (e.g. top 100)
        # and compute cosine similarity in memory, which is blazing fast for developer scale.
        cursor = cache_collection.find(
            {"embedding": {"$exists": True}},
            {"response": 1, "embedding": 1, "prompt_tokens": 1, "completion_tokens": 1}
        ).sort("_id", -1).limit(100)

        best_match = None
        highest_score = 0.0

        for doc in cursor:
            score = cosine_similarity(prompt_embedding, doc["embedding"])
            if score > highest_score:
                highest_score = score
                best_match = doc

        if highest_score >= CACHE_SIMILARITY_THRESHOLD and best_match:
            logger.info(f"Semantic Cache: Hit found with similarity score: {highest_score:.4f}")
            return {
                "response": best_match["response"],
                "similarity_score": highest_score,
                "prompt_tokens": best_match.get("prompt_tokens", 0),
                "completion_tokens": best_match.get("completion_tokens", 0)
            }
            
    except Exception as e:
        logger.error(f"Error searching semantic cache: {e}")
        
    return None

def save_to_cache(prompt_text: str, embedding: Optional[List[float]], response_text: str, prompt_tokens: int, completion_tokens: int):
    """Asynchronously writes a prompt, response, and embedding to MongoDB semantic cache."""
    if not mongo_client:
        return
    try:
        import hashlib
        prompt_hash = hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()
        cache_doc = {
            "prompt": prompt_text,
            "prompt_hash": prompt_hash,
            "embedding": embedding,
            "response": response_text,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "created_at": time.time()
        }
        # Use replace_one with upsert to avoid duplicate prompt_hash conflicts
        cache_collection.replace_one({"prompt_hash": prompt_hash}, cache_doc, upsert=True)
        logger.info("Successfully saved response to semantic cache.")
    except Exception as e:
        logger.error(f"Failed to save to cache: {e}")

# ---------------------------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------------------------
@app.post("/ask", response_model=AskResponse)
async def ask(payload: AskRequest):
    """
    Submits a query to the LLM Gateway.
    Checks semantic cache first. On miss, routes request to local Ollama instance.
    """
    start_time = time.time()
    prompt = payload.prompt.strip()
    model = payload.model
    
    if not prompt:
        raise HTTPException(status_code=400, detail="Prompt cannot be empty")

    logger.info(f"Received request for model {model}. Prompt length: {len(prompt)}")

    prompt_embedding = None
    if not payload.bypass_cache:
        # Fetch embedding for semantic search
        prompt_embedding = await get_embedding(prompt)
        
        # Check cache
        cache_result = await search_semantic_cache(prompt, prompt_embedding)
        if cache_result:
            latency = time.time() - start_time
            CACHE_HITS.labels(outcome="hit").inc()
            
            # Record cached tokens
            p_tokens = cache_result["prompt_tokens"]
            c_tokens = cache_result["completion_tokens"]
            TOKEN_COUNT.labels(model=model, token_type="prompt").inc(p_tokens)
            TOKEN_COUNT.labels(model=model, token_type="completion").inc(c_tokens)

            return AskResponse(
                response=cache_result["response"],
                cached=True,
                similarity_score=cache_result["similarity_score"],
                latency_seconds=latency,
                tokens_used={"prompt_tokens": p_tokens, "completion_tokens": c_tokens, "total_tokens": p_tokens + c_tokens}
            )

    # Cache Miss -> Call Ollama LLM
    CACHE_HITS.labels(outcome="miss").inc()
    logger.info(f"Cache miss. Routing request directly to Ollama endpoint ({OLLAMA_URL}).")
    
    ollama_start = time.time()
    try:
        response = await async_client.post(
            f"{OLLAMA_URL}/api/generate",
            json={
                "model": model,
                "prompt": prompt,
                "options": {"temperature": payload.temperature},
                "stream": False
            },
            timeout=payload.timeout_seconds if payload.timeout_seconds is not None else 45.0
        )
        
        # Record latency metrics
        ollama_latency = time.time() - ollama_start
        status_label = "success" if response.status_code == 200 else "error"
        LLM_REQUEST_LATENCY.labels(model=model, status=status_label).observe(ollama_latency)

        if response.status_code != 200:
            logger.error(f"Ollama returned error: {response.text}")
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Ollama inference service error: {response.status_code}"
            )
            
        data = response.json()
        response_text = data.get("response", "").strip()
        
        # Calculate tokens (Ollama provides token counts in generate metadata)
        prompt_tokens = data.get("prompt_eval_count", len(prompt) // 4)
        completion_tokens = data.get("eval_count", len(response_text) // 4)
        
        # Log token metrics
        TOKEN_COUNT.labels(model=model, token_type="prompt").inc(prompt_tokens)
        TOKEN_COUNT.labels(model=model, token_type="completion").inc(completion_tokens)

        # Save to cache asynchronously in the background
        save_to_cache(prompt, prompt_embedding, response_text, prompt_tokens, completion_tokens)
        
        latency = time.time() - start_time
        return AskResponse(
            response=response_text,
            cached=False,
            latency_seconds=latency,
            tokens_used={
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens
            }
        )
        
    except httpx.RequestError as exc:
        LLM_REQUEST_LATENCY.labels(model=model, status="failed").observe(time.time() - ollama_start)
        logger.error(f"Connection failure to Ollama: {exc}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Unable to connect to Ollama at {OLLAMA_URL}. Ensure Ollama is running on your Host OS."
        )

# ---------------------------------------------------------------------------
# Kubernetes Probes (Liveness & Readiness)
# ---------------------------------------------------------------------------
@app.get("/health", status_code=status.HTTP_200_OK)
def liveness_probe() -> Dict[str, str]:
    """Liveness probe to tell Kubernetes if the app is alive."""
    return {"status": "alive", "timestamp": str(time.time())}

@app.get("/ready")
def readiness_probe() -> Dict[str, Any]:
    """
    Readiness probe to check if downstream dependencies (MongoDB and Ollama) are fully active.
    Ensures that Kubernetes doesn't route user traffic to an unready pod.
    """
    dependencies = {
        "mongodb": "unhealthy",
        "ollama": "unhealthy"
    }
    
    # 1. Verify MongoDB connection
    if mongo_client:
        try:
            # The admin.command("ping") checks if db is reachable
            mongo_client.admin.command("ping")
            dependencies["mongodb"] = "healthy"
        except Exception as e:
            logger.warning(f"Readiness check: MongoDB ping failed: {e}")

    # 2. Verify Ollama Connection
    try:
        # Check if Ollama is responsive
        response = httpx.get(OLLAMA_URL, timeout=1.0)
        if response.status_code == 200:
            dependencies["ollama"] = "healthy"
    except Exception as e:
        logger.warning(f"Readiness check: Ollama endpoint unreachable: {e}")

    # If any crucial dependency is down, return 503 so K8s temporarily removes pod from Service endpoints
    if "unhealthy" in dependencies.values():
        logger.warning(f"Readiness check failed. Dependencies: {dependencies}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"status": "not_ready", "dependencies": dependencies}
        )
        
    return {"status": "ready", "dependencies": dependencies}
