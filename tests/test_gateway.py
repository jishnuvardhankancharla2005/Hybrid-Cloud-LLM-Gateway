import sys
import os
import pytest
import hashlib
from unittest.mock import MagicMock, AsyncMock, patch
from fastapi.testclient import TestClient

# Ensure gateway directory is in the path so we can import main
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../gateway")))

# Import the FastAPI app and modules
import main
from main import app

# Create a test client
client = TestClient(app)

@pytest.fixture(autouse=True)
def setup_mocks():
    """Fixture to reset mocks before each test case."""
    # Mock MongoDB client and collection
    main.mongo_client = MagicMock()
    main.cache_collection = MagicMock()
    
    yield

def test_liveness_probe():
    """Verify that the /health liveness probe returns a healthy status."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "alive"

def test_readiness_probe_healthy():
    """Verify readiness check succeeds when MongoDB and Ollama are healthy."""
    main.mongo_client = MagicMock()
    # Mock ping command to succeed
    main.mongo_client.admin.command.return_value = {"ok": 1.0}
    
    with patch("httpx.get") as mock_get:
        mock_get.return_value = MagicMock(status_code=200)
        response = client.get("/ready")
        assert response.status_code == 200
        assert response.json()["dependencies"]["mongodb"] == "healthy"
        assert response.json()["dependencies"]["ollama"] == "healthy"

def test_readiness_probe_unhealthy():
    """Verify readiness check fails (503) when dependencies are unhealthy."""
    main.mongo_client = MagicMock()
    # Mock ping command to fail
    main.mongo_client.admin.command.side_effect = Exception("Connection failed")
    
    with patch("httpx.get") as mock_get:
        mock_get.side_effect = Exception("Ollama offline")
        response = client.get("/ready")
        assert response.status_code == 503
        assert response.json()["detail"]["dependencies"]["mongodb"] == "unhealthy"
        assert response.json()["detail"]["dependencies"]["ollama"] == "unhealthy"

@pytest.mark.asyncio
async def test_ask_exact_cache_hit():
    """Test that an exact prompt match results in a cache hit (SHA256 match)."""
    prompt = "Hello, world!"
    prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    
    # Mock exact match in MongoDB
    mock_cached_item = {
        "response": "Hello, Human! This is an exact cached response.",
        "prompt_tokens": 5,
        "completion_tokens": 10,
        "prompt_hash": prompt_hash
    }
    main.cache_collection.find_one.return_value = mock_cached_item
    
    # Mock embedding request (though exact match is checked, embedding is fetched first if not bypassed)
    mock_post = AsyncMock()
    mock_post_resp = MagicMock()
    mock_post_resp.status_code = 200
    mock_post_resp.json.return_value = {"embedding": [0.1, 0.2, 0.3]}
    mock_post.return_value = mock_post_resp
    
    with patch.object(main.async_client, "post", mock_post):
        response = client.post("/ask", json={"prompt": prompt})
        
        assert response.status_code == 200
        data = response.json()
        assert data["cached"] is True
        assert data["response"] == "Hello, Human! This is an exact cached response."
        assert data["similarity_score"] == 1.0
        assert data["tokens_used"]["prompt_tokens"] == 5
        assert data["tokens_used"]["completion_tokens"] == 10
        
        # Verify exact cache lookup was performed
        main.cache_collection.find_one.assert_called_once_with({"prompt_hash": prompt_hash})

@pytest.mark.asyncio
async def test_ask_semantic_cache_hit():
    """Test that a semantic cache match (high cosine similarity) results in a cache hit."""
    prompt = "What is Kubernetes?"
    
    # Mock find_one to return None (no exact match)
    main.cache_collection.find_one.return_value = None
    
    # Mock database to return a collection of embeddings
    # We'll set up a candidate with highly similar vector [1.0, 0.0] compared to query [0.99, 0.05]
    mock_db_candidates = [
        {
            "response": "Kubernetes is an open-source container orchestration system.",
            "embedding": [1.0, 0.0],
            "prompt_tokens": 15,
            "completion_tokens": 25
        }
    ]
    main.cache_collection.find.return_value = mock_db_candidates
    
    # Mock embedding retrieval for query to return [0.99, 0.05]
    mock_post = AsyncMock()
    mock_post_resp = MagicMock()
    mock_post_resp.status_code = 200
    mock_post_resp.json.return_value = {"embedding": [0.99, 0.05]}
    mock_post.return_value = mock_post_resp
    
    with patch.object(main.async_client, "post", mock_post):
        response = client.post("/ask", json={"prompt": prompt})
        
        assert response.status_code == 200
        data = response.json()
        assert data["cached"] is True
        assert data["response"] == "Kubernetes is an open-source container orchestration system."
        assert data["similarity_score"] > 0.85 # CACHE_SIMILARITY_THRESHOLD is 0.85
        assert data["tokens_used"]["prompt_tokens"] == 15
        assert data["tokens_used"]["completion_tokens"] == 25

@pytest.mark.asyncio
async def test_ask_cache_miss_and_generate():
    """Test that a cache miss results in a call to Ollama generate and saves response to cache."""
    prompt = "Explain quantum computing."
    
    # Mock cache search to miss
    main.cache_collection.find_one.return_value = None
    main.cache_collection.find.return_value = [] # No semantic candidates
    
    # Mock embedding request and generation request
    async def mock_post_handler(url, json, **kwargs):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        if "/api/embeddings" in url:
            mock_resp.json.return_value = {"embedding": [0.1, 0.2, 0.3]}
        elif "/api/generate" in url:
            mock_resp.json.return_value = {
                "response": "Quantum computing is a rapidly-emerging technology.",
                "prompt_eval_count": 20,
                "eval_count": 35
            }
        return mock_resp
    
    mock_post = AsyncMock(side_effect=mock_post_handler)
    
    with patch.object(main.async_client, "post", mock_post):
        response = client.post("/ask", json={"prompt": prompt})
        
        assert response.status_code == 200
        data = response.json()
        assert data["cached"] is False
        assert data["response"] == "Quantum computing is a rapidly-emerging technology."
        assert data["tokens_used"]["prompt_tokens"] == 20
        assert data["tokens_used"]["completion_tokens"] == 35
        
        # Verify it saved the new entry to cache
        main.cache_collection.replace_one.assert_called_once()
        saved_doc = main.cache_collection.replace_one.call_args[0][1]
        assert saved_doc["prompt"] == prompt
        assert saved_doc["response"] == "Quantum computing is a rapidly-emerging technology."

@pytest.mark.asyncio
async def test_ask_bypass_cache():
    """Test that bypass_cache=True forces Ollama generation, ignoring cached entries."""
    prompt = "Hello, world!"
    
    # Mock generation request only, no embedding should be fetched
    mock_post = AsyncMock()
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "response": "Bypassed cache response",
        "prompt_eval_count": 5,
        "eval_count": 8
    }
    mock_post.return_value = mock_resp
    
    with patch.object(main.async_client, "post", mock_post):
        response = client.post("/ask", json={"prompt": prompt, "bypass_cache": True})
        
        assert response.status_code == 200
        data = response.json()
        assert data["cached"] is False
        assert data["response"] == "Bypassed cache response"
        
        # Ensure we didn't call get_embedding (which would call embeddings API)
        for call in mock_post.call_args_list:
            assert "/api/embeddings" not in call[0][0]

@pytest.mark.asyncio
async def test_ask_custom_timeout():
    """Test that custom timeout_seconds is propagated correctly to Ollama generate request."""
    prompt = "Explain LLM timeouts."
    
    # Mock cache search to miss
    main.cache_collection.find_one.return_value = None
    main.cache_collection.find.return_value = []
    
    mock_post = AsyncMock()
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "response": "Timeout explained.",
        "prompt_eval_count": 5,
        "eval_count": 8
    }
    mock_post.return_value = mock_resp
    
    with patch.object(main.async_client, "post", mock_post):
        response = client.post("/ask", json={"prompt": prompt, "timeout_seconds": 15.0})
        
        assert response.status_code == 200
        data = response.json()
        assert data["response"] == "Timeout explained."
        
        # Verify that the post to /api/generate received timeout=15.0
        generate_call = None
        for call in mock_post.call_args_list:
            if "/api/generate" in call[0][0]:
                generate_call = call
                break
        
        assert generate_call is not None
        assert generate_call[1]["timeout"] == 15.0
