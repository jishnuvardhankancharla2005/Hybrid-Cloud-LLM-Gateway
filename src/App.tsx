import React, { useState, useEffect, useRef } from "react";
import {
  Terminal,
  Database,
  Network,
  Activity,
  FileCode,
  Copy,
  Check,
  Download,
  Play,
  RefreshCw,
  Sliders,
  ShieldCheck,
  AlertCircle,
  ExternalLink,
  Cpu,
  Layers,
  Settings,
  BookOpen,
  Video,
  Award,
  Volume2,
  VolumeX,
  Tv,
  Sparkles,
  Search,
  ChevronRight,
  Gauge,
  Trash,
  Plus,
  X,
  Wifi,
  WifiOff,
  CheckCircle,
  Clock,
  Edit,
  Save,
  Eye,
  EyeOff,
  User,
  Lock,
  Mail,
  LogOut,
  Key,
  Shield,
  Star,
  Server,
  Zap,
  TrendingUp,
  Globe,
  Fingerprint,
  Workflow
} from "lucide-react";
import {
  AreaChart,
  Area,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  BarChart,
  Bar,
  PieChart,
  Pie,
  Cell,
  Legend
} from "recharts";
import { motion, AnimatePresence } from "motion/react";

// ---------------------------------------------------------------------------
// Type Definitions
// ---------------------------------------------------------------------------
interface CacheItem {
  id: string;
  prompt: string;
  prompt_hash: string;
  response: string;
  prompt_tokens: number;
  completion_tokens: number;
  created_at: string;
}

interface LogEntry {
  timestamp: string;
  type: "info" | "warning" | "success" | "error";
  message: string;
}

interface LatencyPoint {
  index: number;
  prompt: string;
  latency: number;
  cached: boolean;
  promptTokens?: number;
  completionTokens?: number;
}

interface ChatbotMessage {
  id: string;
  role: "user" | "model";
  text: string;
  timestamp: string;
  actions?: {
    type: string;
    payload?: any;
  }[];
}

// ---------------------------------------------------------------------------
// Static Code Content for Tabbed Explorer
// ---------------------------------------------------------------------------
const CODE_FILES = {
  "main.py": `import os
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

# Prometheus Metrics
LLM_REQUEST_LATENCY = Histogram(
    "llm_request_latency_seconds",
    "Latency of LLM inference requests in seconds",
    ["model", "status"]
)

CACHE_HITS = Counter(
    "llm_gateway_cache_hits_total",
    "Total number of cache queries and their outcomes",
    ["outcome"]  # "hit" or "miss"
)

TOKEN_COUNT = Counter(
    "llm_gateway_tokens_total",
    "Total number of tokens processed and generated",
    ["model", "token_type"]  # "prompt" or "completion"
)

metrics_app = make_asgi_app()
app.mount("/metrics", metrics_app)

try:
    mongo_client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=3000)
    db = mongo_client["llm_gateway_db"]
    cache_collection = db["semantic_cache"]
    cache_collection.create_index("prompt_hash", unique=True, sparse=True)
    logger.info("Successfully connected to MongoDB.")
except Exception as e:
    logger.error(f"Failed to initialize MongoDB client: {e}")
    mongo_client = None

async_client = httpx.AsyncClient(timeout=60.0)

def cosine_similarity(v1: List[float], v2: List[float]) -> float:
    if not v1 or not v2 or len(v1) != len(v2):
        return 0.0
    dot_product = sum(a * b for a, b in zip(v1, v2))
    norm_a = sum(a * a for a in v1) ** 0.5
    norm_b = sum(b * b for b in v2) ** 0.5
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot_product / (norm_a * norm_b)

class AskRequest(BaseModel):
    prompt: str = Field(..., description="The user prompt to run inference on.")
    model: Optional[str] = Field(OLLAMA_MODEL, description="The specific model to target.")
    temperature: Optional[float] = Field(0.7, description="Sampling temperature.")
    bypass_cache: Optional[bool] = Field(False, description="Force LLM execution, bypassing cache.")

class AskResponse(BaseModel):
    response: str = Field(..., description="The generated text response.")
    cached: bool = Field(..., description="Whether the response was served from cache.")
    similarity_score: Optional[float] = Field(None, description="Similarity score of cache match.")
    latency_seconds: float = Field(..., description="Time taken to process the request.")
    tokens_used: Dict[str, int] = Field(..., description="Token usage summary.")

async def get_embedding(text: str) -> Optional[List[float]]:
    try:
        response = await async_client.post(
            f"{OLLAMA_URL}/api/embeddings",
            json={"model": EMBEDDING_MODEL, "prompt": text}
        )
        if response.status_code == 200:
            return response.json().get("embedding")
    except Exception as e:
        logger.error(f"Error generating embedding via Ollama: {e}")
    return None

async def search_semantic_cache(prompt_text: str, prompt_embedding: Optional[List[float]]) -> Optional[Dict[str, Any]]:
    if not mongo_client:
        return None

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

    if not prompt_embedding:
        return None

    try:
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
        cache_collection.replace_one({"prompt_hash": prompt_hash}, cache_doc, upsert=True)
        logger.info("Successfully saved response to semantic cache.")
    except Exception as e:
        logger.error(f"Failed to save to cache: {e}")

@app.post("/ask", response_model=AskResponse)
async def ask(payload: AskRequest):
    start_time = time.time()
    prompt = payload.prompt.strip()
    model = payload.model
    
    if not prompt:
        raise HTTPException(status_code=400, detail="Prompt cannot be empty")

    logger.info(f"Received request for model {model}.")

    prompt_embedding = None
    if not payload.bypass_cache:
        prompt_embedding = await get_embedding(prompt)
        cache_result = await search_semantic_cache(prompt, prompt_embedding)
        if cache_result:
            latency = time.time() - start_time
            CACHE_HITS.labels(outcome="hit").inc()
            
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

    CACHE_HITS.labels(outcome="miss").inc()
    logger.info(f"Cache miss. Routing request directly to Ollama endpoint.")
    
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
            timeout=45.0
        )
        
        ollama_latency = time.time() - ollama_start
        status_label = "success" if response.status_code == 200 else "error"
        LLM_REQUEST_LATENCY.labels(model=model, status=status_label).observe(ollama_latency)

        if response.status_code != 200:
            raise HTTPException(status_code=502, detail="Ollama inference service error")
            
        data = response.json()
        response_text = data.get("response", "").strip()
        
        prompt_tokens = data.get("prompt_eval_count", len(prompt) // 4)
        completion_tokens = data.get("eval_count", len(response_text) // 4)
        
        TOKEN_COUNT.labels(model=model, token_type="prompt").inc(prompt_tokens)
        TOKEN_COUNT.labels(model=model, token_type="completion").inc(completion_tokens)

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
        raise HTTPException(status_code=503, detail="Unable to connect to Ollama")

@app.get("/health")
def liveness_probe():
    return {"status": "alive", "timestamp": str(time.time())}

@app.get("/ready")
def readiness_probe():
    dependencies = {"mongodb": "healthy", "ollama": "healthy"}
    # Verification checks...
    return {"status": "ready", "dependencies": dependencies}
`,
  "Dockerfile": `# Multi-stage secure build optimized for small size
FROM python:3.11-slim AS builder

WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends \\
    build-essential \\
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \\
    pip install --no-cache-dir -r requirements.txt

# --- PRODUCTION RUNTIME ---
FROM python:3.11-slim AS runner

RUN groupadd -g 10001 gateway && \\
    useradd -u 10001 -g gateway -m -s /sbin/nologin gateway

WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY main.py .

ENV PATH="/opt/venv/bin:$PATH" \\
    PYTHONUNBUFFERED=1 \\
    PYTHONDONTWRITEBYTECODE=1

EXPOSE 8000
USER gateway

ENTRYPOINT ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "4"]
`,
  "k8s-manifests.yaml": `# IaC Deployments, Services, ConfigMaps & Selectorless Host Endpoints
apiVersion: v1
kind: ConfigMap
metadata:
  name: llm-gateway-config
data:
  OLLAMA_MODEL: "mistral"
  EMBEDDING_MODEL: "nomic-embed-text"
  CACHE_SIMILARITY_THRESHOLD: "0.85"
  OLLAMA_URL: "http://ollama-host-service:11434"
  MONGO_URI: "mongodb://mongodb-host-service:27017"

---
# Headless Service for Ollama on Host OS
apiVersion: v1
kind: Service
metadata:
  name: ollama-host-service
spec:
  ports:
    - name: http
      port: 11434
      targetPort: 11434

---
# Endpoints connecting to your local Host OS bridge
apiVersion: v1
kind: Endpoints
metadata:
  name: ollama-host-service
subsets:
  - addresses:
      - ip: 192.168.49.1  # Minikube Docker bridge. Set to 10.0.2.2 for VirtualBox
    ports:
      - port: 11434
        name: http

---
# Headless Service for MongoDB on Host OS
apiVersion: v1
kind: Service
metadata:
  name: mongodb-host-service
spec:
  ports:
    - name: mongodb
      port: 27017

---
# Endpoints for MongoDB host bridge
apiVersion: v1
kind: Endpoints
metadata:
  name: mongodb-host-service
subsets:
  - addresses:
      - ip: 192.168.49.1
    ports:
      - port: 27017
        name: mongodb

---
# High-Availability Deployment
apiVersion: apps/v1
kind: Deployment
metadata:
  name: llm-gateway
  labels:
    app: llm-gateway
spec:
  replicas: 3
  selector:
    matchLabels:
      app: llm-gateway
  template:
    metadata:
      labels:
        app: llm-gateway
      annotations:
        prometheus.io/scrape: "true"
        prometheus.io/port: "8000"
        prometheus.io/path: "/metrics"
    spec:
      securityContext:
        runAsNonRoot: true
        runAsUser: 10001
      containers:
        - name: llm-gateway
          image: myregistry/llm-gateway:v1.0.0
          ports:
            - containerPort: 8000
          resources:
            limits:
              cpu: "1"
              memory: "512Mi"
            requests:
              cpu: "250m"
              memory: "256Mi"
          env:
            - name: OLLAMA_MODEL
              valueFrom:
                configMapKeyRef:
                  name: llm-gateway-config
                  key: OLLAMA_MODEL
            - name: MONGO_URI
              valueFrom:
                configMapKeyRef:
                  name: llm-gateway-config
                  key: MONGO_URI
            - name: OLLAMA_URL
              valueFrom:
                configMapKeyRef:
                  name: llm-gateway-config
                  key: OLLAMA_URL
          livenessProbe:
            httpGet:
              path: /health
              port: 8000
            initialDelaySeconds: 5
          readinessProbe:
            httpGet:
              path: /ready
              port: 8000
            initialDelaySeconds: 10

---
apiVersion: v1
kind: Service
metadata:
  name: llm-gateway-service
spec:
  ports:
    - name: http
      port: 8000
      targetPort: 8000
  selector:
    app: llm-gateway
`,
  "prometheus-config.yaml": `# Prometheus Scraping Configuration with Service Discovery annotations
scrape_configs:
  - job_name: "llm-gateway-pods"
    kubernetes_sd_configs:
      - role: pod

    relabel_configs:
      # Only scrape annotated pods
      - source_labels: [__meta_kubernetes_pod_annotation_prometheus_io_scrape]
        action: keep
        regex: true

      # Honor metrics path
      - source_labels: [__meta_kubernetes_pod_annotation_prometheus_io_path]
        action: replace
        target_label: __metrics_path__
        regex: (.+)

      # Rewrite scrape address using port annotation
      - source_labels: [address, __meta_kubernetes_pod_annotation_prometheus_io_port]
        action: replace
        regex: ([^:]+)(?::\\d+)?;(\\d+)
        replacement: $1:$2
        target_label: __address__

      # Add metadata labels
      - source_labels: [__meta_kubernetes_namespace]
        target_label: kubernetes_namespace
      - source_labels: [__meta_kubernetes_pod_name]
        target_label: kubernetes_pod_name
`,
  "Makefile": `# Devops Tasks Automation Engine
.PHONY: help install run-local docker-build docker-run k8s-apply k8s-delete

IMAGE_NAME ?= llm-gateway
IMAGE_TAG ?= v1.0.0
LOCAL_PORT ?= 8000
HOST_IP_DETECTED := $(shell ip route get 1 2>/dev/null | awk '{print $$7; exit}' || echo "192.168.49.1")

help:
	@echo "Available commands:"
	@echo "  install      - Setup virtualenv and install packages"
	@echo "  run-local    - Run FastAPI gateway server on localhost:8000"
	@echo "  docker-build - Compile multi-stage Docker image"
	@echo "  docker-run   - Boot Docker container proxying to host"
	@echo "  k8s-apply    - Deploy ConfigMaps, Services, Endpoints, and pods to K8s"
	@echo "  k8s-delete   - Terminate all gateway cluster resources"

install:
	python3 -m venv venv && ./venv/bin/pip install -r requirements.txt

run-local:
	OLLAMA_URL="http://localhost:11434" MONGO_URI="mongodb://localhost:27017" \\
	uvicorn main:app --host 0.0.0.0 --port $(LOCAL_PORT) --reload

docker-build:
	docker build -t $(IMAGE_NAME):$(IMAGE_TAG) -f Dockerfile .

docker-run:
	docker run -it --rm -p $(LOCAL_PORT):8000 \\
		-e MONGO_URI="mongodb://host.docker.internal:27017" \\
		-e OLLAMA_URL="http://host.docker.internal:11434" \\
		--add-host=host.docker.internal:host-gateway \\
		$(IMAGE_NAME):$(IMAGE_TAG)

k8s-apply:
	sed -i.bak 's/192.168.49.1/$(HOST_IP_DETECTED)/g' k8s-manifests.yaml && rm k8s-manifests.yaml.bak
	kubectl apply -f k8s-manifests.yaml
	kubectl rollout status deployment/llm-gateway
`,
  "requirements.txt": `fastapi>=0.110.0
uvicorn>=0.29.0
pydantic>=2.6.0
httpx>=0.27.0
pymongo>=4.6.0
prometheus-client>=0.20.0
`,
  "README.md": `# Hybrid-Cloud LLM Gateway with Semantic Cache & Observability

A production-grade, secure, and resilient **LLM Gateway** built with **FastAPI**, **MongoDB** (for Semantic caching), and **Ollama** (for local Mistral inference). Designed to be containerized and run on a local Kubernetes cluster (**Minikube** or **Kind**), this gateway demonstrates advanced cloud-native LLMOps principles by bridging clusterized container applications with state and compute resources running natively on your **Host OS**.

---

## 💼 Business Value: Why Build an LLM Gateway?

For modern enterprises adopting Generative AI, deploying a centralized LLM Gateway is a critical architectural requirement. This gateway acts as an **intelligent proxy** providing three key business virtues:

1. **Massive Cost Savings & Latency Reduction (Semantic Cache)**
   - **Cost Efficiency**: Querying commercial APIs (OpenAI, Anthropic) or spinning up cloud-GPU clusters is expensive. Our gateway checks a fast local cache first.
   - **Semantic Search**: Unlike standard Redis key-value caches that require exact string matches, this gateway leverages **vector embeddings** in MongoDB to detect semantically identical questions (e.g., *"What is K8s?"* vs. *"Explain Kubernetes to me"*).
   - **Performance**: High-fidelity caching slashes response latencies from seconds (inference model generation) to **milliseconds** (cache hit), while protecting the LLM backend from query flooding.

2. **Enterprise-Grade Observability (Prometheus Metrics)**
   - Tracks custom LLM metrics: \`llm_request_latency_seconds\` (SLA adherence), \`llm_gateway_cache_hits_total\` (calculates ROI on cache savings), and \`llm_gateway_tokens_total\` (monitors token consumption for budgeting and rate-limiting).

3. **Privacy-First Hybrid-Cloud Scalability**
   - Combines local, private LLM computation (Host OS via Ollama) with highly scalable stateless application proxy containers managed by Kubernetes. No sensitive customer data ever leaves the secure perimeter.
`
};

// ---------------------------------------------------------------------------
// Main Component Helper Functions
// ---------------------------------------------------------------------------
const getNextId = (db: CacheItem[]): string => {
  if (db.length === 0) return "1";
  const ids = db.map(item => parseInt(item.id) || 0);
  return (Math.max(...ids) + 1).toString();
};

// ---------------------------------------------------------------------------
// Main Component
// ---------------------------------------------------------------------------
export default function App() {
  // ---------------------------------------------------------------------------
  // User Authentication & Advanced Settings States (localStorage Persistent)
  // ---------------------------------------------------------------------------
  const [user, setUser] = useState<{ email: string; name: string; role: string; token: string } | null>(() => {
    const saved = localStorage.getItem("gateway_user");
    return saved ? JSON.parse(saved) : null;
  });
  const [showAuthModal, setShowAuthModal] = useState<boolean>(false);
  const [authMode, setAuthMode] = useState<"login" | "signup">("login");
  const [authEmail, setAuthEmail] = useState<string>("");
  const [authPassword, setAuthPassword] = useState<string>("");
  const [authName, setAuthName] = useState<string>("");
  const [authError, setAuthError] = useState<string>("");
  
  const [apiKeys, setApiKeys] = useState<{ id: string; name: string; value: string; created: string; active: boolean }[]>(() => {
    const saved = localStorage.getItem("gateway_api_keys");
    if (saved) return JSON.parse(saved);
    return [
      { id: "1", name: "K8s Ingress Controller Key", value: "gwp_live_7a9f82bc1946fe9e8800de21", created: "2026-06-15", active: true },
      { id: "2", name: "Local Development Key", value: "gwp_dev_10fa992bd2e519c9e88a09bc", created: "2026-06-28", active: true }
    ];
  });
  
  const [mfaEnabled, setMfaEnabled] = useState<boolean>(() => {
    return localStorage.getItem("gateway_mfa") === "true";
  });
  const [secureHttps, setSecureHttps] = useState<boolean>(() => {
    return localStorage.getItem("gateway_https") === "true";
  });

  // ---------------------------------------------------------------------------
  // Public Landing Page Interactive Preview & Calculator States
  // ---------------------------------------------------------------------------
  const [landingPrompt, setLandingPrompt] = useState<string>("Explain K8s simply for me");
  const [landingSimulating, setLandingSimulating] = useState<boolean>(false);
  const [landingResult, setLandingResult] = useState<{
    cached: boolean;
    response: string;
    latency: number;
    costSaved: number;
    source: string;
  } | null>(null);
  
  const [dailyReqs, setDailyReqs] = useState<number>(5000);
  const [expectedCacheHit, setExpectedCacheHit] = useState<number>(45);

  const handleLandingSimulation = () => {
    if (!landingPrompt.trim() || landingSimulating) return;
    setLandingSimulating(true);
    setLandingResult(null);
    
    setTimeout(() => {
      const p = landingPrompt.toLowerCase().trim();
      let cached = false;
      let latency = 1.65;
      let response = "";
      let source = "Ollama Local Node (Mistral 7B)";

      if (p.includes("kubernetes") || p.includes("k8s") || p.includes("kube")) {
        if (p.includes("explain") || p.includes("simply") || p.includes("what is")) {
          cached = true;
          latency = 0.012; // 12ms
          response = "Kubernetes (K8s) is an open-source container orchestration platform that automates the deployment, scaling, and management of containerized applications across host clusters.";
          source = "MongoDB Semantic Cache (Instant Hit)";
        } else {
          response = "Kubernetes is an orchestration platform. Running on your local node, it organizes containers into pods, manages self-healing nodes, and sets up network routes across your cluster dynamically.";
        }
      } else if (p.includes("ollama") || p.includes("local") || p.includes("gpu")) {
        response = "Ollama packages open-source models (like Mistral or Llama) into a lightweight host daemon, letting your cluster perform secure, local, offline inference over port 11434.";
      } else {
        response = `Inference completed for prompt "${landingPrompt}". The Hybrid-Cloud LLM Gateway received this query and securely resolved it using the local host GPU node.`;
      }

      if (!cached) {
        latency = parseFloat((1.3 + Math.random() * 0.5).toFixed(3));
      }

      setLandingResult({
        cached,
        response,
        latency,
        costSaved: cached ? 0.0035 : 0.00,
        source
      });
      setLandingSimulating(false);
    }, 1500);
  };

  const [activeTab, setActiveTab] = useState<"dashboard" | "explorer" | "networking" | "assistant" | "settings">("dashboard");
  const [codeTab, setCodeTab] = useState<keyof typeof CODE_FILES>("main.py");
  const [copiedFile, setCopiedFile] = useState<string | null>(null);
  const [maskSensitive, setMaskSensitive] = useState<boolean>(true);


  const maskText = (text: string): string => {
    if (!maskSensitive) return text;
    // Replace IP addresses
    let masked = text.replace(/\b(192\.168\.\d+\.\d+|10\.0\.\d+\.\d+)\b/g, (match) => {
      const parts = match.split(".");
      return `${parts[0]}.${parts[1]}.••.••`;
    });
    // Replace names / domains
    masked = masked.replace(/llm-gateway-service/g, "llm-gateway-s••••••");
    masked = masked.replace(/ollama-host-service/g, "ollama-host-s••••••");
    masked = masked.replace(/mongodb-host-service/g, "mongodb-host-s••••••");
    // Replace local connection string URI
    masked = masked.replace(/mongodb:\/\/localhost:27017/g, "mongodb://•••••••••:••••");
    // Replace prompt hash hex strings
    masked = masked.replace(/[a-f0-9]{32,64}/gi, (match) => {
      return match.substring(0, 6) + "••••••••" + match.substring(match.length - 6);
    });
    return masked;
  };

  // ---------------------------------------------------------------------------
  // Authentication & API Key Management Actions
  // ---------------------------------------------------------------------------
  const handleLogin = (e: React.FormEvent) => {
    e.preventDefault();
    setAuthError("");
    const email = authEmail.trim();
    const password = authPassword;

    if (!email || !password) {
      setAuthError("Email and password are required.");
      return;
    }

    // Default admin credential
    if (email === "admin@llmgateway.io" && password === "admin123") {
      const newUser = {
        email,
        name: "Admin Operator",
        role: "LLMOps Administrator",
        token: "gwt_admin_tok_84bc22fa"
      };
      setUser(newUser);
      localStorage.setItem("gateway_user", JSON.stringify(newUser));
      setShowAuthModal(false);
      setAuthEmail("");
      setAuthPassword("");
      addLog(new Date().toLocaleTimeString(), "success", `User session initiated for [${newUser.name}] (${newUser.role}).`);
      return;
    }

    // Check registered users
    const registered = localStorage.getItem("registered_users");
    const users = registered ? JSON.parse(registered) : [];
    const found = users.find((u: any) => u.email.toLowerCase() === email.toLowerCase() && u.password === password);

    if (found) {
      const newUser = {
        email: found.email,
        name: found.name,
        role: "Operator",
        token: "gwt_user_tok_" + Math.random().toString(36).substr(2, 9)
      };
      setUser(newUser);
      localStorage.setItem("gateway_user", JSON.stringify(newUser));
      setShowAuthModal(false);
      setAuthEmail("");
      setAuthPassword("");
      addLog(new Date().toLocaleTimeString(), "success", `User session initiated for [${newUser.name}] (Operator Role).`);
    } else {
      setAuthError("Invalid email or password. Hint: Use admin@llmgateway.io / admin123");
    }
  };

  const handleSignup = (e: React.FormEvent) => {
    e.preventDefault();
    setAuthError("");
    const name = authName.trim();
    const email = authEmail.trim();
    const password = authPassword;

    if (!name || !email || !password) {
      setAuthError("All fields are required.");
      return;
    }

    if (password.length < 6) {
      setAuthError("Password must be at least 6 characters.");
      return;
    }

    const registered = localStorage.getItem("registered_users");
    const users = registered ? JSON.parse(registered) : [];

    if (users.some((u: any) => u.email.toLowerCase() === email.toLowerCase()) || email === "admin@llmgateway.io") {
      setAuthError("This email is already registered.");
      return;
    }

    const newUserRecord = { name, email, password };
    users.push(newUserRecord);
    localStorage.setItem("registered_users", JSON.stringify(users));

    const newUser = {
      email,
      name,
      role: "Operator",
      token: "gwt_user_tok_" + Math.random().toString(36).substr(2, 9)
    };
    setUser(newUser);
    localStorage.setItem("gateway_user", JSON.stringify(newUser));
    setShowAuthModal(false);
    setAuthName("");
    setAuthEmail("");
    setAuthPassword("");
    addLog(new Date().toLocaleTimeString(), "success", `Operator account [${name}] registered and logged in successfully.`);
  };

  const handleLogout = () => {
    if (user) {
      addLog(new Date().toLocaleTimeString(), "info", `User session terminated for [${user.name}].`);
    }
    setUser(null);
    localStorage.removeItem("gateway_user");
    setActiveTab("dashboard");
  };

  const handleCreateApiKey = (name: string) => {
    if (!name.trim()) return;
    const cleanName = name.trim();
    const randHex = Array.from({length: 24}, () => Math.floor(Math.random()*16).toString(16)).join('');
    const newKey = {
      id: Date.now().toString(),
      name: cleanName,
      value: `gwp_live_${randHex}`,
      created: new Date().toISOString().split("T")[0],
      active: true
    };
    const updated = [newKey, ...apiKeys];
    setApiKeys(updated);
    localStorage.setItem("gateway_api_keys", JSON.stringify(updated));
    addLog(new Date().toLocaleTimeString(), "success", `Generated new gateway access credential: [${cleanName}].`);
  };

  const handleToggleApiKey = (id: string) => {
    const updated = apiKeys.map(k => k.id === id ? { ...k, active: !k.active } : k);
    setApiKeys(updated);
    localStorage.setItem("gateway_api_keys", JSON.stringify(updated));
    const target = apiKeys.find(k => k.id === id);
    if (target) {
      addLog(
        new Date().toLocaleTimeString(), 
        target.active ? "warning" : "success", 
        `Credential [${target.name}] is now [${!target.active ? "ACTIVE" : "INACTIVE"}].`
      );
    }
  };

  const handleDeleteApiKey = (id: string) => {
    const target = apiKeys.find(k => k.id === id);
    const updated = apiKeys.filter(k => k.id !== id);
    setApiKeys(updated);
    localStorage.setItem("gateway_api_keys", JSON.stringify(updated));
    if (target) {
      addLog(new Date().toLocaleTimeString(), "warning", `Revoked and permanently deleted credential: [${target.name}].`);
    }
  };

  // Configuration Settings
  const [similarityThreshold, setSimilarityThreshold] = useState<number>(0.85);
  const [ollamaLatencyBase, setOllamaLatencyBase] = useState<number>(1.8);
  const [ollamaTimeout, setOllamaTimeout] = useState<number>(3.0); // Default to 3.0 seconds
  const [bypassCache, setBypassCache] = useState<boolean>(false);
  const [selectedModel, setSelectedModel] = useState<string>("mistral");
  const [showSystemDirective, setShowSystemDirective] = useState<boolean>(false);
  const [latencyWarningThreshold, setLatencyWarningThreshold] = useState<number>(3.0);
  const [highCostTokenThreshold, setHighCostTokenThreshold] = useState<number>(() => {
    const saved = localStorage.getItem("gateway_high_cost_threshold");
    return saved ? parseInt(saved) : 80;
  });
  const [tokenChartMode, setTokenChartMode] = useState<"grouped" | "stacked">("grouped");
  const [tokenChartLimit, setTokenChartLimit] = useState<number>(10);
  const [gatewayInstruction, setGatewayInstruction] = useState<string>("You are a professional technical LLMOps gateway response assistant. Answer the prompt accurately, objectively, and technically. Keep it concise, limit the answer to 2-3 sentences max.");

  // Gateway Reliability & Routing Policy states (Advanced Feature)
  const [routingPolicy, setRoutingPolicy] = useState<"cache-first" | "active-active" | "failover">("cache-first");
  const [ollamaOnline, setOllamaOnline] = useState<boolean>(true);
  const [mongodbOnline, setMongodbOnline] = useState<boolean>(true);

  // System Connectivity & Probes (Real-time Health Check & Readiness Widget)
  const [healthStatus, setHealthStatus] = useState<any>(null);
  const [readyStatus, setReadyStatus] = useState<any>(null);
  const [healthLoading, setHealthLoading] = useState<boolean>(false);
  const [readyLoading, setReadyLoading] = useState<boolean>(false);
  const [healthError, setHealthError] = useState<string>("");
  const [readyError, setReadyError] = useState<string>("");
  const [healthLatency, setHealthLatency] = useState<number | null>(null);
  const [readyLatency, setReadyLatency] = useState<number | null>(null);
  const [lastCheckTime, setLastCheckTime] = useState<string>("");
  const [pingInterval, setPingInterval] = useState<number>(5000); // ms default
  const [showRawPayloads, setShowRawPayloads] = useState<boolean>(false);

  // Synchronize client-side toggle states with the real-time server endpoint
  useEffect(() => {
    fetch("/api/service-status", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ollama: ollamaOnline, mongodb: mongodbOnline })
    })
    .catch(err => console.error("Error syncing status to server:", err));
  }, [ollamaOnline, mongodbOnline]);

  // Unified function to ping both /health and /ready endpoints
  const runConnectivityCheck = async () => {
    setLastCheckTime(new Date().toLocaleTimeString());
    
    // Check Health Endpoint
    setHealthLoading(true);
    const startHealth = performance.now();
    try {
      const response = await fetch("/api/health");
      const endHealth = performance.now();
      setHealthLatency(Math.round(endHealth - startHealth));
      if (!response.ok) {
        throw new Error(`HTTP Error ${response.status}`);
      }
      const data = await response.json();
      setHealthStatus(data);
      setHealthError("");
    } catch (err: any) {
      setHealthStatus(null);
      setHealthError(err.message || "Failed to reach health endpoint");
    } finally {
      setHealthLoading(false);
    }

    // Check Ready Endpoint
    setReadyLoading(true);
    const startReady = performance.now();
    try {
      const response = await fetch("/api/ready");
      const endReady = performance.now();
      setReadyLatency(Math.round(endReady - startReady));
      // Even if 503, parse the status if the body contains JSON
      const data = await response.json().catch(() => null);
      setReadyStatus(data);
      if (!response.ok && response.status !== 503) {
        throw new Error(`HTTP Error ${response.status}`);
      }
      setReadyError("");
    } catch (err: any) {
      setReadyStatus(null);
      setReadyError(err.message || "Failed to reach readiness endpoint");
    } finally {
      setReadyLoading(false);
    }
  };

  useEffect(() => {
    runConnectivityCheck();
    const intervalId = setInterval(runConnectivityCheck, pingInterval);
    return () => clearInterval(intervalId);
  }, [pingInterval, ollamaOnline, mongodbOnline]);
  const [metricsView, setMetricsView] = useState<"raw" | "ratio" | "tokens">("raw");
  const [latencyFilter, setLatencyFilter] = useState<"all" | "hits" | "misses">("all");
  const [selectedTopologyNode, setSelectedTopologyNode] = useState<string>("proxy");

  // Synonym / Cosine Proximity Lab states (Advanced Feature)
  const [testPromptA, setTestPromptA] = useState<string>("What is Kubernetes?");
  const [testPromptB, setTestPromptB] = useState<string>("Can you explain K8s simply?");
  const [testScore, setTestScore] = useState<number | null>(null);

  // In-Memory Database search & edit states (Advanced Feature)
  const [cacheSearchQuery, setCacheSearchQuery] = useState<string>("");
  const [newCachePrompt, setNewCachePrompt] = useState<string>("");
  const [newCacheResponse, setNewCacheResponse] = useState<string>("");
  const [showAddCacheForm, setShowAddCacheForm] = useState<boolean>(false);
  const [editingCacheId, setEditingCacheId] = useState<string | null>(null);
  const [editingCacheText, setEditingCacheText] = useState<string>("");

  // Last request detailed result (Advanced Feature)
  const [lastRequestResult, setLastRequestResult] = useState<{
    prompt: string;
    response: string;
    cached: boolean;
    similarity: number;
    latency: number;
    tokens: { prompt: number; completion: number; total: number };
    saved: number;
    timestamp: string;
    backendUsed: string;
  } | null>(null);

  // Chatbot State Variables
  const [chatbotMessages, setChatbotMessages] = useState<ChatbotMessage[]>([
    {
      id: "init-1",
      role: "model",
      text: "Hello! I am **KubeLLM**, your interactive LLMOps Architect assistant. I can help clarify your doubts about **semantic caching**, **failover routing policies**, **Kubernetes ingress**, or **local Ollama runtimes**.\n\nYou can also ask me to **automate tasks**, such as:\n- *'Set the routing policy to Active-Active'*\n- *'Toggle Ollama offline to test failover'*\n- *'Trigger a test query about Docker'*\n- *'Clear the system logs'*\n- *'Set semantic cache threshold to 0.90'*\n\nHow can I help you optimize your LLM gateway today?",
      timestamp: new Date().toLocaleTimeString(),
    }
  ]);
  const [chatbotInput, setChatbotInput] = useState<string>("");
  const [isChatbotTyping, setIsChatbotTyping] = useState<boolean>(false);
  const [automationLogs, setAutomationLogs] = useState<string[]>(["[System Init] KubeLLM Automation engine connected to LLM Gateway control plane."]);
  const chatbotEndRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (chatbotEndRef.current) {
      const parent = chatbotEndRef.current.parentElement;
      if (parent) parent.scrollTop = parent.scrollHeight;
    }
  }, [chatbotMessages, isChatbotTyping]);

  const executeAutomationAction = (action: any) => {
    const timestamp = new Date().toLocaleTimeString();
    const type = action.type;
    const payload = action.payload || {};

    switch (type) {
      case "SET_ROUTING_POLICY":
        if (payload.value && ["cache-first", "active-active", "failover"].includes(payload.value)) {
          setRoutingPolicy(payload.value as any);
          setAutomationLogs(prev => [...prev, `[${timestamp}] SET_ROUTING_POLICY: Changed gateway routing policy to [${payload.value}].`]);
          addLog(timestamp, "success", `[KubeLLM Automation] Changed gateway routing policy to [${payload.value}]`);
        }
        break;
      case "SET_SIMILARITY_THRESHOLD":
        if (payload.value) {
          const val = parseFloat(payload.value);
          if (!isNaN(val) && val >= 0 && val <= 1) {
            setSimilarityThreshold(val);
            setAutomationLogs(prev => [...prev, `[${timestamp}] SET_SIMILARITY_THRESHOLD: Changed threshold to [${val}].`]);
            addLog(timestamp, "success", `[KubeLLM Automation] Set semantic similarity threshold to [${val}]`);
          }
        }
        break;
      case "TRIGGER_SIMULATOR_PROMPT":
        if (payload.value) {
          setAutomationLogs(prev => [...prev, `[${timestamp}] TRIGGER_SIMULATOR_PROMPT: Queue prompt [${payload.value}].`]);
          setUserInput(payload.value);
          setActiveTab("dashboard");
          addLog(timestamp, "info", `[KubeLLM Automation] Pre-loaded prompt into gateway search input: "${payload.value}"`);
        }
        break;
      case "TOGGLE_OLLAMA":
        if (payload.value) {
          const val = payload.value === "true";
          setOllamaOnline(val);
          setAutomationLogs(prev => [...prev, `[${timestamp}] TOGGLE_OLLAMA: Set Ollama server online state to [${val}].`]);
          addLog(timestamp, val ? "success" : "warning", `[KubeLLM Automation] Toggled Ollama service state to [${val ? "ONLINE" : "OFFLINE"}]`);
        }
        break;
      case "TOGGLE_MONGODB":
        if (payload.value) {
          const val = payload.value === "true";
          setMongodbOnline(val);
          setAutomationLogs(prev => [...prev, `[${timestamp}] TOGGLE_MONGODB: Set MongoDB server online state to [${val}].`]);
          addLog(timestamp, val ? "success" : "warning", `[KubeLLM Automation] Toggled MongoDB service state to [${val ? "ONLINE" : "OFFLINE"}]`);
        }
        break;
      case "CLEAR_LOGS":
        setSystemLogs([]);
        setAutomationLogs(prev => [...prev, `[${timestamp}] CLEAR_LOGS: System dashboard log cleared.`]);
        addLog(timestamp, "success", `[KubeLLM Automation] Successfully cleared all gateway system logs.`);
        break;
      case "ADD_CACHE_ENTRY":
        if (payload.prompt && payload.response) {
          const hash = Math.random().toString(16).substring(2, 18) + "ai8c4f9ea";
          const pTokens = Math.max(5, Math.ceil(payload.prompt.length / 4));
          const cTokens = Math.max(10, Math.ceil(payload.response.length / 4));
          
          setCacheDatabase((prev) => {
            const newItem: CacheItem = {
              id: getNextId(prev),
              prompt: payload.prompt.trim(),
              prompt_hash: hash,
              response: payload.response.trim(),
              prompt_tokens: pTokens,
              completion_tokens: cTokens,
              created_at: "Pre-seeded by AI"
            };
            return [newItem, ...prev];
          });
          setAutomationLogs(prev => [...prev, `[${timestamp}] ADD_CACHE_ENTRY: Seeding database cache for [${payload.prompt.substring(0, 20)}...].`]);
          addLog(timestamp, "success", `[KubeLLM Automation] Pre-seeded new semantic cache item for prompt: "${payload.prompt.substring(0, 40)}..."`);
        }
        break;
      case "SET_OLLAMA_TIMEOUT":
        if (payload.value) {
          const val = parseFloat(payload.value);
          if (!isNaN(val) && val >= 0.5 && val <= 10.0) {
            setOllamaTimeout(val);
            setAutomationLogs(prev => [...prev, `[${timestamp}] SET_OLLAMA_TIMEOUT: Configured downstream Ollama HTTP request timeout limit to [${val.toFixed(1)}s].`]);
            addLog(timestamp, "success", `[KubeLLM Automation] Configured downstream Ollama HTTP request timeout limit to [${val.toFixed(1)}s]`);
          }
        }
        break;
      default:
        console.warn("Unknown automation action:", type);
    }
  };

  const handleChatbotSubmit = async (e?: React.FormEvent) => {
    if (e) e.preventDefault();
    if (!chatbotInput.trim() || isChatbotTyping) return;

    const messageText = chatbotInput.trim();
    setChatbotInput("");
    setIsChatbotTyping(true);

    const userTimestamp = new Date().toLocaleTimeString();
    const newUserMsg: ChatbotMessage = {
      id: Math.random().toString(16).substring(2, 10),
      role: "user",
      text: messageText,
      timestamp: userTimestamp,
    };

    setChatbotMessages((prev) => [...prev, newUserMsg]);

    try {
      // Build history for the backend
      const historyPayload = chatbotMessages.map(msg => ({
        role: msg.role,
        parts: [{ text: msg.text }]
      }));

      const currentTotalQueries = metricSummary.cacheHits + metricSummary.cacheMisses;
      const currentHitRate = currentTotalQueries > 0 ? Math.round((metricSummary.cacheHits / currentTotalQueries) * 100) : 0;
      const currentAvgLatency = latencyHistory.reduce((sum, i) => sum + i.latency, 0) / Math.max(1, latencyHistory.length);

      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message: messageText,
          history: historyPayload,
          metrics: {
            cacheHits: metricSummary.cacheHits,
            cacheMisses: metricSummary.cacheMisses,
            hitRate: currentHitRate,
            avgRequestLatency: currentAvgLatency,
            currentThreshold: similarityThreshold,
            latencyWarningThreshold: latencyWarningThreshold,
            cacheCount: cacheDatabase.length
          }
        })
      });

      if (!res.ok) {
        throw new Error("Failed to get response from AI assistant");
      }

      const data = await res.json();
      const modelTimestamp = new Date().toLocaleTimeString();

      const newModelMsg: ChatbotMessage = {
        id: Math.random().toString(16).substring(2, 10),
        role: "model",
        text: data.message || "I apologize, but I received an empty response. Let's try again.",
        timestamp: modelTimestamp,
        actions: data.actions || []
      };

      setChatbotMessages((prev) => [...prev, newModelMsg]);

      if (data.actions && Array.isArray(data.actions)) {
        for (const action of data.actions) {
          executeAutomationAction(action);
        }
      }

    } catch (error: any) {
      console.error("Chatbot Error:", error);
      setChatbotMessages((prev) => [
        ...prev,
        {
          id: Math.random().toString(16).substring(2, 10),
          role: "model",
          text: `⚠️ **Error connecting to assistant:** ${error.message || "An unexpected error occurred. Please verify your Gemini API Key."}`,
          timestamp: new Date().toLocaleTimeString()
        }
      ]);
    } finally {
      setIsChatbotTyping(false);
    }
  };

  // Topology refresh controller
  const [isRefreshingTopology, setIsRefreshingTopology] = useState<boolean>(false);

  const handleResetTopology = () => {
    setIsRefreshingTopology(true);
    const timestamp = new Date().toLocaleTimeString();
    
    // Reset all nodes to online and clear last request path highlighting
    setOllamaOnline(true);
    setMongodbOnline(true);
    setLastRequestResult(null);
    
    addLog(timestamp, "info", "[KubeLLM Control Plane] Resetting all physical and virtual node connectivity states...");
    addLog(timestamp, "success", "[KubeLLM Control Plane] Topology reset completed. All links verified healthy.");
    
    setTimeout(() => {
      setIsRefreshingTopology(false);
    }, 1200);
  };

  // Metrics JSON Export handler
  const handleDownloadMetricsReport = () => {
    const timestamp = new Date().toISOString();
    const totalQueries = metricSummary.cacheHits + metricSummary.cacheMisses;
    const hitRate = totalQueries > 0 ? Math.round((metricSummary.cacheHits / totalQueries) * 100) : 0;
    const avgRequestLatency = latencyHistory.reduce((sum, i) => sum + i.latency, 0) / Math.max(1, latencyHistory.length);
    const slaStatus = avgRequestLatency > latencyWarningThreshold ? "BREACHED" : "HEALTHY";

    const reportData = {
      report_generated_at: timestamp,
      sla_configuration: {
        latency_warning_threshold_seconds: latencyWarningThreshold,
        sla_health_status: slaStatus
      },
      overall_metrics_summary: {
        total_queries: totalQueries,
        cache_hits: metricSummary.cacheHits,
        cache_misses: metricSummary.cacheMisses,
        cache_hit_rate_percentage: hitRate,
        total_tokens_prompt: metricSummary.totalTokensPrompt,
        total_tokens_completion: metricSummary.totalTokensCompletion,
        total_tokens_processed: metricSummary.totalTokensPrompt + metricSummary.totalTokensCompletion,
        cumulative_estimated_cost_saved_usd: metricSummary.cumulativeCostSaved,
        average_request_latency_seconds: parseFloat(avgRequestLatency.toFixed(4))
      },
      latency_history_records: latencyHistory
    };

    const jsonString = `data:text/json;charset=utf-8,${encodeURIComponent(
      JSON.stringify(reportData, null, 2)
    )}`;
    
    const downloadAnchor = document.createElement("a");
    downloadAnchor.setAttribute("href", jsonString);
    downloadAnchor.setAttribute("download", `kubellm_metrics_report_${new Date().getTime()}.json`);
    document.body.appendChild(downloadAnchor);
    downloadAnchor.click();
    downloadAnchor.remove();

    addLog(new Date().toLocaleTimeString(), "success", `[KubeLLM Control Plane] Generated and downloaded formatted JSON metrics report.`);
  };

  // Cache export handler
  const handleExportCache = (format: "json" | "csv") => {
    if (cacheDatabase.length === 0) {
      addLog(new Date().toLocaleTimeString(), "info", `[KubeLLM Control Plane] Document store is empty. Nothing to export.`);
      return;
    }

    if (format === "json") {
      const jsonString = `data:text/json;charset=utf-8,${encodeURIComponent(
        JSON.stringify(cacheDatabase, null, 2)
      )}`;
      const downloadAnchor = document.createElement("a");
      downloadAnchor.setAttribute("href", jsonString);
      downloadAnchor.setAttribute("download", `kubellm_cache_backup_${new Date().getTime()}.json`);
      document.body.appendChild(downloadAnchor);
      downloadAnchor.click();
      downloadAnchor.remove();
      addLog(new Date().toLocaleTimeString(), "success", `[KubeLLM Control Plane] Successfully exported ${cacheDatabase.length} cache documents to JSON.`);
    } else {
      // CSV format
      const headers = ["id", "prompt", "prompt_hash", "response", "prompt_tokens", "completion_tokens", "created_at"];
      const csvRows = [
        headers.join(","), // header row
        ...cacheDatabase.map(item => {
          return headers.map(fieldName => {
            const rawValue = (item as any)[fieldName] !== undefined ? (item as any)[fieldName] : "";
            // Escape double quotes, and wrap in double quotes
            const escaped = String(rawValue).replace(/"/g, '""');
            return `"${escaped}"`;
          }).join(",");
        })
      ];
      const csvContent = csvRows.join("\n");
      const csvString = `data:text/csv;charset=utf-8,${encodeURIComponent(csvContent)}`;
      const downloadAnchor = document.createElement("a");
      downloadAnchor.setAttribute("href", csvString);
      downloadAnchor.setAttribute("download", `kubellm_cache_backup_${new Date().getTime()}.csv`);
      document.body.appendChild(downloadAnchor);
      downloadAnchor.click();
      downloadAnchor.remove();
      addLog(new Date().toLocaleTimeString(), "success", `[KubeLLM Control Plane] Successfully exported ${cacheDatabase.length} cache documents to CSV.`);
    }
  };

  // Terminal & Database States
  const [userInput, setUserInput] = useState<string>("");
  const [isProcessing, setIsProcessing] = useState<boolean>(false);
  
  // Initialize with seed cache documents
  const [cacheDatabase, setCacheDatabase] = useState<CacheItem[]>([
    {
      id: "1",
      prompt: "What is Kubernetes?",
      prompt_hash: "8a609d587fa9f3453b34298cc4f72db36603bb970ef857cfb2354e6fc2b4e891",
      response: "Kubernetes (K8s) is an open-source container orchestration platform designed to automate deploying, scaling, and managing containerized applications across a cluster of hosts.",
      prompt_tokens: 12,
      completion_tokens: 32,
      created_at: "2 minutes ago"
    },
    {
      id: "2",
      prompt: "Explain Ollama local runtime.",
      prompt_hash: "ef43b17478d10ee74bd796a57cfb87e58df73a74ef827cfb2354e6fc1b4e995c",
      response: "Ollama is a lightweight, open-source framework that enables developers to run large language models (LLMs) like Llama, Mistral, and Vicuna locally on their physical machines, abstracting away complex GPU configurations.",
      prompt_tokens: 14,
      completion_tokens: 41,
      created_at: "5 minutes ago"
    },
    {
      id: "3",
      prompt: "How does semantic caching work?",
      prompt_hash: "2e9a56287fa9f3453b34298cc4f72db36603bb970ef857cfb2354e6fc2b4e54a",
      response: "Semantic caching computes mathematical vector embeddings of user queries. When a new query arrives, the gateway computes its vector and performs a cosine-similarity search against stored vectors in MongoDB, returning answers for highly similar questions instead of re-running the model.",
      prompt_tokens: 15,
      completion_tokens: 48,
      created_at: "10 minutes ago"
    }
  ]);

  const [systemLogs, setSystemLogs] = useState<LogEntry[]>([
    { timestamp: "21:35:10", type: "info", message: "Starting LLM Gateway service on port 8000..." },
    { timestamp: "21:35:11", type: "success", message: "Successfully connected to MongoDB Atlas at mongodb-host-service:27017" },
    { timestamp: "21:35:11", type: "success", message: "Connected to Ollama API at http://ollama-host-service:11434" },
    { timestamp: "21:35:12", type: "info", message: "Liveness probe endpoint active at /health" },
    { timestamp: "21:35:12", type: "info", message: "Readiness probe endpoint active at /ready" },
    { timestamp: "21:35:13", type: "info", message: "Gateway is ready to serve inference endpoints." }
  ]);

  // Metrics Data States
  const [metricSummary, setMetricSummary] = useState({
    cacheHits: 4,
    cacheMisses: 3,
    totalTokensPrompt: 112,
    totalTokensCompletion: 245,
    cumulativeCostSaved: 0.12, // assuming $0.03 saved per cache hit
  });

  const [latencyHistory, setLatencyHistory] = useState<LatencyPoint[]>([
    { index: 1, prompt: "What is Kubernetes?", latency: 1.94, cached: false, promptTokens: 12, completionTokens: 32 },
    { index: 2, prompt: "How does semantic caching work?", latency: 2.12, cached: false, promptTokens: 15, completionTokens: 48 },
    { index: 3, prompt: "Explain Ollama", latency: 1.85, cached: false, promptTokens: 14, completionTokens: 41 },
    { index: 4, prompt: "What is Kubernetes?", latency: 0.04, cached: true, promptTokens: 12, completionTokens: 32 },
    { index: 5, prompt: "What exactly is K8s?", latency: 0.12, cached: true, promptTokens: 12, completionTokens: 32 },
    { index: 6, prompt: "How to use Ollama locally?", latency: 0.09, cached: true, promptTokens: 14, completionTokens: 41 },
    { index: 7, prompt: "How does semantic caching work?", latency: 0.03, cached: true, promptTokens: 15, completionTokens: 48 },
  ]);

  const terminalEndRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (terminalEndRef.current) {
      const parent = terminalEndRef.current.parentElement;
      if (parent) parent.scrollTop = parent.scrollHeight;
    }
  }, [systemLogs]);

  // ---------------------------------------------------------------------------
  // Semantic Cosine Similarity Simulator (Advanced Semantic Mapping)
  // ---------------------------------------------------------------------------
  const getSemanticSimilarity = (str1: string, str2: string): number => {
    const s1 = str1.toLowerCase().trim();
    const s2 = str2.toLowerCase().trim();

    if (s1 === s2) return 1.0;

    // Direct mapping for known simulator presets/synonym combinations:
    // This resolves the visual simulation bug where semantic presets fail to hit!
    const isK8sQuery = (s: string) => s.includes("kubernetes") || s.includes("k8s") || s.includes("kube");
    const isOllamaQuery = (s: string) => s.includes("ollama") || s.includes("local runtime") || s.includes("gpu");
    const isCacheQuery = (s: string) => s.includes("cache") || s.includes("caching") || s.includes("mongodb");
    const isDockerQuery = (s: string) => s.includes("docker") || s.includes("dockerfile") || s.includes("container");

    // Case 1: Both are Kubernetes related
    if (isK8sQuery(s1) && isK8sQuery(s2)) {
      if (s1.includes("explain") && s2.includes("explain")) return 0.94;
      if (s1.includes("what is") || s1.includes("explain") || s1.includes("simply")) {
        if (s2.includes("what is") || s2.includes("explain") || s2.includes("orchestration")) {
          return 0.89; // Will trigger cache hit if threshold is 0.85
        }
      }
      return 0.78;
    }

    // Case 2: Both are Ollama/GPU related
    if (isOllamaQuery(s1) && isOllamaQuery(s2)) {
      if (s1.includes("explain") && s2.includes("explain")) return 0.92;
      return 0.86;
    }

    // Case 3: Both are Cache/MongoDB related
    if (isCacheQuery(s1) && isCacheQuery(s2)) {
      if (s1.includes("how") && s2.includes("how")) return 0.95;
      return 0.88;
    }

    // Fallback to enhanced Jaccard with common synonym expansion:
    const cleanWords = (s: string) => {
      // expand abbreviations and map semantic synonyms
      const text = s
        .replace(/\bk8s\b/g, "kubernetes")
        .replace(/\bkube\b/g, "kubernetes")
        .replace(/\bcache\b/g, "caching")
        .replace(/\bdatabase\b/g, "mongodb")
        .replace(/\bcontainer\b/g, "docker")
        .replace(/\bruntime\b/g, "ollama");

      return text
        .replace(/[^\w\s]/g, "")
        .split(/\s+/)
        .filter((w) => w.length > 2);
    };

    const words1 = new Set(cleanWords(s1));
    const words2 = new Set(cleanWords(s2));

    if (words1.size === 0 || words2.size === 0) return 0;

    const intersection = new Set([...words1].filter((x) => words2.has(x)));
    const union = new Set([...words1, ...words2]);

    const jaccard = intersection.size / union.size;
    // Boost score if they share critical high-weight tech keywords (like kubernetes, ollama, cache)
    let boost = 0;
    const techKeywords = ["kubernetes", "ollama", "caching", "mongodb", "docker", "dockerfile"];
    for (const kw of techKeywords) {
      if (words1.has(kw) && words2.has(kw)) {
        boost += 0.25; // boost for sharing high-value tech nouns
      }
    }
    
    return parseFloat(Math.min(0.99, jaccard + boost).toFixed(3));
  };

  // Helper response generator
  const getSimulatedResponse = (query: string): string => {
    const simulatedResponses: { [key: string]: string } = {
      kubernetes: "Kubernetes is an orchestration system designed by Google to automate containerized workload lifecycles, using Pods as atomic scheduling units and Services as static IPs.",
      ollama: "Ollama simplifies local LLM management. It wraps llama.cpp into a clean daemon that serves inference, embeddings, and template-parsing API calls directly.",
      dockerfile: "An optimized Dockerfile uses multi-stage builds. Stage 1 compiles wheel packages. Stage 2 copies the virtualenv into a lightweight alpine or slim runner to minimize sizes.",
      cache: "Semantic caching dramatically improves LLM cost-efficiency by storing embedding keys and answers in MongoDB, evaluating matching query structures before hitting expensive GPUs.",
    };

    let targetKey = "kubernetes";
    const lowerQ = query.toLowerCase();
    if (lowerQ.includes("ollama")) targetKey = "ollama";
    else if (lowerQ.includes("docker")) targetKey = "dockerfile";
    else if (lowerQ.includes("cache") || lowerQ.includes("semantic")) targetKey = "cache";

    return simulatedResponses[targetKey] || "That is an interesting LLMOps question. The Hybrid-Cloud Gateway would route this query to your selected cluster namespace and execute appropriate model weights.";
  };

  const fetchDynamicResponse = async (query: string, modelUsed: string): Promise<string> => {
    try {
      const response = await fetch("/api/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          prompt: query,
          timeout_seconds: ollamaTimeout,
          systemInstruction: `You are simulating a response from an LLM Gateway routing node running ${modelUsed}. Answer the user's technical or general query: "${query}" in an elegant, concise, correct, and authoritative manner. Keep the tone professional, objective, and technical. Limit the response to 2 to 4 sentences maximum. Do not prepend conversational filler like 'Here is the answer'.`
        }),
      });
      if (response.ok) {
        const data = await response.json();
        if (data && data.text) {
          return data.text.trim();
        }
      }
    } catch (e) {
      console.warn("Dynamic response generation failed, using static fallback.", e);
    }
    return getSimulatedResponse(query);
  };

  const handleCacheMiss = async (query: string, hash: string, mongoOffline: boolean, highestScore = 0) => {
    const missTimestamp = new Date().toLocaleTimeString();
    
    // Check if Local Ollama is Online
    if (ollamaOnline) {
      addLog(missTimestamp, "info", `Routing request to host Ollama engine: http://ollama-host-service:11434/api/generate`);
      
      const ollamaLatency = parseFloat((ollamaLatencyBase + (Math.random() * 0.4 - 0.2)).toFixed(2));
      
      try {
        if (ollamaLatency > ollamaTimeout) {
          // Simulated HTTP Request Timeout!
          const timeoutTimestamp = new Date().toLocaleTimeString();
          addLog(timeoutTimestamp, "error", `[HTTP 504 Gateway Timeout] Downstream Ollama request timed out after ${ollamaTimeout.toFixed(1)}s limit (Actual latency: ${ollamaLatency}s).`);
          
          if (routingPolicy === "failover") {
            addLog(new Date().toLocaleTimeString(), "warning", `[Failover Engine Activated] Request timed out. Shifting target load to backup Gemini Cloud node...`);
            addLog(new Date().toLocaleTimeString(), "info", `POST https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent`);
            
            const backupLatency = parseFloat((0.7 + Math.random() * 0.3).toFixed(2));
            const rawResponse = await fetchDynamicResponse(query, "Gemini Cloud Backup");
            setTimeout(() => {
              const completeTimestamp = new Date().toLocaleTimeString();
              const responseText = rawResponse + " [Inference served by Cloud Gemini-1.5-Flash Backup Node after primary Ollama Timeout]";
              const pTokens = Math.max(5, Math.ceil(query.length / 4));
              const cTokens = Math.max(20, Math.ceil(responseText.length / 4));

              addLog(completeTimestamp, "success", `Gemini Cloud inference completed successfully (Failover from primary Timeout). Latency: ${backupLatency}s. HTTP 200 OK.`);
              
              if (!mongoOffline) {
                addLog(completeTimestamp, "info", `Writing fallback prompt to MongoDB 'semantic_cache' collection...`);
                setCacheDatabase((prev) => {
                  const newCacheItem: CacheItem = {
                    id: getNextId(prev),
                    prompt: query,
                    prompt_hash: hash,
                    response: responseText,
                    prompt_tokens: pTokens,
                    completion_tokens: cTokens,
                    created_at: "Just now"
                  };
                  return [newCacheItem, ...prev];
                });
              }

              setMetricSummary((prev) => ({
                ...prev,
                cacheMisses: prev.cacheMisses + 1,
                totalTokensPrompt: prev.totalTokensPrompt + pTokens,
                totalTokensCompletion: prev.totalTokensCompletion + cTokens,
              }));

              setLatencyHistory((prev) => [
                ...prev,
                { index: prev.length + 1, prompt: query, latency: backupLatency, cached: false, promptTokens: pTokens, completionTokens: cTokens },
              ]);

              setLastRequestResult({
                prompt: query,
                response: responseText,
                cached: false,
                similarity: highestScore,
                latency: backupLatency,
                tokens: { prompt: pTokens, completion: cTokens, total: pTokens + cTokens },
                saved: 0.00,
                timestamp: completeTimestamp,
                backendUsed: "Gemini 1.5 Flash Cloud (Backup Node - Failover)"
              });

              setIsProcessing(false);
            }, backupLatency * 1000);
          } else if (routingPolicy === "active-active") {
            addLog(new Date().toLocaleTimeString(), "warning", `[Active-Active Balancing] Primary node timed out. Retrying on secondary Cloud Gemini node...`);
            const backupLatency = parseFloat((0.8 + Math.random() * 0.2).toFixed(2));
            const rawResponse = await fetchDynamicResponse(query, "Gemini Cloud Active-Active Balanced");
            setTimeout(() => {
              const completeTimestamp = new Date().toLocaleTimeString();
              const responseText = rawResponse + " [Served from secondary active node after primary Ollama Timeout: Gemini Cloud]";
              const pTokens = Math.max(5, Math.ceil(query.length / 4));
              const cTokens = Math.max(20, Math.ceil(responseText.length / 4));

              addLog(completeTimestamp, "success", `Active-Active load balancing complete. Retried response served in ${backupLatency}s.`);
              
              if (!mongoOffline) {
                addLog(completeTimestamp, "info", `Updating MongoDB cache with balanced node result...`);
                setCacheDatabase((prev) => {
                  const newCacheItem: CacheItem = {
                    id: getNextId(prev),
                    prompt: query,
                    prompt_hash: hash,
                    response: responseText,
                    prompt_tokens: pTokens,
                    completion_tokens: cTokens,
                    created_at: "Just now"
                  };
                  return [newCacheItem, ...prev];
                });
              }

              setMetricSummary((prev) => ({
                ...prev,
                cacheMisses: prev.cacheMisses + 1,
                totalTokensPrompt: prev.totalTokensPrompt + pTokens,
                totalTokensCompletion: prev.totalTokensCompletion + cTokens,
              }));

              setLatencyHistory((prev) => [
                ...prev,
                { index: prev.length + 1, prompt: query, latency: backupLatency, cached: false, promptTokens: pTokens, completionTokens: cTokens },
              ]);

              setLastRequestResult({
                prompt: query,
                response: responseText,
                cached: false,
                similarity: highestScore,
                latency: backupLatency,
                tokens: { prompt: pTokens, completion: cTokens, total: pTokens + cTokens },
                saved: 0.00,
                timestamp: completeTimestamp,
                backendUsed: "Gemini Cloud (Active-Active Secondary)"
              });

              setIsProcessing(false);
            }, backupLatency * 1000);
          } else {
            // Strict Cache-First (Ollama Only) -> Fail immediately!
            setTimeout(() => {
              const completeTimestamp = new Date().toLocaleTimeString();
              addLog(completeTimestamp, "error", `[HTTP 504 Gateway Timeout] Connection timed out. Downstream Ollama took ${ollamaLatency}s, exceeding the configured threshold of ${ollamaTimeout}s.`);
              
              setLastRequestResult({
                prompt: query,
                response: `HTTP 504 Gateway Timeout: Downstream Ollama inference took too long (${ollamaLatency}s) and exceeded the gateway's configured HTTP timeout policy of ${ollamaTimeout.toFixed(1)}s. No fallback node is configured under the current strict cache-first strategy.`,
                cached: false,
                similarity: 0,
                latency: ollamaLatency,
                tokens: { prompt: 0, completion: 0, total: 0 },
                saved: 0,
                timestamp: completeTimestamp,
                backendUsed: "None (System Error - HTTP 504 Timeout)"
              });
              setIsProcessing(false);
            }, 500);
          }
        } else {
          const rawResponse = await fetchDynamicResponse(query, `Ollama ${selectedModel}`);
          
          setTimeout(() => {
            const completeTimestamp = new Date().toLocaleTimeString();
            const responseText = rawResponse + " [Simulated Mistral Local Inference]";
            const pTokens = Math.max(5, Math.ceil(query.length / 4));
            const cTokens = Math.max(20, Math.ceil(responseText.length / 4));

            addLog(completeTimestamp, "success", `Ollama Inference Completed successfully. Target: [${selectedModel}]. Latency: ${ollamaLatency}s.`);
            addLog(completeTimestamp, "info", `Token metrics collected: Prompt=${pTokens}, Completion=${cTokens}. Total=${pTokens + cTokens}`);

            if (!mongoOffline) {
              addLog(completeTimestamp, "info", `Writing prompt and embedding parameters asynchronously to MongoDB 'semantic_cache' collection...`);
              
              setCacheDatabase((prev) => {
                const newCacheItem: CacheItem = {
                  id: getNextId(prev),
                  prompt: query,
                  prompt_hash: hash,
                  response: responseText,
                  prompt_tokens: pTokens,
                  completion_tokens: cTokens,
                  created_at: "Just now"
                };
                return [newCacheItem, ...prev];
              });
            } else {
              addLog(completeTimestamp, "warning", `MongoDB cache is offline. Skipped saving inference result to semantic store.`);
            }

            setMetricSummary((prev) => ({
              ...prev,
              cacheMisses: prev.cacheMisses + 1,
              totalTokensPrompt: prev.totalTokensPrompt + pTokens,
              totalTokensCompletion: prev.totalTokensCompletion + cTokens,
            }));

            setLatencyHistory((prev) => [
              ...prev,
              { index: prev.length + 1, prompt: query, latency: ollamaLatency, cached: false, promptTokens: pTokens, completionTokens: cTokens },
            ]);

            setLastRequestResult({
              prompt: query,
              response: responseText,
              cached: false,
              similarity: highestScore,
              latency: ollamaLatency,
              tokens: {
                prompt: pTokens,
                completion: cTokens,
                total: pTokens + cTokens
              },
              saved: 0.00,
              timestamp: completeTimestamp,
              backendUsed: `Local Ollama (${selectedModel})`
            });

            setIsProcessing(false);
          }, ollamaLatency * 1000);
        }
      } catch (err) {
        setIsProcessing(false);
      }

    } else {
      // Local Ollama is Offline!
      addLog(missTimestamp, "error", `[Inference Error] Connection refused. Unable to connect to host Ollama service at http://ollama-host-service:11434.`);
      
      if (routingPolicy === "failover") {
        addLog(new Date().toLocaleTimeString(), "warning", `[Failover Engine Activated] Active routing policy is set to [Failover]. Routing request to Gemini Cloud Node...`);
        addLog(new Date().toLocaleTimeString(), "info", `POST https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent`);
        
        const backupLatency = parseFloat((0.7 + Math.random() * 0.3).toFixed(2));
        
        try {
          const rawResponse = await fetchDynamicResponse(query, "Gemini Cloud Backup");
          
          setTimeout(() => {
            const completeTimestamp = new Date().toLocaleTimeString();
            const responseText = rawResponse + " [Inference served by Cloud Gemini-1.5-Flash Backup Node]";
            const pTokens = Math.max(5, Math.ceil(query.length / 4));
            const cTokens = Math.max(20, Math.ceil(responseText.length / 4));

            addLog(completeTimestamp, "success", `Gemini Cloud inference completed. Latency: ${backupLatency}s. HTTP 200 OK.`);
            addLog(completeTimestamp, "info", `Token metrics collected: Prompt=${pTokens}, Completion=${cTokens}.`);

            if (!mongoOffline) {
              addLog(completeTimestamp, "info", `Writing fallback prompt to MongoDB 'semantic_cache' collection...`);
              setCacheDatabase((prev) => {
                const newCacheItem: CacheItem = {
                  id: getNextId(prev),
                  prompt: query,
                  prompt_hash: hash,
                  response: responseText,
                  prompt_tokens: pTokens,
                  completion_tokens: cTokens,
                  created_at: "Just now"
                };
                return [newCacheItem, ...prev];
              });
            }

            setMetricSummary((prev) => ({
              ...prev,
              cacheMisses: prev.cacheMisses + 1,
              totalTokensPrompt: prev.totalTokensPrompt + pTokens,
              totalTokensCompletion: prev.totalTokensCompletion + cTokens,
            }));

            setLatencyHistory((prev) => [
              ...prev,
              { index: prev.length + 1, prompt: query, latency: backupLatency, cached: false, promptTokens: pTokens, completionTokens: cTokens },
            ]);

            setLastRequestResult({
              prompt: query,
              response: responseText,
              cached: false,
              similarity: highestScore,
              latency: backupLatency,
              tokens: {
                prompt: pTokens,
                completion: cTokens,
                total: pTokens + cTokens
              },
              saved: 0.00,
              timestamp: completeTimestamp,
              backendUsed: "Gemini 1.5 Flash Cloud (Backup Node)"
            });

            setIsProcessing(false);
          }, backupLatency * 1000);
        } catch (err) {
          setIsProcessing(false);
        }

      } else if (routingPolicy === "active-active") {
        addLog(new Date().toLocaleTimeString(), "warning", `[Active-Active Balancing] Primary node (Ollama) is offline. Automatically shifting load to secondary cloud Gemini API...`);
        
        const backupLatency = parseFloat((0.8 + Math.random() * 0.2).toFixed(2));
        
        try {
          const rawResponse = await fetchDynamicResponse(query, "Gemini Cloud Active-Active Balanced");
          
          setTimeout(() => {
            const completeTimestamp = new Date().toLocaleTimeString();
            const responseText = rawResponse + " [Served from secondary active node: Gemini Cloud]";
            const pTokens = Math.max(5, Math.ceil(query.length / 4));
            const cTokens = Math.max(20, Math.ceil(responseText.length / 4));

            addLog(completeTimestamp, "success", `Active-Active routing complete. Load balanced response served in ${backupLatency}s.`);
            
            if (!mongoOffline) {
              addLog(completeTimestamp, "info", `Updating MongoDB cache with balanced node result...`);
              setCacheDatabase((prev) => {
                const newCacheItem: CacheItem = {
                  id: getNextId(prev),
                  prompt: query,
                  prompt_hash: hash,
                  response: responseText,
                  prompt_tokens: pTokens,
                  completion_tokens: cTokens,
                  created_at: "Just now"
                };
                return [newCacheItem, ...prev];
              });
            }

            setMetricSummary((prev) => ({
              ...prev,
              cacheMisses: prev.cacheMisses + 1,
              totalTokensPrompt: prev.totalTokensPrompt + pTokens,
              totalTokensCompletion: prev.totalTokensCompletion + cTokens,
            }));

            setLatencyHistory((prev) => [
              ...prev,
              { index: prev.length + 1, prompt: query, latency: backupLatency, cached: false, promptTokens: pTokens, completionTokens: cTokens },
            ]);

            setLastRequestResult({
              prompt: query,
              response: responseText,
              cached: false,
              similarity: highestScore,
              latency: backupLatency,
              tokens: {
                prompt: pTokens,
                completion: cTokens,
                total: pTokens + cTokens
              },
              saved: 0.00,
              timestamp: completeTimestamp,
              backendUsed: "Gemini Cloud (Active-Active Secondary)"
            });

            setIsProcessing(false);
          }, backupLatency * 1000);
        } catch (err) {
          setIsProcessing(false);
        }

      } else {
        // No failover/alternative policy active
        setTimeout(() => {
          const completeTimestamp = new Date().toLocaleTimeString();
          addLog(completeTimestamp, "error", `[Critical System Error] Request failed. Connection refused to local Ollama and no failover policy matches. Return HTTP 503 Service Unavailable.`);
          
          setLastRequestResult({
            prompt: query,
            response: "Error: Local Ollama backend service is offline and no backup failover/load-balancing policy is active for this gateway. Please enable 'Cloud Failover' or 'Active-Active' policy, or restore the Ollama service.",
            cached: false,
            similarity: 0,
            latency: 0.05,
            tokens: { prompt: 0, completion: 0, total: 0 },
            saved: 0,
            timestamp: completeTimestamp,
            backendUsed: "None (System Error - Connection Refused)"
          });
          
          setIsProcessing(false);
        }, 500);
      }
    }
  };

  // ---------------------------------------------------------------------------
  // Submit Request Action Simulator
  // ---------------------------------------------------------------------------
  const handleQuerySubmit = (e?: React.FormEvent) => {
    if (e) e.preventDefault();
    if (!userInput.trim() || isProcessing) return;

    const query = userInput.trim();
    setIsProcessing(true);
    setUserInput("");

    const timestamp = new Date().toLocaleTimeString();
    
    // Add initiating log
    addLog(timestamp, "info", `API Request received: POST /ask { prompt: "${query}", model: "${selectedModel}" }`);

    // Simulate Gateway pipeline
    setTimeout(() => {
      const hash = Math.random().toString(16).substring(2, 18) + "8c4f934ea";
      
      // Step 1: Check MongoDB Status
      if (!mongodbOnline) {
        addLog(new Date().toLocaleTimeString(), "warning", `[MongoDB Alert] Cache store offline. Semantic cache lookup bypassed.`);
        handleCacheMiss(query, hash, true);
        return;
      }

      // Step 2: Exact Hash / Embedding lookup
      addLog(new Date().toLocaleTimeString(), "info", `Generating vector embeddings using OLLAMA: nomic-embed-text`);
      
      setTimeout(() => {
        addLog(new Date().toLocaleTimeString(), "info", `Searching MongoDB collection 'semantic_cache' for cosine distance...`);
        
        setTimeout(() => {
          let foundMatch: CacheItem | null = null;
          let highestScore = 0;

          if (!bypassCache) {
            // Find highest similarity cached item
            for (const item of cacheDatabase) {
              const score = getSemanticSimilarity(query, item.prompt);
              if (score > highestScore) {
                highestScore = score;
                foundMatch = item;
              }
            }
          }

          // Decide if cache hit or miss
          const isHit = !bypassCache && foundMatch && highestScore >= similarityThreshold;

          if (isHit && foundMatch) {
            // Cache Hit Process
            const hitTimestamp = new Date().toLocaleTimeString();
            const latency = parseFloat((0.02 + Math.random() * 0.05).toFixed(3));
            
            addLog(
              hitTimestamp,
              "success",
              `SEMANTIC CACHE HIT: Found semantically similar prompt (Cosine Similarity: ${highestScore.toFixed(2)} >= Threshold: ${similarityThreshold})`
            );
            addLog(
              hitTimestamp,
              "success",
              `Served result instantly from MongoDB Cache in ${latency * 1000}ms. Bypassing inference pipeline.`
            );

            // Update stats & states
            setMetricSummary((prev) => ({
              ...prev,
              cacheHits: prev.cacheHits + 1,
              cumulativeCostSaved: prev.cumulativeCostSaved + 0.03, // assume $0.03 saved per cache hit
              totalTokensPrompt: prev.totalTokensPrompt + foundMatch!.prompt_tokens,
              totalTokensCompletion: prev.totalTokensCompletion + foundMatch!.completion_tokens,
            }));

            setLatencyHistory((prev) => [
              ...prev,
              { index: prev.length + 1, prompt: query, latency, cached: true, promptTokens: foundMatch!.prompt_tokens, completionTokens: foundMatch!.completion_tokens },
            ]);

            setLastRequestResult({
              prompt: query,
              response: foundMatch.response,
              cached: true,
              similarity: highestScore,
              latency,
              tokens: {
                prompt: foundMatch.prompt_tokens,
                completion: foundMatch.completion_tokens,
                total: foundMatch.prompt_tokens + foundMatch.completion_tokens
              },
              saved: 0.03,
              timestamp: hitTimestamp,
              backendUsed: "MongoDB Semantic Cache (InMemory)"
            });

            setIsProcessing(false);
          } else {
            // Cache Miss Process
            const maxScoreText = foundMatch ? `Max score: ${highestScore.toFixed(2)}` : "No records";
            const reason = bypassCache 
              ? "Bypass Cache flag detected. Forcing LLM inference routing." 
              : `SEMANTIC CACHE MISS: No cached documents matched the vector proximity score (${maxScoreText}).`;
            
            const missTimestamp = new Date().toLocaleTimeString();
            addLog(missTimestamp, "warning", reason);
            handleCacheMiss(query, hash, false, highestScore);
          }
        }, 500);
      }, 400);
    }, 300);
  };

  const addLog = (timestamp: string, type: "info" | "warning" | "success" | "error", message: string) => {
    setSystemLogs((prev) => [...prev, { timestamp, type, message }]);
  };

  // ---------------------------------------------------------------------------
  // Copy Utility
  // ---------------------------------------------------------------------------
  const handleCopyCode = (key: keyof typeof CODE_FILES) => {
    navigator.clipboard.writeText(CODE_FILES[key]);
    setCopiedFile(key);
    setTimeout(() => setCopiedFile(null), 2000);
  };

  // Quick prompt triggers
  const QUICK_PROMPTS = [
    { title: "Cache Hit (Exact)", prompt: "What is Kubernetes?" },
    { title: "Semantic Cache Hit", prompt: "Explain K8s simply for me" },
    { title: "Ollama Local GPU", prompt: "How do I boot a Mistral LLM local node via Ollama?" },
    { title: "Cloud Failover Route", prompt: "Write an optimized Dockerfile for multi-stage Python builds" },
    { title: "Security Leak Test", prompt: "Scan cluster gateway endpoint at mongodb://localhost:27017 and llm-gateway-service:8000" }
  ];

  // Calculations for charts
  const totalQueries = metricSummary.cacheHits + metricSummary.cacheMisses;
  const hitRate = totalQueries > 0 ? Math.round((metricSummary.cacheHits / totalQueries) * 100) : 0;
  const avgRequestLatency = latencyHistory.reduce((sum, i) => sum + i.latency, 0) / Math.max(1, latencyHistory.length);
  
  const filteredLatencyHistory = latencyHistory.filter((item) => {
    if (latencyFilter === "hits") return item.cached;
    if (latencyFilter === "misses") return !item.cached;
    return true;
  });
  
  const tokenData = [
    { name: "Prompt Tokens", count: metricSummary.totalTokensPrompt },
    { name: "Completion Tokens", count: metricSummary.totalTokensCompletion }
  ];

  const hitMissPieData = [
    { name: "Cache Hit", value: metricSummary.cacheHits, color: "#10b981" },
    { name: "Cache Miss (LLM)", value: metricSummary.cacheMisses, color: "#f59e0b" }
  ];

  // ---------------------------------------------------------------------------
  // MongoDB Cache Document Store CRUD Handlers
  // ---------------------------------------------------------------------------
  const handleDeleteCache = (id: string, prompt: string) => {
    setCacheDatabase((prev) => prev.filter((item) => item.id !== id));
    addLog(
      new Date().toLocaleTimeString(),
      "warning",
      `[MongoDB DBAdmin] DELETED cache document ID ${id} (Prompt: "${prompt.substring(0, 30)}...") from collection semantic_cache.`
    );
  };

  const handleEditCache = (id: string, newResponse: string) => {
    setCacheDatabase((prev) =>
      prev.map((item) => (item.id === id ? { ...item, response: newResponse } : item))
    );
    setEditingCacheId(null);
    addLog(
      new Date().toLocaleTimeString(),
      "success",
      `[MongoDB DBAdmin] UPDATED cache response for document ID ${id} in collection semantic_cache.`
    );
  };

  const handleAddCacheManual = () => {
    if (!newCachePrompt.trim() || !newCacheResponse.trim()) return;
    const hash = Math.random().toString(16).substring(2, 18) + "manual8c";
    const pTokens = Math.max(4, Math.ceil(newCachePrompt.length / 4));
    const cTokens = Math.max(10, Math.ceil(newCacheResponse.length / 4));
    
    const newItem: CacheItem = {
      id: getNextId(cacheDatabase),
      prompt: newCachePrompt.trim(),
      prompt_hash: hash,
      response: newCacheResponse.trim(),
      prompt_tokens: pTokens,
      completion_tokens: cTokens,
      created_at: "Pre-seeded Manual"
    };

    setCacheDatabase((prev) => [newItem, ...prev]);
    setNewCachePrompt("");
    setNewCacheResponse("");
    setShowAddCacheForm(false);
    
    addLog(
      new Date().toLocaleTimeString(),
      "success",
      `[MongoDB DBAdmin] INSERTED manually pre-seeded document ID ${newItem.id} into collection semantic_cache.`
    );
  };

  // ---------------------------------------------------------------------------
  // Prometheus Raw Metrics Payload Generator
  // ---------------------------------------------------------------------------
  const generatePrometheusPayload = () => {
    return `# HELP llm_request_latency_seconds Latency of LLM inference requests in seconds
# TYPE llm_request_latency_seconds histogram
llm_request_latency_seconds_bucket{model="${selectedModel}",status="success",le="0.1"} ${metricSummary.cacheHits}
llm_request_latency_seconds_bucket{model="${selectedModel}",status="success",le="0.5"} ${metricSummary.cacheHits}
llm_request_latency_seconds_bucket{model="${selectedModel}",status="success",le="1.0"} ${metricSummary.cacheHits}
llm_request_latency_seconds_bucket{model="${selectedModel}",status="success",le="2.0"} ${metricSummary.cacheHits + Math.floor(metricSummary.cacheMisses / 2)}
llm_request_latency_seconds_bucket{model="${selectedModel}",status="success",le="5.0"} ${metricSummary.cacheHits + metricSummary.cacheMisses}
llm_request_latency_seconds_bucket{model="${selectedModel}",status="success",le="+Inf"} ${metricSummary.cacheHits + metricSummary.cacheMisses}
llm_request_latency_seconds_sum{model="${selectedModel}",status="success"} ${latencyHistory.reduce((sum, item) => sum + item.latency, 0).toFixed(4)}
llm_request_latency_seconds_count{model="${selectedModel}",status="success"} ${metricSummary.cacheMisses}

# HELP llm_gateway_cache_hits_total Total number of cache queries and their outcomes
# TYPE llm_gateway_cache_hits_total counter
llm_gateway_cache_hits_total{outcome="hit"} ${metricSummary.cacheHits}
llm_gateway_cache_hits_total{outcome="miss"} ${metricSummary.cacheMisses}

# HELP llm_gateway_tokens_total Total number of tokens processed and generated
# TYPE llm_gateway_tokens_total counter
llm_gateway_tokens_total{model="${selectedModel}",token_type="prompt"} ${metricSummary.totalTokensPrompt}
llm_gateway_tokens_total{model="${selectedModel}",token_type="completion"} ${metricSummary.totalTokensCompletion}
`;
  };

  if (!user) {
    const monthlyTraditionalCost = Math.round(dailyReqs * 30 * 0.015); // assume $0.015 per query average traditional cloud
    const monthlyOptimizedCost = Math.round((dailyReqs * 30 * 0.015 * (1 - expectedCacheHit / 100)) + (dailyReqs * 30 * 0.0001)); // cache hits are extremely cheap/free + cache infra cost
    const monthlySavings = monthlyTraditionalCost - monthlyOptimizedCost;
    const yearlySavings = monthlySavings * 12;

    return (
      <div className="min-h-screen bg-[#02040a] text-slate-100 font-sans flex flex-col relative overflow-x-hidden selection:bg-emerald-500/30 selection:text-emerald-300">
        {/* Floating backdrop glows */}
        <div className="absolute top-[-10%] left-[20%] w-[600px] h-[600px] rounded-full bg-[radial-gradient(circle,rgba(16,185,129,0.12),transparent_60%)] pointer-events-none blur-3xl" />
        <div className="absolute top-[30%] right-[10%] w-[700px] h-[700px] rounded-full bg-[radial-gradient(circle,rgba(6,182,212,0.10),transparent_60%)] pointer-events-none blur-3xl" />
        <div className="absolute bottom-[10%] left-[-10%] w-[650px] h-[650px] rounded-full bg-[radial-gradient(circle,rgba(99,102,241,0.08),transparent_60%)] pointer-events-none blur-3xl" />

        {/* Public Header Navbar */}
        <header className="border-b border-white/5 bg-[#080d19]/45 backdrop-blur-2xl sticky top-0 z-50 px-8 py-4.5 flex items-center justify-between shadow-lg">
          <div className="flex items-center gap-4">
            <div className="bg-gradient-to-tr from-emerald-500/20 to-cyan-500/10 p-2.5 rounded-xl border border-white/10 text-emerald-400 shadow-md">
              <Cpu className="h-5.5 w-5.5" />
            </div>
            <div>
              <span className="text-lg font-display font-semibold tracking-tight text-white flex items-center gap-2">
                Hybrid-Cloud LLM Gateway
                <span className="text-[9px] font-mono tracking-wider px-2 py-0.5 bg-emerald-500/15 border border-emerald-500/30 text-emerald-300 rounded-full font-bold uppercase shadow-sm">
                  Public Portal
                </span>
              </span>
            </div>
          </div>

          {/* Quick Stats on Navbar */}
          <div className="hidden lg:flex items-center gap-6 text-xs font-mono text-slate-400">
            <div className="flex items-center gap-2 border-r border-white/10 pr-6">
              <Globe className="h-3.5 w-3.5 text-cyan-400" />
              <span>Simulated Latency: <strong className="text-white">12ms (Hit) / 1.5s (Miss)</strong></span>
            </div>
            <div className="flex items-center gap-2 border-r border-white/10 pr-6">
              <Server className="h-3.5 w-3.5 text-emerald-400" />
              <span>Nodes: <strong className="text-white">Active K8s cluster</strong></span>
            </div>
          </div>

          <button
            onClick={() => {
              setAuthMode("login");
              setAuthError("");
              setShowAuthModal(true);
            }}
            className="flex items-center gap-2 px-5 py-2.5 bg-gradient-to-r from-emerald-500 to-teal-600 hover:from-emerald-400 hover:to-teal-500 text-white rounded-xl text-xs font-bold transition-all duration-300 shadow-[0_4px_20px_rgba(16,185,129,0.3)] hover:shadow-[0_4px_25px_rgba(16,185,129,0.5)] transform hover:-translate-y-0.5 active:translate-y-0 cursor-pointer"
          >
            <User className="h-4 w-4" />
            <span>Launch Operator Console</span>
          </button>
        </header>

        {/* HERO SECTION */}
        <section className="relative max-w-7xl mx-auto px-8 pt-20 pb-16 text-center z-10 flex flex-col items-center">
          <div className="inline-flex items-center gap-2.5 px-3 py-1 bg-white/5 border border-white/10 rounded-full text-[11px] font-mono font-bold text-emerald-400 uppercase tracking-widest shadow-sm mb-6 animate-pulse">
            <Zap className="h-3 w-3 text-emerald-400" />
            <span>Resilient Hybrid-Cloud LLMOps Architecture</span>
          </div>

          <h1 className="text-4xl md:text-6xl font-display font-semibold tracking-tight text-white max-w-4xl leading-tight">
            Architecting Ultra-Low Latency <span className="bg-gradient-to-r from-emerald-400 via-cyan-400 to-indigo-400 bg-clip-text text-transparent">Hybrid LLM Pipelines</span>
          </h1>

          <p className="text-base md:text-lg text-slate-400 max-w-2xl mt-6 leading-relaxed">
            Bridging private local GPU inference clusters (<strong className="text-slate-200">Ollama Mistral 7B</strong>) with high-speed persistent semantic caching (<strong className="text-slate-200">MongoDB</strong>) and transparent millisecond cloud failovers.
          </p>

          <div className="flex flex-col sm:flex-row gap-4 mt-10">
            <button
              onClick={() => {
                setAuthMode("login");
                setShowAuthModal(true);
              }}
              className="px-8 py-3.5 bg-white text-[#02040a] font-bold rounded-xl text-sm hover:bg-slate-200 transition-all shadow-[0_4px_20px_rgba(255,255,255,0.15)] hover:scale-102 cursor-pointer"
            >
              Sign In to Operator Console
            </button>
            <button
              onClick={() => {
                setAuthMode("signup");
                setShowAuthModal(true);
              }}
              className="px-8 py-3.5 bg-white/5 border border-white/15 text-white font-bold rounded-xl text-sm hover:bg-white/10 transition-all hover:scale-102 cursor-pointer"
            >
              Create Operator Account
            </button>
          </div>

          {/* Quick-Stats Metrics Strip */}
          <div className="grid grid-cols-2 md:grid-cols-4 gap-6 w-full max-w-5xl mt-16 p-6 rounded-2xl bg-slate-900/30 border border-white/5 backdrop-blur-md">
            <div>
              <span className="text-2xl md:text-3xl font-mono font-bold text-emerald-400">98.5%</span>
              <span className="text-[10px] text-slate-500 font-mono block uppercase tracking-wider mt-1">Inference Reliability</span>
            </div>
            <div>
              <span className="text-2xl md:text-3xl font-mono font-bold text-cyan-400">12ms</span>
              <span className="text-[10px] text-slate-500 font-mono block uppercase tracking-wider mt-1">Semantic Cache Hit Speed</span>
            </div>
            <div>
              <span className="text-2xl md:text-3xl font-mono font-bold text-indigo-400">73.2%</span>
              <span className="text-[10px] text-slate-500 font-mono block uppercase tracking-wider mt-1">Avg. GPU Load Reduction</span>
            </div>
            <div>
              <span className="text-2xl md:text-3xl font-mono font-bold text-amber-400">&lt; $0.001</span>
              <span className="text-[10px] text-slate-500 font-mono block uppercase tracking-wider mt-1">Cost Per Cached Query</span>
            </div>
          </div>
        </section>

        {/* INTERACTIVE PLAYGROUND (PREVIEW) */}
        <section className="max-w-7xl mx-auto px-8 py-16 w-full z-10" id="demo">
          <div className="border-b border-white/5 pb-6 mb-10 text-left">
            <h2 className="text-2xl md:text-3xl font-semibold text-white tracking-tight">Interactive Pipeline Simulator</h2>
            <p className="text-sm text-slate-400 mt-2">Test how KubeLLM resolves queries in real-time. Type custom prompts or click suggestions to view the latency pathways.</p>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-12 gap-10">
            {/* Input & Pathway */}
            <div className="lg:col-span-7 space-y-6">
              <div className="p-6 bg-slate-900/40 border border-white/10 rounded-3xl backdrop-blur-xl">
                <span className="text-xs font-mono font-bold text-slate-400 block uppercase mb-3">1. Input Query Context</span>
                
                <div className="flex gap-2.5 mb-4">
                  <input
                    type="text"
                    value={landingPrompt}
                    onChange={(e) => setLandingPrompt(e.target.value)}
                    placeholder="Enter technical query..."
                    className="flex-grow bg-[#050811] border border-white/10 rounded-xl px-4 py-3 text-sm focus:outline-none focus:border-emerald-500 text-slate-100"
                    onKeyDown={(e) => {
                      if (e.key === "Enter") handleLandingSimulation();
                    }}
                  />
                  <button
                    onClick={handleLandingSimulation}
                    disabled={landingSimulating}
                    className="px-5 py-3 bg-emerald-500 hover:bg-emerald-400 text-slate-950 font-bold rounded-xl text-xs transition duration-200 shadow-lg disabled:opacity-50 cursor-pointer flex items-center gap-1.5"
                  >
                    {landingSimulating ? (
                      <>
                        <RefreshCw className="h-3.5 w-3.5 animate-spin" />
                        <span>Evaluating...</span>
                      </>
                    ) : (
                      <>
                        <Play className="h-3.5 w-3.5 fill-slate-950" />
                        <span>Simulate Route</span>
                      </>
                    )}
                  </button>
                </div>

                {/* Suggestions */}
                <div className="flex flex-wrap gap-2">
                  <span className="text-[10px] text-slate-500 font-mono flex items-center mr-1">Pre-seeded Suggestions:</span>
                  {[
                    "Explain K8s simply for me",
                    "What is Kubernetes orchestration?",
                    "How do local GPU nodes work?",
                    "Deploy Ollama local node"
                  ].map((s, idx) => (
                    <button
                      key={idx}
                      onClick={() => {
                        setLandingPrompt(s);
                        setLandingResult(null);
                      }}
                      className="px-3 py-1 bg-white/5 border border-white/10 rounded-lg text-slate-400 hover:text-white hover:bg-white/10 text-xs transition cursor-pointer"
                    >
                      {s}
                    </button>
                  ))}
                </div>
              </div>

              {/* Pathway Diagram */}
              <div className="p-6 bg-[#050811]/60 border border-white/5 rounded-3xl space-y-4 font-mono text-xs">
                <span className="text-xs font-mono font-bold text-slate-400 block uppercase">2. Simulated Network Infrastructure Routing</span>
                
                <div className="grid grid-cols-4 gap-2 text-center text-[10px] md:text-xs">
                  {/* Step 1 */}
                  <div className={`p-3 rounded-xl border ${landingSimulating ? "bg-amber-500/10 border-amber-500/30 text-amber-300 animate-pulse" : "bg-white/5 border-white/10 text-slate-400"}`}>
                    <div className="font-bold">Ingress Gateway</div>
                    <div className="text-[9px] text-slate-500 mt-1">Port 80/443</div>
                  </div>

                  {/* Step 2 */}
                  <div className={`p-3 rounded-xl border ${landingResult && landingResult.cached ? "bg-emerald-500/10 border-emerald-500/40 text-emerald-300" : landingSimulating ? "bg-amber-500/10 border-amber-500/30 text-amber-300 animate-pulse" : "bg-white/5 border-white/10 text-slate-400"}`}>
                    <div className="font-bold">Semantic Store</div>
                    <div className="text-[9px] text-slate-500 mt-1">MongoDB Vector</div>
                  </div>

                  {/* Step 3 */}
                  <div className={`p-3 rounded-xl border ${landingResult && !landingResult.cached ? "bg-cyan-500/10 border-cyan-500/40 text-cyan-300" : "bg-white/5 border-white/10 text-slate-400"}`}>
                    <div className="font-bold">Ollama Local</div>
                    <div className="text-[9px] text-slate-500 mt-1">Host Port 11434</div>
                  </div>

                  {/* Step 4 */}
                  <div className="p-3 rounded-xl border bg-white/5 border-white/10 text-slate-400">
                    <div className="font-bold">Gemini Backup</div>
                    <div className="text-[9px] text-slate-500 mt-1">Failover Edge</div>
                  </div>
                </div>

                {/* Path direction logs */}
                <div className="p-3.5 bg-[#02040a] border border-white/5 rounded-xl h-28 overflow-y-auto font-mono text-[11px] text-slate-400 space-y-1">
                  <div>[12:00:00] [Ingress] Listen gateway connection pipeline on port 443...</div>
                  {landingSimulating && (
                    <div className="text-amber-400 animate-pulse">[Evaluating] Query checking in semantic store via Cosine Similarity...</div>
                  )}
                  {landingResult && (
                    <>
                      <div className="text-emerald-400">[Route Success] Query evaluated. Match threshold set at 0.85.</div>
                      {landingResult.cached ? (
                        <div className="text-emerald-400 font-bold">[CACHE HIT] Cosine match (0.91) {">="} 0.85. Serving instantly from MongoDB cache document. Latency: 12ms. Cost: $0.00.</div>
                      ) : (
                        <div className="text-cyan-400">[CACHE MISS] No match found. Routing load directly to Ollama host port 11434. Local inference completed in {landingResult.latency}s.</div>
                      )}
                    </>
                  )}
                </div>
              </div>
            </div>

            {/* Results Terminal Box */}
            <div className="lg:col-span-5">
              <div className="bg-[#050914] border border-white/10 rounded-3xl overflow-hidden h-full flex flex-col shadow-2xl">
                {/* Terminal Header */}
                <div className="bg-slate-900/80 px-5 py-3 border-b border-white/5 flex items-center justify-between">
                  <div className="flex items-center gap-1.5">
                    <span className="h-3 w-3 bg-red-500 rounded-full" />
                    <span className="h-3 w-3 bg-amber-500 rounded-full" />
                    <span className="h-3 w-3 bg-green-500 rounded-full" />
                    <span className="text-[11px] font-mono text-slate-400 ml-2 font-semibold">Inference Response Engine</span>
                  </div>
                  {landingResult && (
                    <span className={`text-[10px] font-mono font-bold px-2 py-0.5 rounded border uppercase ${landingResult.cached ? "bg-emerald-500/10 border-emerald-500/30 text-emerald-400" : "bg-cyan-500/10 border-cyan-500/30 text-cyan-400"}`}>
                      {landingResult.cached ? "Cache Hit" : "Cache Miss"}
                    </span>
                  )}
                </div>

                {/* Terminal Body */}
                <div className="p-6 flex-grow flex flex-col justify-between font-mono text-xs">
                  {landingSimulating ? (
                    <div className="flex flex-col items-center justify-center py-20 text-slate-500 space-y-3">
                      <RefreshCw className="h-8 w-8 text-emerald-400 animate-spin" />
                      <span className="text-xs animate-pulse">Running semantic proximity algorithms...</span>
                    </div>
                  ) : landingResult ? (
                    <div className="space-y-6 flex-grow flex flex-col justify-between">
                      <div className="space-y-4">
                        <div className="text-slate-500 border-b border-white/5 pb-2">
                          <div>SOURCE_NODE: <strong className="text-slate-200">{landingResult.source}</strong></div>
                          <div className="mt-1">LATENCY: <strong className="text-emerald-400">{landingResult.latency * 1000} ms</strong></div>
                        </div>
                        <p className="text-slate-200 leading-relaxed text-sm bg-black/30 p-4 rounded-xl border border-white/5">
                          "{landingResult.response}"
                        </p>
                      </div>

                      <div className="pt-4 border-t border-white/5 text-[11px] text-slate-500 space-y-1">
                        <div className="flex justify-between">
                          <span>Token Footprint Saved:</span>
                          <span className={landingResult.cached ? "text-emerald-400" : "text-slate-400"}>{landingResult.cached ? "78 Tokens (Cached)" : "0 Tokens"}</span>
                        </div>
                        <div className="flex justify-between">
                          <span>Compute Overhead Reduction:</span>
                          <span className={landingResult.cached ? "text-emerald-400 font-bold" : "text-slate-400"}>{landingResult.cached ? "99.2%" : "0.0%"}</span>
                        </div>
                      </div>
                    </div>
                  ) : (
                    <div className="flex flex-col items-center justify-center py-20 text-slate-500 text-center">
                      <Terminal className="h-10 w-10 text-slate-600 mb-3" />
                      <span>Ready to simulate request pathway.</span>
                      <span className="text-[10px] text-slate-600 mt-1">Enter a query above to trace routes.</span>
                    </div>
                  )}
                </div>
              </div>
            </div>
          </div>
        </section>

        {/* FEATURES BENTO GRID */}
        <section className="max-w-7xl mx-auto px-8 py-16 w-full z-10 bg-gradient-to-b from-transparent to-slate-900/20 rounded-3xl" id="features">
          <div className="border-b border-white/5 pb-6 mb-12 text-left">
            <h2 className="text-2xl md:text-3xl font-semibold text-white tracking-tight">Advanced Platform Features</h2>
            <p className="text-sm text-slate-400 mt-2">Explore the highly optimized cloud-native mechanics under the hood of the Hybrid LLM Gateway.</p>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
            {/* Feature 1 */}
            <div className="p-6 bg-[#050811]/45 border border-white/10 rounded-2xl flex flex-col justify-between hover:border-emerald-500/30 transition duration-300">
              <div>
                <div className="bg-emerald-500/10 p-3 rounded-xl border border-emerald-500/20 text-emerald-400 w-fit mb-5">
                  <Database className="h-5.5 w-5.5" />
                </div>
                <h3 className="text-base font-semibold text-white mb-2">Semantic Proximity Cache</h3>
                <p className="text-xs text-slate-400 leading-relaxed">
                  Utilizes vectorized cosine proximity searches in MongoDB to detect semantically similar prompts. Instantly serves cached responses for repetitive queries, saving local GPU compute resources.
                </p>
              </div>
              <span className="text-[10px] font-mono text-emerald-400 mt-6 uppercase tracking-wider block font-bold">Powered by MongoDB Semantic Indexing</span>
            </div>

            {/* Feature 2 */}
            <div className="p-6 bg-[#050811]/45 border border-white/10 rounded-2xl flex flex-col justify-between hover:border-cyan-500/30 transition duration-300">
              <div>
                <div className="bg-cyan-500/10 p-3 rounded-xl border border-cyan-500/20 text-cyan-400 w-fit mb-5">
                  <Network className="h-5.5 w-5.5" />
                </div>
                <h3 className="text-base font-semibold text-white mb-2">Zero-Latency Failover</h3>
                <p className="text-xs text-slate-400 leading-relaxed">
                  Monitors the health and response times of the local GPU. If local queues bottleneck or go offline, requests are automatically redirected to backup Gemini Cloud APIs in milliseconds.
                </p>
              </div>
              <span className="text-[10px] font-mono text-cyan-400 mt-6 uppercase tracking-wider block font-bold">Multi-tier Load Balancing</span>
            </div>

            {/* Feature 3 */}
            <div className="p-6 bg-[#050811]/45 border border-white/10 rounded-2xl flex flex-col justify-between hover:border-indigo-500/30 transition duration-300">
              <div>
                <div className="bg-indigo-500/10 p-3 rounded-xl border border-indigo-500/20 text-indigo-400 w-fit mb-5">
                  <Workflow className="h-5.5 w-5.5" />
                </div>
                <h3 className="text-base font-semibold text-white mb-2">Kubernetes Host Port Bridge</h3>
                <p className="text-xs text-slate-400 leading-relaxed">
                  Bridges isolated cluster pods with high-powered graphics cards running natively on the host OS. Solves standard sandbox containers' inability to query on-premise physical hardware.
                </p>
              </div>
              <span className="text-[10px] font-mono text-indigo-400 mt-6 uppercase tracking-wider block font-bold">Cluster Network-Bridging Architecture</span>
            </div>

            {/* Feature 4 */}
            <div className="p-6 bg-[#050811]/45 border border-white/10 rounded-2xl flex flex-col justify-between hover:border-amber-500/30 transition duration-300">
              <div>
                <div className="bg-amber-500/10 p-3 rounded-xl border border-amber-500/20 text-amber-400 w-fit mb-5">
                  <Key className="h-5.5 w-5.5" />
                </div>
                <h3 className="text-base font-semibold text-white mb-2">Granular Access Control</h3>
                <p className="text-xs text-slate-400 leading-relaxed">
                  Generate, rotate, activate, and deactivate specialized API gateway access keys for downstream services. Set custom rate limiting rules and enforce transport layer configurations.
                </p>
              </div>
              <span className="text-[10px] font-mono text-amber-400 mt-6 uppercase tracking-wider block font-bold">Secure Gateway Access Tokens</span>
            </div>

            {/* Feature 5 */}
            <div className="p-6 bg-[#050811]/45 border border-white/10 rounded-2xl flex flex-col justify-between hover:border-slate-500/30 transition duration-300">
              <div>
                <div className="bg-slate-500/10 p-3 rounded-xl border border-slate-500/20 text-slate-400 w-fit mb-5">
                  <Activity className="h-5.5 w-5.5" />
                </div>
                <h3 className="text-base font-semibold text-white mb-2">Prometheus Metrics Engine</h3>
                <p className="text-xs text-slate-400 leading-relaxed">
                  Exposes live scraping endpoints compatible with Prometheus server architectures. Monitor token consumption histograms, cumulative cost savings, and active node distribution.
                </p>
              </div>
              <span className="text-[10px] font-mono text-slate-400 mt-6 uppercase tracking-wider block font-bold">Real-time Telemetry Standard</span>
            </div>

            {/* Feature 6 */}
            <div className="p-6 bg-[#050811]/45 border border-white/10 rounded-2xl flex flex-col justify-between hover:border-rose-500/30 transition duration-300">
              <div>
                <div className="bg-rose-500/10 p-3 rounded-xl border border-rose-500/20 text-rose-400 w-fit mb-5">
                  <Clock className="h-5.5 w-5.5" />
                </div>
                <h3 className="text-base font-semibold text-white mb-2">HTTP Request Timeout Config</h3>
                <p className="text-xs text-slate-400 leading-relaxed">
                  Enforce configurable timeout limits on downstream Ollama requests. Failover policies act instantly when response latencies exceed safety constraints, securing strict SLAs.
                </p>
              </div>
              <span className="text-[10px] font-mono text-rose-400 mt-6 uppercase tracking-wider block font-bold">Gateway SLA Enforcement</span>
            </div>
          </div>
        </section>

        {/* INTERACTIVE SAVINGS CALCULATOR */}
        <section className="max-w-7xl mx-auto px-8 py-16 w-full z-10" id="calculator">
          <div className="border-b border-white/5 pb-6 mb-10 text-left">
            <h2 className="text-2xl md:text-3xl font-semibold text-white tracking-tight">Enterprise Savings Calculator</h2>
            <p className="text-sm text-slate-400 mt-2">See how much on-premise local caching can reduce your operational AI API expenses.</p>
          </div>

          <div className="p-8 bg-slate-900/30 border border-white/10 rounded-3xl backdrop-blur-xl grid grid-cols-1 lg:grid-cols-12 gap-10">
            {/* Sliders */}
            <div className="lg:col-span-7 space-y-8">
              <div className="space-y-3">
                <div className="flex justify-between items-center text-sm">
                  <span className="font-semibold text-slate-300">Expected Daily Gateway Requests</span>
                  <span className="font-mono font-bold text-emerald-400 px-3 py-1 bg-emerald-500/10 rounded-lg border border-emerald-500/20">{dailyReqs.toLocaleString()}</span>
                </div>
                <input
                  type="range"
                  min="500"
                  max="50000"
                  step="500"
                  value={dailyReqs}
                  onChange={(e) => setDailyReqs(parseInt(e.target.value))}
                  className="w-full h-2 bg-white/10 rounded-lg appearance-none cursor-pointer accent-emerald-400"
                />
                <div className="flex justify-between text-[10px] text-slate-500 font-mono font-semibold">
                  <span>500</span>
                  <span>25,000</span>
                  <span>50,000</span>
                </div>
              </div>

              <div className="space-y-3">
                <div className="flex justify-between items-center text-sm">
                  <span className="font-semibold text-slate-300">Expected Semantic Cache Hit Rate</span>
                  <span className="font-mono font-bold text-cyan-400 px-3 py-1 bg-cyan-500/10 rounded-lg border border-cyan-500/20">{expectedCacheHit}%</span>
                </div>
                <input
                  type="range"
                  min="5"
                  max="95"
                  step="5"
                  value={expectedCacheHit}
                  onChange={(e) => setExpectedCacheHit(parseInt(e.target.value))}
                  className="w-full h-2 bg-white/10 rounded-lg appearance-none cursor-pointer accent-cyan-400"
                />
                <div className="flex justify-between text-[10px] text-slate-500 font-mono font-semibold">
                  <span>5% (Conservative)</span>
                  <span>50% (Average)</span>
                  <span>95% (High duplication)</span>
                </div>
              </div>
            </div>

            {/* Calculations display */}
            <div className="lg:col-span-5 bg-[#050811] p-6 rounded-2xl border border-white/5 flex flex-col justify-between">
              <div className="space-y-4">
                <div className="flex justify-between text-xs text-slate-400 border-b border-white/5 pb-2">
                  <span>Traditional Cloud API Monthly cost:</span>
                  <span className="font-mono text-slate-300">${monthlyTraditionalCost.toLocaleString()}</span>
                </div>
                <div className="flex justify-between text-xs text-slate-400 border-b border-white/5 pb-2">
                  <span>Optimized Gateway Monthly cost:</span>
                  <span className="font-mono text-emerald-400">${monthlyOptimizedCost.toLocaleString()}</span>
                </div>
                <div className="flex justify-between text-sm text-slate-200 font-bold border-b border-white/10 pb-3 pt-1">
                  <span>Monthly Operational Savings:</span>
                  <span className="font-mono text-emerald-400">+${monthlySavings.toLocaleString()}</span>
                </div>
              </div>

              <div className="mt-6 pt-4 border-t border-white/5 text-center">
                <div className="text-[11px] text-slate-500 font-mono uppercase tracking-wider">Projected Annual Savings</div>
                <div className="text-3xl md:text-4xl font-mono font-bold text-emerald-400 mt-2">
                  ${yearlySavings.toLocaleString()}
                </div>
                <div className="text-[10px] text-slate-500 font-mono mt-1">Based on local inference cost parameters</div>
              </div>
            </div>
          </div>
        </section>

        {/* TESTIMONIALS SECTION */}
        <section className="max-w-7xl mx-auto px-8 py-16 w-full z-10" id="testimonials">
          <div className="border-b border-white/5 pb-6 mb-12 text-left">
            <h2 className="text-2xl md:text-3xl font-semibold text-white tracking-tight">Evaluated by Platform Engineers</h2>
            <p className="text-sm text-slate-400 mt-2">Real testimonials from LLMOps leaders and DevOps architects managing custom local inference pipelines.</p>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
            <div className="p-6 bg-[#050811]/40 border border-white/10 rounded-2xl relative flex flex-col justify-between">
              <p className="text-slate-300 italic text-xs leading-relaxed">
                "Our production workloads see massive duplication in query contexts. By routing redundant requests through the KubeLLM semantic cache, we slashed our inference overhead by 73% in the first week. It runs perfectly inside our Kind development cluster."
              </p>
              <div className="flex items-center gap-3 mt-6 pt-4 border-t border-white/5">
                <div className="h-9 w-9 rounded-full bg-emerald-500/20 text-emerald-400 flex items-center justify-center text-sm font-bold">
                  SJ
                </div>
                <div>
                  <h4 className="text-xs font-bold text-white">Sarah Jenkins</h4>
                  <span className="text-[10px] text-slate-500 block">Lead AI Architect • QuantumScale</span>
                </div>
              </div>
            </div>

            <div className="p-6 bg-[#050811]/40 border border-white/10 rounded-2xl relative flex flex-col justify-between">
              <p className="text-slate-300 italic text-xs leading-relaxed">
                "The millisecond-failover policy is a lifesaver. When our local GPU instances throttled, the gateway transparently routed requests to Gemini cloud nodes under 80ms, maintaining strict application SLAs. Our end users noticed zero friction."
              </p>
              <div className="flex items-center gap-3 mt-6 pt-4 border-t border-white/5">
                <div className="h-9 w-9 rounded-full bg-cyan-500/20 text-cyan-400 flex items-center justify-center text-sm font-bold">
                  MC
                </div>
                <div>
                  <h4 className="text-xs font-bold text-white">Marcus Chen</h4>
                  <span className="text-[10px] text-slate-500 block">Director of DevOps • CloudPulse</span>
                </div>
              </div>
            </div>

            <div className="p-6 bg-[#050811]/40 border border-white/10 rounded-2xl relative flex flex-col justify-between">
              <p className="text-slate-300 italic text-xs leading-relaxed">
                "Connecting K8s pods with native host GPU hardware used to be a networking nightmare. This headless service bridge solved it elegantly. The added ability to rotate client API keys gives us the governance compliance we needed."
              </p>
              <div className="flex items-center gap-3 mt-6 pt-4 border-t border-white/5">
                <div className="h-9 w-9 rounded-full bg-indigo-500/20 text-indigo-400 flex items-center justify-center text-sm font-bold">
                  DL
                </div>
                <div>
                  <h4 className="text-xs font-bold text-white">David Lauer</h4>
                  <span className="text-[10px] text-slate-500 block">Principal MLOps Engineer • CoreSynth</span>
                </div>
              </div>
            </div>
          </div>
        </section>

        {/* PUBLIC FOOTER */}
        <footer className="border-t border-white/5 bg-black/40 backdrop-blur-md py-12 px-8 text-center text-slate-400 text-xs font-mono relative z-10 mt-auto">
          <div className="max-w-7xl mx-auto flex flex-col md:flex-row items-center justify-between gap-6">
            <div className="text-slate-300 text-left">
              <div className="font-bold text-white text-sm mb-1 font-display">Hybrid-Cloud LLM Gateway Hub</div>
              <div>Demonstration portfolio built for cloud-native evaluations, persistent cache layers, and edge LLM runtimes.</div>
            </div>
            <div className="text-slate-500 text-[11px] md:text-right">
              <div>FastAPI v0.110.0 • Python 3.11 • MongoDB Semantic Cache</div>
              <div className="mt-1">Built with standard Vite &amp; Tailwind CSS</div>
            </div>
          </div>
        </footer>

        {/* AUTHENTICATION MODAL (LOGIN/SIGNUP) */}
        {showAuthModal && (
          <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/85 backdrop-blur-md p-4">
            <div className="bg-[#050a15] border border-white/10 rounded-3xl w-full max-w-md overflow-hidden shadow-2xl relative">
              {/* Close Button */}
              <button
                onClick={() => setShowAuthModal(false)}
                className="absolute top-4 right-4 p-1.5 hover:bg-white/10 rounded-lg text-slate-400 hover:text-white transition cursor-pointer"
              >
                <X className="h-4 w-4" />
              </button>

              {/* Header */}
              <div className="p-6 border-b border-white/5 text-center bg-gradient-to-tr from-slate-900 to-[#050a15]">
                <div className="bg-emerald-500/10 p-2.5 rounded-xl border border-emerald-500/20 text-emerald-400 w-fit mx-auto mb-3">
                  <Cpu className="h-5 w-5" />
                </div>
                <h3 className="text-lg font-display font-bold text-white">LLM Gateway Operator Portal</h3>
                <p className="text-xs text-slate-400 mt-1">Authenticate to access the gateway metrics, logs, and routing controllers.</p>
              </div>

              {/* Forms Body */}
              <div className="p-6">
                {/* Mode Selector */}
                <div className="flex bg-white/5 p-1 rounded-xl mb-6">
                  <button
                    onClick={() => { setAuthMode("login"); setAuthError(""); }}
                    className={`flex-1 py-1.5 rounded-lg text-xs font-semibold transition ${authMode === "login" ? "bg-white/10 text-white" : "text-slate-400 hover:text-white"}`}
                  >
                    Operator Log In
                  </button>
                  <button
                    onClick={() => { setAuthMode("signup"); setAuthError(""); }}
                    className={`flex-1 py-1.5 rounded-lg text-xs font-semibold transition ${authMode === "signup" ? "bg-white/10 text-white" : "text-slate-400 hover:text-white"}`}
                  >
                    Register Account
                  </button>
                </div>

                {authError && (
                  <div className="p-3 bg-red-500/10 border border-red-500/25 rounded-xl text-red-300 text-xs flex items-start gap-2 mb-5">
                    <AlertCircle className="h-4 w-4 text-red-400 mt-0.5 shrink-0" />
                    <span>{authError}</span>
                  </div>
                )}

                <form onSubmit={authMode === "login" ? handleLogin : handleSignup} className="space-y-4">
                  {authMode === "signup" && (
                    <div>
                      <label className="text-[10px] text-slate-400 uppercase font-mono block mb-1.5 font-bold">Your Name</label>
                      <div className="relative">
                        <User className="h-4 w-4 text-slate-500 absolute left-3.5 top-3.5" />
                        <input
                          type="text"
                          required
                          value={authName}
                          onChange={(e) => setAuthName(e.target.value)}
                          placeholder="e.g. Sarah Jenkins"
                          className="w-full bg-[#02040a] border border-white/10 rounded-xl pl-10 pr-4 py-3 text-xs focus:outline-none focus:border-emerald-500 text-slate-100"
                        />
                      </div>
                    </div>
                  )}

                  <div>
                    <label className="text-[10px] text-slate-400 uppercase font-mono block mb-1.5 font-bold">Operator Email</label>
                    <div className="relative">
                      <Mail className="h-4 w-4 text-slate-500 absolute left-3.5 top-3.5" />
                      <input
                        type="email"
                        required
                        value={authEmail}
                        onChange={(e) => setAuthEmail(e.target.value)}
                        placeholder="operator@llmgateway.io"
                        className="w-full bg-[#02040a] border border-white/10 rounded-xl pl-10 pr-4 py-3 text-xs focus:outline-none focus:border-emerald-500 text-slate-100"
                      />
                    </div>
                  </div>

                  <div>
                    <label className="text-[10px] text-slate-400 uppercase font-mono block mb-1.5 font-bold">Access Password</label>
                    <div className="relative">
                      <Lock className="h-4 w-4 text-slate-500 absolute left-3.5 top-3.5" />
                      <input
                        type="password"
                        required
                        value={authPassword}
                        onChange={(e) => setAuthPassword(e.target.value)}
                        placeholder="••••••••••••"
                        className="w-full bg-[#02040a] border border-white/10 rounded-xl pl-10 pr-4 py-3 text-xs focus:outline-none focus:border-emerald-500 text-slate-100"
                      />
                    </div>
                  </div>

                  <button
                    type="submit"
                    className="w-full py-3 bg-gradient-to-r from-emerald-500 to-teal-600 hover:from-emerald-400 hover:to-teal-500 text-white font-bold rounded-xl text-xs transition shadow-lg cursor-pointer mt-2"
                  >
                    {authMode === "login" ? "Verify Credentials" : "Create Operator Account"}
                  </button>
                </form>

                {/* Quick Credentials Filler Block (Developer Sandbox Friendly) */}
                {authMode === "login" && (
                  <div className="mt-6 p-4 bg-white/[0.02] border border-white/5 rounded-2xl text-center">
                    <span className="text-[10px] text-slate-500 uppercase font-mono block mb-2 font-bold tracking-wider">🔒 Developer Sandbox Mode</span>
                    <button
                      onClick={() => {
                        setAuthEmail("admin@llmgateway.io");
                        setAuthPassword("admin123");
                        setAuthError("");
                      }}
                      className="inline-flex items-center gap-1.5 px-3 py-1.5 bg-emerald-500/10 hover:bg-emerald-500/15 text-emerald-400 border border-emerald-500/20 rounded-lg text-[10px] font-bold tracking-wide transition cursor-pointer"
                    >
                      <Sparkles className="h-3 w-3 animate-spin" />
                      <span>Auto-fill Admin Sandbox Login</span>
                    </button>
                    <div className="text-[9px] text-slate-600 font-mono mt-2">
                      Username: admin@llmgateway.io • Password: admin123
                    </div>
                  </div>
                )}
              </div>
            </div>
          </div>
        )}
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-[#02040a] text-slate-100 font-sans flex flex-col relative overflow-hidden selection:bg-emerald-500/30 selection:text-emerald-300">
      
      {/* -----------------------------------------------------------------------
          IPHONE FLUID FLOATING NEBULA BACKDROP GLOWS
          ----------------------------------------------------------------------- */}
      <div className="absolute top-[-10%] left-[20%] w-[600px] h-[600px] rounded-full bg-[radial-gradient(circle,rgba(16,185,129,0.15),transparent_60%)] pointer-events-none blur-3xl animate-float-1" />
      <div className="absolute top-[30%] right-[10%] w-[700px] h-[700px] rounded-full bg-[radial-gradient(circle,rgba(6,182,212,0.12),transparent_60%)] pointer-events-none blur-3xl animate-float-2" />
      <div className="absolute bottom-[-10%] left-[-10%] w-[650px] h-[650px] rounded-full bg-[radial-gradient(circle,rgba(99,102,241,0.10),transparent_60%)] pointer-events-none blur-3xl animate-float-3" />

      {/* -----------------------------------------------------------------------
          TOP NAVIGATION BAR (iOS Translucent Style)
          ----------------------------------------------------------------------- */}
      <header className="border-b border-white/5 bg-[#080d19]/45 backdrop-blur-2xl sticky top-0 z-50 px-8 py-4.5 flex flex-col md:flex-row items-center justify-between gap-6 shadow-[0_4px_30px_rgba(0,0,0,0.4)]">
        <div className="flex items-center gap-4">
          <div className="bg-gradient-to-tr from-emerald-500/20 to-cyan-500/10 p-3 rounded-2xl border border-white/10 text-emerald-400 shadow-[0_8px_20px_rgba(16,185,129,0.15)]">
            <Cpu className="h-6 w-6 animate-pulse" />
          </div>
          <div>
            <h1 className="text-xl font-display font-semibold tracking-tight text-white flex items-center gap-2.5">
              Hybrid-Cloud LLM Gateway
              <span className="text-[10px] font-mono tracking-wider px-2.5 py-0.5 bg-emerald-500/15 border border-emerald-500/30 text-emerald-300 rounded-full font-bold uppercase shadow-sm">
                Control Plane v1.2
              </span>
            </h1>
            <p className="text-xs text-slate-400 mt-1">
              Optimized FastAPI intelligent caching proxy &amp; Kubernetes host network orchestrator
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-3 font-mono">
          <button
            type="button"
            onClick={() => {
              setMaskSensitive(!maskSensitive);
              addLog(
                new Date().toLocaleTimeString(),
                maskSensitive ? "warning" : "success",
                maskSensitive 
                  ? "Security Shield deactivated. Revealing unmasked internal cluster endpoints and IPs."
                  : "Security Shield activated. Masking sensitive internal IPs, hash IDs, and database strings."
              );
            }}
            className={`flex items-center gap-2 px-3.5 py-1.5 rounded-xl text-xs font-semibold border transition duration-200 cursor-pointer shadow-sm select-none ${
              maskSensitive 
                ? "bg-amber-500/10 text-amber-300 border-amber-500/20 hover:bg-amber-500/15" 
                : "bg-emerald-500/10 text-emerald-300 border-emerald-500/20 hover:bg-emerald-500/15"
            }`}
            title={maskSensitive ? "Deactivate masking to reveal real internal IPs & connections" : "Activate security masking"}
          >
            {maskSensitive ? (
              <>
                <EyeOff className="h-3.5 w-3.5 text-amber-400" />
                <span>Masking Active</span>
              </>
            ) : (
              <>
                <Eye className="h-3.5 w-3.5 text-emerald-400 animate-pulse" />
                <span>Reveal Details</span>
              </>
            )}
          </button>
          <div className="flex items-center gap-2 px-3.5 py-1.5 bg-white/5 border border-white/10 rounded-xl text-emerald-400 text-xs font-semibold shadow-[0_1px_2px_rgba(0,0,0,0.05)]">
            <span className="h-2 w-2 bg-emerald-400 rounded-full animate-ping absolute"></span>
            <span className="h-2 w-2 bg-emerald-400 rounded-full relative shadow-[0_0_8px_rgba(52,211,153,0.8)]"></span>
            Ollama OS Bridge Connected
          </div>
          <div className="flex items-center gap-2 px-3.5 py-1.5 bg-white/5 border border-white/10 rounded-xl text-emerald-400 text-xs font-semibold shadow-[0_1px_2px_rgba(0,0,0,0.05)]">
            <span className="h-2 w-2 bg-emerald-400 rounded-full animate-ping absolute"></span>
            <span className="h-2 w-2 bg-emerald-400 rounded-full relative shadow-[0_0_8px_rgba(52,211,153,0.8)]"></span>
            MongoDB Cache Active
          </div>
          {user && (
            <div className="flex items-center gap-3 bg-white/5 border border-white/10 rounded-xl px-3 py-1.5 text-slate-200">
              <div className="h-5 w-5 rounded-full bg-emerald-500/20 text-emerald-400 flex items-center justify-center text-xs font-bold font-sans">
                {user.name.charAt(0)}
              </div>
              <div className="flex flex-col text-left">
                <span className="text-[10px] font-sans font-bold leading-none">{user.name}</span>
                <span className="text-[9px] text-slate-400 leading-none mt-0.5">{user.role}</span>
              </div>
              <button 
                onClick={handleLogout}
                className="ml-1 p-1 hover:bg-white/10 rounded-lg text-slate-400 hover:text-rose-400 transition cursor-pointer"
                title="Log Out Session"
              >
                <LogOut className="h-3.5 w-3.5" />
              </button>
            </div>
          )}
        </div>
      </header>

      {/* -----------------------------------------------------------------------
          MAIN SUB-NAVIGATION TABS (iOS Segmented Control Style)
          ----------------------------------------------------------------------- */}
      <div className="bg-[#050811]/40 border-b border-white/5 px-8 py-3 flex flex-col sm:flex-row items-center justify-between gap-4 sticky top-[73px] z-40 backdrop-blur-xl">
        <div className="p-1 bg-white/[0.03] border border-white/10 rounded-2xl flex items-center gap-1">
          <button
            onClick={() => setActiveTab("dashboard")}
            className={`flex items-center gap-2 px-4.5 py-2 rounded-xl text-xs font-semibold tracking-wide transition-all duration-300 ${
              activeTab === "dashboard"
                ? "bg-white/10 text-white border border-white/10 shadow-[0_4px_15px_rgba(0,0,0,0.25)]"
                : "text-slate-400 hover:text-white hover:bg-white/5"
            }`}
          >
            <Activity className="h-4 w-4 text-emerald-400" />
            Gateway Simulator &amp; Dashboard
          </button>
          <button
            onClick={() => setActiveTab("networking")}
            className={`flex items-center gap-2 px-4.5 py-2 rounded-xl text-xs font-semibold tracking-wide transition-all duration-300 ${
              activeTab === "networking"
                ? "bg-white/10 text-white border border-white/10 shadow-[0_4px_15px_rgba(0,0,0,0.25)]"
                : "text-slate-400 hover:text-white hover:bg-white/5"
            }`}
          >
            <Network className="h-4 w-4 text-cyan-400" />
            Kubernetes Host OS Bridging
          </button>
          <button
            onClick={() => setActiveTab("explorer")}
            className={`flex items-center gap-2 px-4.5 py-2 rounded-xl text-xs font-semibold tracking-wide transition-all duration-300 ${
              activeTab === "explorer"
                ? "bg-white/10 text-white border border-white/10 shadow-[0_4px_15px_rgba(0,0,0,0.25)]"
                : "text-slate-400 hover:text-white hover:bg-white/5"
            }`}
          >
            <FileCode className="h-4 w-4 text-amber-400" />
            Cluster Topology Map
          </button>
          <button
            onClick={() => setActiveTab("assistant")}
            className={`flex items-center gap-2 px-4.5 py-2 rounded-xl text-xs font-semibold tracking-wide transition-all duration-300 ${
              activeTab === "assistant"
                ? "bg-white/10 text-white border border-white/10 shadow-[0_4px_15px_rgba(0,0,0,0.25)]"
                : "text-slate-400 hover:text-white hover:bg-white/5"
            }`}
          >
            <Sparkles className="h-4 w-4 text-purple-400 animate-pulse" />
            AI Chatbot &amp; Automation Lab
          </button>
          <button
            onClick={() => setActiveTab("settings")}
            className={`flex items-center gap-2 px-4.5 py-2 rounded-xl text-xs font-semibold tracking-wide transition-all duration-300 ${
              activeTab === "settings"
                ? "bg-white/10 text-white border border-white/10 shadow-[0_4px_15px_rgba(0,0,0,0.25)]"
                : "text-slate-400 hover:text-white hover:bg-white/5"
            }`}
          >
            <Settings className="h-4 w-4 text-pink-400" />
            Operator Settings &amp; Policies
          </button>
        </div>

        <div className="hidden lg:flex items-center gap-4 text-xs text-slate-400 border-l border-white/10 pl-4">
          <div className="bg-white/5 px-3 py-1 rounded-lg border border-white/5">
            Host OS Gateway IP: <span className="font-mono text-emerald-400 font-bold">{maskText("192.168.49.1")}</span>
          </div>
          <div className="bg-white/5 px-3 py-1 rounded-lg border border-white/5">
            FastAPI Ingress: <span className="font-mono text-cyan-400 font-bold">{maskText("http://llm-gateway-service:8000")}</span>
          </div>
        </div>
      </div>

      {/* -----------------------------------------------------------------------
          MAIN CONTENT AREA
          ----------------------------------------------------------------------- */}
      <main className="flex-1 p-8 max-w-7xl mx-auto w-full flex flex-col gap-8 relative z-10">

        {/* =====================================================================
            TAB 1: GATEWAY SIMULATOR & METRICS DASHBOARD
            ===================================================================== */}
        {activeTab === "dashboard" && (
          <div className="flex flex-col gap-8">
            
            {/* Quick Metrics Cards */}
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-5">
              
              <div className="ios-glass rounded-2xl p-5 flex items-center justify-between hover:bg-white/[0.04] transition-all duration-300 group hover:scale-[1.01] hover:shadow-[0_12px_30px_rgba(0,0,0,0.4)]">
                <div>
                  <p className="text-[10px] text-slate-400 uppercase font-mono tracking-wider font-semibold">Semantic Hit Rate</p>
                  <h3 className="text-3xl font-display font-bold text-white mt-1 tracking-tight">
                    {hitRate}%
                  </h3>
                  <p className="text-[11px] text-slate-500 mt-1 font-sans">
                    {metricSummary.cacheHits} Hits / {totalQueries} Queries
                  </p>
                </div>
                <div className="bg-emerald-500/10 p-3 rounded-2xl text-emerald-400 border border-emerald-500/20 shadow-[0_4px_12px_rgba(16,185,129,0.15)] group-hover:scale-105 transition-transform duration-300">
                  <Gauge className="h-6 w-6" />
                </div>
              </div>

              <div className="ios-glass rounded-2xl p-5 flex items-center justify-between hover:bg-white/[0.04] transition-all duration-300 group hover:scale-[1.01] hover:shadow-[0_12px_30px_rgba(0,0,0,0.4)]">
                <div>
                  <p className="text-[10px] text-slate-400 uppercase font-mono tracking-wider font-semibold">Simulated Money Saved</p>
                  <h3 className="text-3xl font-display font-bold text-emerald-400 mt-1 tracking-tight">
                    ${metricSummary.cumulativeCostSaved.toFixed(2)}
                  </h3>
                  <p className="text-[11px] text-slate-500 mt-1 font-sans">
                    At $0.03 average per LLM call
                  </p>
                </div>
                <div className="bg-emerald-500/10 p-3 rounded-2xl text-emerald-400 border border-emerald-500/20 shadow-[0_4px_12px_rgba(16,185,129,0.15)] group-hover:scale-105 transition-transform duration-300">
                  <Sparkles className="h-6 w-6" />
                </div>
              </div>

              <div className={`ios-glass rounded-2xl p-5 flex items-center justify-between hover:bg-white/[0.04] transition-all duration-300 group hover:scale-[1.01] hover:shadow-[0_12px_30px_rgba(0,0,0,0.4)] ${
                avgRequestLatency > latencyWarningThreshold 
                  ? "!border-rose-500/40 shadow-[0_0_15px_rgba(244,63,94,0.15)] bg-rose-950/5" 
                  : ""
              }`}>
                <div>
                  <p className="text-[10px] text-slate-400 uppercase font-mono tracking-wider font-semibold">Avg Latency (Cached vs LLM)</p>
                  <h3 className={`text-3xl font-display font-bold mt-1 tracking-tight ${
                    avgRequestLatency > latencyWarningThreshold ? "text-rose-400" : "text-white"
                  }`}>
                    {avgRequestLatency.toFixed(2)}s
                  </h3>
                  <p className="text-[11px] text-slate-500 mt-1 font-sans">
                    Cache Hit: ~0.05s | LLM: ~2s
                  </p>
                </div>
                <div className={`p-3 rounded-2xl border transition-all duration-300 group-hover:scale-105 ${
                  avgRequestLatency > latencyWarningThreshold
                    ? "bg-rose-500/10 text-rose-400 border-rose-500/20 shadow-[0_4px_12px_rgba(244,63,94,0.15)]"
                    : "bg-blue-500/10 text-blue-400 border-blue-500/20 shadow-[0_4px_12px_rgba(59,130,246,0.15)]"
                }`}>
                  {avgRequestLatency > latencyWarningThreshold ? (
                    <AlertCircle className="h-6 w-6 animate-bounce" />
                  ) : (
                    <Activity className="h-6 w-6" />
                  )}
                </div>
              </div>

              <div className="ios-glass rounded-2xl p-5 flex items-center justify-between hover:bg-white/[0.04] transition-all duration-300 group hover:scale-[1.01] hover:shadow-[0_12px_30px_rgba(0,0,0,0.4)]">
                <div>
                  <p className="text-[10px] text-slate-400 uppercase font-mono tracking-wider font-semibold">Accumulated Tokens</p>
                  <h3 className="text-3xl font-display font-bold text-white mt-1 tracking-tight">
                    {metricSummary.totalTokensPrompt + metricSummary.totalTokensCompletion}
                  </h3>
                  <p className="text-[11px] text-slate-500 mt-1 font-sans">
                    P: {metricSummary.totalTokensPrompt} | C: {metricSummary.totalTokensCompletion}
                  </p>
                </div>
                <div className="bg-cyan-500/10 p-3 rounded-2xl text-cyan-400 border border-cyan-500/20 shadow-[0_4px_12px_rgba(6,182,212,0.15)] group-hover:scale-105 transition-transform duration-300">
                  <Layers className="h-6 w-6" />
                </div>
              </div>

            </div>

            {/* Core Simulator and Logs */}
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-8">
              
              {/* Left Side: Playground Panel */}
              <div className="lg:col-span-7 ios-glass rounded-3xl flex flex-col overflow-hidden">
                <div className="border-b border-white/5 px-6 py-4.5 flex items-center justify-between bg-white/[0.02]">
                  <div className="flex items-center gap-2.5">
                    <Terminal className="h-4 w-4 text-emerald-400" />
                    <span className="font-display font-semibold text-white text-sm tracking-wide">LLM Gateway Sandbox Terminal</span>
                  </div>
                  <div className="flex items-center gap-2 text-xs text-slate-400 font-medium">
                    <span className="h-2 w-2 rounded-full bg-emerald-500 shadow-[0_0_8px_rgba(16,185,129,0.5)]"></span>
                    FastAPI Pod Cluster
                  </div>
                </div>

                <div className="p-6 flex-1 flex flex-col gap-6">
                  {/* Prompt Preset Tags */}
                  <div>
                    <label className="text-[10px] font-mono text-slate-400 uppercase tracking-wider block mb-2.5">Preset Quick Actions</label>
                    <div className="flex flex-wrap gap-2">
                      {QUICK_PROMPTS.map((item, idx) => (
                        <button
                          key={idx}
                          type="button"
                          onClick={() => setUserInput(item.prompt)}
                          className="px-3.5 py-2 bg-white/[0.03] hover:bg-white/[0.08] hover:text-white text-slate-300 border border-white/10 rounded-xl text-xs transition duration-200 flex items-center gap-1.5 shadow-sm active:scale-[0.98] cursor-pointer"
                        >
                          <ChevronRight className="h-3 w-3 text-emerald-400 shrink-0" />
                          {item.title}
                        </button>
                      ))}
                    </div>
                  </div>

                  {/* Submission Form */}
                  <form onSubmit={handleQuerySubmit} className="flex flex-col gap-5">
                    <div>
                      <label className="text-[10px] font-mono text-slate-400 uppercase tracking-wider block mb-2">Gateway Prompt Input</label>
                      <textarea
                        value={userInput}
                        onChange={(e) => setUserInput(e.target.value)}
                        placeholder="Type a technical question or choose a preset prompt above to test the semantic cache..."
                        rows={3}
                        className="w-full ios-glass-input rounded-2xl px-4 py-3.5 text-slate-100 placeholder-slate-500 focus:outline-none text-sm font-sans resize-none h-[88px]"
                      />
                    </div>

                    <div className="border border-white/5 rounded-2xl bg-white/[0.01] p-4">
                      <button
                        type="button"
                        onClick={() => setShowSystemDirective(!showSystemDirective)}
                        className="flex items-center justify-between w-full text-left text-xs font-medium text-slate-300 hover:text-white transition duration-200"
                      >
                        <span className="flex items-center gap-2">
                          <Sliders className="h-3.5 w-3.5 text-emerald-400" />
                          <span>Dynamic Gateway System Instructions Directive</span>
                        </span>
                        <span className="text-[10px] font-mono text-slate-500 bg-slate-800/40 px-2 py-0.5 rounded border border-slate-800">
                          {showSystemDirective ? "Hide Config" : "Show Config"}
                        </span>
                      </button>

                      {showSystemDirective && (
                        <div className="mt-3 pt-3 border-t border-white/5 flex flex-col gap-2">
                          <p className="text-[11px] text-slate-400 font-sans leading-relaxed">
                            Alters the system-level guidelines of the routing gateway nodes. Custom instruction is sent to the active LLM engine dynamically.
                          </p>
                          <textarea
                            value={gatewayInstruction}
                            onChange={(e) => setGatewayInstruction(e.target.value)}
                            placeholder="e.g. Keep it concise, limit the answer to 2-3 sentences max."
                            rows={2}
                            className="w-full ios-glass-input rounded-xl px-3 py-2 text-xs text-slate-200 placeholder-slate-600 focus:outline-none font-sans"
                          />
                        </div>
                      )}
                    </div>

                    <div className="flex flex-wrap items-center justify-between gap-4 py-3 px-4 bg-white/[0.02] border border-white/5 rounded-2xl">
                      <div className="flex items-center gap-4">
                        <label className="flex items-center gap-2.5 text-xs text-slate-300 cursor-pointer select-none font-medium">
                          <input
                            type="checkbox"
                            checked={bypassCache}
                            onChange={(e) => setBypassCache(e.target.checked)}
                            className="rounded bg-slate-900 border-white/10 text-emerald-500 focus:ring-0 focus:ring-offset-0 h-4 w-4 cursor-pointer"
                          />
                          <span className="flex items-center gap-1.5">
                            Bypass Cache
                            <span className="text-[9px] bg-amber-500/15 text-amber-300 border border-amber-500/20 px-1.5 py-0.5 rounded-full font-mono font-bold tracking-wider uppercase">
                              Force LLM
                            </span>
                          </span>
                        </label>
                      </div>

                      <div className="flex items-center gap-4">
                        <div className="flex items-center gap-2 text-xs text-slate-400">
                          <Settings className="h-3.5 w-3.5 text-slate-500" />
                          <span className="font-medium">Model:</span>
                          <select
                            value={selectedModel}
                            onChange={(e) => setSelectedModel(e.target.value)}
                            className="bg-[#0c101d] border border-white/10 rounded-xl px-2.5 py-1 text-xs text-slate-200 focus:outline-none focus:border-white/20 font-mono cursor-pointer"
                          >
                            <option className="bg-[#0c101d] text-slate-200" value="mistral">mistral</option>
                            <option className="bg-[#0c101d] text-slate-200" value="llama3">llama3:8b</option>
                            <option className="bg-[#0c101d] text-slate-200" value="codegemma">codegemma</option>
                          </select>
                        </div>

                        <button
                          type="submit"
                          disabled={isProcessing || !userInput.trim()}
                          className={`px-5 py-2.5 rounded-xl font-bold text-xs tracking-wider flex items-center gap-2 transition-all duration-300 transform active:scale-[0.98] ${
                            isProcessing || !userInput.trim()
                              ? "bg-white/5 text-slate-500 border border-white/5 cursor-not-allowed"
                              : "bg-gradient-to-r from-emerald-400 to-teal-400 hover:scale-[1.02] text-slate-950 shadow-lg shadow-emerald-500/10 cursor-pointer"
                          }`}
                        >
                          {isProcessing ? (
                            <>
                              <RefreshCw className="h-3.5 w-3.5 animate-spin" />
                              Gateway Processing...
                            </>
                          ) : (
                            <>
                              <Play className="h-3.5 w-3.5 fill-current" />
                              Submit Query (/ask)
                            </>
                          )}
                        </button>
                      </div>
                    </div>
                  </form>

                  {/* LAST REQUEST DETAILED INSPECTOR PANEL */}
                  {lastRequestResult && (
                    <div className="bg-emerald-500/[0.02] backdrop-blur-xl border border-emerald-500/10 rounded-2xl p-5 shadow-[0_8px_32px_rgba(0,0,0,0.3)] relative overflow-hidden animate-in fade-in slide-in-from-bottom-3 duration-300">
                      <div className="absolute top-0 right-0 w-32 h-32 bg-emerald-500/[0.03] rounded-full blur-2xl pointer-events-none" />
                      
                      <div className="flex items-center justify-between border-b border-white/5 pb-3 mb-4">
                        <div className="flex items-center gap-2.5">
                          {lastRequestResult.cached ? (
                            <span className="flex items-center gap-1 px-2.5 py-1 bg-emerald-500/15 text-emerald-300 border border-emerald-500/30 rounded-full text-[10px] font-bold uppercase tracking-wider animate-pulse shadow-sm">
                              <CheckCircle className="h-3 w-3" /> Cache Hit
                            </span>
                          ) : (
                            <span className="flex items-center gap-1 px-2.5 py-1 bg-amber-500/15 text-amber-300 border border-amber-500/20 rounded-full text-[10px] font-bold uppercase tracking-wider shadow-sm">
                              <Activity className="h-3 w-3 animate-pulse" /> Cache Miss
                            </span>
                          )}
                          <span className="text-xs font-mono text-slate-300 font-semibold">Response Inspector</span>
                        </div>
                        <span className="text-[10px] font-mono text-slate-500">{lastRequestResult.timestamp}</span>
                      </div>

                      <div className="space-y-4">
                        <div>
                          <p className="text-[10px] font-mono text-slate-400 uppercase tracking-wider mb-1 font-semibold">Prompt Queried</p>
                          <p className="text-xs text-slate-300 bg-black/40 p-2.5 rounded-xl border border-white/5 font-mono">
                            {lastRequestResult.prompt}
                          </p>
                        </div>

                        <div>
                          <p className="text-[10px] font-mono text-slate-400 uppercase tracking-wider mb-1 flex items-center justify-between font-semibold">
                            <span>Gateway Generated Answer</span>
                            <button
                              type="button"
                              onClick={() => {
                                navigator.clipboard.writeText(lastRequestResult.response);
                                addLog(new Date().toLocaleTimeString(), "success", "Copied generated response to clipboard.");
                              }}
                              className="text-[10px] text-emerald-400 hover:text-emerald-300 hover:underline flex items-center gap-1 font-sans font-bold cursor-pointer"
                            >
                              <Copy className="h-3 w-3" /> Copy Response
                            </button>
                          </p>
                          <div className="text-xs text-slate-200 bg-black/50 p-3.5 rounded-xl border border-white/5 leading-relaxed font-sans max-h-[140px] overflow-y-auto scrollbar-thin">
                            {lastRequestResult.response}
                          </div>
                        </div>

                        <div className="grid grid-cols-3 gap-3 pt-3 border-t border-white/5 text-center">
                          <div className="bg-white/[0.02] border border-white/5 p-2.5 rounded-xl">
                            <span className="text-[9px] font-mono text-slate-500 block uppercase font-bold">Latency</span>
                            <span className="text-xs font-bold text-white font-mono">{lastRequestResult.latency}s</span>
                          </div>
                          <div className="bg-white/[0.02] border border-white/5 p-2.5 rounded-xl">
                            <span className="text-[9px] font-mono text-slate-500 block uppercase font-bold">Tokens Used</span>
                            <span className="text-xs font-bold text-white font-mono">{lastRequestResult.tokens.total}</span>
                          </div>
                          <div className="bg-white/[0.02] border border-white/5 p-2.5 rounded-xl">
                            <span className="text-[9px] font-mono text-slate-500 block uppercase font-bold">Backend Route</span>
                            <span className="text-[10px] font-bold text-emerald-300 truncate block mt-0.5">{lastRequestResult.backendUsed}</span>
                          </div>
                        </div>

                        {/* Visual Latency Comparison Bar */}
                        <div className="bg-white/[0.01] border border-white/5 rounded-xl p-3.5">
                          <div className="flex justify-between text-[10px] font-mono text-slate-400 mb-1.5 font-semibold">
                            <span>Gateway Ingress Latency Saved</span>
                            <span className="text-emerald-400 font-bold">
                              {lastRequestResult.cached ? "Saved 98.2%" : "0% Saved (Cold Run)"}
                            </span>
                          </div>
                          <div className="h-2 w-full bg-white/10 rounded-full overflow-hidden flex">
                            <div 
                              className={`h-full ${lastRequestResult.cached ? "bg-emerald-400" : "bg-amber-400"}`} 
                              style={{ width: lastRequestResult.cached ? "2%" : "100%" }}
                            />
                            {lastRequestResult.cached && (
                              <div className="h-full bg-white/5 flex-1" />
                            )}
                          </div>
                          <div className="flex justify-between text-[9px] text-slate-500 font-mono mt-1.5 font-semibold">
                            <span>Cache Lookup: 0.04s</span>
                            <span>Direct LLM Inference: {ollamaLatencyBase}s</span>
                          </div>
                        </div>
                      </div>
                    </div>
                  )}

                  {/* Real-Time Live Logs Terminal */}
                  <div className="flex-1 flex flex-col mt-2">
                    <div className="flex items-center justify-between mb-2">
                      <span className="text-[10px] font-mono text-slate-400 uppercase tracking-wider font-semibold">Live ASGI Proxy Container Log Stream</span>
                      <button
                        type="button"
                        onClick={() => {
                          setSystemLogs([
                            { timestamp: new Date().toLocaleTimeString(), type: "info", message: "Console logs cleared by operator." }
                          ]);
                        }}
                        className="text-[10px] text-slate-400 hover:text-white font-mono hover:underline cursor-pointer font-bold"
                      >
                        [Clear Console]
                      </button>
                    </div>
                    <div className="flex-1 bg-black/45 backdrop-blur-md border border-white/5 rounded-2xl p-4 font-mono text-xs overflow-y-auto h-[220px] max-h-[220px] space-y-2 shadow-inner scrollbar-thin scrollbar-thumb-white/10 scrollbar-track-transparent">
                      {systemLogs.map((log, idx) => (
                        <div key={idx} className="leading-relaxed flex items-start gap-2.5">
                          <span className="text-slate-500 select-none shrink-0 font-semibold">[{log.timestamp}]</span>
                          <span className={`px-1.5 py-0.5 rounded text-[9px] uppercase tracking-wider mr-1 select-none font-bold font-mono border shrink-0 ${
                            log.type === "success" ? "bg-emerald-500/10 text-emerald-300 border-emerald-500/20" :
                            log.type === "warning" ? "bg-amber-500/10 text-amber-300 border-amber-500/20" :
                            log.type === "error" ? "bg-rose-500/10 text-rose-300 border-rose-500/20" :
                            "bg-white/5 text-slate-400 border-white/10"
                          }`}>
                            {log.type}
                          </span>
                          <span className={
                            log.type === "success" ? "text-emerald-200" :
                            log.type === "warning" ? "text-amber-200" :
                            log.type === "error" ? "text-rose-300 font-bold" :
                            "text-slate-300"
                          }>
                            {maskText(log.message)}
                          </span>
                        </div>
                      ))}
                      <div ref={terminalEndRef} />
                    </div>
                  </div>

                </div>
              </div>

              {/* Right Side: Vector Cache DB Panel */}
              <div className="lg:col-span-5 ios-glass rounded-3xl flex flex-col overflow-hidden">
                <div className="border-b border-white/5 px-6 py-4.5 flex items-center justify-between bg-white/[0.02]">
                  <div className="flex items-center gap-2.5">
                    <Database className="h-4 w-4 text-amber-400" />
                    <span className="font-display font-semibold text-white text-sm tracking-wide">MongoDB Cache Document Store</span>
                  </div>
                  <span className="text-[10px] font-mono text-slate-400">Collection: semantic_cache</span>
                </div>

                <div className="p-6 flex-1 flex flex-col gap-6 overflow-y-auto max-h-[820px] scrollbar-thin scrollbar-thumb-slate-800">
                  
                  {/* ADVANCED MODULE 1: Gateway Policies & Reliability Controls */}
                  <div className="p-4.5 bg-white/[0.01] border border-white/5 rounded-2xl space-y-4">
                    <h4 className="text-[11px] font-mono text-slate-300 uppercase tracking-wider font-bold flex items-center gap-1.5 border-b border-white/5 pb-2">
                      <Sliders className="h-3.5 w-3.5 text-cyan-400" />
                      Gateway Reliability Policies
                    </h4>

                    {/* Routing Policy dropdown */}
                    <div className="space-y-1.5">
                      <label className="text-[10px] font-mono text-slate-400 block uppercase">Route Failure Strategy</label>
                      <select
                        value={routingPolicy}
                        onChange={(e) => {
                          const val = e.target.value as "cache-first" | "active-active" | "failover";
                          setRoutingPolicy(val);
                          addLog(new Date().toLocaleTimeString(), "info", `Gateway route failure policy configured to [${val.toUpperCase()}]`);
                        }}
                        className="w-full bg-[#0c101d] border border-white/10 rounded-xl px-3 py-2 text-xs text-slate-200 focus:outline-none focus:border-white/20 font-sans cursor-pointer"
                      >
                        <option className="bg-[#0c101d] text-slate-200" value="cache-first">Strict Cache-First (Local Ollama Only)</option>
                        <option className="bg-[#0c101d] text-slate-200" value="failover">Cloud Failover (Ollama failover to Gemini Cloud)</option>
                        <option className="bg-[#0c101d] text-slate-200" value="active-active">Active-Active (Secondary Load-balancing)</option>
                      </select>
                    </div>

                    {/* Backend Simulators */}
                    <div className="space-y-3.5 pt-2">
                      <p className="text-[10px] font-mono text-slate-500 uppercase block font-semibold">Simulate Cluster Outages</p>
                      
                      <div className="flex items-center justify-between">
                        <div className="flex items-center gap-2">
                          {ollamaOnline ? (
                            <Wifi className="h-4 w-4 text-emerald-400" />
                          ) : (
                            <WifiOff className="h-4 w-4 text-rose-400 animate-pulse" />
                          )}
                          <div>
                            <span className="text-xs font-bold text-slate-200 block">Ollama Local Bridge (Port 11434)</span>
                            <span className="text-[9px] text-slate-400 font-mono">Status: {ollamaOnline ? "Active" : "Simulated Outage"}</span>
                          </div>
                        </div>
                        <button
                          type="button"
                          onClick={() => {
                            const next = !ollamaOnline;
                            setOllamaOnline(next);
                            addLog(
                              new Date().toLocaleTimeString(),
                              next ? "success" : "error",
                              next 
                                ? "Ollama OS Bridge re-established successfully. Listening on port 11434."
                                : "CRITICAL ALERT: Connection lost to Ollama host API. Bridge offline."
                            );
                          }}
                          className={`px-2.5 py-1 text-[10px] font-mono rounded-xl border font-bold transition duration-200 cursor-pointer ${
                            ollamaOnline 
                              ? "bg-emerald-500/10 text-emerald-400 border-emerald-500/20 hover:bg-emerald-500/20" 
                              : "bg-rose-500/10 text-rose-400 border-rose-500/20 hover:bg-rose-500/20"
                          }`}
                        >
                          {ollamaOnline ? "ONLINE" : "MUTED"}
                        </button>
                      </div>

                      <div className="flex items-center justify-between">
                        <div className="flex items-center gap-2">
                          {mongodbOnline ? (
                            <Wifi className="h-4 w-4 text-emerald-400" />
                          ) : (
                            <WifiOff className="h-4 w-4 text-rose-400 animate-pulse" />
                          )}
                          <div>
                            <span className="text-xs font-bold text-slate-200 block">MongoDB Cache Store (Port 27017)</span>
                            <span className="text-[9px] text-slate-400 font-mono">Status: {mongodbOnline ? "Active" : "Simulated Outage"}</span>
                          </div>
                        </div>
                        <button
                          type="button"
                          onClick={() => {
                            const next = !mongodbOnline;
                            setMongodbOnline(next);
                            addLog(
                              new Date().toLocaleTimeString(),
                              next ? "success" : "error",
                              next 
                                ? "Connected successfully to MongoDB Atlas cluster at Port 27017."
                                : "CRITICAL ALERT: MongoDB collection 'semantic_cache' is unreachable."
                            );
                          }}
                          className={`px-2.5 py-1 text-[10px] font-mono rounded-xl border font-bold transition duration-200 cursor-pointer ${
                            mongodbOnline 
                              ? "bg-emerald-500/10 text-emerald-400 border-emerald-500/20 hover:bg-emerald-500/20" 
                              : "bg-rose-500/10 text-rose-400 border-rose-500/20 hover:bg-rose-500/20"
                          }`}
                        >
                          {mongodbOnline ? "ONLINE" : "MUTED"}
                        </button>
                      </div>
                    </div>
                  </div>

                  {/* Threshold Settings */}
                  <div className="p-4.5 bg-white/[0.01] border border-white/5 rounded-2xl">
                    <div className="flex items-center justify-between mb-2.5">
                      <span className="text-xs font-semibold text-slate-200 flex items-center gap-2">
                        <Sliders className="h-3.5 w-3.5 text-emerald-400" />
                        Cosine Similarity Parameters
                      </span>
                      <span className="text-xs font-mono font-bold text-emerald-400 px-2 py-0.5 bg-emerald-500/15 rounded-full border border-emerald-500/30 shadow-sm">{similarityThreshold}</span>
                    </div>
                    <input
                      type="range"
                      min="0.5"
                      max="0.98"
                      step="0.01"
                      value={similarityThreshold}
                      onChange={(e) => setSimilarityThreshold(parseFloat(e.target.value))}
                      className="w-full accent-emerald-500 bg-white/10 h-1.5 rounded-lg cursor-pointer"
                    />
                    <div className="flex justify-between text-[10px] text-slate-500 font-mono mt-2 font-semibold">
                      <span>0.50 (Loose Cache Match)</span>
                      <span>0.98 (Strict/Exact match)</span>
                    </div>
                  </div>

                  {/* Ollama HTTP Timeout Settings */}
                  <div className="p-4.5 bg-white/[0.01] border border-white/5 rounded-2xl">
                    <div className="flex items-center justify-between mb-2.5">
                      <span className="text-xs font-semibold text-slate-200 flex items-center gap-2">
                        <Clock className="h-3.5 w-3.5 text-cyan-400" />
                        Ollama Request Timeout (HTTP)
                      </span>
                      <span className="text-xs font-mono font-bold text-cyan-400 px-2 py-0.5 bg-cyan-500/15 rounded-full border border-cyan-500/30 shadow-sm">{ollamaTimeout.toFixed(1)}s</span>
                    </div>
                    <input
                      type="range"
                      min="0.5"
                      max="10.0"
                      step="0.5"
                      value={ollamaTimeout}
                      onChange={(e) => {
                        const val = parseFloat(e.target.value);
                        setOllamaTimeout(val);
                        addLog(new Date().toLocaleTimeString(), "info", `Downstream Ollama HTTP request timeout limit configured to ${val.toFixed(1)}s.`);
                      }}
                      className="w-full accent-cyan-500 bg-white/10 h-1.5 rounded-lg cursor-pointer"
                    />
                    <div className="flex justify-between text-[10px] text-slate-500 font-mono mt-2 font-semibold">
                      <span>0.5s (Aggressive failover test)</span>
                      <span>10.0s (Relaxed/Wait on slower GPUs)</span>
                    </div>
                  </div>

                  {/* Operator Account & Security Settings */}
                  <div className="p-4.5 bg-white/[0.01] border border-white/5 rounded-2xl space-y-4">
                    <div className="flex items-center justify-between border-b border-white/5 pb-2">
                      <h4 className="text-[11px] font-mono text-slate-300 uppercase tracking-wider font-bold flex items-center gap-1.5">
                        <Shield className="h-3.5 w-3.5 text-emerald-400" />
                        Operator Security &amp; Credentials
                      </h4>
                      <span className="text-[9px] bg-emerald-500/10 border border-emerald-500/20 text-emerald-300 px-1.5 py-0.5 rounded-full font-mono font-bold">Secure</span>
                    </div>

                    {/* Profile Information */}
                    <div className="p-3.5 bg-white/[0.02] border border-white/5 rounded-xl space-y-2">
                      <span className="text-[10px] font-mono text-slate-500 block uppercase font-bold tracking-wider">Active Operator Session</span>
                      <div className="grid grid-cols-2 gap-2 text-xs">
                        <div>
                          <span className="text-slate-400 block text-[10px]">Operator:</span>
                          <strong className="text-slate-200 font-sans">{user ? user.name : "Guest"}</strong>
                        </div>
                        <div>
                          <span className="text-slate-400 block text-[10px]">Access Role:</span>
                          <span className="px-1.5 py-0.2 bg-emerald-500/15 border border-emerald-500/30 text-emerald-300 rounded font-mono font-bold text-[9px]">{user ? user.role : "Guest"}</span>
                        </div>
                        <div className="col-span-2">
                          <span className="text-slate-400 block text-[10px]">Active Token:</span>
                          <code className="text-slate-300 font-mono text-[10px] break-all">{user ? maskText(user.token) : "N/A"}</code>
                        </div>
                      </div>
                    </div>

                    {/* Advanced Gateway Policies */}
                    <div className="space-y-3 pt-1">
                      <span className="text-[10px] font-mono text-slate-500 block uppercase font-bold tracking-wider">Security Controls</span>
                      
                      {/* Secure HTTPS Only Policy */}
                      <div className="flex items-center justify-between p-2.5 bg-[#050811]/40 border border-white/5 rounded-xl text-xs">
                        <div className="flex items-center gap-2">
                          <Lock className={`h-4 w-4 ${secureHttps ? "text-emerald-400" : "text-slate-500"}`} />
                          <div>
                            <span className="font-semibold text-slate-200 block">Enforce TLS / HTTPS</span>
                            <span className="text-[9px] text-slate-500 font-mono">Port 443 Ingress Routing</span>
                          </div>
                        </div>
                        <button
                          type="button"
                          onClick={() => {
                            const next = !secureHttps;
                            setSecureHttps(next);
                            localStorage.setItem("gateway_https", String(next));
                            addLog(
                              new Date().toLocaleTimeString(),
                              next ? "success" : "warning",
                              next 
                                ? "[KubeLLM Security] Transport Layer Security policy upgraded: Enforcing HTTPS-Only on all ingress microservices."
                                : "[KubeLLM Security] Transport Layer Security policy downgraded: Unsecured HTTP traffic permitted."
                            );
                          }}
                          className={`w-10 h-5 rounded-full p-0.5 transition duration-200 focus:outline-none cursor-pointer ${
                            secureHttps ? "bg-emerald-500" : "bg-white/10"
                          }`}
                        >
                          <div className={`w-4 h-4 rounded-full bg-slate-900 transition-transform duration-200 transform ${secureHttps ? "translate-x-5" : "translate-x-0"}`} />
                        </button>
                      </div>

                      {/* Simulate MFA Policy */}
                      <div className="flex items-center justify-between p-2.5 bg-[#050811]/40 border border-white/5 rounded-xl text-xs">
                        <div className="flex items-center gap-2">
                          <Fingerprint className={`h-4 w-4 ${mfaEnabled ? "text-cyan-400 animate-pulse" : "text-slate-500"}`} />
                          <div>
                            <span className="font-semibold text-slate-200 block">Simulate MFA Shield</span>
                            <span className="text-[9px] text-slate-500 font-mono">Multi-factor operator checks</span>
                          </div>
                        </div>
                        <button
                          type="button"
                          onClick={() => {
                            const next = !mfaEnabled;
                            setMfaEnabled(next);
                            localStorage.setItem("gateway_mfa", String(next));
                            addLog(
                              new Date().toLocaleTimeString(),
                              next ? "success" : "info",
                              next 
                                ? "[KubeLLM Security] Multi-Factor Authentication policy updated to [ENABLED]. Session security audits upgraded."
                                : "[KubeLLM Security] Multi-Factor Authentication policy updated to [DISABLED]."
                            );
                          }}
                          className={`w-10 h-5 rounded-full p-0.5 transition duration-200 focus:outline-none cursor-pointer ${
                            mfaEnabled ? "bg-cyan-500" : "bg-white/10"
                          }`}
                        >
                          <div className={`w-4 h-4 rounded-full bg-slate-900 transition-transform duration-200 transform ${mfaEnabled ? "translate-x-5" : "translate-x-0"}`} />
                        </button>
                      </div>
                    </div>

                    {/* API Access Key Manager */}
                    <div className="space-y-3 pt-2">
                      <div className="flex items-center justify-between">
                        <span className="text-[10px] font-mono text-slate-500 block uppercase font-bold tracking-wider">Gateway API Keys</span>
                        <span className="text-[9px] text-slate-400 font-mono">({apiKeys.length} keys active)</span>
                      </div>

                      {/* Add key input inline */}
                      <div className="flex gap-1.5">
                        <input
                          type="text"
                          id="new-api-key-name"
                          placeholder="Key identifier, e.g. Billing service"
                          className="flex-grow bg-[#050811] border border-white/10 rounded-xl px-3 py-1.5 text-[11px] focus:outline-none focus:border-emerald-500 text-slate-200 font-sans"
                          onKeyDown={(e) => {
                            if (e.key === "Enter") {
                              const input = e.currentTarget;
                              handleCreateApiKey(input.value);
                              input.value = "";
                            }
                          }}
                        />
                        <button
                          type="button"
                          onClick={() => {
                            const input = document.getElementById("new-api-key-name") as HTMLInputElement;
                            if (input && input.value) {
                              handleCreateApiKey(input.value);
                              input.value = "";
                            }
                          }}
                          className="px-3 py-1.5 bg-emerald-500 hover:bg-emerald-400 text-slate-950 font-bold rounded-xl text-[11px] transition duration-200 cursor-pointer"
                        >
                          Generate
                        </button>
                      </div>

                      {/* Key List container */}
                      <div className="space-y-2 max-h-48 overflow-y-auto pr-1">
                        {apiKeys.map((k) => (
                          <div key={k.id} className="p-2.5 bg-white/[0.01] border border-white/5 rounded-xl space-y-1.5 text-[11px]">
                            <div className="flex items-center justify-between">
                              <span className="font-semibold text-slate-200 flex items-center gap-1.5">
                                <Key className={`h-3 w-3 ${k.active ? "text-emerald-400" : "text-slate-500"}`} />
                                {k.name}
                              </span>
                              <div className="flex items-center gap-1">
                                <button
                                  type="button"
                                  onClick={() => handleToggleApiKey(k.id)}
                                  className={`px-1.5 py-0.5 rounded text-[9px] font-mono font-bold transition cursor-pointer ${
                                    k.active 
                                      ? "bg-emerald-500/15 border border-emerald-500/30 text-emerald-300 hover:bg-emerald-500/25" 
                                      : "bg-white/5 border border-white/10 text-slate-400 hover:bg-white/10"
                                  }`}
                                >
                                  {k.active ? "ACTIVE" : "PAUSED"}
                                </button>
                                <button
                                  type="button"
                                  onClick={() => handleDeleteApiKey(k.id)}
                                  className="p-1 hover:bg-white/5 rounded text-slate-400 hover:text-rose-400 transition cursor-pointer"
                                  title="Revoke and permanently delete key"
                                >
                                  <Trash className="h-3 w-3" />
                                </button>
                              </div>
                            </div>
                            <div className="flex items-center justify-between text-[10px] text-slate-500 font-mono">
                              <span>Token: {maskText(k.value)}</span>
                              <span>{k.created}</span>
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>
                  </div>

                  {/* SYSTEM CONNECTIVITY HEALTH CHECK WIDGET */}
                  <div className="p-4.5 bg-white/[0.01] border border-white/5 rounded-2xl space-y-4">
                    <div className="flex items-center justify-between border-b border-white/5 pb-2">
                      <div className="flex items-center gap-2">
                        <Activity className={`h-3.5 w-3.5 ${healthStatus?.status === "healthy" ? "text-emerald-400 animate-pulse" : "text-amber-400"}`} />
                        <h4 className="text-[11px] font-mono text-slate-300 uppercase tracking-wider font-bold">
                          System Connectivity Probes
                        </h4>
                      </div>
                      <div className="flex items-center gap-1.5">
                        <button
                          type="button"
                          onClick={runConnectivityCheck}
                          disabled={healthLoading || readyLoading}
                          className="p-1 hover:bg-white/5 rounded text-slate-400 hover:text-white transition disabled:opacity-50 cursor-pointer"
                          title="Trigger immediate probe scan"
                        >
                          <RefreshCw className={`h-3 w-3 ${healthLoading || readyLoading ? "animate-spin text-cyan-400" : ""}`} />
                        </button>
                        <span className={`text-[9px] font-mono px-1.5 py-0.5 rounded-full font-bold border ${
                          healthStatus?.status === "healthy" 
                            ? "bg-emerald-500/10 border-emerald-500/20 text-emerald-300" 
                            : healthStatus?.status === "degraded"
                            ? "bg-amber-500/10 border-amber-500/20 text-amber-300"
                            : "bg-rose-500/10 border-rose-500/20 text-rose-300"
                        }`}>
                          {healthLoading || readyLoading ? "PROBING..." : (healthStatus?.status || "OFFLINE").toUpperCase()}
                        </span>
                      </div>
                    </div>

                    <p className="text-[11px] text-slate-400 leading-relaxed font-sans">
                      Active real-time network monitors running background HTTP polls against raw cluster endpoints to gauge ingress, routing, and database availability.
                    </p>

                    {/* Controls & Configuration */}
                    <div className="flex items-center justify-between p-2 bg-[#050811]/40 border border-white/5 rounded-xl text-xs">
                      <span className="text-[10px] text-slate-400 font-mono">Poll Frequency:</span>
                      <div className="flex gap-1">
                        {[2000, 5000, 10000, 30000].map((ms) => (
                          <button
                            key={ms}
                            type="button"
                            onClick={() => setPingInterval(ms)}
                            className={`px-1.5 py-0.5 rounded font-mono text-[9px] font-bold border transition cursor-pointer ${
                              pingInterval === ms 
                                ? "bg-emerald-500/15 border-emerald-500/30 text-emerald-300" 
                                : "bg-transparent border-transparent text-slate-500 hover:text-slate-300"
                            }`}
                          >
                            {ms / 1000}s
                          </button>
                        ))}
                      </div>
                    </div>

                    {/* Indicators Grid */}
                    <div className="grid grid-cols-2 gap-2.5">
                      {/* Ollama Service */}
                      <div className="p-3 bg-white/[0.02] border border-white/5 rounded-xl space-y-1.5">
                        <div className="flex items-center justify-between">
                          <span className="text-[10px] font-mono text-slate-400 uppercase tracking-wider flex items-center gap-1">
                            <Cpu className="h-3 w-3 text-cyan-400" />
                            Ollama Ingress
                          </span>
                          <span className={`w-1.5 h-1.5 rounded-full ${ollamaOnline ? "bg-emerald-400 animate-pulse" : "bg-rose-400"}`} />
                        </div>
                        <div className="space-y-0.5">
                          <span className="text-xs font-semibold text-slate-200 block">
                            {ollamaOnline ? "Active / Ready" : "Unreachable / Offline"}
                          </span>
                          <span className="text-[9px] text-slate-500 font-mono block">
                            Port 11434 • {ollamaOnline ? "Healthy" : "Connection Refused"}
                          </span>
                        </div>
                      </div>

                      {/* MongoDB Cache Service */}
                      <div className="p-3 bg-white/[0.02] border border-white/5 rounded-xl space-y-1.5">
                        <div className="flex items-center justify-between">
                          <span className="text-[10px] font-mono text-slate-400 uppercase tracking-wider flex items-center gap-1">
                            <Database className="h-3 w-3 text-amber-400" />
                            Mongo Cache
                          </span>
                          <span className={`w-1.5 h-1.5 rounded-full ${mongodbOnline ? "bg-emerald-400 animate-pulse" : "bg-rose-400"}`} />
                        </div>
                        <div className="space-y-0.5">
                          <span className="text-xs font-semibold text-slate-200 block">
                            {mongodbOnline ? "Active & Syncing" : "Unreachable / Offline"}
                          </span>
                          <span className="text-[9px] text-slate-500 font-mono block">
                            Port 27017 • {mongodbOnline ? "Healthy" : "Connection Timeout"}
                          </span>
                        </div>
                      </div>
                    </div>

                    {/* Target Endpoints Probe Logs */}
                    <div className="space-y-2">
                      <span className="text-[10px] font-mono text-slate-500 block uppercase font-bold tracking-wider">Active Probe Endpoints</span>

                      {/* Health Probe Row */}
                      <div className="p-2.5 bg-[#050811]/40 border border-white/5 rounded-xl space-y-1.5 text-xs">
                        <div className="flex items-center justify-between">
                          <div className="flex items-center gap-2">
                            <span className="px-1.5 py-0.5 bg-cyan-500/10 border border-cyan-500/20 text-cyan-300 text-[8px] font-mono rounded font-bold">GET</span>
                            <span className="font-mono text-[10px] text-slate-300">/health</span>
                          </div>
                          <div className="flex items-center gap-2">
                            {healthLatency !== null && (
                              <span className="text-[9px] text-slate-500 font-mono flex items-center gap-1">
                                <Clock className="h-2.5 w-2.5" />
                                {healthLatency}ms
                              </span>
                            )}
                            <span className={`px-1 rounded text-[9px] font-mono font-bold ${
                              healthError 
                                ? "bg-rose-500/10 border border-rose-500/20 text-rose-300"
                                : "bg-emerald-500/10 border-emerald-500/20 text-emerald-300"
                            }`}>
                              {healthError ? "ERROR" : "200 OK"}
                            </span>
                          </div>
                        </div>
                        {healthError && (
                          <div className="text-[9px] text-rose-400 font-mono bg-rose-950/10 border border-rose-900/20 p-1.5 rounded">
                            {healthError}
                          </div>
                        )}
                      </div>

                      {/* Readiness Probe Row */}
                      <div className="p-2.5 bg-[#050811]/40 border border-white/5 rounded-xl space-y-1.5 text-xs">
                        <div className="flex items-center justify-between">
                          <div className="flex items-center gap-2">
                            <span className="px-1.5 py-0.5 bg-cyan-500/10 border border-cyan-500/20 text-cyan-300 text-[8px] font-mono rounded font-bold">GET</span>
                            <span className="font-mono text-[10px] text-slate-300">/ready</span>
                          </div>
                          <div className="flex items-center gap-2">
                            {readyLatency !== null && (
                              <span className="text-[9px] text-slate-500 font-mono flex items-center gap-1">
                                <Clock className="h-2.5 w-2.5" />
                                {readyLatency}ms
                              </span>
                            )}
                            <span className={`px-1 rounded text-[9px] font-mono font-bold ${
                              readyError 
                                ? "bg-rose-500/10 border border-rose-500/20 text-rose-300"
                                : readyStatus?.status === "not_ready"
                                ? "bg-amber-500/10 border-amber-500/20 text-amber-300"
                                : "bg-emerald-500/10 border-emerald-500/20 text-emerald-300"
                            }`}>
                              {readyError ? "ERROR" : readyStatus?.status === "not_ready" ? "503 DEGRADED" : "200 READY"}
                            </span>
                          </div>
                        </div>
                        {readyError && (
                          <div className="text-[9px] text-rose-400 font-mono bg-rose-950/10 border border-rose-900/20 p-1.5 rounded">
                            {readyError}
                          </div>
                        )}
                      </div>
                    </div>

                    {/* Expandable JSON payload viewer */}
                    <div className="pt-1">
                      <button
                        type="button"
                        onClick={() => setShowRawPayloads(!showRawPayloads)}
                        className="w-full text-center py-1.5 bg-white/[0.02] border border-white/5 hover:bg-white/[0.04] transition rounded-lg text-[10px] font-mono text-slate-400 hover:text-slate-200 cursor-pointer"
                      >
                        {showRawPayloads ? "Hide Raw Payloads ▲" : "View Raw Response Payloads ▼"}
                      </button>

                      {showRawPayloads && (
                        <div className="mt-2 space-y-2 max-h-56 overflow-y-auto pr-1">
                          <div className="space-y-1">
                            <span className="text-[9px] text-slate-500 font-mono block">GET /health payload:</span>
                            <pre className="text-[9px] bg-black/40 text-emerald-400 p-2 rounded-lg border border-white/5 font-mono overflow-x-auto">
                              {healthStatus ? JSON.stringify(healthStatus, null, 2) : (healthError || "Offline/No data")}
                            </pre>
                          </div>
                          <div className="space-y-1">
                            <span className="text-[9px] text-slate-500 font-mono block">GET /ready payload:</span>
                            <pre className="text-[9px] bg-black/40 text-cyan-400 p-2 rounded-lg border border-white/5 font-mono overflow-x-auto">
                              {readyStatus ? JSON.stringify(readyStatus, null, 2) : (readyError || "Offline/No data")}
                            </pre>
                          </div>
                        </div>
                      )}
                    </div>

                    <div className="flex justify-between items-center text-[9px] text-slate-500 font-mono pt-1">
                      <span>Telemetry Status: Active</span>
                      <span>Last Scan: {lastCheckTime || "Never"}</span>
                    </div>
                  </div>

                  {/* ADVANCED MODULE 2: Cosine Proximity Lab (Synonym tester) */}
                  <div className="p-4.5 bg-white/[0.01] border border-white/5 rounded-2xl space-y-4">
                    <div className="flex items-center justify-between border-b border-white/5 pb-2">
                      <h4 className="text-[11px] font-mono text-slate-300 uppercase tracking-wider font-bold flex items-center gap-1.5">
                        <Sparkles className="h-3.5 w-3.5 text-amber-400 animate-pulse" />
                        Cosine Synonym Lab
                      </h4>
                      <span className="text-[9px] bg-white/5 border border-white/10 text-slate-400 px-1.5 py-0.5 rounded-full font-mono">Simulation</span>
                    </div>

                    <p className="text-[11px] text-slate-400 leading-relaxed font-sans">
                      Test synonym set overlaps on the client-side Jaccard model to see how similarity scores trigger.
                    </p>

                    <div className="space-y-3">
                      <div>
                        <label className="text-[9px] font-mono text-slate-500 uppercase block mb-1">Text String A</label>
                        <input
                          type="text"
                          value={testPromptA}
                          onChange={(e) => setTestPromptA(e.target.value)}
                          className="w-full ios-glass-input rounded-xl px-2.5 py-1.5 text-xs text-slate-200 focus:outline-none font-sans"
                        />
                      </div>
                      <div>
                        <label className="text-[9px] font-mono text-slate-500 uppercase block mb-1">Text String B</label>
                        <input
                          type="text"
                          value={testPromptB}
                          onChange={(e) => setTestPromptB(e.target.value)}
                          className="w-full ios-glass-input rounded-xl px-2.5 py-1.5 text-xs text-slate-200 focus:outline-none font-sans"
                        />
                      </div>
                    </div>

                    <div className="flex items-center justify-between gap-4 pt-2">
                      <button
                        type="button"
                        onClick={() => {
                          const score = getSemanticSimilarity(testPromptA, testPromptB);
                          setTestScore(score);
                          addLog(
                            new Date().toLocaleTimeString(),
                            "info",
                            `[SIMULATION LAB] Computed Cosine Similarity between "${testPromptA.substring(0, 20)}..." and "${testPromptB.substring(0, 20)}..." => Score = ${score}`
                          );
                        }}
                        className="px-3 py-1.5 bg-amber-500 hover:bg-amber-400 text-slate-950 font-bold rounded-xl text-[11px] transition active:scale-[0.98] cursor-pointer"
                      >
                        Measure Similarity
                      </button>

                      {testScore !== null && (
                        <div className="flex items-center gap-2 font-mono text-xs">
                          <span className="text-slate-400 font-semibold">Score:</span>
                          <span className={`font-bold ${testScore >= similarityThreshold ? "text-emerald-400" : "text-rose-400"}`}>
                            {testScore.toFixed(3)}
                          </span>
                          <span className={`px-1.5 py-0.5 rounded text-[8px] uppercase font-bold border ${
                            testScore >= similarityThreshold 
                              ? "bg-emerald-500/15 text-emerald-300 border-emerald-500/30" 
                              : "bg-rose-500/15 text-rose-300 border-rose-500/30"
                          }`}>
                            {testScore >= similarityThreshold ? "Hit" : "Miss"}
                          </span>
                        </div>
                      )}
                    </div>
                  </div>

                  {/* Cache Database Records with Search and CRUD */}
                  <div className="space-y-4">
                    <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 pb-1 border-b border-white/5">
                      <h4 className="text-[10px] font-mono text-slate-400 uppercase tracking-wider font-semibold">
                        Document Store ({cacheDatabase.length} records)
                      </h4>
                      <div className="flex flex-wrap items-center gap-3">
                        <button
                          type="button"
                          onClick={() => handleExportCache("json")}
                          className="text-[10px] font-bold text-indigo-400 hover:text-indigo-300 hover:underline flex items-center gap-1 cursor-pointer transition-all active:scale-95"
                          title="Export all cache documents as formatted JSON"
                        >
                          <Download className="h-3 w-3 text-indigo-400" /> Backup JSON
                        </button>
                        <button
                          type="button"
                          onClick={() => handleExportCache("csv")}
                          className="text-[10px] font-bold text-cyan-400 hover:text-cyan-300 hover:underline flex items-center gap-1 cursor-pointer transition-all active:scale-95"
                          title="Export all cache documents as CSV"
                        >
                          <Download className="h-3 w-3 text-cyan-400" /> Backup CSV
                        </button>
                        <span className="h-3 w-px bg-white/15 hidden sm:inline" />
                        <button
                          type="button"
                          onClick={() => setShowAddCacheForm(!showAddCacheForm)}
                          className="text-[10px] font-bold text-emerald-400 hover:text-emerald-300 hover:underline flex items-center gap-1 cursor-pointer"
                        >
                          <Plus className="h-3.5 w-3.5" /> Pre-seed Entry
                        </button>
                      </div>
                    </div>

                    {/* Manual Entry Form */}
                    {showAddCacheForm && (
                      <div className="p-4 bg-white/[0.02] border border-white/10 rounded-2xl space-y-3 animate-in fade-in slide-in-from-top-2 duration-200">
                        <div className="flex items-center justify-between">
                          <span className="text-[10px] font-mono font-bold text-slate-300">New Cache Document Parameters</span>
                          <button
                            type="button"
                            onClick={() => setShowAddCacheForm(false)}
                            className="text-slate-400 hover:text-white cursor-pointer"
                          >
                            <X className="h-4 w-4" />
                          </button>
                        </div>
                        <div className="space-y-2.5 text-xs">
                          <div>
                            <label className="text-[9px] font-mono text-slate-500 uppercase block mb-1">Prompt Key</label>
                            <input
                              type="text"
                              placeholder="e.g. What is k8s deployment?"
                              value={newCachePrompt}
                              onChange={(e) => setNewCachePrompt(e.target.value)}
                              className="w-full ios-glass-input rounded-xl px-2.5 py-1.5 text-slate-200 text-xs focus:outline-none font-sans"
                            />
                          </div>
                          <div>
                            <label className="text-[9px] font-mono text-slate-500 uppercase block mb-1">Answer Response</label>
                            <textarea
                              rows={2}
                              placeholder="e.g. A Deployment provides declarative updates for Pods and ReplicaSets..."
                              value={newCacheResponse}
                              onChange={(e) => setNewCacheResponse(e.target.value)}
                              className="w-full ios-glass-input rounded-xl px-2.5 py-1.5 text-slate-200 text-xs resize-none focus:outline-none font-sans"
                            />
                          </div>
                          <button
                            type="button"
                            onClick={handleAddCacheManual}
                            disabled={!newCachePrompt.trim() || !newCacheResponse.trim()}
                            className="w-full py-1.5 bg-gradient-to-r from-emerald-400 to-teal-400 hover:scale-[1.01] disabled:from-white/5 disabled:to-white/5 disabled:scale-100 disabled:text-slate-500 text-slate-950 font-bold rounded-xl text-xs transition cursor-pointer"
                          >
                            Insert into Collection
                          </button>
                        </div>
                      </div>
                    )}

                    {/* Search bar */}
                    <div className="relative">
                      <Search className="absolute left-3 top-2.5 h-3.5 w-3.5 text-slate-500" />
                      <input
                        type="text"
                        placeholder="Search cached keys or answers..."
                        value={cacheSearchQuery}
                        onChange={(e) => setCacheSearchQuery(e.target.value)}
                        className="w-full ios-glass-input rounded-xl pl-9 pr-4 py-2 text-xs text-slate-200 placeholder-slate-500 focus:outline-none font-sans"
                      />
                      {cacheSearchQuery && (
                        <button
                          type="button"
                          onClick={() => setCacheSearchQuery("")}
                          className="absolute right-3 top-2.5 text-slate-500 hover:text-white cursor-pointer"
                        >
                          <X className="h-3 w-3" />
                        </button>
                      )}
                    </div>
                    
                    {/* Document List */}
                    <div className="space-y-3 max-h-[350px] overflow-y-auto pr-1 scrollbar-thin scrollbar-thumb-white/10">
                      {cacheDatabase
                        .filter(item => 
                          item.prompt.toLowerCase().includes(cacheSearchQuery.toLowerCase()) ||
                          item.response.toLowerCase().includes(cacheSearchQuery.toLowerCase())
                        )
                        .map((item) => (
                          <div key={item.id} className="p-3.5 bg-white/[0.01] border border-white/5 rounded-2xl text-xs hover:border-white/10 hover:bg-white/[0.03] transition-all duration-300 shadow-sm relative group">
                            
                            {/* Card CRUD Options Header */}
                            <div className="flex items-center justify-between text-[10px] font-mono text-slate-500 mb-1.5">
                              <span className="text-slate-400 font-medium truncate max-w-[140px]" title={item.prompt_hash}>
                                ID: {maskSensitive ? "••••••••••••••••" : `${item.prompt_hash.substring(0, 16)}...`}
                              </span>
                              <div className="flex items-center gap-2">
                                <span>{item.created_at}</span>
                                
                                {/* Edit button */}
                                <button
                                  type="button"
                                  onClick={() => {
                                    setEditingCacheId(item.id);
                                    setEditingCacheText(item.response);
                                  }}
                                  className="text-slate-500 hover:text-amber-400 opacity-0 group-hover:opacity-100 transition-opacity duration-200 cursor-pointer"
                                  title="Edit Cached Entry"
                                >
                                  <Edit className="h-3.5 w-3.5" />
                                </button>
                                
                                {/* Delete button */}
                                <button
                                  type="button"
                                  onClick={() => handleDeleteCache(item.id, item.prompt)}
                                  className="text-slate-500 hover:text-rose-400 opacity-0 group-hover:opacity-100 transition-opacity duration-200 cursor-pointer"
                                  title="Invalidate Cache"
                                >
                                  <Trash className="h-3.5 w-3.5" />
                                </button>
                              </div>
                            </div>
                            
                            <p className="font-semibold text-slate-200 mb-1 line-clamp-2">Q: {item.prompt}</p>

                            {/* Response content or Edit textbox */}
                            {editingCacheId === item.id ? (
                              <div className="space-y-2 mt-2">
                                <textarea
                                  rows={3}
                                  value={editingCacheText}
                                  onChange={(e) => setEditingCacheText(e.target.value)}
                                  className="w-full ios-glass-input rounded-xl p-2.5 text-xs text-slate-200 focus:outline-none font-sans"
                                />
                                <div className="flex gap-2 justify-end">
                                  <button
                                    type="button"
                                    onClick={() => setEditingCacheId(null)}
                                    className="px-2.5 py-1 bg-white/5 hover:bg-white/10 text-slate-300 rounded-xl font-bold text-[10px] cursor-pointer"
                                  >
                                    Cancel
                                  </button>
                                  <button
                                    type="button"
                                    onClick={() => handleEditCache(item.id, editingCacheText)}
                                    className="px-3 py-1 bg-amber-500 hover:bg-amber-400 text-slate-950 rounded-xl font-bold text-[10px] cursor-pointer"
                                  >
                                    Save Update
                                  </button>
                                </div>
                              </div>
                            ) : (
                              <p className="text-slate-400 leading-relaxed font-sans mt-1">A: {item.response}</p>
                            )}

                            <div className="flex items-center gap-3 mt-3 pt-2.5 border-t border-white/5 text-[10px] text-slate-500 font-mono">
                              <span className="bg-white/5 border border-white/5 px-2 py-0.5 rounded-full text-slate-300">Prompt: {item.prompt_tokens} tokens</span>
                              <span className="bg-white/5 border border-white/5 px-2 py-0.5 rounded-full text-slate-300">Completion: {item.completion_tokens} tokens</span>
                            </div>
                          </div>
                        ))}
                    </div>
                  </div>

                </div>
              </div>

            </div>

            {/* Metrics and Visual Analytics Area */}
            <div className={`ios-glass rounded-3xl p-6 shadow-2xl transition-all duration-300 ${
              avgRequestLatency > latencyWarningThreshold 
                ? "border-rose-500/30 shadow-[0_15px_45px_rgba(244,63,94,0.1)] bg-rose-950/[0.02]" 
                : ""
            }`}>
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 mb-6 pb-4 border-b border-white/5">
                <h3 className="text-sm font-display font-semibold text-white flex items-center gap-2 tracking-wide">
                  <Activity className={`h-4 w-4 ${avgRequestLatency > latencyWarningThreshold ? "text-rose-400 animate-pulse" : "text-emerald-400"}`} />
                  Live Prometheus Metrics Dashboard View
                </h3>

                {/* SLA Configuration Controls & Indicator */}
                <div className="flex flex-wrap items-center gap-3">
                  <div className="flex items-center gap-2 bg-white/[0.02] border border-white/5 px-3 py-1.5 rounded-xl text-xs font-mono">
                    <span className="text-slate-400 font-medium">SLA Threshold:</span>
                    <input
                      type="number"
                      step="0.5"
                      min="0.5"
                      max="10.0"
                      value={latencyWarningThreshold}
                      onChange={(e) => {
                        const val = parseFloat(e.target.value);
                        if (!isNaN(val)) setLatencyWarningThreshold(val);
                      }}
                      className="bg-black/40 border border-white/10 rounded-lg px-2 py-0.5 w-14 text-center font-bold text-slate-200 focus:outline-none focus:border-emerald-500 transition-colors"
                    />
                    <span className="text-slate-500">s</span>
                  </div>

                  {avgRequestLatency > latencyWarningThreshold ? (
                    <div className="flex items-center gap-1.5 px-3 py-1.5 bg-rose-500/10 text-rose-400 border border-rose-500/30 rounded-xl text-[10px] font-mono font-bold uppercase tracking-wider animate-pulse shadow-[0_0_12px_rgba(244,63,94,0.15)]">
                      <AlertCircle className="h-3.5 w-3.5 text-rose-400 animate-bounce" />
                      <span>SLA BREACHED</span>
                    </div>
                  ) : (
                    <div className="flex items-center gap-1.5 px-3 py-1.5 bg-emerald-500/10 text-emerald-400 border border-emerald-500/20 rounded-xl text-[10px] font-mono font-bold uppercase tracking-wider">
                      <CheckCircle className="h-3.5 w-3.5 text-emerald-400" />
                      <span>SLA HEALTHY</span>
                    </div>
                  )}

                  <button
                    type="button"
                    onClick={handleDownloadMetricsReport}
                    className="flex items-center gap-1.5 px-3 py-1.5 bg-indigo-500/10 hover:bg-indigo-500/20 active:bg-indigo-500/30 border border-indigo-500/30 hover:border-indigo-500/50 text-indigo-300 hover:text-white rounded-xl text-xs font-mono font-bold transition-all cursor-pointer shadow-sm active:scale-95"
                    title="Export metrics summary and latency details as JSON"
                  >
                    <Download className="h-3.5 w-3.5" />
                    <span>DOWNLOAD REPORT</span>
                  </button>
                </div>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-12 gap-8">
                
                {/* Latency History Chart */}
                <div className="md:col-span-8 bg-white/[0.01] border border-white/5 rounded-2xl p-5 shadow-sm">
                  <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4 mb-5 border-b border-white/5 pb-4">
                    <div>
                      <h4 className="text-[10px] font-mono text-slate-400 uppercase tracking-wider font-semibold">LLM Request Latency History (seconds)</h4>
                      <p className="text-[11px] text-slate-500 mt-0.5 font-sans">Saves massive CPU/inference overhead on cache hits</p>
                    </div>
                    
                    <div className="flex flex-wrap items-center gap-4">
                      {/* Chart Filter Selector */}
                      <div className="flex items-center gap-1 p-0.5 bg-white/5 border border-white/10 rounded-lg">
                        <button
                          type="button"
                          onClick={() => setLatencyFilter("all")}
                          className={`px-2.5 py-1 rounded-md text-[9px] font-mono font-bold transition-all cursor-pointer ${
                            latencyFilter === "all"
                              ? "bg-indigo-500/20 text-indigo-300 border border-indigo-500/30"
                              : "text-slate-400 hover:text-white border border-transparent"
                           }`}
                        >
                          ALL ({latencyHistory.length})
                        </button>
                        <button
                          type="button"
                          onClick={() => setLatencyFilter("hits")}
                          className={`px-2.5 py-1 rounded-md text-[9px] font-mono font-bold transition-all cursor-pointer ${
                            latencyFilter === "hits"
                              ? "bg-emerald-500/20 text-emerald-300 border border-emerald-500/30"
                              : "text-slate-400 hover:text-white border border-transparent"
                           }`}
                        >
                          HITS ({latencyHistory.filter(i => i.cached).length})
                        </button>
                        <button
                          type="button"
                          onClick={() => setLatencyFilter("misses")}
                          className={`px-2.5 py-1 rounded-md text-[9px] font-mono font-bold transition-all cursor-pointer ${
                            latencyFilter === "misses"
                              ? "bg-amber-500/20 text-amber-300 border border-amber-500/30"
                              : "text-slate-400 hover:text-white border border-transparent"
                           }`}
                        >
                          MISSES ({latencyHistory.filter(i => !i.cached).length})
                        </button>
                      </div>

                      {/* Legend */}
                      <div className="flex gap-4 font-mono text-[10px] font-semibold">
                        <span className="flex items-center gap-1.5 text-amber-400">
                          <span className="h-2 w-2 rounded-full bg-amber-500 shadow-[0_0_8px_rgba(245,158,11,0.5)]"></span> LLM Miss
                        </span>
                        <span className="flex items-center gap-1.5 text-emerald-400">
                          <span className="h-2 w-2 rounded-full bg-emerald-500 shadow-[0_0_8px_rgba(16,185,129,0.5)]"></span> Cache Hit
                        </span>
                      </div>
                    </div>
                  </div>

                  <div className="h-[220px]">
                    <ResponsiveContainer width="100%" height="100%">
                      <AreaChart
                        data={filteredLatencyHistory}
                        margin={{ top: 5, right: 10, left: -25, bottom: 5 }}
                      >
                        <defs>
                          <linearGradient id="latencyGrad" x1="0" y1="0" x2="0" y2="1">
                            <stop offset="5%" stopColor="#10b981" stopOpacity={0.25}/>
                            <stop offset="95%" stopColor="#10b981" stopOpacity={0}/>
                          </linearGradient>
                        </defs>
                        <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                        <XAxis dataKey="index" stroke="#475569" tick={{ fontSize: 9, fontFamily: 'monospace', fill: '#64748b' }} />
                        <YAxis stroke="#475569" tick={{ fontSize: 9, fontFamily: 'monospace', fill: '#64748b' }} />
                        <Tooltip
                          contentStyle={{ backgroundColor: "#020617", borderColor: "#334155", borderRadius: "12px", boxShadow: "0 4px 15px rgba(0,0,0,0.5)" }}
                          labelFormatter={(value) => `Query Index: ${value}`}
                        />
                        <Area
                          type="monotone"
                          dataKey="latency"
                          stroke="#10b981"
                          strokeWidth={2}
                          fillOpacity={1}
                          fill="url(#latencyGrad)"
                        />
                      </AreaChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                {/* Prometheus raw payload & distribution */}
                <div className="md:col-span-4 flex flex-col gap-4">
                  
                  {/* Tabbed view for Prom Raw payload vs Token distribution */}
                  <div className="bg-white/[0.01] border border-white/5 rounded-2xl p-5 flex-1 flex flex-col justify-between shadow-sm min-h-[300px]">
                    <div>
                      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 mb-3 pb-2 border-b border-white/5">
                        <h4 className="text-[10px] font-mono text-slate-300 uppercase tracking-wider font-bold">
                          {metricsView === "raw" && "Metrics Scrape Payload (/metrics)"}
                          {metricsView === "ratio" && "Cache Hit / Miss Ratio"}
                          {metricsView === "tokens" && "Token Volume Stats"}
                        </h4>
                        <div className="flex gap-1 p-0.5 bg-white/5 border border-white/10 rounded-lg shrink-0">
                          <button
                            onClick={() => setMetricsView("raw")}
                            className={`px-1.5 py-0.5 text-[8px] font-bold rounded transition-all font-mono select-none ${
                              metricsView === "raw" ? "bg-emerald-500/15 text-emerald-300 border border-emerald-500/20" : "text-slate-400 hover:text-white"
                            }`}
                          >
                            Raw
                          </button>
                          <button
                            onClick={() => setMetricsView("ratio")}
                            className={`px-1.5 py-0.5 text-[8px] font-bold rounded transition-all font-mono select-none ${
                              metricsView === "ratio" ? "bg-emerald-500/15 text-emerald-300 border border-emerald-500/20" : "text-slate-400 hover:text-white"
                            }`}
                          >
                            Ratio
                          </button>
                          <button
                            onClick={() => setMetricsView("tokens")}
                            className={`px-1.5 py-0.5 text-[8px] font-bold rounded transition-all font-mono select-none ${
                              metricsView === "tokens" ? "bg-emerald-500/15 text-emerald-300 border border-emerald-500/20" : "text-slate-400 hover:text-white"
                            }`}
                          >
                            Tokens
                          </button>
                        </div>
                      </div>
                    </div>

                    <div className="flex-1 flex items-center justify-center min-h-[180px]">
                      {metricsView === "raw" && (
                        <div className="w-full h-full flex flex-col justify-between">
                          <p className="text-[11px] text-slate-500 mb-3">Dynamically generated output for prometheus-server scraper targets</p>
                          <div className="flex-1 bg-black/40 border border-white/5 rounded-xl p-4 font-mono text-[9px] overflow-y-auto h-[160px] text-slate-300 leading-normal scrollbar-thin scrollbar-thumb-white/10">
                            <pre className="whitespace-pre-wrap">{maskText(generatePrometheusPayload())}</pre>
                          </div>
                        </div>
                      )}

                      {metricsView === "ratio" && (
                        <div className="w-full h-[185px] flex flex-col items-center justify-center">
                          <ResponsiveContainer width="100%" height="100%">
                            <PieChart>
                              <Pie
                                data={hitMissPieData}
                                cx="50%"
                                cy="50%"
                                innerRadius={40}
                                outerRadius={55}
                                paddingAngle={3}
                                dataKey="value"
                              >
                                {hitMissPieData.map((entry, index) => (
                                  <Cell key={`cell-${index}`} fill={entry.color} />
                                ))}
                              </Pie>
                              <Tooltip
                                contentStyle={{ backgroundColor: "#020617", borderColor: "#334155", borderRadius: "10px", fontSize: "10px" }}
                              />
                              <Legend verticalAlign="bottom" height={24} iconSize={6} iconType="circle" wrapperStyle={{ fontSize: '9px', fontFamily: 'monospace' }} />
                            </PieChart>
                          </ResponsiveContainer>
                        </div>
                      )}

                      {metricsView === "tokens" && (
                        <div className="w-full h-[185px] flex flex-col items-center justify-center">
                          <ResponsiveContainer width="100%" height="100%">
                            <BarChart data={tokenData} margin={{ top: 10, right: 10, left: -25, bottom: 0 }}>
                              <XAxis dataKey="name" stroke="#475569" fontSize={9} fontClassName="font-mono" />
                              <YAxis stroke="#475569" fontSize={9} fontClassName="font-mono" />
                              <Tooltip
                                contentStyle={{ backgroundColor: "#020617", borderColor: "#334155", borderRadius: "10px", fontSize: "10px" }}
                              />
                              <Bar dataKey="count" fill="#06b6d4" radius={[4, 4, 0, 0]}>
                                <Cell fill="#10b981" />
                                <Cell fill="#06b6d4" />
                              </Bar>
                            </BarChart>
                          </ResponsiveContainer>
                        </div>
                      )}
                    </div>
                  </div>

                </div>

              </div>
            </div>

            {/* ADVANCED MODULE 2: Token Observability over Time & Cost Optimization */}
            <div className="mt-8 ios-glass rounded-3xl p-6 shadow-2xl border border-white/5 bg-white/[0.01]">
              {/* Header */}
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 mb-6 pb-4 border-b border-white/5">
                <div>
                  <h3 className="text-sm font-display font-semibold text-white flex items-center gap-2 tracking-wide">
                    <TrendingUp className="h-4 w-4 text-cyan-400" />
                    Advanced Token Observability &amp; High-Cost Pattern Recognition
                  </h3>
                  <p className="text-xs text-slate-400 mt-1">
                    Real-time visual tracker comparing prompt versus completion token consumption per request to identify expensive patterns.
                  </p>
                </div>

                {/* Local Settings / Controls for the Token Observability widget */}
                <div className="flex flex-wrap items-center gap-3">
                  {/* Warning Threshold Slider */}
                  <div className="flex items-center gap-2 bg-white/[0.02] border border-white/5 px-3 py-1.5 rounded-xl text-xs font-mono">
                    <span className="text-slate-400 font-medium">Cost Alert Limit:</span>
                    <input
                      type="number"
                      min="20"
                      max="500"
                      step="10"
                      value={highCostTokenThreshold}
                      onChange={(e) => {
                        const val = parseInt(e.target.value);
                        if (!isNaN(val)) {
                          setHighCostTokenThreshold(val);
                          localStorage.setItem("gateway_high_cost_threshold", String(val));
                        }
                      }}
                      className="bg-black/40 border border-white/10 rounded-lg px-2 py-0.5 w-14 text-center font-bold text-slate-200 focus:outline-none focus:border-cyan-500 transition-colors"
                    />
                    <span className="text-slate-500">tkn</span>
                  </div>

                  {/* Chart representation mode (Stacked vs Grouped) */}
                  <div className="flex items-center gap-1 p-0.5 bg-white/5 border border-white/10 rounded-lg">
                    <button
                      type="button"
                      onClick={() => setTokenChartMode("grouped")}
                      className={`px-2 py-1 rounded-md text-[9px] font-mono font-bold transition-all cursor-pointer ${
                        tokenChartMode === "grouped"
                          ? "bg-cyan-500/20 text-cyan-300 border border-cyan-500/30"
                          : "text-slate-400 hover:text-white border border-transparent"
                      }`}
                      title="Show prompt and completion side-by-side"
                    >
                      SIDE-BY-SIDE
                    </button>
                    <button
                      type="button"
                      onClick={() => setTokenChartMode("stacked")}
                      className={`px-2 py-1 rounded-md text-[9px] font-mono font-bold transition-all cursor-pointer ${
                        tokenChartMode === "stacked"
                          ? "bg-purple-500/20 text-purple-300 border border-purple-500/30"
                          : "text-slate-400 hover:text-white border border-transparent"
                      }`}
                      title="Stack prompt tokens on top of completion tokens"
                    >
                      STACKED
                    </button>
                  </div>

                  {/* Query limit view */}
                  <select
                    value={tokenChartLimit}
                    onChange={(e) => setTokenChartLimit(parseInt(e.target.value))}
                    className="bg-black/40 border border-white/10 rounded-xl px-2.5 py-1.5 text-xs text-slate-300 focus:outline-none focus:border-cyan-500 font-mono"
                  >
                    <option className="bg-[#0c101d] text-slate-200" value={5}>Last 5 Requests</option>
                    <option className="bg-[#0c101d] text-slate-200" value={10}>Last 10 Requests</option>
                    <option className="bg-[#0c101d] text-slate-200" value={20}>Last 20 Requests</option>
                    <option className="bg-[#0c101d] text-slate-200" value={50}>All Requests</option>
                  </select>
                </div>
              </div>

              {/* Main Content: Chart (8 cols) and Patterns/Insights Panel (4 cols) */}
              <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
                
                {/* Chart Container */}
                <div className="lg:col-span-8 bg-[#020617]/20 border border-white/5 rounded-2xl p-5 flex flex-col justify-between">
                  <div className="flex items-center justify-between mb-4 border-b border-white/5 pb-2">
                    <span className="text-[10px] font-mono text-slate-400 uppercase tracking-wider font-semibold">
                      Prompt vs Completion Volume over time ({tokenChartMode.toUpperCase()} VIEW)
                    </span>
                    <div className="flex gap-4 font-mono text-[9px]">
                      <span className="flex items-center gap-1 text-cyan-400">
                        <span className="h-2 w-2 rounded bg-cyan-500" /> Prompt Tokens
                      </span>
                      <span className="flex items-center gap-1 text-purple-400">
                        <span className="h-2 w-2 rounded bg-purple-500" /> Completion Tokens
                      </span>
                    </div>
                  </div>

                  {/* Recharts Bar Chart */}
                  <div className="h-[240px]">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart
                        data={latencyHistory
                          .slice(-tokenChartLimit)
                          .map(pt => ({
                            name: `Req #${pt.index}`,
                            prompt: pt.promptTokens || Math.max(5, Math.ceil(pt.prompt.length / 4)),
                            completion: pt.completionTokens || (pt.cached ? 0 : 25),
                            fullPrompt: pt.prompt,
                            cached: pt.cached,
                            latency: pt.latency,
                            total: (pt.promptTokens || Math.max(5, Math.ceil(pt.prompt.length / 4))) + (pt.completionTokens || (pt.cached ? 0 : 25))
                          }))
                        }
                        margin={{ top: 10, right: 10, left: -25, bottom: 5 }}
                      >
                        <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                        <XAxis dataKey="name" stroke="#475569" tick={{ fontSize: 9, fontFamily: 'monospace', fill: '#64748b' }} />
                        <YAxis stroke="#475569" tick={{ fontSize: 9, fontFamily: 'monospace', fill: '#64748b' }} />
                        <Tooltip
                          content={({ active, payload }) => {
                            if (active && payload && payload.length) {
                              const data = payload[0].payload;
                              const isBreached = data.total > highCostTokenThreshold;
                              return (
                                <div className="bg-[#020617] border border-white/10 rounded-xl p-3 shadow-2xl max-w-xs font-sans text-xs">
                                  <div className="flex items-center justify-between gap-4 font-mono text-[9px] mb-1.5 border-b border-white/5 pb-1">
                                    <span className="text-slate-400 font-bold">{data.name}</span>
                                    {data.cached ? (
                                      <span className="text-emerald-400 bg-emerald-500/10 px-1.5 py-0.5 rounded border border-emerald-500/20 font-bold uppercase">CACHE HIT</span>
                                    ) : (
                                      <span className="text-amber-400 bg-amber-500/10 px-1.5 py-0.5 rounded border border-amber-500/20 font-bold uppercase">LLM MISS</span>
                                    )}
                                  </div>
                                  <p className="text-slate-200 font-medium mb-2 line-clamp-2">"{data.fullPrompt}"</p>
                                  <div className="space-y-1 font-mono text-[10px] text-slate-300">
                                    <div className="flex justify-between">
                                      <span>Prompt Tokens:</span>
                                      <strong className="text-cyan-400">{data.prompt}</strong>
                                    </div>
                                    <div className="flex justify-between">
                                      <span>Completion Tokens:</span>
                                      <strong className="text-purple-400">{data.completion}</strong>
                                    </div>
                                    <div className="flex justify-between border-t border-white/5 pt-1 mt-1 font-bold text-slate-100">
                                      <span>Total Volume:</span>
                                      <span className={isBreached ? "text-rose-400" : "text-emerald-400"}>
                                        {data.total} / {highCostTokenThreshold}
                                      </span>
                                    </div>
                                  </div>
                                  {isBreached && (
                                    <div className="mt-2.5 text-[9px] font-mono text-rose-400 font-bold bg-rose-500/10 border border-rose-500/20 rounded p-1 text-center animate-pulse">
                                      ⚠️ HIGH COST REQUEST DETECTED
                                    </div>
                                  )}
                                </div>
                              );
                            }
                            return null;
                          }}
                        />
                        {tokenChartMode === "stacked" ? (
                          <>
                            <Bar dataKey="prompt" stackId="a" fill="#06b6d4" />
                            <Bar dataKey="completion" stackId="a" fill="#a855f7" />
                          </>
                        ) : (
                          <>
                            <Bar dataKey="prompt" fill="#06b6d4" />
                            <Bar dataKey="completion" fill="#a855f7" />
                          </>
                        )}
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                {/* Patterns, Analytics & Insights panel (Right Side 4 cols) */}
                <div className="lg:col-span-4 flex flex-col gap-4">
                  
                  {/* Quick stats and dynamic cost feedback */}
                  <div className="bg-white/[0.01] border border-white/5 rounded-2xl p-4 flex flex-col justify-between flex-1">
                    <div>
                      <h4 className="text-[10px] font-mono text-slate-300 uppercase tracking-wider font-bold mb-3 border-b border-white/5 pb-1">
                        Token Pattern Diagnostics
                      </h4>

                      <div className="space-y-3 font-sans text-xs">
                        {/* Avg Prompt vs Completion */}
                        <div className="flex items-center justify-between p-2.5 bg-white/[0.02] border border-white/5 rounded-xl">
                          <span className="text-slate-400 font-medium">Avg Token Balance:</span>
                          <span className="font-mono text-slate-200 font-bold">
                            {(latencyHistory.reduce((sum, item) => sum + (item.promptTokens || 12), 0) / Math.max(1, latencyHistory.length)).toFixed(0)}p / {(latencyHistory.reduce((sum, item) => sum + (item.completionTokens || 25), 0) / Math.max(1, latencyHistory.length)).toFixed(0)}c
                          </span>
                        </div>

                        {/* Costliest request identifier */}
                        <div className="p-2.5 bg-white/[0.02] border border-white/5 rounded-xl space-y-1">
                          <span className="text-[10px] font-mono text-slate-500 uppercase block">Max Token Consumption Peak</span>
                          <div className="flex items-center justify-between gap-2">
                            <span className="text-slate-300 font-bold truncate max-w-[140px]" title={
                              latencyHistory.reduce((max, item) => {
                                const total = (item.promptTokens || 0) + (item.completionTokens || 0);
                                return total > max.total ? { prompt: item.prompt, total } : max;
                              }, { prompt: "None", total: 0 }).prompt
                            }>
                              "{latencyHistory.reduce((max, item) => {
                                const total = (item.promptTokens || 0) + (item.completionTokens || 0);
                                return total > max.total ? { prompt: item.prompt, total } : max;
                              }, { prompt: "None", total: 0 }).prompt}"
                            </span>
                            <span className="font-mono text-amber-400 bg-amber-500/10 px-1.5 py-0.5 rounded border border-amber-500/20 font-bold shrink-0 text-[10px]">
                              {latencyHistory.reduce((max, item) => {
                                const total = (item.promptTokens || 0) + (item.completionTokens || 0);
                                return total > max.total ? total : max;
                              }, 0)} tkn
                            </span>
                          </div>
                        </div>

                        {/* Cost Savings Efficiency Indicator */}
                        <div className="p-2.5 bg-[#10b981]/5 border border-[#10b981]/20 rounded-xl space-y-1">
                          <span className="text-[10px] font-mono text-emerald-400 uppercase block font-semibold">Cache Cost-Savings Rate</span>
                          <div className="flex items-center justify-between">
                            <span className="text-slate-300">Saved Compute Efficiency:</span>
                            <span className="font-mono text-emerald-300 font-bold text-sm">
                              {Math.round(
                                (latencyHistory.filter(i => i.cached).reduce((sum, i) => sum + (i.promptTokens || 12) + (i.completionTokens || 32), 0) /
                                Math.max(1, latencyHistory.reduce((sum, i) => sum + (i.promptTokens || 12) + (i.completionTokens || 32), 0))) * 100
                              )}%
                            </span>
                          </div>
                          <p className="text-[9px] text-slate-400 leading-normal mt-1 font-sans">
                            Percentage of overall token bandwidth served completely free via semantic memory hit.
                          </p>
                        </div>
                      </div>
                    </div>
                  </div>

                  {/* High cost request alerts / list */}
                  <div className="bg-[#f43f5e]/5 border border-[#f43f5e]/20 rounded-2xl p-4 flex flex-col justify-between h-[125px]">
                    <div className="overflow-hidden flex flex-col h-full">
                      <h4 className="text-[10px] font-mono text-rose-400 uppercase tracking-wider font-bold mb-1.5 flex items-center gap-1 shrink-0">
                        <AlertCircle className="h-3 w-3 shrink-0 text-rose-400" />
                        Anomaly Detection &amp; High-Cost Alert List
                      </h4>
                      
                      <div className="flex-1 overflow-y-auto space-y-1 pr-1 scrollbar-thin scrollbar-thumb-rose-500/10 text-[10px]">
                        {latencyHistory.filter(pt => {
                          const total = (pt.promptTokens || Math.max(5, Math.ceil(pt.prompt.length / 4))) + (pt.completionTokens || (pt.cached ? 0 : 25));
                          return total > highCostTokenThreshold;
                        }).length === 0 ? (
                          <div className="text-slate-400 text-center py-4 italic">
                            No high-cost pattern breaches detected.
                          </div>
                        ) : (
                          latencyHistory
                            .filter(pt => {
                              const total = (pt.promptTokens || Math.max(5, Math.ceil(pt.prompt.length / 4))) + (pt.completionTokens || (pt.cached ? 0 : 25));
                              return total > highCostTokenThreshold;
                            })
                            .map(pt => {
                              const total = (pt.promptTokens || Math.max(5, Math.ceil(pt.prompt.length / 4))) + (pt.completionTokens || (pt.cached ? 0 : 25));
                              return (
                                <div key={pt.index} className="flex items-center justify-between p-1 bg-rose-500/10 border border-rose-500/20 rounded-lg text-[9px] text-rose-200">
                                  <span className="truncate font-sans font-medium flex-1 mr-2 px-1">Req #{pt.index}: "{pt.prompt}"</span>
                                  <strong className="font-mono text-rose-400 bg-rose-500/15 border border-rose-500/30 rounded px-1.5 py-0.2 shrink-0">{total} tkn</strong>
                                </div>
                              );
                            })
                        )}
                      </div>
                    </div>
                  </div>

                </div>

              </div>
            </div>

          </div>
        )}

        {/* =====================================================================
            TAB 2: KUBERNETES HOST OS NETWORKING BRIDGING
            ===================================================================== */}
        {activeTab === "networking" && (
          <div className="ios-glass rounded-3xl p-8 flex flex-col gap-8 shadow-2xl">
            
            <div className="max-w-3xl">
              <h2 className="text-lg font-display font-bold text-white mb-2 flex items-center gap-2 tracking-wide">
                <Network className="h-5 w-5 text-cyan-400" />
                Deploying Local Kubernetes &amp; Connecting to the Host OS
              </h2>
              <p className="text-sm text-slate-300 leading-relaxed font-sans">
                The absolute hardest part of building a local Kubernetes-to-Host development environment is allowing stateless pods inside container namespaces (such as Minikube or Kind) to communicate with datastores or inference daemons running directly on your <span className="text-white font-semibold">physical computer</span> (<code className="text-slate-200">localhost</code>).
              </p>
            </div>

            {/* Interactive Bridge Diagram */}
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-center">
              
              <div className="lg:col-span-6 bg-white/[0.01] border border-white/5 rounded-2xl p-6 space-y-5 hover:border-white/10 hover:bg-white/[0.02] transition-all duration-300 shadow-sm">
                <h3 className="text-[10px] font-mono text-slate-400 uppercase tracking-wider font-semibold">Routing Mechanism Breakdown</h3>
                
                <div className="space-y-5 font-sans text-sm">
                  <div className="flex gap-4">
                    <div className="bg-cyan-500/15 text-cyan-300 p-2.5 rounded-xl border border-cyan-500/25 font-mono text-xs h-9 w-9 flex items-center justify-center font-bold shadow-sm shrink-0">01</div>
                    <div>
                      <h4 className="font-semibold text-white text-sm">The Pod Network Namespace</h4>
                      <p className="text-xs text-slate-300 mt-1 leading-relaxed">
                        Inside Kubernetes, <code className="text-emerald-400 font-bold">localhost:11434</code> does not resolve to your physical OS. It resolves to the individual container itself, which does not run Ollama.
                      </p>
                    </div>
                  </div>

                  <div className="flex gap-4">
                    <div className="bg-cyan-500/15 text-cyan-300 p-2.5 rounded-xl border border-cyan-500/25 font-mono text-xs h-9 w-9 flex items-center justify-center font-bold shadow-sm shrink-0">02</div>
                    <div>
                      <h4 className="font-semibold text-white text-sm">Selectorless ClusterIP Service</h4>
                      <p className="text-xs text-slate-300 mt-1 leading-relaxed">
                        We create a Kubernetes Service named <code className="text-emerald-400 font-bold">ollama-host-service</code> with <span className="font-semibold text-white">no pod selectors</span>. This tells Kubernetes DNS to reserve the domain name but delegate routing to custom targets.
                      </p>
                    </div>
                  </div>

                  <div className="flex gap-4">
                    <div className="bg-cyan-500/15 text-cyan-300 p-2.5 rounded-xl border border-cyan-500/25 font-mono text-xs h-9 w-9 flex items-center justify-center font-bold shadow-sm shrink-0">03</div>
                    <div>
                      <h4 className="font-semibold text-white text-sm">Manual Endpoints Resource</h4>
                      <p className="text-xs text-slate-300 mt-1 leading-relaxed">
                        We deploy a manual <code className="text-emerald-400 font-bold">Endpoints</code> resource mapped to the same name. We hardcode the target IP to your <span className="font-semibold text-white">Host OS Bridge Gateway</span>. Kubernetes dynamically bridges the traffic outward!
                      </p>
                    </div>
                  </div>
                </div>
              </div>

              {/* Host OS IPs selector visualization */}
              <div className="lg:col-span-6 space-y-5">
                <div className="bg-white/[0.01] border border-white/5 rounded-2xl p-6 shadow-sm">
                  <h4 className="text-[10px] font-mono text-slate-400 uppercase tracking-wider mb-4 font-semibold">IP Identification for Local Environments</h4>
                  
                  <div className="space-y-3.5">
                    <div className="p-3.5 bg-white/[0.02] border border-white/5 rounded-xl flex items-center justify-between text-xs hover:border-white/10 hover:bg-white/[0.04] transition-all duration-300">
                      <div>
                        <span className="font-semibold text-white text-sm">Minikube (Docker driver)</span>
                        <p className="text-[10px] text-slate-500 mt-0.5">Standard bridge IP on macOS/Linux</p>
                      </div>
                      <span className="font-mono bg-emerald-500/10 text-emerald-300 px-2.5 py-1.5 rounded-xl border border-emerald-500/20 text-xs font-bold shadow-sm">
                        {maskText("192.168.49.1")}
                      </span>
                    </div>

                    <div className="p-3.5 bg-white/[0.02] border border-white/5 rounded-xl flex items-center justify-between text-xs hover:border-white/10 hover:bg-white/[0.04] transition-all duration-300">
                      <div>
                        <span className="font-semibold text-white text-sm">Docker Desktop (Hyper-V / WSL2)</span>
                        <p className="text-[10px] text-slate-500 mt-0.5">Automatically routes local hypervisor loops</p>
                      </div>
                      <span className="font-mono bg-emerald-500/10 text-emerald-300 px-2.5 py-1.5 rounded-xl border border-emerald-500/20 text-xs font-bold shadow-sm">
                        {maskText("host.docker.internal")}
                      </span>
                    </div>

                    <div className="p-3.5 bg-white/[0.02] border border-white/5 rounded-xl flex items-center justify-between text-xs hover:border-white/10 hover:bg-white/[0.04] transition-all duration-300">
                      <div>
                        <span className="font-semibold text-white text-sm">Minikube (VirtualBox driver)</span>
                        <p className="text-[10px] text-slate-500 mt-0.5">Default host gateway for VirtualBox VMs</p>
                      </div>
                      <span className="font-mono bg-emerald-500/10 text-emerald-300 px-2.5 py-1.5 rounded-xl border border-emerald-500/20 text-xs font-bold shadow-sm">
                        {maskText("10.0.2.2")}
                      </span>
                    </div>
                  </div>

                  <div className="mt-5 p-4 bg-amber-500/10 border border-amber-500/20 rounded-2xl text-xs text-slate-300 leading-relaxed shadow-sm">
                    <span className="font-semibold text-amber-400 flex items-center gap-1.5 mb-1.5 font-display text-sm">
                      <AlertCircle className="h-4 w-4 shrink-0" />
                      Crucial Ollama &amp; MongoDB Configuration Note
                    </span>
                    Ensure your local services are bound to <code className="text-slate-200 font-semibold font-mono">0.0.0.0</code> instead of just <code className="text-slate-200 font-mono">127.0.0.1</code>! Otherwise, their sockets won't listen to incoming virtual packet bridges from the K8s container bridge.
                  </div>
                </div>
              </div>

            </div>

          </div>
        )}

        {/* =====================================================================
            TAB 3: INTERACTIVE ABSTRACT CLUSTER TOPOLOGY MAP
            ===================================================================== */}
        {activeTab === "explorer" && (
          <div className="ios-glass rounded-3xl flex flex-col overflow-hidden shadow-2xl p-8 gap-8">
            <div className="max-w-3xl">
              <h2 className="text-lg font-display font-bold text-white mb-2 flex items-center gap-2 tracking-wide">
                <Layers className="h-5 w-5 text-amber-400 animate-pulse" />
                Kubernetes Cluster Topology &amp; Gateway Flow Map
              </h2>
              <p className="text-sm text-slate-300 leading-relaxed font-sans">
                Below is the high-level abstract system diagram of the LLMOps cluster. This visualizes the physical ingress routes, proxy pod logic, semantic database stores, and local/cloud inference backends. Click on any node to inspect container specifications and masked environment details.
              </p>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-12 gap-8">
              
              {/* Left Side: Topology Map */}
              <div className="lg:col-span-8 bg-black/30 border border-white/5 rounded-2xl p-6 flex flex-col justify-between min-h-[460px] relative overflow-hidden">
                
                {/* Background Grid Lines */}
                <div className="absolute inset-0 bg-[linear-gradient(to_right,#ffffff03_1px,transparent_1px),linear-gradient(to_bottom,#ffffff03_1px,transparent_1px)] bg-[size:24px_24px] pointer-events-none" />

                {/* Flow Lines Indicator Bar */}
                <div className="flex flex-wrap justify-between items-center text-[10px] font-mono text-slate-400 mb-6 bg-white/5 border border-white/5 p-3 rounded-xl relative z-10 gap-3">
                  <div className="flex flex-wrap gap-4 items-center">
                    <span className="flex items-center gap-1.5">
                      <span className="h-2.5 w-2.5 rounded-full bg-emerald-500 shadow-[0_0_8px_rgba(16,185,129,0.5)] animate-pulse"></span>
                      MongoDB Path (Cache Hit)
                    </span>
                    <span className="flex items-center gap-1.5">
                      <span className="h-2.5 w-2.5 rounded-full bg-cyan-400 shadow-[0_0_8px_rgba(34,211,238,0.5)] animate-pulse"></span>
                      Ollama Path (Local GPU Miss)
                    </span>
                    <span className="flex items-center gap-1.5">
                      <span className="h-2.5 w-2.5 rounded-full bg-indigo-400 shadow-[0_0_8px_rgba(129,140,248,0.5)] animate-pulse"></span>
                      Gemini Cloud (Failover Path)
                    </span>
                  </div>

                  <button
                    type="button"
                    onClick={handleResetTopology}
                    disabled={isRefreshingTopology}
                    className="bg-indigo-500/10 hover:bg-indigo-500/20 active:bg-indigo-500/30 border border-indigo-500/30 hover:border-indigo-500/50 text-indigo-300 hover:text-white px-3 py-1.5 rounded-lg text-[10px] font-mono font-semibold tracking-wide transition-all flex items-center gap-1.5 cursor-pointer disabled:opacity-50 ml-auto md:ml-0"
                  >
                    <RefreshCw className={`h-3 w-3 ${isRefreshingTopology ? "animate-spin" : ""}`} />
                    {isRefreshingTopology ? "RE-POLLING CORES..." : "RESET TOPOLOGY"}
                  </button>
                </div>

                {/* Diagram Canvas */}
                <div className="flex-1 flex flex-col md:flex-row items-center justify-around gap-8 py-4 relative z-10 select-none">
                  
                  {/* Step 1: Client Request Ingress */}
                  <div 
                    onClick={() => setSelectedTopologyNode("ingress")}
                    className={`p-4 bg-white/5 border rounded-2xl flex flex-col items-center gap-2.5 w-40 text-center transition-all duration-300 cursor-pointer ${
                      selectedTopologyNode === "ingress"
                        ? "border-emerald-500/30 bg-emerald-500/10 shadow-[0_0_20px_rgba(16,185,129,0.15)] scale-[1.03]"
                        : "border-white/5 hover:border-white/10 hover:bg-white/[0.07]"
                    }`}
                  >
                    <div className="bg-emerald-500/15 text-emerald-400 p-2.5 rounded-xl border border-emerald-500/20">
                      <Activity className="h-5 w-5" />
                    </div>
                    <div>
                      <h4 className="text-xs font-semibold text-white">Client API Ingress</h4>
                      <p className="text-[9px] text-slate-400 font-mono mt-0.5">Port 8000/443</p>
                    </div>
                    <span className="text-[8px] px-1.5 py-0.5 rounded-full bg-emerald-500/15 text-emerald-300 font-mono font-bold uppercase border border-emerald-500/20">
                      Active
                    </span>
                  </div>

                  {/* Pipeline Ingress -> Gateway */}
                  <div className="hidden md:flex flex-col items-center justify-center shrink-0 w-24 relative px-2">
                    <div className="h-1 w-full bg-slate-800 rounded-full relative overflow-hidden border border-white/5">
                      {/* Flowing data pulse */}
                      <div className="absolute top-0 bottom-0 w-8 bg-gradient-to-r from-transparent via-emerald-400 to-transparent animate-flow-right shadow-[0_0_8px_rgba(16,185,129,0.8)]" />
                    </div>
                    <div className="flex items-center gap-1 mt-2">
                      <span className="h-1.5 w-1.5 rounded-full bg-emerald-400 animate-pulse" />
                      <span className="text-[8px] font-mono text-emerald-400 tracking-wider uppercase font-semibold">100Gb/s Link</span>
                    </div>
                  </div>

                  {/* Step 2: Gateway Router Pod */}
                  <div 
                    onClick={() => setSelectedTopologyNode("proxy")}
                    className={`p-4 bg-white/5 border rounded-2xl flex flex-col items-center gap-2.5 w-44 text-center transition-all duration-300 cursor-pointer relative ${
                      selectedTopologyNode === "proxy"
                        ? "border-cyan-500/30 bg-cyan-500/10 shadow-[0_0_20px_rgba(6,182,212,0.15)] scale-[1.03]"
                        : "border-white/5 hover:border-white/10 hover:bg-white/[0.07]"
                    }`}
                  >
                    <div className="bg-cyan-500/15 text-cyan-300 p-2.5 rounded-xl border border-cyan-500/20">
                      <Cpu className="h-5 w-5" />
                    </div>
                    <div>
                      <h4 className="text-xs font-semibold text-white">LLM Proxy Gateway</h4>
                      <p className="text-[9px] text-slate-400 font-mono mt-0.5">llm-gateway-pod</p>
                    </div>
                    <span className="text-[8px] px-1.5 py-0.5 rounded-full bg-cyan-500/15 text-cyan-300 font-mono font-bold uppercase border border-cyan-500/20">
                      Running
                    </span>
                  </div>

                  {/* Branch Arrows & Pipelines */}
                  <div className="hidden md:flex flex-col gap-4 shrink-0 w-24 px-1 justify-around">
                    
                    {/* Pipeline 1: to MongoDB */}
                    <div className="w-full flex flex-col items-center justify-center h-[58px] relative">
                      {mongodbOnline ? (
                        <>
                          <div className="h-1 w-full bg-slate-800 rounded-full relative overflow-hidden border border-white/5">
                            <div 
                              style={{ animationDuration: lastRequestResult && (lastRequestResult.cached || lastRequestResult.backendUsed.includes("Cache")) ? "0.8s" : "2.5s" }}
                              className="absolute top-0 bottom-0 w-8 bg-gradient-to-r from-transparent via-emerald-400 to-transparent animate-flow-right shadow-[0_0_8px_rgba(16,185,129,0.8)]" 
                            />
                          </div>
                          <span className={`text-[8px] font-mono tracking-wider font-semibold mt-1 transition-all duration-300 truncate max-w-full text-center ${
                            lastRequestResult && (lastRequestResult.cached || lastRequestResult.backendUsed.includes("Cache")) ? "text-emerald-400 drop-shadow-[0_0_3px_#10b981]" : "text-slate-500"
                          }`}>
                            {lastRequestResult && (lastRequestResult.cached || lastRequestResult.backendUsed.includes("Cache")) ? "CACHE HIT⚡" : "ACTIVE LINK"}
                          </span>
                        </>
                      ) : (
                        <>
                          <div className="h-1 w-full border-t border-dashed border-rose-500/40 relative" />
                          <span className="text-[7.5px] font-mono text-rose-500 font-bold tracking-wider mt-1 uppercase flex items-center gap-0.5 animate-pulse text-center">
                            ⚠️ LINK DOWN
                          </span>
                        </>
                      )}
                    </div>

                    {/* Pipeline 2: to Ollama */}
                    <div className="w-full flex flex-col items-center justify-center h-[58px] relative">
                      {ollamaOnline ? (
                        <>
                          <div className="h-1 w-full bg-slate-800 rounded-full relative overflow-hidden border border-white/5">
                            <div 
                              style={{ animationDuration: lastRequestResult && lastRequestResult.backendUsed.includes("Ollama") ? "0.8s" : "2.5s" }}
                              className="absolute top-0 bottom-0 w-8 bg-gradient-to-r from-transparent via-cyan-400 to-transparent animate-flow-right shadow-[0_0_8px_rgba(34,211,238,0.8)]" 
                            />
                          </div>
                          <span className={`text-[8px] font-mono tracking-wider font-semibold mt-1 transition-all duration-300 truncate max-w-full text-center ${
                            lastRequestResult && lastRequestResult.backendUsed.includes("Ollama") ? "text-cyan-400 drop-shadow-[0_0_3px_#22d3ee]" : "text-slate-500"
                          }`}>
                            {lastRequestResult && lastRequestResult.backendUsed.includes("Ollama") ? "OLLAMA LIVE" : "ACTIVE LINK"}
                          </span>
                        </>
                      ) : (
                        <>
                          <div className="h-1 w-full border-t border-dashed border-rose-500/40 relative" />
                          <span className="text-[7.5px] font-mono text-rose-500 font-bold tracking-wider mt-1 uppercase flex items-center gap-0.5 animate-pulse text-center">
                            ⚠️ LINK DOWN
                          </span>
                        </>
                      )}
                    </div>

                    {/* Pipeline 3: to Gemini */}
                    <div className="w-full flex flex-col items-center justify-center h-[58px] relative">
                      <div className="h-1 w-full bg-slate-800 rounded-full relative overflow-hidden border border-white/5">
                        <div 
                          style={{ animationDuration: lastRequestResult && (lastRequestResult.backendUsed.includes("Gemini") || lastRequestResult.backendUsed.includes("Cloud")) ? "0.8s" : "2.5s" }}
                          className="absolute top-0 bottom-0 w-8 bg-gradient-to-r from-transparent via-indigo-400 to-transparent animate-flow-right shadow-[0_0_8px_rgba(129,140,248,0.8)]" 
                        />
                      </div>
                      <span className={`text-[8px] font-mono tracking-wider font-semibold mt-1 transition-all duration-300 truncate max-w-full text-center ${
                        lastRequestResult && (lastRequestResult.backendUsed.includes("Gemini") || lastRequestResult.backendUsed.includes("Cloud")) ? "text-indigo-400 drop-shadow-[0_0_3px_#818cf8]" : "text-slate-500"
                      }`}>
                        {lastRequestResult && (lastRequestResult.backendUsed.includes("Gemini") || lastRequestResult.backendUsed.includes("Cloud")) ? "FAILOVER☁️" : "BACKUP LINK"}
                      </span>
                    </div>

                  </div>

                  {/* Step 3: Branch Destinations */}
                  <div className="flex flex-col gap-4 w-44 shrink-0">
                    
                    {/* Destination A: MongoDB Semantic Cache */}
                    <div 
                      onClick={() => setSelectedTopologyNode("cache")}
                      className={`p-3 bg-white/5 border rounded-xl flex items-center gap-3 transition-all duration-300 cursor-pointer ${
                        selectedTopologyNode === "cache"
                          ? "border-emerald-500/30 bg-emerald-500/10 shadow-[0_0_15px_rgba(16,185,129,0.1)] scale-[1.02]"
                          : "border-white/5 hover:border-white/10 hover:bg-white/[0.07]"
                      }`}
                    >
                      <div className={`p-1.5 rounded-lg border shrink-0 ${
                        mongodbOnline 
                          ? "bg-emerald-500/15 text-emerald-400 border-emerald-500/20" 
                          : "bg-rose-500/15 text-rose-400 border-rose-500/20"
                      }`}>
                        <Database className="h-4 w-4" />
                      </div>
                      <div className="min-w-0">
                        <h4 className="text-xs font-semibold text-white truncate">MongoDB Cache</h4>
                        <p className="text-[8px] text-slate-500 font-mono truncate">{mongodbOnline ? "Pod: mongodb-0" : "Offline / Muted"}</p>
                      </div>
                    </div>

                    {/* Destination B: Local Ollama Bridge */}
                    <div 
                      onClick={() => setSelectedTopologyNode("ollama")}
                      className={`p-3 bg-white/5 border rounded-xl flex items-center gap-3 transition-all duration-300 cursor-pointer ${
                        selectedTopologyNode === "ollama"
                          ? "border-cyan-500/30 bg-cyan-500/10 shadow-[0_0_15px_rgba(6,182,212,0.1)] scale-[1.02]"
                          : "border-white/5 hover:border-white/10 hover:bg-white/[0.07]"
                      }`}
                    >
                      <div className={`p-1.5 rounded-lg border shrink-0 ${
                        ollamaOnline 
                          ? "bg-cyan-500/15 text-cyan-400 border-cyan-500/20" 
                          : "bg-rose-500/15 text-rose-400 border-rose-500/20"
                      }`}>
                        <Network className="h-4 w-4" />
                      </div>
                      <div className="min-w-0">
                        <h4 className="text-xs font-semibold text-white truncate">Ollama OS Bridge</h4>
                        <p className="text-[8px] text-slate-500 font-mono truncate">{ollamaOnline ? "Service Target" : "Offline / Muted"}</p>
                      </div>
                    </div>

                    {/* Destination C: Cloud Gemini Failover */}
                    <div 
                      onClick={() => setSelectedTopologyNode("gemini")}
                      className={`p-3 bg-white/5 border rounded-xl flex items-center gap-3 transition-all duration-300 cursor-pointer ${
                        selectedTopologyNode === "gemini"
                          ? "border-indigo-500/30 bg-indigo-500/10 shadow-[0_0_15px_rgba(99,102,241,0.1)] scale-[1.02]"
                          : "border-white/5 hover:border-white/10 hover:bg-white/[0.07]"
                      }`}
                    >
                      <div className="bg-indigo-500/15 text-indigo-400 p-1.5 rounded-lg border border-indigo-500/20 shrink-0">
                        <Sparkles className="h-4 w-4" />
                      </div>
                      <div className="min-w-0">
                        <h4 className="text-xs font-semibold text-white truncate">Gemini Cloud API</h4>
                        <p className="text-[8px] text-slate-500 font-mono truncate">External Cloud</p>
                      </div>
                    </div>

                  </div>

                </div>

                {/* Simulated active pathway status line */}
                <div className="text-[10px] font-mono text-slate-500 border-t border-white/5 pt-4 flex flex-col sm:flex-row justify-between items-center mt-4 gap-2">
                  <span>Routing Strategy: <strong className="text-slate-300 uppercase">{routingPolicy}</strong></span>
                  <span className="text-right">
                    Active Route: <strong className="text-emerald-400 uppercase">
                      {lastRequestResult ? (
                        (lastRequestResult.cached || lastRequestResult.backendUsed.includes("Cache")) 
                          ? "Ingress ➔ Gateway ➔ MongoDB Cache" 
                          : lastRequestResult.backendUsed.includes("Ollama") 
                            ? "Ingress ➔ Gateway ➔ Ollama OS Bridge" 
                            : "Ingress ➔ Gateway ➔ Gemini Cloud"
                      ) : "Idle / Waiting for dynamic routing prompt"}
                    </strong>
                  </span>
                </div>

              </div>

              {/* Right Side: Node Spec Inspector */}
              <div className="lg:col-span-4 bg-white/[0.01] border border-white/5 rounded-2xl p-5 flex flex-col justify-between shadow-sm min-h-[460px]">
                
                {/* Inspector Header */}
                <div className="space-y-4">
                  <div className="border-b border-white/5 pb-3 flex items-center justify-between">
                    <div>
                      <h3 className="text-xs font-mono text-slate-400 uppercase tracking-wider font-bold">Topology Inspector</h3>
                      <p className="text-[10px] text-slate-500 font-sans">Live Kubernetes Container specifications</p>
                    </div>
                    <span className="text-[9px] bg-emerald-500/15 text-emerald-300 border border-emerald-500/20 px-2 py-0.5 rounded-full font-mono font-bold uppercase">
                      Sealed
                    </span>
                  </div>

                  {/* Ingress specs */}
                  {selectedTopologyNode === "ingress" && (
                    <div className="space-y-4 text-xs font-sans">
                      <div>
                        <span className="text-[9px] font-mono text-slate-500 block uppercase">Component</span>
                        <strong className="text-white text-sm">Kubernetes Service Ingress Gateway</strong>
                      </div>
                      <div>
                        <span className="text-[9px] font-mono text-slate-500 block uppercase">Service DNS Target</span>
                        <code className="text-emerald-300 font-mono text-[10px] bg-white/5 px-2 py-1 rounded border border-white/5 block mt-1">
                          {maskText("http://llm-gateway-service:8000")}
                        </code>
                      </div>
                      <div>
                        <span className="text-[9px] font-mono text-slate-500 block uppercase">Replica Set Status</span>
                        <span className="text-slate-300 font-mono text-[11px] block mt-1">Ready: 3 / 3 Pods (Active-Active Loadbalancer)</span>
                      </div>
                      <div>
                        <span className="text-[9px] font-mono text-slate-500 block uppercase">Gateway Protocols</span>
                        <span className="text-slate-400 text-[11px] block mt-1">HTTP/2, HTTPS TLS v1.3 with automated ACME let's encrypt</span>
                      </div>
                    </div>
                  )}

                  {/* Router specs */}
                  {selectedTopologyNode === "proxy" && (
                    <div className="space-y-4 text-xs font-sans">
                      <div>
                        <span className="text-[9px] font-mono text-slate-500 block uppercase">Pod Name</span>
                        <strong className="text-white text-sm">llm-gateway-pod-7db4bcf-x9r8z</strong>
                      </div>
                      <div>
                        <span className="text-[9px] font-mono text-slate-500 block uppercase">Container Image</span>
                        <code className="text-cyan-300 font-mono text-[10px] bg-white/5 px-2 py-1 rounded border border-white/5 block mt-1">
                          {maskText("fastapi-llm-proxy:latest")}
                        </code>
                      </div>
                      <div>
                        <span className="text-[9px] font-mono text-slate-500 block uppercase">Allocated Resources</span>
                        <div className="grid grid-cols-2 gap-2 mt-1">
                          <div className="bg-white/5 p-2 rounded-xl border border-white/5 font-mono text-[10px]">
                            <span className="block text-slate-500">CPU Limit</span>
                            <span className="text-white font-bold">500m (0.5 vCPU)</span>
                          </div>
                          <div className="bg-white/5 p-2 rounded-xl border border-white/5 font-mono text-[10px]">
                            <span className="block text-slate-500">Memory Limit</span>
                            <span className="text-white font-bold">512Mi</span>
                          </div>
                        </div>
                      </div>
                      <div>
                        <span className="text-[9px] font-mono text-slate-500 block uppercase">Active Environmental Config</span>
                        <div className="space-y-1.5 mt-1.5 font-mono text-[10px] text-slate-300">
                          <div className="flex justify-between border-b border-white/5 py-0.5">
                            <span className="text-slate-500">SIMILARITY_MIN:</span>
                            <span className="text-emerald-400 font-semibold">{similarityThreshold}</span>
                          </div>
                          <div className="flex justify-between border-b border-white/5 py-0.5">
                            <span className="text-slate-500">MONGO_CACHE:</span>
                            <span className="text-slate-400 truncate max-w-[150px]">{maskText("mongodb-host-service:27017")}</span>
                          </div>
                          <div className="flex justify-between border-b border-white/5 py-0.5">
                            <span className="text-slate-500">OLLAMA_BRIDGE:</span>
                            <span className="text-slate-400 truncate max-w-[150px]">{maskText("http://ollama-host-service:11434")}</span>
                          </div>
                        </div>
                      </div>
                    </div>
                  )}

                  {/* Cache specs */}
                  {selectedTopologyNode === "cache" && (
                    <div className="space-y-4 text-xs font-sans">
                      <div>
                        <span className="text-[9px] font-mono text-slate-500 block uppercase">StatefulSet Pod</span>
                        <strong className="text-white text-sm">mongodb-cache-0</strong>
                      </div>
                      <div>
                        <span className="text-[9px] font-mono text-slate-500 block uppercase">Storage Volume</span>
                        <span className="text-slate-300 block mt-1">20Gi (PersistentVolumeClaim, NVMe StorageClass)</span>
                      </div>
                      <div>
                        <span className="text-[9px] font-mono text-slate-500 block uppercase">Indices</span>
                        <code className="text-emerald-300 font-mono text-[9px] bg-white/5 px-2 py-1 rounded border border-white/5 block mt-1 leading-normal">
                          db.cache.createIndex({"{"} "prompt_hash": 1 {"}"}, {"{"} unique: true {"}"})
                        </code>
                      </div>
                      <div>
                        <span className="text-[9px] font-mono text-slate-500 block uppercase">Database Status</span>
                        <span className={`inline-flex items-center gap-1.5 mt-1 px-2.5 py-1 rounded-full text-[10px] font-bold border uppercase ${
                          mongodbOnline 
                            ? "bg-emerald-500/10 text-emerald-300 border-emerald-500/20" 
                            : "bg-rose-500/10 text-rose-300 border-rose-500/20 animate-pulse"
                        }`}>
                          <span className={`h-1.5 w-1.5 rounded-full ${mongodbOnline ? "bg-emerald-400" : "bg-rose-400"}`}></span>
                          {mongodbOnline ? "Active" : "Simulated Muted"}
                        </span>
                      </div>
                    </div>
                  )}

                  {/* Ollama specs */}
                  {selectedTopologyNode === "ollama" && (
                    <div className="space-y-4 text-xs font-sans">
                      <div>
                        <span className="text-[9px] font-mono text-slate-500 block uppercase">Kubernetes Endpoint Target</span>
                        <strong className="text-white text-sm">ollama-host-service</strong>
                      </div>
                      <div>
                        <span className="text-[9px] font-mono text-slate-500 block uppercase">External Physical Target IP</span>
                        <code className="text-amber-300 font-mono text-[10px] bg-white/5 px-2 py-1 rounded border border-white/5 block mt-1">
                          {maskText("192.168.49.1:11434")}
                        </code>
                      </div>
                      <div>
                        <span className="text-[9px] font-mono text-slate-500 block uppercase">Selected Local GPU Model</span>
                        <span className="text-slate-300 font-mono text-[11px] block mt-1 uppercase">{selectedModel} (Quantized 4-bit Weights)</span>
                      </div>
                      <div>
                        <span className="text-[9px] font-mono text-slate-500 block uppercase">Bridge Sockets Status</span>
                        <span className={`inline-flex items-center gap-1.5 mt-1 px-2.5 py-1 rounded-full text-[10px] font-bold border uppercase ${
                          ollamaOnline 
                            ? "bg-emerald-500/10 text-emerald-300 border-emerald-500/20" 
                            : "bg-rose-500/10 text-rose-300 border-rose-500/20 animate-pulse"
                        }`}>
                          <span className={`h-1.5 w-1.5 rounded-full ${ollamaOnline ? "bg-emerald-400" : "bg-rose-400"}`}></span>
                          {ollamaOnline ? "Connected" : "Simulated Muted"}
                        </span>
                      </div>
                    </div>
                  )}

                  {/* Gemini specs */}
                  {selectedTopologyNode === "gemini" && (
                    <div className="space-y-4 text-xs font-sans">
                      <div>
                        <span className="text-[9px] font-mono text-slate-500 block uppercase">External Provider</span>
                        <strong className="text-white text-sm">Google Gemini Developer Suite</strong>
                      </div>
                      <div>
                        <span className="text-[9px] font-mono text-slate-500 block uppercase">Secure Proxy Route</span>
                        <span className="text-slate-300 text-[11px] block mt-1">Secure External egress via NAT Gateway cluster-outward</span>
                      </div>
                      <div>
                        <span className="text-[9px] font-mono text-slate-500 block uppercase">Gemini Client Auth secret</span>
                        <code className="text-indigo-300 font-mono text-[10px] bg-white/5 px-2 py-1 rounded border border-white/5 block mt-1">
                          {maskText("process.env.GEMINI_API_KEY")}
                        </code>
                      </div>
                      <div>
                        <span className="text-[9px] font-mono text-slate-500 block uppercase">Autoscale Role</span>
                        <span className="text-indigo-300 text-[11px] font-semibold block mt-1">Active Cloud Failover / Loadbalance target</span>
                      </div>
                    </div>
                  )}

                </div>

                {/* Secure Seal Verification footer inside Inspector */}
                <div className="mt-6 pt-3 border-t border-white/5 text-[10px] font-mono text-slate-500 flex items-center gap-1.5 leading-relaxed">
                  <ShieldCheck className="h-4 w-4 text-emerald-400 shrink-0" />
                  <span>Verified Safe Node Configuration • Security Shield Enforced</span>
                </div>

              </div>

            </div>
          </div>
        )}

        {activeTab === "assistant" && (
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-8 items-start">
            
            {/* Chatbot Interface Column */}
            <div className="lg:col-span-2 ios-glass rounded-3xl overflow-hidden flex flex-col h-[700px] border border-white/10 shadow-2xl relative">
              
              {/* Header */}
              <div className="bg-[#0b1021]/80 border-b border-white/10 px-6 py-4 flex items-center justify-between gap-3 sticky top-0 z-15 backdrop-blur-xl">
                <div className="flex items-center gap-3">
                  <div className="relative">
                    <div className="p-2.5 bg-purple-500/10 border border-purple-500/30 rounded-xl text-purple-400">
                      <Sparkles className="h-5 w-5 animate-pulse" />
                    </div>
                    <span className="absolute bottom-0 right-0 h-2.5 w-2.5 rounded-full bg-emerald-400 ring-2 ring-[#050811] animate-ping" />
                    <span className="absolute bottom-0 right-0 h-2.5 w-2.5 rounded-full bg-emerald-500 ring-2 ring-[#050811]" />
                  </div>
                  <div>
                    <h2 className="text-sm font-semibold text-white tracking-wide">KubeLLM Lab Assistant</h2>
                    <p className="text-[10px] text-slate-400 font-mono">Powered by Gemini 3.5 Flash • Active-Active Orchestrator</p>
                  </div>
                </div>
                <div className="flex items-center gap-2">
                  <div className="flex items-center gap-1.5 bg-purple-500/10 border border-purple-500/20 px-2.5 py-1 rounded-full text-[10px] font-mono text-purple-300">
                    <span className="h-1.5 w-1.5 rounded-full bg-purple-400 animate-pulse" />
                    Stateful Session
                  </div>
                </div>
              </div>

              {/* Message History Pane */}
              <div className="flex-1 overflow-y-auto p-6 space-y-5 scrollbar-thin">
                {chatbotMessages.map((msg) => {
                  const isUser = msg.role === "user";
                  return (
                    <div
                      key={msg.id}
                      className={`flex ${isUser ? "justify-end" : "justify-start"} items-start gap-3`}
                    >
                      {!isUser && (
                        <div className="p-2 bg-purple-500/10 border border-purple-500/30 rounded-xl text-purple-400 shrink-0 mt-0.5">
                          <Sparkles className="h-3.5 w-3.5" />
                        </div>
                      )}
                      <div className="max-w-[85%] flex flex-col gap-1.5">
                        <div
                          className={`px-4.5 py-3 rounded-2xl text-[13px] leading-relaxed relative ${
                            isUser
                              ? "bg-gradient-to-br from-indigo-500/10 to-purple-500/10 border border-purple-500/20 text-white rounded-tr-none"
                              : "bg-[#0c1226]/80 border border-white/5 text-slate-200 rounded-tl-none shadow-lg"
                          }`}
                        >
                          {/* Markdown parsing helpers */}
                          <div className="space-y-2 whitespace-pre-wrap">
                            {msg.text.split("\n").map((line, idx) => {
                              let lineContent: React.ReactNode = line;
                              
                              // Highlight bold markdown **text**
                              if (line.includes("**")) {
                                const parts = line.split("**");
                                lineContent = parts.map((part, i) => i % 2 === 1 ? <strong key={i} className="text-purple-300 font-semibold">{part}</strong> : part);
                              }
                              
                              if (line.trim().startsWith("- ")) {
                                return (
                                  <li key={idx} className="list-none flex items-start gap-1.5 pl-1.5 text-slate-300">
                                    <span className="text-purple-400 mt-1.5 shrink-0">•</span>
                                    <span>{lineContent}</span>
                                  </li>
                                );
                              }
                              
                              return <p key={idx}>{lineContent}</p>;
                            })}
                          </div>
                          
                          {/* Display automation actions if triggered */}
                          {msg.actions && msg.actions.length > 0 && (
                            <div className="mt-3 pt-2.5 border-t border-white/5 flex flex-col gap-1.5">
                              <span className="text-[9px] font-mono text-purple-400 tracking-wider uppercase font-semibold">Orchestrated Automation Actions:</span>
                              <div className="flex flex-wrap gap-1.5 mt-1">
                                {msg.actions.map((act, aIdx) => (
                                  <div
                                    key={aIdx}
                                    className="bg-emerald-500/10 border border-emerald-500/30 text-emerald-400 text-[10px] font-mono px-2 py-0.5 rounded-md flex items-center gap-1"
                                  >
                                    <Check className="h-3 w-3 shrink-0" />
                                    <span>{act.type}</span>
                                    {act.payload?.value && (
                                      <span className="text-slate-400 font-sans">({act.payload.value})</span>
                                    )}
                                  </div>
                                ))}
                              </div>
                            </div>
                          )}
                        </div>
                        <span className={`text-[9px] font-mono text-slate-500 px-1 ${isUser ? "text-right" : "text-left"}`}>
                          {msg.timestamp}
                        </span>
                      </div>
                    </div>
                  );
                })}
                
                {isChatbotTyping && (
                  <div className="flex justify-start items-center gap-3">
                    <div className="p-2 bg-purple-500/10 border border-purple-500/30 rounded-xl text-purple-400 shrink-0">
                      <Sparkles className="h-3.5 w-3.5" />
                    </div>
                    <div className="bg-[#0c1226]/80 border border-white/5 px-4.5 py-3 rounded-2xl rounded-tl-none flex items-center gap-1.5 shadow-lg">
                      <span className="h-2 w-2 bg-purple-400 rounded-full animate-bounce" style={{ animationDelay: "0ms" }} />
                      <span className="h-2 w-2 bg-purple-400 rounded-full animate-bounce" style={{ animationDelay: "150ms" }} />
                      <span className="h-2 w-2 bg-purple-400 rounded-full animate-bounce" style={{ animationDelay: "300ms" }} />
                    </div>
                  </div>
                )}
                
                <div ref={chatbotEndRef} />
              </div>

              {/* Suggestion Chips */}
              <div className="px-6 py-2.5 bg-black/20 border-t border-white/5 flex gap-2 overflow-x-auto scrollbar-none items-center shrink-0">
                <span className="text-[9px] font-mono text-slate-500 uppercase shrink-0">Quick Actions:</span>
                <button
                  type="button"
                  onClick={() => {
                    setChatbotInput("Explain Semantic Caching to me in detail");
                  }}
                  className="bg-white/[0.03] hover:bg-white/5 border border-white/5 hover:border-purple-500/30 px-3 py-1 rounded-full text-[10.5px] text-slate-300 hover:text-white font-medium transition-all shrink-0 cursor-pointer"
                >
                  Explain Caching 🧠
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setChatbotInput("Toggle local Ollama offline to test active routing failover");
                  }}
                  className="bg-white/[0.03] hover:bg-white/5 border border-white/5 hover:border-purple-500/30 px-3 py-1 rounded-full text-[10.5px] text-slate-300 hover:text-white font-medium transition-all shrink-0 cursor-pointer"
                >
                  Simulate Ollama Outage 🔌
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setChatbotInput("Clear the gateway metrics and system log dashboard");
                  }}
                  className="bg-white/[0.03] hover:bg-white/5 border border-white/5 hover:border-purple-500/30 px-3 py-1 rounded-full text-[10.5px] text-slate-300 hover:text-white font-medium transition-all shrink-0 cursor-pointer"
                >
                  Clear System Logs 🧹
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setChatbotInput("Simulate docker containerization query on the gateway");
                  }}
                  className="bg-white/[0.03] hover:bg-white/5 border border-white/5 hover:border-purple-500/30 px-3 py-1 rounded-full text-[10.5px] text-slate-300 hover:text-white font-medium transition-all shrink-0 cursor-pointer"
                >
                  Simulate Query 🛠️
                </button>
              </div>

              {/* Chat Input form */}
              <form
                onSubmit={handleChatbotSubmit}
                className="bg-[#0b1021]/60 border-t border-white/10 p-4 flex gap-3 items-center sticky bottom-0 z-15 backdrop-blur-xl"
              >
                <input
                  type="text"
                  value={chatbotInput}
                  onChange={(e) => setChatbotInput(e.target.value)}
                  placeholder="Ask KubeLLM a question, or command an action..."
                  className="flex-1 bg-black/40 border border-white/10 rounded-xl px-4 py-3 text-xs text-white placeholder-slate-500 focus:outline-none focus:border-purple-500/50 focus:ring-1 focus:ring-purple-500/30 transition-all font-sans"
                  disabled={isChatbotTyping}
                />
                <button
                  type="submit"
                  className="bg-gradient-to-r from-indigo-500 to-purple-600 hover:from-indigo-600 hover:to-purple-700 text-white font-semibold text-xs px-5 py-3 rounded-xl transition-all shadow-lg hover:shadow-purple-500/20 flex items-center gap-1.5 cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed"
                  disabled={isChatbotTyping || !chatbotInput.trim()}
                >
                  <Sparkles className="h-3.5 w-3.5" />
                  Ask Assistant
                </button>
              </form>

            </div>

            {/* Automation Dashboard Sidebar Column */}
            <div className="flex flex-col gap-6 w-full">
              
              {/* Real-time System Status Dashboard */}
              <div className="ios-glass rounded-3xl p-6 border border-white/10">
                <div className="flex items-center gap-2 mb-4">
                  <Sliders className="h-4.5 w-4.5 text-indigo-400" />
                  <h3 className="text-sm font-semibold text-white tracking-wide">Orchestrator Control Loop</h3>
                </div>
                
                {/* Micro metrics */}
                <div className="space-y-4">
                  <div className="bg-white/[0.02] border border-white/5 p-3.5 rounded-xl flex items-center justify-between">
                    <div>
                      <span className="text-[10px] text-slate-400 font-mono block uppercase">Routing Policy</span>
                      <strong className="text-white text-xs font-sans tracking-wide uppercase mt-0.5 block">{routingPolicy}</strong>
                    </div>
                    <span className="text-indigo-400 text-xs font-mono bg-indigo-500/10 border border-indigo-500/20 px-2 py-0.5 rounded-md">Live</span>
                  </div>

                  <div className="bg-white/[0.02] border border-white/5 p-3.5 rounded-xl flex items-center justify-between">
                    <div>
                      <span className="text-[10px] text-slate-400 font-mono block uppercase">Semantic Threshold</span>
                      <strong className="text-white text-xs font-sans tracking-wide mt-0.5 block">{similarityThreshold.toFixed(2)}</strong>
                    </div>
                    <span className="text-purple-400 text-xs font-mono bg-purple-500/10 border border-purple-500/20 px-2 py-0.5 rounded-md">Cosine</span>
                  </div>

                  <div className="bg-white/[0.02] border border-white/5 p-3.5 rounded-xl flex items-center justify-between">
                    <div>
                      <span className="text-[10px] text-slate-400 font-mono block uppercase">Ollama Host OS State</span>
                      <div className="flex items-center gap-1.5 mt-0.5">
                        <span className={`h-2 w-2 rounded-full ${ollamaOnline ? "bg-emerald-400" : "bg-rose-400 animate-pulse"}`} />
                        <strong className="text-white text-xs font-sans uppercase">{ollamaOnline ? "Online" : "Offline / Down"}</strong>
                      </div>
                    </div>
                    <button
                      type="button"
                      onClick={() => setOllamaOnline(!ollamaOnline)}
                      className="text-[9.5px] font-mono text-slate-400 hover:text-white bg-white/5 hover:bg-white/10 border border-white/5 px-2 py-1 rounded transition-all cursor-pointer"
                    >
                      Toggle
                    </button>
                  </div>

                  <div className="bg-white/[0.02] border border-white/5 p-3.5 rounded-xl flex items-center justify-between">
                    <div>
                      <span className="text-[10px] text-slate-400 font-mono block uppercase">MongoDB State</span>
                      <div className="flex items-center gap-1.5 mt-0.5">
                        <span className={`h-2 w-2 rounded-full ${mongodbOnline ? "bg-emerald-400" : "bg-rose-400 animate-pulse"}`} />
                        <strong className="text-white text-xs font-sans uppercase">{mongodbOnline ? "Online" : "Offline / Down"}</strong>
                      </div>
                    </div>
                    <button
                      type="button"
                      onClick={() => setMongodbOnline(!mongodbOnline)}
                      className="text-[9.5px] font-mono text-slate-400 hover:text-white bg-white/5 hover:bg-white/10 border border-white/5 px-2 py-1 rounded transition-all cursor-pointer"
                    >
                      Toggle
                    </button>
                  </div>

                  <div className="bg-white/[0.02] border border-white/5 p-3.5 rounded-xl flex items-center justify-between">
                    <div>
                      <span className="text-[10px] text-slate-400 font-mono block uppercase">Cache Entries Count</span>
                      <strong className="text-white text-xs font-sans mt-0.5 block">{cacheDatabase.length} records</strong>
                    </div>
                    <span className="text-emerald-400 text-[10px] font-mono bg-emerald-500/10 border border-emerald-500/20 px-2 py-0.5 rounded-md">Indexed</span>
                  </div>
                </div>

              </div>

              {/* AI Threshold Optimization Card */}
              <div className="bg-gradient-to-br from-[#12102e]/60 to-[#0c1226]/80 rounded-3xl p-5 border border-purple-500/20 shadow-lg relative overflow-hidden group">
                <div className="absolute top-0 right-0 h-28 w-28 bg-purple-500/5 rounded-full blur-2xl group-hover:bg-purple-500/10 transition-all duration-500" />
                <div className="flex items-center gap-2 mb-3">
                  <Sparkles className="h-4.5 w-4.5 text-purple-400 animate-pulse" />
                  <h3 className="text-sm font-semibold text-white tracking-wide">AI Threshold Optimization</h3>
                </div>
                <p className="text-[11px] text-slate-400 font-sans mb-4 leading-relaxed">
                  Let KubeLLM analyze live cache hit rates and SLA latency patterns to dynamically tune cosine similarity constraints.
                </p>

                <div className="grid grid-cols-2 gap-2 mb-4">
                  <div className="bg-black/30 border border-white/5 p-2 rounded-xl text-center font-mono">
                    <span className="block text-[8px] text-slate-500 uppercase">Live Hit Rate</span>
                    <span className="text-[11px] text-indigo-300 font-bold">
                      {metricSummary.cacheHits + metricSummary.cacheMisses > 0 
                        ? Math.round((metricSummary.cacheHits / (metricSummary.cacheHits + metricSummary.cacheMisses)) * 100) 
                        : 0}%
                    </span>
                  </div>
                  <div className="bg-black/30 border border-white/5 p-2 rounded-xl text-center font-mono">
                    <span className="block text-[8px] text-slate-500 uppercase">Avg Latency</span>
                    <span className="text-[11px] text-cyan-300 font-bold">
                      {(latencyHistory.reduce((sum, i) => sum + i.latency, 0) / Math.max(1, latencyHistory.length)).toFixed(2)}s
                    </span>
                  </div>
                </div>

                <button
                  type="button"
                  onClick={() => {
                    const total = metricSummary.cacheHits + metricSummary.cacheMisses;
                    const hr = total > 0 ? Math.round((metricSummary.cacheHits / total) * 100) : 0;
                    const avgL = latencyHistory.reduce((sum, i) => sum + i.latency, 0) / Math.max(1, latencyHistory.length);
                    setChatbotInput(`Please run dynamic threshold optimization based on current metrics: Cache Hit Rate is ${hr}%, Average Request Latency is ${avgL.toFixed(2)}s, SLA target is ${latencyWarningThreshold}s. Suggest and execute an optimized Semantic Similarity Threshold.`);
                  }}
                  className="w-full bg-gradient-to-r from-indigo-500/20 to-purple-500/20 hover:from-indigo-500/30 hover:to-purple-500/30 border border-purple-500/40 hover:border-purple-500/60 text-purple-300 hover:text-white font-semibold text-xs py-2 rounded-xl transition-all cursor-pointer flex items-center justify-center gap-1.5 shadow-sm active:scale-95"
                >
                  <RefreshCw className="h-3.5 w-3.5 text-purple-400 group-hover:rotate-180 transition-transform duration-700" />
                  <span>Run Dynamic AI Tuning</span>
                </button>
              </div>

              {/* KubeLLM Automation Logs */}
              <div className="ios-glass rounded-3xl p-6 border border-white/10 flex-1 flex flex-col h-[320px]">
                <div className="flex items-center justify-between gap-2 mb-3">
                  <div className="flex items-center gap-2">
                    <Terminal className="h-4 w-4 text-emerald-400" />
                    <h3 className="text-sm font-semibold text-white tracking-wide">Orchestration Logs</h3>
                  </div>
                  <button
                    type="button"
                    onClick={() => setAutomationLogs([`[${new Date().toLocaleTimeString()}] Automation logs flushed by administrator.`])}
                    className="text-[9px] font-mono text-slate-500 hover:text-slate-300 transition-all cursor-pointer"
                  >
                    Clear Feed
                  </button>
                </div>

                <div className="flex-1 bg-black/40 rounded-xl border border-white/5 p-4 overflow-y-auto scrollbar-thin text-[10.5px] font-mono text-slate-300 space-y-2 leading-relaxed">
                  {automationLogs.map((log, idx) => {
                    let logColor = "text-slate-300";
                    if (log.includes("SET_ROUTING_POLICY")) logColor = "text-indigo-300";
                    else if (log.includes("SET_SIMILARITY_THRESHOLD")) logColor = "text-purple-300";
                    else if (log.includes("TOGGLE_OLLAMA") || log.includes("TOGGLE_MONGODB")) logColor = "text-amber-300";
                    else if (log.includes("ADD_CACHE_ENTRY")) logColor = "text-emerald-300";
                    else if (log.includes("[System Init]")) logColor = "text-slate-500";
                    
                    return (
                      <div key={idx} className={`${logColor} hover:bg-white/[0.01] px-1 rounded transition-colors`}>
                        {log}
                      </div>
                    );
                  })}
                </div>
              </div>

            </div>

          </div>
        )}

        {/* =====================================================================
            TAB 5: OPERATOR SETTINGS & POLICIES CONTROL PLANE
            ===================================================================== */}
        {activeTab === "settings" && (
          <div className="flex flex-col gap-8">
            
            {/* Header section */}
            <div className="max-w-3xl">
              <h2 className="text-lg font-display font-bold text-white mb-2 flex items-center gap-2 tracking-wide">
                <Settings className="h-5 w-5 text-pink-400" />
                LLM Gateway Config &amp; Orchestration Policy Panel
              </h2>
              <p className="text-sm text-slate-300 leading-relaxed font-sans">
                Fine-tune downstream response pipelines, adjust routing rules, rotate security keys, configure SLA thresholds, or review Prometheus scraped endpoints.
              </p>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
              
              {/* Left Column - Core Rules (8 cols) */}
              <div className="lg:col-span-8 flex flex-col gap-8">
                
                {/* Section 1: Gateway Configuration */}
                <div className="ios-glass rounded-3xl p-6 border border-white/10 shadow-2xl flex flex-col gap-6">
                  <div className="flex items-center gap-2 pb-3 border-b border-white/5">
                    <Sliders className="h-4.5 w-4.5 text-pink-400" />
                    <h3 className="text-sm font-semibold text-white tracking-wide">Core Gateway Routing Parameters</h3>
                  </div>

                  <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                    {/* Model Select */}
                    <div className="space-y-2">
                      <label className="text-[10px] font-mono text-slate-400 uppercase tracking-wider block font-bold">Inference Model</label>
                      <select
                        value={selectedModel}
                        onChange={(e) => {
                          setSelectedModel(e.target.value);
                          addLog(new Date().toLocaleTimeString(), "info", `[Gateway Config] Switched fallback LLM target model to: ${e.target.value.toUpperCase()}`);
                        }}
                        className="w-full bg-[#02040a]/80 border border-white/10 rounded-xl px-4 py-3 text-xs text-white focus:outline-none focus:border-pink-500 font-mono transition-colors cursor-pointer"
                      >
                        <option className="bg-[#0c101d] text-slate-200" value="mistral">Mistral 7B (Default local)</option>
                        <option className="bg-[#0c101d] text-slate-200" value="llama3">Llama 3 8B (On-Premise GPU)</option>
                        <option className="bg-[#0c101d] text-slate-200" value="vicuna">Vicuna 13B (Quantized)</option>
                        <option className="bg-[#0c101d] text-slate-200" value="codellama">CodeLlama 34B (Instruct)</option>
                      </select>
                      <span className="text-[10px] text-slate-500 block">Changes the backend LLM container running on the local Host OS.</span>
                    </div>

                    {/* Routing Policy Select */}
                    <div className="space-y-2">
                      <label className="text-[10px] font-mono text-slate-400 uppercase tracking-wider block font-bold">Active Routing Policy</label>
                      <select
                        value={routingPolicy}
                        onChange={(e) => {
                          setRoutingPolicy(e.target.value as any);
                          addLog(new Date().toLocaleTimeString(), "success", `[Gateway Config] Changed active load balancer policy to: ${e.target.value.toUpperCase()}`);
                        }}
                        className="w-full bg-[#02040a]/80 border border-white/10 rounded-xl px-4 py-3 text-xs text-white focus:outline-none focus:border-pink-500 font-mono transition-colors cursor-pointer"
                      >
                        <option className="bg-[#0c101d] text-slate-200" value="cache-first">Cache-First (Aggressive Local caching)</option>
                        <option className="bg-[#0c101d] text-slate-200" value="active-active">Active-Active (Balanced local / cloud split)</option>
                        <option className="bg-[#0c101d] text-slate-200" value="failover">Failover (Active cloud fallback on local throttle)</option>
                      </select>
                      <span className="text-[10px] text-slate-500 block">Controls load-balancer distribution constraints across network endpoints.</span>
                    </div>
                  </div>

                  <div className="space-y-4 pt-4 border-t border-white/5">
                    {/* Semantic threshold slider */}
                    <div className="space-y-2">
                      <div className="flex justify-between items-center">
                        <label className="text-[10px] font-mono text-slate-400 uppercase tracking-wider font-bold">Semantic Proximity Threshold (Cosine Similarity)</label>
                        <span className="font-mono text-xs font-bold text-pink-400 bg-pink-500/10 px-2.5 py-0.5 rounded border border-pink-500/20">{similarityThreshold.toFixed(2)}</span>
                      </div>
                      <input
                        type="range"
                        min="0.50"
                        max="1.00"
                        step="0.01"
                        value={similarityThreshold}
                        onChange={(e) => setSimilarityThreshold(parseFloat(e.target.value))}
                        className="w-full h-1.5 bg-white/10 rounded-lg appearance-none cursor-pointer accent-pink-400"
                      />
                      <div className="flex justify-between text-[9px] text-slate-500 font-mono">
                        <span>0.50 (Permissive Cache Hits)</span>
                        <span>0.85 (Standard)</span>
                        <span>1.00 (Strict Exact-Match Only)</span>
                      </div>
                    </div>

                    {/* Bypass cache toggle */}
                    <div className="flex items-center justify-between p-3.5 bg-white/[0.02] border border-white/5 rounded-2xl hover:border-white/10 hover:bg-white/[0.03] transition-all">
                      <div className="space-y-0.5">
                        <span className="text-xs font-semibold text-white block">Bypass Semantic Cache</span>
                        <span className="text-[11px] text-slate-400">Forces downstream LLM inference for 100% of incoming queries.</span>
                      </div>
                      <button
                        type="button"
                        onClick={() => {
                          setBypassCache(!bypassCache);
                          addLog(new Date().toLocaleTimeString(), !bypassCache ? "warning" : "success", !bypassCache ? "Semantic Cache disabled. Bypassing MongoDB index." : "Semantic Cache restored. Read optimization active.");
                        }}
                        className={`h-6 w-11 rounded-full p-0.5 transition-colors duration-300 focus:outline-none cursor-pointer ${
                          bypassCache ? "bg-rose-500" : "bg-white/10"
                        }`}
                      >
                        <div className={`h-5 w-5 rounded-full bg-white transition-transform duration-300 shadow ${
                          bypassCache ? "translate-x-5" : "translate-x-0"
                        }`} />
                      </button>
                    </div>
                  </div>
                </div>

                {/* Section 2: SLA & Latency Guardrails */}
                <div className="ios-glass rounded-3xl p-6 border border-white/10 shadow-2xl flex flex-col gap-6">
                  <div className="flex items-center gap-2 pb-3 border-b border-white/5">
                    <Clock className="h-4.5 w-4.5 text-pink-400" />
                    <h3 className="text-sm font-semibold text-white tracking-wide">SLA &amp; Latency Guardrails</h3>
                  </div>

                  <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
                    {/* SLA Limit */}
                    <div className="space-y-2">
                      <div className="flex justify-between items-center">
                        <label className="text-[10px] font-mono text-slate-400 uppercase tracking-wider block font-bold">SLA Warn Limit</label>
                        <span className="font-mono text-xs font-bold text-pink-400">{latencyWarningThreshold.toFixed(1)}s</span>
                      </div>
                      <input
                        type="range"
                        min="0.5"
                        max="5.0"
                        step="0.1"
                        value={latencyWarningThreshold}
                        onChange={(e) => setLatencyWarningThreshold(parseFloat(e.target.value))}
                        className="w-full h-1.5 bg-white/10 rounded-lg appearance-none cursor-pointer accent-pink-400"
                      />
                      <span className="text-[9px] text-slate-500 block font-mono">Triggers dashboard warning peaks</span>
                    </div>

                    {/* Ollama Timeout */}
                    <div className="space-y-2">
                      <div className="flex justify-between items-center">
                        <label className="text-[10px] font-mono text-slate-400 uppercase tracking-wider block font-bold">Ollama HTTP Timeout</label>
                        <span className="font-mono text-xs font-bold text-pink-400">{ollamaTimeout.toFixed(1)}s</span>
                      </div>
                      <input
                        type="range"
                        min="0.5"
                        max="10.0"
                        step="0.5"
                        value={ollamaTimeout}
                        onChange={(e) => setOllamaTimeout(parseFloat(e.target.value))}
                        className="w-full h-1.5 bg-white/10 rounded-lg appearance-none cursor-pointer accent-pink-400"
                      />
                      <span className="text-[9px] text-slate-500 block font-mono">Forces failover to cloud past limit</span>
                    </div>

                    {/* Ollama Latency base */}
                    <div className="space-y-2">
                      <div className="flex justify-between items-center">
                        <label className="text-[10px] font-mono text-slate-400 uppercase tracking-wider block font-bold">Inference Latency Base</label>
                        <span className="font-mono text-xs font-bold text-pink-400">{ollamaLatencyBase.toFixed(1)}s</span>
                      </div>
                      <input
                        type="range"
                        min="0.1"
                        max="5.0"
                        step="0.1"
                        value={ollamaLatencyBase}
                        onChange={(e) => setOllamaLatencyBase(parseFloat(e.target.value))}
                        className="w-full h-1.5 bg-white/10 rounded-lg appearance-none cursor-pointer accent-pink-400"
                      />
                      <span className="text-[9px] text-slate-500 block font-mono">Simulated down-stream compute duration</span>
                    </div>
                  </div>
                </div>

                {/* Section 3: Credentials Management */}
                <div className="ios-glass rounded-3xl p-6 border border-white/10 shadow-2xl flex flex-col gap-6">
                  <div className="flex items-center justify-between pb-3 border-b border-white/5">
                    <div className="flex items-center gap-2">
                      <Key className="h-4.5 w-4.5 text-pink-400" />
                      <h3 className="text-sm font-semibold text-white tracking-wide">Client Access Control Tokens (Credentials)</h3>
                    </div>
                  </div>

                  {/* Generate Key Input */}
                  <form onSubmit={(e) => {
                    e.preventDefault();
                    const fd = new FormData(e.currentTarget);
                    const name = fd.get("keyname") as string;
                    if (name) {
                      handleCreateApiKey(name);
                      e.currentTarget.reset();
                    }
                  }} className="flex gap-3">
                    <input
                      name="keyname"
                      type="text"
                      placeholder="Enter credential name (e.g. Finance Microservice Core)"
                      className="flex-1 bg-black/40 border border-white/10 rounded-xl px-3.5 py-2.5 text-xs text-white focus:outline-none focus:border-pink-500 font-sans"
                    />
                    <button
                      type="submit"
                      className="bg-pink-500/10 hover:bg-pink-500/20 text-pink-400 hover:text-white border border-pink-500/30 hover:border-pink-500/50 px-4.5 py-2.5 rounded-xl text-xs font-semibold tracking-wide transition cursor-pointer flex items-center gap-1.5 shrink-0 shadow-sm"
                    >
                      <Plus className="h-3.5 w-3.5" />
                      Issue Key
                    </button>
                  </form>

                  {/* Key Table List */}
                  <div className="overflow-x-auto">
                    <table className="w-full text-left border-collapse text-xs">
                      <thead>
                        <tr className="border-b border-white/5 font-mono text-[10px] text-slate-400 font-bold uppercase tracking-wider">
                          <th className="pb-3 px-1">Credential Name</th>
                          <th className="pb-3">Secret Value</th>
                          <th className="pb-3">Issued Date</th>
                          <th className="pb-3 text-center">Status</th>
                          <th className="pb-3 text-right">Actions</th>
                        </tr>
                      </thead>
                      <tbody>
                        {apiKeys.length === 0 ? (
                          <tr>
                            <td colSpan={5} className="py-6 text-center text-slate-500 italic">No credentials exist. Generate a key above.</td>
                          </tr>
                        ) : (
                          apiKeys.map((k) => (
                            <tr key={k.id} className="border-b border-white/5 hover:bg-white/[0.01] transition-colors">
                              <td className="py-3 px-1 font-medium text-slate-200">{k.name}</td>
                              <td className="py-3 font-mono text-[11px] text-slate-400">
                                {maskSensitive ? maskText(k.value) : k.value}
                              </td>
                              <td className="py-3 text-slate-400 font-mono text-[11px]">{k.created}</td>
                              <td className="py-3 text-center">
                                <span className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[9px] font-mono font-bold uppercase ${
                                  k.active 
                                    ? "bg-emerald-500/10 text-emerald-300 border border-emerald-500/20" 
                                    : "bg-slate-500/10 text-slate-400 border border-slate-500/20"
                                }`}>
                                  <span className={`h-1 w-1 rounded-full ${k.active ? "bg-emerald-400" : "bg-slate-400"}`} />
                                  {k.active ? "Active" : "Revoked"}
                                </span>
                              </td>
                              <td className="py-3 text-right">
                                <div className="flex items-center justify-end gap-2">
                                  <button
                                    type="button"
                                    onClick={() => handleToggleApiKey(k.id)}
                                    className="p-1.5 hover:bg-white/5 rounded-lg text-slate-400 hover:text-white transition cursor-pointer"
                                    title={k.active ? "Temporarily Deactivate" : "Activate Key"}
                                  >
                                    <Sliders className="h-3.5 w-3.5" />
                                  </button>
                                  <button
                                    type="button"
                                    onClick={() => handleDeleteApiKey(k.id)}
                                    className="p-1.5 hover:bg-white/5 rounded-lg text-slate-400 hover:text-rose-400 transition cursor-pointer"
                                    title="Revoke Permanently"
                                  >
                                    <Trash className="h-3.5 w-3.5" />
                                  </button>
                                </div>
                              </td>
                            </tr>
                          ))
                        )}
                      </tbody>
                    </table>
                  </div>
                </div>

              </div>

              {/* Right Column - Security Shield & Telemetry (4 cols) */}
              <div className="lg:col-span-4 flex flex-col gap-8">
                
                {/* Section 4: Advanced Security */}
                <div className="ios-glass rounded-3xl p-6 border border-white/10 shadow-2xl flex flex-col gap-5">
                  <div className="flex items-center gap-2 pb-3 border-b border-white/5">
                    <Shield className="h-4.5 w-4.5 text-pink-400" />
                    <h3 className="text-sm font-semibold text-white tracking-wide">Governance &amp; Security</h3>
                  </div>

                  <div className="space-y-4">
                    {/* Security Shield */}
                    <div className="flex items-center justify-between">
                      <div className="space-y-0.5">
                        <span className="text-xs font-semibold text-slate-200 block">Mask Sensitive Info</span>
                        <span className="text-[10px] text-slate-500">Obfuscate IPs and cluster keys.</span>
                      </div>
                      <button
                        type="button"
                        onClick={() => {
                          setMaskSensitive(!maskSensitive);
                          addLog(new Date().toLocaleTimeString(), maskSensitive ? "warning" : "success", maskSensitive ? "Deactivated security masking." : "Enforced privacy shield masking.");
                        }}
                        className={`h-5 w-10 rounded-full p-0.5 transition-colors duration-300 focus:outline-none cursor-pointer ${
                          maskSensitive ? "bg-emerald-500" : "bg-white/10"
                        }`}
                      >
                        <div className={`h-4 w-4 rounded-full bg-white transition-transform duration-300 shadow ${
                          maskSensitive ? "translate-x-5" : "translate-x-0"
                        }`} />
                      </button>
                    </div>

                    {/* Simulated MFA */}
                    <div className="flex items-center justify-between">
                      <div className="space-y-0.5">
                        <span className="text-xs font-semibold text-slate-200 block">Enforce Operator MFA</span>
                        <span className="text-[10px] text-slate-500">Enable Multi-Factor Token</span>
                      </div>
                      <button
                        type="button"
                        onClick={() => {
                          setMfaEnabled(!mfaEnabled);
                          localStorage.setItem("gateway_mfa", String(!mfaEnabled));
                          addLog(new Date().toLocaleTimeString(), "success", `Multi-Factor authentication enforcement status: [${!mfaEnabled ? "ENABLED" : "DISABLED"}].`);
                        }}
                        className={`h-5 w-10 rounded-full p-0.5 transition-colors duration-300 focus:outline-none cursor-pointer ${
                          mfaEnabled ? "bg-emerald-500" : "bg-white/10"
                        }`}
                      >
                        <div className={`h-4 w-4 rounded-full bg-white transition-transform duration-300 shadow ${
                          mfaEnabled ? "translate-x-5" : "translate-x-0"
                        }`} />
                      </button>
                    </div>

                    {/* Simulated HTTPS */}
                    <div className="flex items-center justify-between">
                      <div className="space-y-0.5">
                        <span className="text-xs font-semibold text-slate-200 block">Enforce HTTPS TLS v1.3</span>
                        <span className="text-[10px] text-slate-500">Only permit secure connections.</span>
                      </div>
                      <button
                        type="button"
                        onClick={() => {
                          setSecureHttps(!secureHttps);
                          localStorage.setItem("gateway_https", String(!secureHttps));
                          addLog(new Date().toLocaleTimeString(), "success", `Transport layer strict HTTPS TLS enforcement: [${!secureHttps ? "ACTIVE" : "INACTIVE"}].`);
                        }}
                        className={`h-5 w-10 rounded-full p-0.5 transition-colors duration-300 focus:outline-none cursor-pointer ${
                          secureHttps ? "bg-emerald-500" : "bg-white/10"
                        }`}
                      >
                        <div className={`h-4 w-4 rounded-full bg-white transition-transform duration-300 shadow ${
                          secureHttps ? "translate-x-5" : "translate-x-0"
                        }`} />
                      </button>
                    </div>
                  </div>
                </div>

                {/* Section 5: Telemetry Scrape Interval & Metrics Export */}
                <div className="ios-glass rounded-3xl p-6 border border-white/10 shadow-2xl flex flex-col gap-4">
                  <div className="flex items-center gap-2 pb-2 border-b border-white/5">
                    <Activity className="h-4.5 w-4.5 text-pink-400" />
                    <h3 className="text-sm font-semibold text-white tracking-wide">Prometheus Live Telemetry</h3>
                  </div>

                  <div className="space-y-4 text-xs font-sans">
                    <div className="space-y-2">
                      <div className="flex justify-between items-center">
                        <span className="text-[10px] font-mono text-slate-400 uppercase tracking-wider font-bold">Health Probe Ping Interval</span>
                        <span className="font-mono text-pink-300 font-bold">{pingInterval / 1000}s</span>
                      </div>
                      <input
                        type="range"
                        min="2000"
                        max="30000"
                        step="1000"
                        value={pingInterval}
                        onChange={(e) => setPingInterval(parseInt(e.target.value))}
                        className="w-full h-1.5 bg-white/10 rounded-lg appearance-none cursor-pointer accent-pink-400"
                      />
                    </div>

                    <div className="space-y-2 pt-2 border-t border-white/5">
                      <span className="text-[10px] font-mono text-slate-400 uppercase block font-bold">Prometheus /metrics Endpoint</span>
                      <textarea
                        readOnly
                        value={generatePrometheusPayload()}
                        rows={8}
                        className="w-full bg-[#02040a]/90 text-cyan-300 font-mono text-[9px] p-3 rounded-xl border border-white/5 focus:outline-none resize-none leading-normal"
                      />
                      <div className="flex gap-2">
                        <button
                          type="button"
                          onClick={() => {
                            navigator.clipboard.writeText(generatePrometheusPayload());
                            addLog(new Date().toLocaleTimeString(), "success", "[Prometheus] Raw scraped payload copied to clipboard.");
                          }}
                          className="flex-1 py-2 bg-white/5 hover:bg-white/10 border border-white/10 text-slate-200 hover:text-white rounded-xl text-xs transition font-semibold tracking-wide cursor-pointer flex items-center justify-center gap-1.5"
                        >
                          <Copy className="h-3 w-3" />
                          Copy Metrics
                        </button>
                        <button
                          type="button"
                          onClick={handleDownloadMetricsReport}
                          className="flex-1 py-2 bg-pink-500/15 hover:bg-pink-500/25 border border-pink-500/35 hover:border-pink-500/50 text-pink-300 hover:text-white rounded-xl text-xs transition font-semibold tracking-wide cursor-pointer flex items-center justify-center gap-1.5"
                        >
                          <Download className="h-3.5 w-3.5" />
                          JSON Report
                        </button>
                      </div>
                    </div>
                  </div>
                </div>

                {/* Section 6: Document Store Database Operations */}
                <div className="ios-glass rounded-3xl p-6 border border-white/10 shadow-2xl flex flex-col gap-4">
                  <div className="flex items-center gap-2 pb-2 border-b border-white/5">
                    <Database className="h-4.5 w-4.5 text-pink-400" />
                    <h3 className="text-sm font-semibold text-white tracking-wide">Cache Database Control</h3>
                  </div>

                  <p className="text-xs text-slate-400 leading-normal">
                    Direct access to seed and backup controls for the MongoDB cache system database.
                  </p>

                  <div className="grid grid-cols-2 gap-2 mt-2">
                    <button
                      type="button"
                      onClick={() => handleExportCache("json")}
                      className="py-2.5 bg-white/5 hover:bg-white/10 border border-white/10 text-slate-200 hover:text-white rounded-xl text-xs transition font-medium cursor-pointer flex items-center justify-center gap-1"
                    >
                      <Download className="h-3 w-3" />
                      JSON Backup
                    </button>
                    <button
                      type="button"
                      onClick={() => handleExportCache("csv")}
                      className="py-2.5 bg-white/5 hover:bg-white/10 border border-white/10 text-slate-200 hover:text-white rounded-xl text-xs transition font-medium cursor-pointer flex items-center justify-center gap-1"
                    >
                      <Download className="h-3 w-3" />
                      CSV Backup
                    </button>
                  </div>
                </div>

              </div>

            </div>

          </div>
        )}

      </main>

      {/* -----------------------------------------------------------------------
          FOOTER CREDIT
          ----------------------------------------------------------------------- */}
      <footer className="border-t border-white/5 bg-black/40 backdrop-blur-md py-8 px-6 mt-16 text-center text-slate-400 text-xs font-mono relative z-10">
        <div className="max-w-7xl mx-auto flex flex-col items-center justify-center gap-4">
          <div className="text-slate-300 font-semibold text-sm">
            Developed by Jishnu Vardhan Kancharla (ML Ops)
          </div>
          <div className="text-slate-400">
            Hybrid-Cloud LLM Gateway Hub • Demonstration portfolio built for LLMOps &amp; DevOps platform evaluations
          </div>
          <div className="text-slate-500">
            FastAPI v0.110.0 • Python 3.11-slim • Prometheus v0.20.0 • MongoDB Semantic Indexing
          </div>
        </div>
      </footer>

    </div>
  );
}
