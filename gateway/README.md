# 🚀 Hybrid-Cloud LLM Gateway with Semantic Cache & Observability

A production-grade, secure, and resilient **LLM Gateway** built with **FastAPI**, **MongoDB** (for Semantic caching), and **Ollama** (for local Mistral inference). Designed to be containerized and run on a local Kubernetes cluster (**Minikube** or **Kind**), this gateway demonstrates advanced cloud-native LLMOps principles by bridging clusterized container applications with state and compute resources running natively on your **Host OS**.

---

## 💼 Business Value: Why Build an LLM Gateway?

For modern enterprises adopting Generative AI, deploying a centralized LLM Gateway is a critical architectural requirement. This gateway acts as an **intelligent proxy** providing three key business virtues:

1. **Massive Cost Savings & Latency Reduction (Semantic Cache)**
   - **Cost Efficiency**: Querying commercial APIs (OpenAI, Anthropic) or spinning up cloud-GPU clusters is expensive. Our gateway checks a fast local cache first.
   - **Semantic Search**: Unlike standard Redis key-value caches that require exact string matches, this gateway leverages **vector embeddings** in MongoDB to detect semantically identical questions (e.g., *"What is K8s?"* vs. *"Explain Kubernetes to me"*).
   - **Performance**: High-fidelity caching slashes response latencies from seconds (inference model generation) to **milliseconds** (cache hit), while protecting the LLM backend from query flooding.

2. **Enterprise-Grade Observability (Prometheus Metrics)**
   - Tracks custom LLM metrics: `llm_request_latency_seconds` (SLA adherence), `llm_gateway_cache_hits_total` (calculates ROI on cache savings), and `llm_gateway_tokens_total` (monitors token consumption for budgeting and rate-limiting).

3. **Privacy-First Hybrid-Cloud Scalability**
   - Combines local, private LLM computation (Host OS via Ollama) with highly scalable stateless application proxy containers managed by Kubernetes. No sensitive customer data ever leaves the secure perimeter.

---

## 🏗️ Architecture & Component Design

```
                     +---------------------------------------+
                     |                HOST OS                |
                     |  +---------------------------------+  |
                     |  |  Ollama (Inference Engine)      |  |
                     |  |  Port 11434 (Mistral / Embed)   |  |
                     |  +----------------+----------------+  |
                     |                   ^                   |
                     |                   | (Host Bridge)     |
                     |                   v                   |
                     |  +----------------+----------------+  |
                     |  |  MongoDB (Semantic State Store) |  |
                     |  |  Port 27017                     |  |
                     |  +----------------+----------------+  |
                     +-------------------|-------------------+
                                         |
                       ==================|==================
                       ||                v                ||
                       ||  +-------------+-------------+  ||
                       ||  |    Kubernetes Service     |  ||
                       ||  |    & Endpoints Proxy      |  ||
                       ||  +-------------+-------------+  ||
                       ||                ^                ||
                       ||                |                ||
                       ||  +-------------+-------------+  ||
                       ||  |   FastAPI LLM Gateway     |  ||
                       ||  |   (Stateless Pods x3)     |  ||
                       ||  +-------------+-------------+  ||
                       ||                ^                ||
                       ||                |                ||
                       ||  +-------------+-------------+  ||
                       ||  |    Prometheus Scraper     |  ||
                       ||  |    (custom metrics)       |  ||
                       ||  +---------------------------+  ||
                       ||       KUBERNETES CLUSTER        ||
                       =====================================
```

### Technical Specs
* **Frontend Proxy:** FastAPI running Uvicorn with ASGI metrics.
* **Inference Engine:** Ollama running the **Mistral** model on the Host OS.
* **Embedding Model:** Nomic-Embed-Text running on Ollama for real-time vector representation of prompts.
* **Caching Database:** MongoDB. If a prompt's cosine vector similarity exceeds `0.85` of a cached item, the stored response is returned instantly.

---

## 🔌 The Technical Challenge: Kubernetes-to-Host Networking

Inside a Kubernetes cluster, `localhost` refers to the isolated container pod. To let a pod communicate with Ollama (`localhost:11434`) and MongoDB (`localhost:27017`) running on your physical **Host OS**, we must bridge the network namespace.

This project implements the **selectorless Kubernetes Service + custom Endpoints** pattern, which is the most robust and production-grade approach:

### How it works:
1. **The Service**: We define a standard Kubernetes service `ollama-host-service` without selectors (so Kubernetes doesn't look for internal pods).
2. **The Endpoints**: We deploy a manual `Endpoints` object of the exact same name, carrying the **virtual network bridge IP of the host machine** (usually `192.168.49.1` for Minikube running on Docker, or `10.0.2.2` inside VirtualBox).
3. **Internal Routing**: Inside the FastAPI pod, we connect using:
   - `OLLAMA_URL = http://ollama-host-service:11434`
   - `MONGO_URI = mongodb://mongodb-host-service:27017`
   Kubernetes DNS automatically translates these requests into direct routes to your physical machine's ports!

---

## 🛠️ Quick Start & Operation

All setup operations are automated using the included `Makefile`.

### 1. Prerequisites (Host OS)
Ensure Ollama and MongoDB are running locally on your machine and bound to `0.0.0.0` or your bridge IP (not just `127.0.0.1` so Kubernetes can reach them):
```bash
# Verify Ollama is responsive
curl http://localhost:11434

# Ensure Mistral and Nomic embedding models are pulled
ollama pull mistral
ollama pull nomic-embed-text
```

### 2. Local Python Development (No Kubernetes)
To test the gateway locally:
```bash
# Install virtualenv and packages
make install

# Start the local FastAPI gateway
make run-local
```

### 3. Containerization
Build the optimized multi-stage secure Docker image (~120MB):
```bash
make docker-build
```

### 4. Deploy to Kubernetes (Minikube / Kind)
Deploy all IaC manifests:
```bash
# Deploys ConfigMaps, Secrets, Services, Endpoints, and rolling-updated Pods.
# Automatically detects your Host bridge IP and binds the Endpoints to it!
make k8s-apply
```

---

## 📊 Observability Metrics & Scraping

The LLM Gateway exposes a Prometheus-compliant metrics endpoint at `/metrics`. 

### Key Custom Metrics Exposed:
| Metric Name | Type | Labels | Description |
|---|---|---|---|
| `llm_request_latency_seconds` | `Histogram` | `model`, `status` | Records Ollama model response time to optimize SLA targets. |
| `llm_gateway_cache_hits_total` | `Counter` | `outcome` (`hit`/`miss`) | Calculates the semantic cache savings ROI. |
| `llm_gateway_tokens_total` | `Counter` | `model`, `token_type` | Tracks exact token counts for financial analytics. |

### Prometheus Auto-Discovery:
We annotated our Kubernetes deployment pods with:
```yaml
annotations:
  prometheus.io/scrape: "true"
  prometheus.io/port: "8000"
  prometheus.io/path: "/metrics"
```
Prometheus will automatically detect and scrape these pods inside your cluster using the relabel rules provided in `prometheus-config.yaml`.

---

## 🧪 Verification & Diagnostics

Use the Makefile commands to query your cluster:
```bash
# Submit a prompt request
make test-ask

# Query Prometheus metrics output
make test-metrics

# Check liveness (Liveness Probe)
make test-health

# Check readiness (Readiness Probe)
make test-ready
```
