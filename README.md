# 🚀 Hybrid-Cloud LLM Gateway with Semantic Cache & Observability

<div align="center">

[![Kubernetes](https://img.shields.io/badge/Kubernetes-v1.28%2B-blue?style=for-the-badge&logo=kubernetes&logoColor=white)](https://kubernetes.io)
[![FastAPI](https://img.shields.io/badge/FastAPI-v0.110-emerald?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![MongoDB](https://img.shields.io/badge/MongoDB-v6.0%2B-green?style=for-the-badge&logo=mongodb&logoColor=white)](https://www.mongodb.com)
[![Prometheus](https://img.shields.io/badge/Prometheus-Telemetry-orange?style=for-the-badge&logo=prometheus&logoColor=white)](https://prometheus.io)
[![Ollama](https://img.shields.io/badge/Ollama-Mistral-darkgrey?style=for-the-badge&logo=ollama&logoColor=white)](https://ollama.com)

<h4>
    <b>Designed & Developed by:</b> <br/>
    <b>Jishnu Vardhan Kancharla (ML Ops Engineer)</b>
</h4>

A production-ready, cloud-native **LLM Gateway proxy** built with **FastAPI**, **MongoDB Atlas (for vector similarity caching)**, and **Ollama (local Mistral/Nomic embeddings inference)**. Orchestrated using **Kubernetes** to bridge clusterized stateless container services with native GPU host resources.

</div>

---

## 💼 Architectural Problem & Business Value

Deploying Generative AI applications at enterprise scale introduces two primary infrastructure bottlenecks:
1. **Compounding API Costs**: Forwarding every incoming user question directly to OpenAI or Anthropic is financially unsustainable.
2. **Inference Latency Spikes**: Generating real-time responses from a large language model takes seconds, breaching SLA targets.

This project solves both issues using an **intelligent semantic cache proxy** and a **high-performance network bridge**:

*   **Sub-Millisecond Response Latency (Semantic Cache)**: Unlike standard Redis caches requiring an exact keyword match, this gateway converts prompts into high-dimensional vector embeddings (`nomic-embed-text`) and measures cosine proximity inside MongoDB. If a new prompt is semantically similar to an existing entry (e.g., *"What is Kubernetes?"* and *"Explain K8s to me"* with a similarity score `> 0.85`), the gateway instantly returns the stored response in **under 40ms**.
*   **Kubernetes-to-Host OS Network Bridging**: Out-of-the-box Kubernetes pods are isolated. This repository implements a selectorless `Service` paired with manual cluster `Endpoints` carrying the Host OS virtual network bridge IP. This safely routes inference traffic from stateless Docker pods inside the cluster directly to high-capacity local host GPU engines (`ollama` on port `11434`), combining cluster scalability with native host compute power.
*   **Enterprise-Grade Observability**: Exposes a standard Prometheus `/metrics` endpoint tracking active request counters, token bandwidth usage, cost savings, and response latency histograms for automated alerting.

---

## 🏗️ Core System Architecture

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

---

## 🔌 The Selectorless Kubernetes Bridge Manifest

To map the cluster services back to the host machine, the following manual configuration is used:

```yaml
apiVersion: v1
kind: Service
metadata:
  name: ollama-host-service
spec:
  ports:
    - protocol: TCP
      port: 11434
      targetPort: 11434

---
apiVersion: v1
kind: Endpoints
metadata:
  name: ollama-host-service
subsets:
  - addresses:
      - ip: 192.168.49.1  # Minikube / Docker virtual network bridge IP
    ports:
      - port: 11434
```

Inside your FastAPI application container, the service is resolved globally via:
`OLLAMA_URL = "http://ollama-host-service:11434"`

---

## 📊 Observability & Telemetry

The gateway exposes a custom Prometheus metrics scraping output at `/metrics`:

| Metric Name | Type | Labels | Description |
|---|---|---|---|
| `gateway_requests_total` | `Counter` | `status`, `policy` | Cumulative sum of incoming client inference queries. |
| `gateway_cache_hits_total` | `Counter` | `store` | Cumulative sum of semantic cache database lookup hits. |
| `gateway_cache_misses_total` | `Counter` | `reason` | Cumulative sum of semantic cache database lookup misses. |
| `gateway_cache_hit_ratio` | `Gauge` | None | Percentage of queries resolved instantly from memory. |
| `gateway_latency_seconds_average` | `Gauge` | None | Calculated average request duration across all endpoints. |
| `gateway_tokens_total` | `Counter` | `type` (`prompt`/`completion`) | Cumulative sum of processed language model tokens. |
| `gateway_savings_usd` | `Counter` | None | Cumulative budget savings. |

---

## 🛠️ Step-by-Step Local Deployment & Operation

All infrastructure operations are structured and simplified using the root `Makefile`.

### 1. Host Machine Prerequisites
Make sure Ollama is installed natively on your Host OS and the models are pulled:
```bash
# Pull the Mistral reasoning model
ollama pull mistral

# Pull the semantic text embedding model
ollama pull nomic-embed-text

# Verify Ollama is running locally
curl http://localhost:11434
```

### 2. Run Locally without Kubernetes
Build a Python virtual environment and launch FastAPI using the Makefile:
```bash
# Setup virtual environment and dependencies
make install

# Spin up FastAPI local server on port 8000
make run-local
```

### 3. Docker Containerization
To package the proxy service into an optimized lightweight container image:
```bash
make docker-build
```

### 4. Deploy to Kubernetes (Minikube / Kind)
Deploys the selectorless network bridge Service, custom Endpoints, and ConfigMaps:
```bash
# Apply all Kubernetes IaC manifests
make k8s-apply
```

---

## 💎 Developed by
*   **Jishnu Vardhan Kancharla** — *ML Ops & DevOps Platform Engineer*
*   **Email**: [jishnuvardhan558@gmail.com](mailto:jishnuvardhan558@gmail.com)
*   **Expertise**: LLMOps, High-Performance Generative AI Architectures, Kubernetes, Vector Databases, Platform Engineering, Prometheus Telemetry.
