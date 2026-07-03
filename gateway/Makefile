# ============================================================================
# HYBRID-CLOUD LLM GATEWAY - MAKEFILE
# ============================================================================
# Purpose: Streamline development, containerization, local cluster deployment,
#          and validation of the LLM Gateway.
# ============================================================================

.PHONY: help install run-local docker-build docker-run k8s-apply k8s-delete test-ask test-metrics test-health test-ready

# Local configurations
IMAGE_NAME ?= llm-gateway
IMAGE_TAG ?= v1.0.0
LOCAL_PORT ?= 8000
HOST_IP_DETECTED := $(shell ip route get 1 2>/dev/null | awk '{print $$7; exit}' || echo "192.168.49.1")

help:
	@echo "======================================================================"
	@echo "             HYBRID-CLOUD LLM GATEWAY DEVELOPMENT ACTIONS             "
	@echo "======================================================================"
	@echo "Local Development:"
	@echo "  install        - Set up a python virtualenv and install dependencies"
	@echo "  run-local      - Run the FastAPI Gateway locally via Uvicorn"
	@echo ""
	@echo "Docker Containerization:"
	@echo "  docker-build   - Build the optimized multi-stage Docker image"
	@echo "  docker-run     - Run the Docker container locally on port $(LOCAL_PORT)"
	@echo ""
	@echo "Kubernetes (Minikube / Kind):"
	@echo "  k8s-apply      - Deploy ConfigMaps, Services, Endpoints, and Gateway Pods"
	@echo "  k8s-delete     - Remove all Gateway resources from the Kubernetes cluster"
	@echo ""
	@echo "Testing & Diagnostics (using curl):"
	@echo "  test-ask       - Submit a standard inference prompt request"
	@echo "  test-metrics   - Fetch real-time exported Prometheus metrics"
	@echo "  test-health    - Test container liveness probe endpoint"
	@echo "  test-ready     - Test container readiness probe endpoint"
	@echo "======================================================================"

install:
	python3 -m venv venv
	./venv/bin/pip install --upgrade pip
	./venv/bin/pip install -r requirements.txt
	@echo "Local virtual environment created. Run 'source venv/bin/activate' to use it."

run-local:
	@echo "Launching FastAPI server locally on port $(LOCAL_PORT)..."
	OLLAMA_URL="http://localhost:11434" MONGO_URI="mongodb://localhost:27017" \
	uvicorn main:app --host 0.0.0.0 --port $(LOCAL_PORT) --reload

docker-build:
	@echo "Building optimized multi-stage container image: $(IMAGE_NAME):$(IMAGE_TAG)..."
	docker build -t $(IMAGE_NAME):$(IMAGE_TAG) -f Dockerfile .

docker-run:
	@echo "Running container locally. Proxying to Ollama on detected host bridge: $(HOST_IP_DETECTED)..."
	docker run -it --rm \
		-p $(LOCAL_PORT):8000 \
		-e MONGO_URI="mongodb://host.docker.internal:27017" \
		-e OLLAMA_URL="http://host.docker.internal:11434" \
		--add-host=host.docker.internal:host-gateway \
		$(IMAGE_NAME):$(IMAGE_TAG)

k8s-apply:
	@echo "Updating host bridge IP in manifests (Detected: $(HOST_IP_DETECTED))..."
	# Replace default Minikube IP with host-detected IP dynamically if needed
	sed -i.bak 's/192.168.49.1/$(HOST_IP_DETECTED)/g' k8s-manifests.yaml && rm k8s-manifests.yaml.bak
	@echo "Applying Kubernetes manifests to active cluster..."
	kubectl apply -f k8s-manifests.yaml
	@echo "Waiting for pods to roll out..."
	kubectl rollout status deployment/llm-gateway

k8s-delete:
	@echo "Tearing down all Gateway Kubernetes resources..."
	kubectl delete -f k8s-manifests.yaml --ignore-not-found=true

test-ask:
	@echo "Sending test inference prompt to Gateway (/ask)..."
	curl -X POST "http://localhost:$(LOCAL_PORT)/ask" \
		-H "Content-Type: application/json" \
		-d '{"prompt": "Explain Kubernetes Services in two sentences.", "bypass_cache": false}' \
		| json_pp || curl -X POST "http://localhost:$(LOCAL_PORT)/ask" -H "Content-Type: application/json" -d '{"prompt": "Explain Kubernetes Services in two sentences.", "bypass_cache": false}'

test-metrics:
	@echo "Fetching live Prometheus metrics (/metrics)..."
	curl -s "http://localhost:$(LOCAL_PORT)/metrics" | grep -E "llm_request_latency|llm_gateway|promhttp"

test-health:
	@echo "Checking liveness endpoint (/health)..."
	curl -i "http://localhost:$(LOCAL_PORT)/health"

test-ready:
	@echo "Checking readiness endpoint (/ready)..."
	curl -i "http://localhost:$(LOCAL_PORT)/ready"
