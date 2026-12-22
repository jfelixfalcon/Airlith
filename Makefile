SHELL := /bin/bash
CONNECTED_REG ?= localhost:5001
AIRGAP_REG ?= localhost:5002
LEDGER ?= .lab-bundles/synced-digests.json

.PHONY: tools lint-chart lab-up lab-down build-edge build-vllm-jit build-tessera build-tessera-universal build-tessera-multiarch test-ci sync-demo audit

tools:
	mkdir -p bin
	cd tools/airgap-sync && CGO_ENABLED=0 go build -trimpath -ldflags="-s -w" -o ../../bin/airgap-sync .
	cd tools/jit-cache-sync && CGO_ENABLED=0 go build -trimpath -ldflags="-s -w" -o ../../bin/jit-cache-sync .

lint-chart:
	helm lint charts/universal-llm-serving
	helm template test-nvidia charts/universal-llm-serving -f charts/universal-llm-serving/values-nvidia-jit.yaml >/dev/null
	helm template test-spark charts/universal-llm-serving -f charts/universal-llm-serving/values-dgx-spark.yaml >/dev/null
	helm template test-amd charts/universal-llm-serving -f charts/universal-llm-serving/values-amd-rocm.yaml >/dev/null
	helm template test-intel charts/universal-llm-serving -f charts/universal-llm-serving/values-intel-xpu.yaml >/dev/null
	helm template test-edge charts/universal-llm-serving -f charts/universal-llm-serving/values-edge-native.yaml >/dev/null
	helm template test-tessera charts/universal-llm-serving -f charts/universal-llm-serving/values-tessera.yaml >/dev/null
	helm template test-tessera-amd charts/universal-llm-serving -f charts/universal-llm-serving/values-tessera-amd-intel.yaml >/dev/null
	helm template test-tessera-gemma4 charts/universal-llm-serving -f charts/universal-llm-serving/values-tessera-gemma4.yaml >/dev/null
	helm template test-tessera-prod charts/universal-llm-serving -f charts/universal-llm-serving/values-tessera.yaml \
	  --set pdb.enabled=true --set metrics.serviceMonitor.enabled=true --set autoscaling.enabled=true \
	  --set auth.apiKeySecretName=tessera-api --set security.signingKeySecretName=tessera-hmac \
	  --set security.hardenedContext=true >/dev/null

build-tessera:
	docker build -t $(CONNECTED_REG)/ai/tessera-zero-sdk:v0.6.0 -f tessera/runtime/Dockerfile tessera/runtime
	docker push $(CONNECTED_REG)/ai/tessera-zero-sdk:v0.6.0

build-tessera-universal:
	docker build -t $(CONNECTED_REG)/ai/tessera-zero-sdk:v0.6.0-universal -f tessera/runtime/Dockerfile.universal tessera/runtime
	docker push $(CONNECTED_REG)/ai/tessera-zero-sdk:v0.6.0-universal

build-tessera-multiarch:
	docker buildx build --platform linux/amd64,linux/arm64 \
	  -t $(CONNECTED_REG)/ai/tessera-zero-sdk:v0.6.0-universal \
	  -f tessera/runtime/Dockerfile.universal tessera/runtime --push

test-ci:
	python3 tools/audit/test_tessera_suite.py --base-url http://127.0.0.1:8090 --model gemma-4-e2b-it

lab-up:
	./kind/setup-airgap-lab.sh

lab-down:
	./kind/teardown-airgap-lab.sh

build-jit-cache-sync:
	docker build -t $(CONNECTED_REG)/ai/jit-cache-sync:v0.1.2 -f tools/jit-cache-sync/Dockerfile tools/jit-cache-sync
	docker push $(CONNECTED_REG)/ai/jit-cache-sync:v0.1.2

build-edge:
	docker build -t $(CONNECTED_REG)/ai/edge-llama-vulkan:v1 -f docker/edge-native/llama-vulkan.Dockerfile docker/edge-native
	docker build -t $(CONNECTED_REG)/ai/edge-llama-cuda-ptx:v1 -f docker/edge-native/llama-cuda-minimal.Dockerfile docker/edge-native
	docker push $(CONNECTED_REG)/ai/edge-llama-vulkan:v1
	docker push $(CONNECTED_REG)/ai/edge-llama-cuda-ptx:v1

build-vllm-jit:
	docker build -t $(CONNECTED_REG)/ai/base-nvidia-jit:cu13-torch2.14 -f docker/vllm-jit/base-nvidia-jit.Dockerfile docker/vllm-jit
	docker build --build-arg BASE_IMAGE=$(CONNECTED_REG)/ai/base-nvidia-jit:cu13-torch2.14 \
	  --build-arg RELEASE_TAG=r1 \
	  -t $(CONNECTED_REG)/ai/vllm-jit-nvidia:v0.35.0-r1 \
	  -f docker/vllm-jit/vllm-core.Dockerfile docker/vllm-jit
	docker push $(CONNECTED_REG)/ai/base-nvidia-jit:cu13-torch2.14
	docker push $(CONNECTED_REG)/ai/vllm-jit-nvidia:v0.35.0-r1
