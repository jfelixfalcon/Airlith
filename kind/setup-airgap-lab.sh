#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CLUSTER_NAME="${CLUSTER_NAME:-airgap-llm-lab}"
CONNECTED_REG_NAME="connected-registry"
CONNECTED_REG_PORT="5001"
AIRGAP_REG_NAME="airgap-registry"
AIRGAP_REG_PORT="5002"

MODELS_DIR="${ROOT_DIR}/.lab-models"
NVIDIA_LIBS_DIR="${ROOT_DIR}/.lab-nvidia-libs"
VULKAN_ICD_DIR="${ROOT_DIR}/.lab-vulkan-icd"
KIND_CFG="${ROOT_DIR}/.lab-kind-config.yaml"

mkdir -p "${MODELS_DIR}" "${NVIDIA_LIBS_DIR}" "${VULKAN_ICD_DIR}"

echo "=== 1. Starting Connected (Source) & Air-Gap (Target) Local OCI Registries ==="
start_registry() {
  local name="$1"
  local port="$2"
  if [ "$(docker inspect -f '{{.State.Running}}' "${name}" 2>/dev/null || true)" != "true" ]; then
    docker rm -f "${name}" >/dev/null 2>&1 || true
    docker run -d --restart=always \
      -p "127.0.0.1:${port}:5000" \
      --name "${name}" \
      registry:2 >/dev/null
    echo "Started ${name} on 127.0.0.1:${port}"
  else
    echo "${name} already running on 127.0.0.1:${port}"
  fi
}

start_registry "${CONNECTED_REG_NAME}" "${CONNECTED_REG_PORT}"
start_registry "${AIRGAP_REG_NAME}" "${AIRGAP_REG_PORT}"

echo "=== 2. Staging Isolated Host GPU Driver Libraries (No glibc Collision) ==="
rm -rf "${NVIDIA_LIBS_DIR:?}"/* "${VULKAN_ICD_DIR:?}"/*
HAS_NVIDIA=0
if [ -e /dev/nvidia0 ]; then
  HAS_NVIDIA=1
  for pat in \
    libcuda.so \
    libnvidia-ml.so \
    libnvidia-ptxjitcompiler.so \
    libnvidia-gpucomp.so \
    libnvidia-nvvm.so \
    libnvidia-cfg.so \
    libnvidia-glcore.so \
    libnvidia-glsi.so \
    libnvidia-tls.so \
    libGLX_nvidia.so; do
    for src in /usr/lib/${pat}* /usr/lib/x86_64-linux-gnu/${pat}*; do
      [ -e "${src}" ] || continue
      cp -a "${src}" "${NVIDIA_LIBS_DIR}/" 2>/dev/null || true
    done
  done
  # Stage nvidia-smi if present for accurate GPU SKU detection inside containers
  if command -v nvidia-smi >/dev/null 2>&1; then
    cp -L "$(command -v nvidia-smi)" "${NVIDIA_LIBS_DIR}/nvidia-smi" 2>/dev/null || true
  fi
  if [ -e "${NVIDIA_LIBS_DIR}/libGLX_nvidia.so.0" ]; then
    cat > "${VULKAN_ICD_DIR}/nvidia_icd.json" <<'EOF'
{
  "file_format_version": "1.0.1",
  "ICD": {
    "library_path": "/host-nvidia-libs/libGLX_nvidia.so.0",
    "api_version": "1.4.303"
  }
}
EOF
  fi
  echo "Staged $(ls -1 "${NVIDIA_LIBS_DIR}" | wc -l) NVIDIA driver entries into ${NVIDIA_LIBS_DIR}"
else
  echo "No /dev/nvidia0 found on host; creating CPU-only kind lab."
fi

echo "=== 3. Generating kind Config (${KIND_CFG}) ==="
cat > "${KIND_CFG}" <<EOF
kind: Cluster
apiVersion: kind.x-k8s.io/v1alpha4
containerdConfigPatches:
- |-
  [plugins."io.containerd.grpc.v1.cri".registry]
    config_path = "/etc/containerd/certs.d"
nodes:
- role: control-plane
  extraMounts:
  - hostPath: ${MODELS_DIR}
    containerPath: /models
    readOnly: true
EOF

if [ "${HAS_NVIDIA}" -eq 1 ]; then
  cat >> "${KIND_CFG}" <<EOF
  - hostPath: ${NVIDIA_LIBS_DIR}
    containerPath: /host-nvidia-libs
    readOnly: true
  - hostPath: ${VULKAN_ICD_DIR}
    containerPath: /host-vulkan-icd
    readOnly: true
  - hostPath: /dev/nvidia0
    containerPath: /dev/nvidia0
  - hostPath: /dev/nvidiactl
    containerPath: /dev/nvidiactl
  - hostPath: /dev/nvidia-uvm
    containerPath: /dev/nvidia-uvm
EOF
fi
if [ -d /dev/dri ]; then
  cat >> "${KIND_CFG}" <<EOF
  - hostPath: /dev/dri
    containerPath: /dev/dri
EOF
fi

echo "=== 4. Creating kind Cluster (${CLUSTER_NAME}) ==="
if kind get clusters | grep -qx "${CLUSTER_NAME}"; then
  echo "Cluster ${CLUSTER_NAME} already exists."
else
  kind create cluster --name "${CLUSTER_NAME}" --config "${KIND_CFG}" --wait 120s
fi

echo "=== 5. Connecting Air-Gap Registry to kind Network & Configuring containerd ==="
if [ "$(docker inspect -f='{{json .NetworkSettings.Networks.kind}}' "${AIRGAP_REG_NAME}")" = "null" ]; then
  docker network connect "kind" "${AIRGAP_REG_NAME}"
fi

for node in $(kind get nodes --name "${CLUSTER_NAME}"); do
  for host_entry in "airgap-registry:5000" "localhost:${AIRGAP_REG_PORT}"; do
    docker exec "${node}" mkdir -p "/etc/containerd/certs.d/${host_entry}"
    cat <<EOF | docker exec -i "${node}" cp /dev/stdin "/etc/containerd/certs.d/${host_entry}/hosts.toml"
server = "http://${AIRGAP_REG_NAME}:5000"

[host."http://${AIRGAP_REG_NAME}:5000"]
  capabilities = ["pull", "resolve"]
  skip_verify = true
EOF
  done
done

# Document local registry per KEP-1755
kubectl --context "kind-${CLUSTER_NAME}" apply -f - <<EOF
apiVersion: v1
kind: ConfigMap
metadata:
  name: local-registry-hosting
  namespace: kube-public
data:
  localRegistryHosting.v1: |
    host: "localhost:${AIRGAP_REG_PORT}"
    hostFromClusterNetwork: "${AIRGAP_REG_NAME}:5000"
    help: "https://kind.sigs.k8s.io/docs/user/local-registry/"
EOF

kubectl --context "kind-${CLUSTER_NAME}" get nodes -o wide
echo "=== Air-Gap Lab Ready ==="
echo "  Connected Build Registry: http://localhost:${CONNECTED_REG_PORT}"
echo "  Air-Gap Target Registry:  http://localhost:${AIRGAP_REG_PORT} (in-cluster: http://${AIRGAP_REG_NAME}:5000)"
echo "  kubectl context:          kind-${CLUSTER_NAME}"
