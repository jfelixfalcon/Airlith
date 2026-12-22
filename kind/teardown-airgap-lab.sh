#!/usr/bin/env bash
set -euo pipefail

CLUSTER_NAME="${CLUSTER_NAME:-airgap-llm-lab}"
kind delete cluster --name "${CLUSTER_NAME}" || true
docker rm -f connected-registry airgap-registry >/dev/null 2>&1 || true
echo "Tore down kind cluster '${CLUSTER_NAME}' and local registries."
