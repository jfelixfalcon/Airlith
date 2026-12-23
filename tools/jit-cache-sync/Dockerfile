# syntax=docker/dockerfile:1.7
FROM --platform=$BUILDPLATFORM golang:1.24-alpine AS builder
ARG TARGETOS=linux
ARG TARGETARCH
WORKDIR /src
COPY go.mod main.go ./
RUN CGO_ENABLED=0 GOOS=${TARGETOS} GOARCH=${TARGETARCH} \
    go build -trimpath -ldflags="-s -w" -o /out/jit-cache-sync .

FROM scratch
LABEL org.opencontainers.image.title="jit-cache-sync" \
      org.opencontainers.image.description="Zero-RWX Kubernetes OCI Registry JIT Kernel Cache Sync Sidecar" \
      org.opencontainers.image.source="https://github.com/jfelixfalcon/Airlith" \
      org.opencontainers.image.licenses="Apache-2.0"
COPY --from=builder /out/jit-cache-sync /jit-cache-sync
USER 65532:65532
HEALTHCHECK --interval=60s --timeout=5s --start-period=5s --retries=3 \
    CMD ["/jit-cache-sync", "detect"]
ENTRYPOINT ["/jit-cache-sync"]
