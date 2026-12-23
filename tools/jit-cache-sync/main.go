package main

import (
	"archive/tar"
	"bytes"
	"compress/gzip"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"regexp"
	"runtime"
	"strings"
	"syscall"
	"time"
)

const (
	ociManifestMediaType = "application/vnd.oci.image.manifest.v1+json"
	ociEmptyConfigType   = "application/vnd.oci.empty.v1+json"
	jitCacheLayerType    = "application/vnd.airgap-llm.jit-cache.v1.tar+gzip"
	maxManifestBytes     = int64(4 << 20)   // 4 MiB max OCI manifest JSON
	maxCacheFileBytes    = int64(512 << 20) // 512 MiB max per extracted JIT cache file
	maxCacheTotalBytes   = int64(4 << 30)   // 4 GiB max total extracted JIT cache archive
)

type Descriptor struct {
	MediaType string `json:"mediaType"`
	Digest    string `json:"digest"`
	Size      int64  `json:"size"`
}

type OCIManifest struct {
	SchemaVersion int               `json:"schemaVersion"`
	MediaType     string            `json:"mediaType"`
	Config        Descriptor        `json:"config"`
	Layers        []Descriptor      `json:"layers"`
	Annotations   map[string]string `json:"annotations,omitempty"`
}

var (
	sanitizeRe     = regexp.MustCompile(`[^a-zA-Z0-9._-]+`)
	sha256DigestRe = regexp.MustCompile(`^sha256:[0-9a-f]{64}$`)
	validRepoRe    = regexp.MustCompile(`^[a-zA-Z0-9][a-zA-Z0-9._/-]{0,254}$`)
)

func validateDigest(d string) error {
	if !sha256DigestRe.MatchString(d) {
		return fmt.Errorf("invalid sha256 digest %q", d)
	}
	return nil
}

func validateRepo(repo string) error {
	if !validRepoRe.MatchString(repo) || strings.Contains(repo, "..") {
		return fmt.Errorf("invalid repository name %q", repo)
	}
	return nil
}

func validateHTTPURL(raw string) error {
	u, err := url.Parse(raw)
	if err != nil {
		return fmt.Errorf("invalid URL %q: %w", raw, err)
	}
	if (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" {
		return fmt.Errorf("URL %q must use http or https with a non-empty host", raw)
	}
	return nil
}

func safeJoin(baseDir, relPath string) (string, error) {
	if relPath == "" || strings.ContainsRune(relPath, 0) {
		return "", fmt.Errorf("invalid empty or NUL path %q", relPath)
	}
	if filepath.IsAbs(relPath) || strings.HasPrefix(relPath, "/") || strings.HasPrefix(relPath, `\`) {
		return "", fmt.Errorf("absolute path not allowed: %q", relPath)
	}
	absBase, err := filepath.Abs(baseDir)
	if err != nil {
		return "", err
	}
	absTarget, err := filepath.Abs(filepath.Join(absBase, relPath))
	if err != nil {
		return "", err
	}
	prefix := absBase + string(os.PathSeparator)
	if absTarget != absBase && !strings.HasPrefix(absTarget, prefix) {
		return "", fmt.Errorf("path escapes destination directory: %q", relPath)
	}
	return absTarget, nil
}

func shortDigest(d string) string {
	if len(d) > 19 {
		return d[:19]
	}
	return d
}

func sanitizeTagPart(s string) string {
	s = strings.ToLower(strings.TrimSpace(s))
	s = sanitizeRe.ReplaceAllString(s, "-")
	s = strings.Trim(s, "-._")
	if s == "" {
		return "unknown"
	}
	if len(s) > 48 {
		return s[:48]
	}
	return s
}

func detectHardwareSignature() string {
	if override := os.Getenv("JIT_GPU_SKU"); override != "" {
		return sanitizeTagPart(override)
	}
	arch := runtime.GOARCH

	// 1. Check NVIDIA
	if out, err := exec.Command("nvidia-smi", "--query-gpu=compute_cap,driver_version", "--format=csv,noheader").Output(); err == nil {
		line := strings.TrimSpace(strings.Split(string(out), "\n")[0])
		parts := strings.Split(line, ",")
		if len(parts) >= 2 {
			cc := strings.ReplaceAll(strings.TrimSpace(parts[0]), ".", "")
			drv := strings.Split(strings.TrimSpace(parts[1]), ".")[0]
			return sanitizeTagPart(fmt.Sprintf("nvidia-%s-sm%s-drv%s", arch, cc, drv))
		}
	}
	if _, err := os.Stat("/dev/nvidia0"); err == nil {
		if matches, _ := filepath.Glob("/proc/driver/nvidia/gpus/*/information"); len(matches) > 0 {
			if raw, err := os.ReadFile(matches[0]); err == nil {
				for _, line := range strings.Split(string(raw), "\n") {
					if strings.HasPrefix(line, "Model:") {
						model := strings.TrimSpace(strings.TrimPrefix(line, "Model:"))
						return sanitizeTagPart(fmt.Sprintf("nvidia-%s-%s", arch, model))
					}
				}
			}
		}
		return sanitizeTagPart(fmt.Sprintf("nvidia-%s-generic", arch))
	}

	// 2. Check AMD ROCm
	if _, err := os.Stat("/dev/kfd"); err == nil {
		if matches, _ := filepath.Glob("/sys/class/kfd/kfd/topology/nodes/*/properties"); len(matches) > 0 {
			for _, m := range matches {
				if raw, err := os.ReadFile(m); err == nil {
					for _, line := range strings.Split(string(raw), "\n") {
						if strings.HasPrefix(line, "gfx_target_version ") {
							val := strings.TrimSpace(strings.TrimPrefix(line, "gfx_target_version "))
							if val != "0" && val != "" {
								return sanitizeTagPart(fmt.Sprintf("amd-%s-gfx%s", arch, val))
							}
						}
					}
				}
			}
		}
		return sanitizeTagPart(fmt.Sprintf("amd-%s-rocm", arch))
	}

	// 3. Check Intel / DRI Vulkan
	if matches, _ := filepath.Glob("/dev/dri/renderD*"); len(matches) > 0 {
		return sanitizeTagPart(fmt.Sprintf("dri-%s-vulkan", arch))
	}

	// 4. Fallback CPU
	return sanitizeTagPart(fmt.Sprintf("cpu-%s", arch))
}

func resolveURL(base, loc string) (string, error) {
	b, err := url.Parse(base)
	if err != nil {
		return "", err
	}
	if (b.Scheme != "http" && b.Scheme != "https") || b.Host == "" {
		return "", fmt.Errorf("invalid registry base URL %q", base)
	}
	r, err := url.Parse(loc)
	if err != nil {
		return "", err
	}
	resolved := b.ResolveReference(r)
	if resolved.Scheme != "http" && resolved.Scheme != "https" {
		return "", fmt.Errorf("unsupported upload location scheme %q", resolved.Scheme)
	}
	if !strings.EqualFold(resolved.Host, b.Host) {
		return "", fmt.Errorf("upload location host %q does not match registry host %q", resolved.Host, b.Host)
	}
	return resolved.String(), nil
}

func uploadBlob(client *http.Client, baseURL, repo, digest string, data []byte) error {
	if err := validateRepo(repo); err != nil {
		return err
	}
	if err := validateDigest(digest); err != nil {
		return err
	}
	headURL := fmt.Sprintf("%s/v2/%s/blobs/%s", baseURL, repo, digest)
	req, err := http.NewRequest("HEAD", headURL, nil)
	if err != nil {
		return err
	}
	if resp, err := client.Do(req); err == nil {
		resp.Body.Close()
		if resp.StatusCode == http.StatusOK {
			return nil
		}
	}

	initURL := fmt.Sprintf("%s/v2/%s/blobs/uploads/", baseURL, repo)
	postReq, err := http.NewRequest("POST", initURL, nil)
	if err != nil {
		return err
	}
	resp, err := client.Do(postReq)
	if err != nil {
		return err
	}
	loc := resp.Header.Get("Location")
	resp.Body.Close()
	if resp.StatusCode != http.StatusAccepted || loc == "" {
		return fmt.Errorf("upload init failed (%d) loc=%q", resp.StatusCode, loc)
	}
	u, err := resolveURL(baseURL, loc)
	if err != nil {
		return err
	}
	sep := "?"
	if strings.Contains(u, "?") {
		sep = "&"
	}
	putURL := fmt.Sprintf("%s%sdigest=%s", u, sep, url.QueryEscape(digest))
	putReq, err := http.NewRequest("PUT", putURL, bytes.NewReader(data))
	if err != nil {
		return err
	}
	putReq.ContentLength = int64(len(data))
	putReq.Header.Set("Content-Type", "application/octet-stream")
	putResp, err := client.Do(putReq)
	if err != nil {
		return err
	}
	defer putResp.Body.Close()
	if putResp.StatusCode != http.StatusCreated && putResp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(io.LimitReader(putResp.Body, 2048))
		return fmt.Errorf("blob PUT failed (%d): %s", putResp.StatusCode, strings.TrimSpace(string(body)))
	}
	return nil
}

func sha256Digest(b []byte) string {
	s := sha256.Sum256(b)
	return "sha256:" + hex.EncodeToString(s[:])
}

func packDirTarGz(dir string) ([]byte, int, error) {
	var buf bytes.Buffer
	gzw := gzip.NewWriter(&buf)
	tw := tar.NewWriter(gzw)
	count := 0

	err := filepath.Walk(dir, func(path string, info os.FileInfo, err error) error {
		if err != nil || path == dir {
			return err
		}
		rel, err := filepath.Rel(dir, path)
		if err != nil {
			return err
		}
		if rel == ".jit-cache-key" || strings.HasPrefix(rel, "lost+found") {
			if info.IsDir() {
				return filepath.SkipDir
			}
			return nil
		}
		// Keep large node-local quantized weight caches (.tq4) and in-progress temp files (.tmp)
		// on the local RWO PVC instead of packing them into the lightweight OCI JIT kernel cache.
		if !info.IsDir() && (strings.HasSuffix(rel, ".tq4") || strings.HasSuffix(rel, ".tmp")) {
			return nil
		}
		if info.Mode()&os.ModeSymlink != 0 {
			return nil
		}
		hdr, err := tar.FileInfoHeader(info, "")
		if err != nil {
			return err
		}
		hdr.Name = filepath.ToSlash(rel)
		if err := tw.WriteHeader(hdr); err != nil {
			return err
		}
		if info.IsDir() {
			return nil
		}
		f, err := os.Open(path)
		if err != nil {
			return err
		}
		_, copyErr := io.Copy(tw, f)
		f.Close()
		if copyErr != nil {
			return copyErr
		}
		count++
		return nil
	})
	if err != nil {
		return nil, 0, err
	}
	if err := tw.Close(); err != nil {
		return nil, 0, err
	}
	if err := gzw.Close(); err != nil {
		return nil, 0, err
	}
	return buf.Bytes(), count, nil
}

func extractTarGz(r io.Reader, dstDir string) (int, error) {
	absBase, err := filepath.Abs(dstDir)
	if err != nil {
		return 0, err
	}
	if err := os.MkdirAll(absBase, 0o755); err != nil {
		return 0, err
	}
	gzr, err := gzip.NewReader(r)
	if err != nil {
		return 0, err
	}
	defer gzr.Close()
	tr := tar.NewReader(gzr)
	count := 0
	var totalBytes int64
	for {
		hdr, err := tr.Next()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return count, err
		}
		target, err := safeJoin(absBase, hdr.Name)
		if err != nil {
			return count, err
		}
		if target == absBase {
			continue
		}
		switch hdr.Typeflag {
		case tar.TypeDir:
			if err := os.MkdirAll(target, 0o755); err != nil {
				return count, err
			}
			continue
		case tar.TypeSymlink, tar.TypeLink:
			return count, fmt.Errorf("unsafe tar link entry %q", hdr.Name)
		case tar.TypeReg, tar.TypeRegA:
		default:
			continue
		}
		if err := os.MkdirAll(filepath.Dir(target), 0o755); err != nil {
			return count, err
		}
		out, err := os.CreateTemp(absBase, ".jit-extract-*.tmp")
		if err != nil {
			return count, err
		}
		tmp := out.Name()
		n, copyErr := io.Copy(out, io.LimitReader(tr, maxCacheFileBytes+1))
		closeErr := out.Close()
		if copyErr != nil {
			os.Remove(tmp)
			return count, copyErr
		}
		if closeErr != nil {
			os.Remove(tmp)
			return count, closeErr
		}
		if n > maxCacheFileBytes {
			os.Remove(tmp)
			return count, fmt.Errorf("tar entry %q exceeds max size (%d bytes)", hdr.Name, maxCacheFileBytes)
		}
		totalBytes += n
		if totalBytes > maxCacheTotalBytes {
			os.Remove(tmp)
			return count, fmt.Errorf("extracted archive exceeds max size (%d bytes)", maxCacheTotalBytes)
		}
		if err := os.Chmod(tmp, 0o644); err != nil {
			os.Remove(tmp)
			return count, err
		}
		if err := os.Rename(tmp, target); err != nil {
			os.Remove(tmp)
			return count, err
		}
		count++
	}
	return count, nil
}

func normalizeRegistry(u string) string {
	u = strings.TrimRight(u, "/")
	if !strings.HasPrefix(u, "http://") && !strings.HasPrefix(u, "https://") {
		u = "http://" + u
	}
	return u
}

func cmdPull(args []string) error {
	fs := flag.NewFlagSet("pull", flag.ExitOnError)
	reg := fs.String("registry", "", "Local OCI registry URL")
	repo := fs.String("repo", "ai-jit-cache", "Repository name for JIT cache artifacts")
	engineTag := fs.String("engine-tag", "v1", "Engine version or digest tag")
	cacheDir := fs.String("cache-dir", "/cache", "Local RWO PVC cache directory")
	fs.Parse(args)

	if err := os.MkdirAll(*cacheDir, 0o755); err != nil {
		return err
	}
	// Ensure standard cache subdirectories exist
	for _, sub := range []string{"vllm", "triton", "nv", "inductor"} {
		_ = os.MkdirAll(filepath.Join(*cacheDir, sub), 0o755)
	}

	hwSig := detectHardwareSignature()
	tag := sanitizeTagPart(*engineTag) + "-" + hwSig
	markerPath := filepath.Join(*cacheDir, ".jit-cache-key")

	if prev, err := os.ReadFile(markerPath); err == nil && strings.TrimSpace(string(prev)) == tag {
		fmt.Printf("[jit-cache-sync] LOCAL_RWO_HIT key=%s dir=%s (skipping registry pull)\n", tag, *cacheDir)
		return nil
	}

	if *reg == "" {
		fmt.Printf("[jit-cache-sync] No --registry configured; cold start with local RWO cache key=%s\n", tag)
		return nil
	}

	if err := validateRepo(*repo); err != nil {
		return err
	}
	baseURL := normalizeRegistry(*reg)
	if err := validateHTTPURL(baseURL); err != nil {
		return err
	}
	client := &http.Client{Timeout: 5 * time.Minute}
	manURL := fmt.Sprintf("%s/v2/%s/manifests/%s", baseURL, *repo, tag)
	req, err := http.NewRequest("GET", manURL, nil)
	if err != nil {
		return err
	}
	req.Header.Set("Accept", ociManifestMediaType)

	resp, err := client.Do(req)
	if err != nil {
		fmt.Printf("[jit-cache-sync] WARN registry unreachable (%v); proceeding with cold start key=%s\n", err, tag)
		return nil
	}
	defer resp.Body.Close()

	if resp.StatusCode == http.StatusNotFound {
		fmt.Printf("[jit-cache-sync] COLD_START cache miss in registry (%s/%s:%s); engine will JIT-compile and publish\n", baseURL, *repo, tag)
		return nil
	}
	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 1024))
		fmt.Printf("[jit-cache-sync] WARN registry returned %d (%s); proceeding with cold start\n", resp.StatusCode, strings.TrimSpace(string(body)))
		return nil
	}

	var man OCIManifest
	if err := json.NewDecoder(io.LimitReader(resp.Body, maxManifestBytes)).Decode(&man); err != nil || len(man.Layers) == 0 {
		fmt.Printf("[jit-cache-sync] WARN invalid manifest; proceeding with cold start\n")
		return nil
	}

	layer := man.Layers[0]
	if err := validateDigest(layer.Digest); err != nil {
		return fmt.Errorf("invalid layer digest in manifest: %w", err)
	}
	blobURL := fmt.Sprintf("%s/v2/%s/blobs/%s", baseURL, *repo, layer.Digest)
	start := time.Now()
	bResp, err := client.Get(blobURL)
	if err != nil {
		return fmt.Errorf("download cache blob: %w", err)
	}
	defer bResp.Body.Close()
	if bResp.StatusCode != http.StatusOK {
		return fmt.Errorf("download cache blob returned %d", bResp.StatusCode)
	}

	tmpBlob, err := os.CreateTemp(*cacheDir, ".jit-pull-*.tmp")
	if err != nil {
		return fmt.Errorf("create temp blob file: %w", err)
	}
	tmpBlobPath := tmpBlob.Name()
	defer os.Remove(tmpBlobPath)

	hasher := sha256.New()
	n, err := io.Copy(io.MultiWriter(tmpBlob, hasher), io.LimitReader(bResp.Body, maxCacheTotalBytes+1))
	if err != nil {
		tmpBlob.Close()
		return fmt.Errorf("read cache blob: %w", err)
	}
	if n > maxCacheTotalBytes {
		tmpBlob.Close()
		return fmt.Errorf("cache blob exceeds max size (%d bytes)", maxCacheTotalBytes)
	}
	gotDigest := "sha256:" + hex.EncodeToString(hasher.Sum(nil))
	if gotDigest != layer.Digest {
		tmpBlob.Close()
		return fmt.Errorf("cache blob digest mismatch: expected %s, got %s", layer.Digest, gotDigest)
	}
	if _, err := tmpBlob.Seek(0, io.SeekStart); err != nil {
		tmpBlob.Close()
		return fmt.Errorf("rewind temp cache blob: %w", err)
	}

	files, err := extractTarGz(tmpBlob, *cacheDir)
	tmpBlob.Close()
	if err != nil {
		return fmt.Errorf("extract cache archive: %w", err)
	}
	_ = os.WriteFile(markerPath, []byte(tag+"\n"), 0o644)
	fmt.Printf("[jit-cache-sync] REGISTRY_CACHE_HIT restored %d files (%d bytes) for key=%s in %s\n",
		files, layer.Size, tag, time.Since(start).Round(time.Millisecond))
	return nil
}

func waitForSignal() {
	ch := make(chan os.Signal, 1)
	signal.Notify(ch, syscall.SIGINT, syscall.SIGTERM)
	<-ch
}

func cmdPush(args []string) error {
	fs := flag.NewFlagSet("push", flag.ExitOnError)
	reg := fs.String("registry", "", "Local OCI registry URL")
	repo := fs.String("repo", "ai-jit-cache", "Repository name for JIT cache artifacts")
	engineTag := fs.String("engine-tag", "v1", "Engine version or digest tag")
	cacheDir := fs.String("cache-dir", "/cache", "Local RWO PVC cache directory")
	healthURL := fs.String("health-url", "", "Optional health URL to wait for before pushing")
	waitSec := fs.Int("wait-timeout", 300, "Max seconds to wait for health URL")
	force := fs.Bool("force", false, "Push even if tag already exists in registry")
	keepAlive := fs.Bool("keep-alive", false, "Stay running after push (for Kubernetes sidecar mode)")
	fs.Parse(args)

	if *reg == "" {
		return errors.New("--registry is required")
	}
	if err := validateRepo(*repo); err != nil {
		return err
	}
	baseURL := normalizeRegistry(*reg)
	if err := validateHTTPURL(baseURL); err != nil {
		return err
	}
	client := &http.Client{Timeout: 5 * time.Minute}

	if *healthURL != "" {
		if err := validateHTTPURL(*healthURL); err != nil {
			return fmt.Errorf("invalid --health-url: %w", err)
		}
		fmt.Printf("[jit-cache-sync] Waiting for engine readiness at %s (timeout=%ds)...\n", *healthURL, *waitSec)
		deadline := time.Now().Add(time.Duration(*waitSec) * time.Second)
		ready := false
		for time.Now().Before(deadline) {
			resp, err := client.Get(*healthURL)
			if err == nil {
				resp.Body.Close()
				if resp.StatusCode >= 200 && resp.StatusCode < 300 {
					ready = true
					break
				}
			}
			time.Sleep(2 * time.Second)
		}
		if !ready {
			return fmt.Errorf("timed out waiting for %s", *healthURL)
		}
		// Give engine a brief settle window to flush JIT cache files
		time.Sleep(2 * time.Second)
	}

	hwSig := detectHardwareSignature()
	tag := sanitizeTagPart(*engineTag) + "-" + hwSig

	if !*force {
		manURL := fmt.Sprintf("%s/v2/%s/manifests/%s", baseURL, *repo, tag)
		req, err := http.NewRequest("HEAD", manURL, nil)
		if err != nil {
			return err
		}
		req.Header.Set("Accept", ociManifestMediaType)
		if resp, err := client.Do(req); err == nil {
			resp.Body.Close()
			if resp.StatusCode == http.StatusOK {
				fmt.Printf("[jit-cache-sync] Cache artifact %s/%s:%s already exists in registry (skipping push)\n", baseURL, *repo, tag)
				if *keepAlive {
					waitForSignal()
				}
				return nil
			}
		}
	}

	blob, fileCount, err := packDirTarGz(*cacheDir)
	if err != nil {
		return err
	}
	if fileCount == 0 {
		// Create a minimal metadata stamp so even pure-AOT/warm caches can be tracked if requested
		stampPath := filepath.Join(*cacheDir, "vllm", "warmup-stamp.json")
		_ = os.MkdirAll(filepath.Dir(stampPath), 0o755)
		stamp := fmt.Sprintf("{\"key\":%q,\"timestamp\":%q,\"arch\":%q}\n", tag, time.Now().UTC().Format(time.RFC3339), runtime.GOARCH)
		_ = os.WriteFile(stampPath, []byte(stamp), 0o644)
		blob, fileCount, err = packDirTarGz(*cacheDir)
		if err != nil {
			return err
		}
	}

	emptyCfg := []byte("{}")
	cfgDigest := sha256Digest(emptyCfg)
	if err := uploadBlob(client, baseURL, *repo, cfgDigest, emptyCfg); err != nil {
		return fmt.Errorf("upload empty config: %w", err)
	}

	layerDigest := sha256Digest(blob)
	if err := uploadBlob(client, baseURL, *repo, layerDigest, blob); err != nil {
		return fmt.Errorf("upload cache blob: %w", err)
	}

	manifest := OCIManifest{
		SchemaVersion: 2,
		MediaType:     ociManifestMediaType,
		Config: Descriptor{
			MediaType: ociEmptyConfigType,
			Digest:    cfgDigest,
			Size:      int64(len(emptyCfg)),
		},
		Layers: []Descriptor{{
			MediaType: jitCacheLayerType,
			Digest:    layerDigest,
			Size:      int64(len(blob)),
		}},
		Annotations: map[string]string{
			"org.airgap-llm.gpu-signature": hwSig,
			"org.airgap-llm.engine-tag":    *engineTag,
			"org.airgap-llm.created-at":    time.Now().UTC().Format(time.RFC3339),
		},
	}
	manBytes, err := json.MarshalIndent(manifest, "", "  ")
	if err != nil {
		return err
	}
	putURL := fmt.Sprintf("%s/v2/%s/manifests/%s", baseURL, *repo, tag)
	putReq, err := http.NewRequest("PUT", putURL, bytes.NewReader(manBytes))
	if err != nil {
		return err
	}
	putReq.Header.Set("Content-Type", ociManifestMediaType)
	putResp, err := client.Do(putReq)
	if err != nil {
		return err
	}
	defer putResp.Body.Close()
	if putResp.StatusCode != http.StatusCreated && putResp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(io.LimitReader(putResp.Body, 2048))
		return fmt.Errorf("manifest PUT failed (%d): %s", putResp.StatusCode, strings.TrimSpace(string(body)))
	}

	_ = os.WriteFile(filepath.Join(*cacheDir, ".jit-cache-key"), []byte(tag+"\n"), 0o644)
	fmt.Printf("[jit-cache-sync] PUBLISHED %d files (%d bytes, %s) -> %s/%s:%s\n",
		fileCount, len(blob), shortDigest(layerDigest), baseURL, *repo, tag)

	if *keepAlive {
		waitForSignal()
	}
	return nil
}

func main() {
	if len(os.Args) < 2 {
		fmt.Fprintf(os.Stderr, "Usage: jit-cache-sync <detect|pull|push> [flags]\n")
		os.Exit(2)
	}
	var err error
	switch os.Args[1] {
	case "detect":
		fmt.Println(detectHardwareSignature())
	case "pull":
		err = cmdPull(os.Args[2:])
	case "push":
		err = cmdPush(os.Args[2:])
	default:
		err = fmt.Errorf("unknown subcommand %q", os.Args[1])
	}
	if err != nil {
		fmt.Fprintf(os.Stderr, "[jit-cache-sync] ERROR: %v\n", err)
		os.Exit(1)
	}
}
