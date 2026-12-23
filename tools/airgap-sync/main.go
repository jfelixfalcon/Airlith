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
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"time"
)

const (
	mediaTypeDockerManifest     = "application/vnd.docker.distribution.manifest.v2+json"
	mediaTypeDockerManifestList = "application/vnd.docker.distribution.manifest.list.v2+json"
	mediaTypeOCIManifest        = "application/vnd.oci.image.manifest.v1+json"
	mediaTypeOCIIndex           = "application/vnd.oci.image.index.v1+json"
	maxManifestBytes            = int64(16 << 20) // 16 MiB max OCI manifest/index JSON
	maxTarEntryBytes            = int64(64 << 30) // 64 GiB max single OCI blob in bundle
)

var (
	sha256DigestRe = regexp.MustCompile(`^sha256:([0-9a-f]{64})$`)
	validRepoRe    = regexp.MustCompile(`^[a-zA-Z0-9][a-zA-Z0-9._/-]{0,254}$`)
	validRefRe     = regexp.MustCompile(`^[a-zA-Z0-9_][a-zA-Z0-9._:@-]{0,254}$`)
)

func parseSHA256Digest(d string) (string, error) {
	m := sha256DigestRe.FindStringSubmatch(d)
	if len(m) != 2 {
		return "", fmt.Errorf("invalid sha256 digest %q", d)
	}
	return m[1], nil
}

func validateRepo(repo string) error {
	if !validRepoRe.MatchString(repo) || strings.Contains(repo, "..") {
		return fmt.Errorf("invalid repository name %q", repo)
	}
	return nil
}

func validateRef(ref string) error {
	if !validRefRe.MatchString(ref) || strings.Contains(ref, "..") {
		return fmt.Errorf("invalid image reference %q", ref)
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

type Descriptor struct {
	MediaType string            `json:"mediaType"`
	Digest    string            `json:"digest"`
	Size      int64             `json:"size"`
	Platform  map[string]string `json:"platform,omitempty"`
}

type ImageManifest struct {
	SchemaVersion int          `json:"schemaVersion"`
	MediaType     string       `json:"mediaType,omitempty"`
	Config        Descriptor   `json:"config"`
	Layers        []Descriptor `json:"layers"`
}

type ImageIndex struct {
	SchemaVersion int          `json:"schemaVersion"`
	MediaType     string       `json:"mediaType,omitempty"`
	Manifests     []Descriptor `json:"manifests"`
}

type SyncLedger struct {
	UpdatedAt   string            `json:"updatedAt"`
	Digests     map[string]int64  `json:"digests"`
	DigestRepos map[string]string `json:"digestRepos,omitempty"`
}

type StoredManifest struct {
	Repo      string `json:"repo"`
	Reference string `json:"reference"`
	Digest    string `json:"digest"`
	MediaType string `json:"mediaType"`
	IsIndex   bool   `json:"isIndex"`
	FilePath  string `json:"filePath"`
}

type BundleMeta struct {
	CreatedAt    string           `json:"createdAt"`
	Source       string           `json:"source"`
	Images       []string         `json:"images"`
	Manifests    []StoredManifest `json:"manifests"`
	IncludedBlob map[string]int64 `json:"includedBlobs"`
	SkippedBlobs map[string]int64 `json:"skippedBlobs"`
	BlobRepos    map[string]string `json:"blobRepos"`
}

type RegistryClient struct {
	BaseURL string
	HTTP    *http.Client
}

func NewRegistryClient(baseURL string) *RegistryClient {
	u := strings.TrimRight(baseURL, "/")
	if !strings.HasPrefix(u, "http://") && !strings.HasPrefix(u, "https://") {
		u = "http://" + u
	}
	return &RegistryClient{
		BaseURL: u,
		HTTP:    &http.Client{Timeout: 30 * time.Minute},
	}
}

func (c *RegistryClient) GetManifest(repo, ref string) ([]byte, string, string, error) {
	if err := validateRepo(repo); err != nil {
		return nil, "", "", err
	}
	if err := validateRef(ref); err != nil {
		return nil, "", "", err
	}
	reqURL := fmt.Sprintf("%s/v2/%s/manifests/%s", c.BaseURL, repo, ref)
	req, err := http.NewRequest("GET", reqURL, nil)
	if err != nil {
		return nil, "", "", err
	}
	req.Header.Set("Accept", strings.Join([]string{
		mediaTypeOCIIndex,
		mediaTypeDockerManifestList,
		mediaTypeOCIManifest,
		mediaTypeDockerManifest,
	}, ", "))

	resp, err := c.HTTP.Do(req)
	if err != nil {
		return nil, "", "", err
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
		return nil, "", "", fmt.Errorf("GET %s failed (%d): %s", reqURL, resp.StatusCode, strings.TrimSpace(string(body)))
	}
	body, err := io.ReadAll(io.LimitReader(resp.Body, maxManifestBytes+1))
	if err != nil {
		return nil, "", "", err
	}
	if int64(len(body)) > maxManifestBytes {
		return nil, "", "", fmt.Errorf("manifest from %s exceeds max size (%d bytes)", reqURL, maxManifestBytes)
	}
	sum := sha256.Sum256(body)
	digest := "sha256:" + hex.EncodeToString(sum[:])
	if hdr := resp.Header.Get("Docker-Content-Digest"); hdr != "" {
		if _, err := parseSHA256Digest(hdr); err != nil {
			return nil, "", "", fmt.Errorf("invalid Docker-Content-Digest header: %w", err)
		}
		digest = hdr
	}
	mt := resp.Header.Get("Content-Type")
	return body, mt, digest, nil
}

func (c *RegistryClient) HeadBlob(repo, digest string) (bool, error) {
	if err := validateRepo(repo); err != nil {
		return false, err
	}
	if _, err := parseSHA256Digest(digest); err != nil {
		return false, err
	}
	reqURL := fmt.Sprintf("%s/v2/%s/blobs/%s", c.BaseURL, repo, digest)
	req, err := http.NewRequest("HEAD", reqURL, nil)
	if err != nil {
		return false, err
	}
	resp, err := c.HTTP.Do(req)
	if err != nil {
		return false, err
	}
	defer resp.Body.Close()
	if resp.StatusCode == http.StatusOK {
		return true, nil
	}
	if resp.StatusCode == http.StatusNotFound {
		return false, nil
	}
	return false, fmt.Errorf("HEAD %s unexpected status %d", reqURL, resp.StatusCode)
}

func (c *RegistryClient) DownloadBlobToFile(repo, digest, dstPath string) (int64, error) {
	if err := validateRepo(repo); err != nil {
		return 0, err
	}
	if _, err := parseSHA256Digest(digest); err != nil {
		return 0, err
	}
	reqURL := fmt.Sprintf("%s/v2/%s/blobs/%s", c.BaseURL, repo, digest)
	resp, err := c.HTTP.Get(reqURL)
	if err != nil {
		return 0, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(io.LimitReader(resp.Body, 2048))
		return 0, fmt.Errorf("GET %s failed (%d): %s", reqURL, resp.StatusCode, strings.TrimSpace(string(b)))
	}
	if err := os.MkdirAll(filepath.Dir(dstPath), 0o755); err != nil {
		return 0, err
	}
	f, err := os.Create(dstPath)
	if err != nil {
		return 0, err
	}

	hasher := sha256.New()
	n, copyErr := io.Copy(io.MultiWriter(f, hasher), resp.Body)
	closeErr := f.Close()
	if copyErr != nil {
		os.Remove(dstPath)
		return 0, copyErr
	}
	if closeErr != nil {
		os.Remove(dstPath)
		return 0, closeErr
	}
	got := "sha256:" + hex.EncodeToString(hasher.Sum(nil))
	if got != digest {
		os.Remove(dstPath)
		return 0, fmt.Errorf("digest mismatch for %s: got %s", digest, got)
	}
	return n, nil
}

func (c *RegistryClient) MountBlob(destRepo, fromRepo, digest string) (bool, error) {
	if err := validateRepo(destRepo); err != nil {
		return false, err
	}
	if fromRepo != "" {
		if err := validateRepo(fromRepo); err != nil {
			return false, err
		}
	}
	if _, err := parseSHA256Digest(digest); err != nil {
		return false, err
	}
	exists, err := c.HeadBlob(destRepo, digest)
	if err != nil {
		return false, err
	}
	if exists {
		return true, nil
	}
	if fromRepo == "" || fromRepo == destRepo {
		return false, nil
	}
	mountURL := fmt.Sprintf("%s/v2/%s/blobs/uploads/?mount=%s&from=%s",
		c.BaseURL, destRepo, url.QueryEscape(digest), url.QueryEscape(fromRepo))
	req, err := http.NewRequest("POST", mountURL, nil)
	if err != nil {
		return false, err
	}
	resp, err := c.HTTP.Do(req)
	if err != nil {
		return false, err
	}
	defer resp.Body.Close()
	if resp.StatusCode == http.StatusCreated {
		return true, nil
	}
	return false, nil
}

func (c *RegistryClient) UploadBlobFromFile(repo, digest, srcPath string) error {
	exists, err := c.HeadBlob(repo, digest)
	if err != nil {
		return err
	}
	if exists {
		return nil
	}

	initURL := fmt.Sprintf("%s/v2/%s/blobs/uploads/", c.BaseURL, repo)
	req, err := http.NewRequest("POST", initURL, nil)
	if err != nil {
		return err
	}
	resp, err := c.HTTP.Do(req)
	if err != nil {
		return err
	}
	loc := resp.Header.Get("Location")
	resp.Body.Close()
	if resp.StatusCode != http.StatusAccepted || loc == "" {
		return fmt.Errorf("POST %s failed (%d), location=%q", initURL, resp.StatusCode, loc)
	}

	uploadURL, err := resolveLocation(c.BaseURL, loc)
	if err != nil {
		return err
	}
	sep := "?"
	if strings.Contains(uploadURL, "?") {
		sep = "&"
	}
	uploadURL = fmt.Sprintf("%s%sdigest=%s", uploadURL, sep, url.QueryEscape(digest))

	f, err := os.Open(srcPath)
	if err != nil {
		return err
	}
	defer f.Close()
	st, err := f.Stat()
	if err != nil {
		return err
	}

	putReq, err := http.NewRequest("PUT", uploadURL, f)
	if err != nil {
		return err
	}
	putReq.ContentLength = st.Size()
	putReq.Header.Set("Content-Type", "application/octet-stream")

	putResp, err := c.HTTP.Do(putReq)
	if err != nil {
		return err
	}
	defer putResp.Body.Close()
	if putResp.StatusCode != http.StatusCreated && putResp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(io.LimitReader(putResp.Body, 4096))
		return fmt.Errorf("PUT %s failed (%d): %s", uploadURL, putResp.StatusCode, strings.TrimSpace(string(b)))
	}
	return nil
}

func (c *RegistryClient) PutManifest(repo, ref, mediaType string, data []byte) error {
	if err := validateRepo(repo); err != nil {
		return err
	}
	if err := validateRef(ref); err != nil {
		return err
	}
	reqURL := fmt.Sprintf("%s/v2/%s/manifests/%s", c.BaseURL, repo, ref)
	req, err := http.NewRequest("PUT", reqURL, bytes.NewReader(data))
	if err != nil {
		return err
	}
	if mediaType == "" {
		mediaType = mediaTypeOCIManifest
	}
	req.Header.Set("Content-Type", mediaType)
	resp, err := c.HTTP.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusCreated && resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
		return fmt.Errorf("PUT %s failed (%d): %s", reqURL, resp.StatusCode, strings.TrimSpace(string(b)))
	}
	return nil
}

func resolveLocation(baseURL, loc string) (string, error) {
	base, err := url.Parse(baseURL)
	if err != nil {
		return "", err
	}
	if (base.Scheme != "http" && base.Scheme != "https") || base.Host == "" {
		return "", fmt.Errorf("invalid registry base URL %q", baseURL)
	}
	rel, err := url.Parse(loc)
	if err != nil {
		return "", err
	}
	resolved := base.ResolveReference(rel)
	if resolved.Scheme != "http" && resolved.Scheme != "https" {
		return "", fmt.Errorf("unsupported upload location scheme %q", resolved.Scheme)
	}
	if !strings.EqualFold(resolved.Host, base.Host) {
		return "", fmt.Errorf("upload location host %q does not match registry host %q", resolved.Host, base.Host)
	}
	return resolved.String(), nil
}

func parseImageRef(img string) (string, string, error) {
	if idx := strings.LastIndex(img, "@"); idx != -1 {
		return img[:idx], img[idx+1:], nil
	}
	if idx := strings.LastIndex(img, ":"); idx != -1 {
		return img[:idx], img[idx+1:], nil
	}
	return "", "", fmt.Errorf("invalid image reference %q (expected repo:tag or repo@digest)", img)
}

func loadLedger(path string) (*SyncLedger, error) {
	l := &SyncLedger{Digests: map[string]int64{}, DigestRepos: map[string]string{}}
	if path == "" {
		return l, nil
	}
	b, err := os.ReadFile(path)
	if errors.Is(err, os.ErrNotExist) {
		return l, nil
	}
	if err != nil {
		return nil, err
	}
	if err := json.Unmarshal(b, l); err != nil {
		return nil, err
	}
	if l.Digests == nil {
		l.Digests = map[string]int64{}
	}
	if l.DigestRepos == nil {
		l.DigestRepos = map[string]string{}
	}
	return l, nil
}

func saveLedger(path string, l *SyncLedger) error {
	if path == "" {
		return nil
	}
	l.UpdatedAt = time.Now().UTC().Format(time.RFC3339)
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil && filepath.Dir(path) != "." {
		return err
	}
	b, err := json.MarshalIndent(l, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, b, 0o644)
}

func humanBytes(b int64) string {
	const unit = 1024
	if b < unit {
		return fmt.Sprintf("%d B", b)
	}
	div, exp := int64(unit), 0
	for n := b / unit; n >= unit; n /= unit {
		div *= unit
		exp++
	}
	return fmt.Sprintf("%.2f %ciB", float64(b)/float64(div), "KMGTPE"[exp])
}

func isIndexType(mt string, raw []byte) bool {
	if strings.Contains(mt, "index") || strings.Contains(mt, "manifest.list") {
		return true
	}
	var idx ImageIndex
	if err := json.Unmarshal(raw, &idx); err == nil && len(idx.Manifests) > 0 {
		return true
	}
	return false
}

func cmdInspect(args []string) error {
	fs := flag.NewFlagSet("inspect", flag.ExitOnError)
	regURL := fs.String("registry", "http://localhost:5001", "OCI registry URL")
	image := fs.String("image", "", "Image ref (repo:tag)")
	fs.Parse(args)
	if *image == "" {
		return errors.New("--image is required")
	}
	repo, ref, err := parseImageRef(*image)
	if err != nil {
		return err
	}
	client := NewRegistryClient(*regURL)
	raw, mt, digest, err := client.GetManifest(repo, ref)
	if err != nil {
		return err
	}
	fmt.Printf("Image: %s (%s)\nMediaType: %s\n", *image, digest, mt)
	if isIndexType(mt, raw) {
		var idx ImageIndex
		if err := json.Unmarshal(raw, &idx); err != nil {
			return err
		}
		fmt.Printf("Multi-arch index with %d manifests:\n", len(idx.Manifests))
		for _, m := range idx.Manifests {
			fmt.Printf("  - %s (%s) platform=%v\n", m.Digest, humanBytes(m.Size), m.Platform)
		}
		return nil
	}
	var man ImageManifest
	if err := json.Unmarshal(raw, &man); err != nil {
		return err
	}
	var total int64 = man.Config.Size
	fmt.Printf("Config: %s (%s)\nLayers (%d):\n", man.Config.Digest, humanBytes(man.Config.Size), len(man.Layers))
	for i, l := range man.Layers {
		total += l.Size
		fmt.Printf("  [%02d] %s  %10s  %s\n", i, shortDigest(l.Digest), humanBytes(l.Size), l.MediaType)
	}
	fmt.Printf("Total Compressed Size: %s (%d bytes)\n", humanBytes(total), total)
	return nil
}

func cmdExport(args []string) error {
	fs := flag.NewFlagSet("export", flag.ExitOnError)
	regURL := fs.String("registry", "http://localhost:5001", "Source OCI registry URL")
	imagesCSV := fs.String("images", "", "Comma-separated list of repo:tag images")
	ledgerPath := fs.String("ledger", "", "Path to synced-digests.json ledger")
	outPath := fs.String("out", "airgap-delta.tar", "Output delta tar bundle path")
	updateLedger := fs.Bool("update-ledger", false, "Update ledger with exported digests")
	compress := fs.Bool("gzip", false, "Gzip-wrap outer bundle (usually unnecessary if layers are already compressed)")
	fs.Parse(args)

	if *imagesCSV == "" {
		return errors.New("--images is required")
	}
	ledger, err := loadLedger(*ledgerPath)
	if err != nil {
		return err
	}
	client := NewRegistryClient(*regURL)
	tmpDir, err := os.MkdirTemp("", "airgap-export-*")
	if err != nil {
		return err
	}
	defer os.RemoveAll(tmpDir)

	meta := BundleMeta{
		CreatedAt:    time.Now().UTC().Format(time.RFC3339),
		Source:       *regURL,
		Images:       []string{},
		Manifests:    []StoredManifest{},
		IncludedBlob: map[string]int64{},
		SkippedBlobs: map[string]int64{},
		BlobRepos:    map[string]string{},
	}

	requiredBlobs := map[string]struct {
		repo string
		size int64
	}{}

	addManifest := func(repo, ref string) error {
		raw, mt, digest, err := client.GetManifest(repo, ref)
		if err != nil {
			return err
		}
		if isIndexType(mt, raw) {
			var idx ImageIndex
			if err := json.Unmarshal(raw, &idx); err != nil {
				return err
			}
			for _, desc := range idx.Manifests {
				childRaw, childMT, childDig, err := client.GetManifest(repo, desc.Digest)
				if err != nil {
					return err
				}
				var childMan ImageManifest
				if err := json.Unmarshal(childRaw, &childMan); err != nil {
					return err
				}
				childHex, err := parseSHA256Digest(childDig)
				if err != nil {
					return err
				}
				childFile := filepath.Join("manifests", "sha256_"+childHex+".json")
				childPath, err := safeJoin(tmpDir, childFile)
				if err != nil {
					return err
				}
				if err := os.MkdirAll(filepath.Join(tmpDir, "manifests"), 0o755); err != nil {
					return err
				}
				if err := os.WriteFile(childPath, childRaw, 0o644); err != nil {
					return err
				}
				meta.Manifests = append(meta.Manifests, StoredManifest{
					Repo: repo, Reference: childDig, Digest: childDig, MediaType: childMT, IsIndex: false, FilePath: childFile,
				})
				requiredBlobs[childMan.Config.Digest] = struct {
					repo string
					size int64
				}{repo, childMan.Config.Size}
				for _, l := range childMan.Layers {
					requiredBlobs[l.Digest] = struct {
						repo string
						size int64
					}{repo, l.Size}
				}
			}
			idxHex, err := parseSHA256Digest(digest)
			if err != nil {
				return err
			}
			idxFile := filepath.Join("manifests", "sha256_"+idxHex+".index.json")
			idxPath, err := safeJoin(tmpDir, idxFile)
			if err != nil {
				return err
			}
			if err := os.MkdirAll(filepath.Join(tmpDir, "manifests"), 0o755); err != nil {
				return err
			}
			if err := os.WriteFile(idxPath, raw, 0o644); err != nil {
				return err
			}
			meta.Manifests = append(meta.Manifests, StoredManifest{
				Repo: repo, Reference: ref, Digest: digest, MediaType: mt, IsIndex: true, FilePath: idxFile,
			})
			return nil
		}

		var man ImageManifest
		if err := json.Unmarshal(raw, &man); err != nil {
			return err
		}
		manHex, err := parseSHA256Digest(digest)
		if err != nil {
			return err
		}
		manFile := filepath.Join("manifests", "sha256_"+manHex+".json")
		manPath, err := safeJoin(tmpDir, manFile)
		if err != nil {
			return err
		}
		if err := os.MkdirAll(filepath.Join(tmpDir, "manifests"), 0o755); err != nil {
			return err
		}
		if err := os.WriteFile(manPath, raw, 0o644); err != nil {
			return err
		}
		meta.Manifests = append(meta.Manifests, StoredManifest{
			Repo: repo, Reference: ref, Digest: digest, MediaType: mt, IsIndex: false, FilePath: manFile,
		})
		requiredBlobs[man.Config.Digest] = struct {
			repo string
			size int64
		}{repo, man.Config.Size}
		for _, l := range man.Layers {
			requiredBlobs[l.Digest] = struct {
				repo string
				size int64
			}{repo, l.Size}
		}
		return nil
	}

	for _, img := range strings.Split(*imagesCSV, ",") {
		img = strings.TrimSpace(img)
		if img == "" {
			continue
		}
		meta.Images = append(meta.Images, img)
		repo, ref, err := parseImageRef(img)
		if err != nil {
			return err
		}
		if err := addManifest(repo, ref); err != nil {
			return err
		}
	}

	var totalBytes, deltaBytes, skippedBytes int64
	digests := make([]string, 0, len(requiredBlobs))
	for d := range requiredBlobs {
		digests = append(digests, d)
	}
	sort.Strings(digests)

	for _, d := range digests {
		info := requiredBlobs[d]
		totalBytes += info.size
		if _, already := ledger.Digests[d]; already {
			skippedBytes += info.size
			meta.SkippedBlobs[d] = info.size
			continue
		}
		hexDigest, err := parseSHA256Digest(d)
		if err != nil {
			return err
		}
		dst, err := safeJoin(tmpDir, filepath.Join("blobs", "sha256", hexDigest))
		if err != nil {
			return err
		}
		n, err := client.DownloadBlobToFile(info.repo, d, dst)
		if err != nil {
			return err
		}
		deltaBytes += n
		meta.IncludedBlob[d] = n
		meta.BlobRepos[d] = info.repo
	}

	metaBytes, err := json.MarshalIndent(meta, "", "  ")
	if err != nil {
		return err
	}
	if err := os.WriteFile(filepath.Join(tmpDir, "bundle-meta.json"), metaBytes, 0o644); err != nil {
		return err
	}

	if err := createTar(tmpDir, *outPath, *compress); err != nil {
		return err
	}
	if *updateLedger && *ledgerPath != "" {
		for d, sz := range meta.IncludedBlob {
			ledger.Digests[d] = sz
			if r := meta.BlobRepos[d]; r != "" && ledger.DigestRepos[d] == "" {
				ledger.DigestRepos[d] = r
			}
		}
		if err := saveLedger(*ledgerPath, ledger); err != nil {
			return err
		}
	}

	savedPct := 0.0
	if totalBytes > 0 {
		savedPct = (float64(skippedBytes) / float64(totalBytes)) * 100.0
	}
	st, _ := os.Stat(*outPath)
	fmt.Printf("=== Air-Gap OCI Delta Export Summary ===\n")
	fmt.Printf("Images:            %s\n", strings.Join(meta.Images, ", "))
	fmt.Printf("Total Image Size:  %s (%d blobs)\n", humanBytes(totalBytes), len(digests))
	fmt.Printf("Skipped (Synced):  %s (%d blobs)\n", humanBytes(skippedBytes), len(meta.SkippedBlobs))
	fmt.Printf("Delta Transferred: %s (%d blobs)\n", humanBytes(deltaBytes), len(meta.IncludedBlob))
	fmt.Printf("Bandwidth Saved:   %.1f%%\n", savedPct)
	if st != nil {
		fmt.Printf("Bundle File:       %s (%s)\n", *outPath, humanBytes(st.Size()))
	}
	return nil
}

func cmdImport(args []string) error {
	fs := flag.NewFlagSet("import", flag.ExitOnError)
	regURL := fs.String("registry", "http://localhost:5002", "Destination air-gap OCI registry URL")
	inPath := fs.String("in", "airgap-delta.tar", "Input delta bundle path")
	ledgerPath := fs.String("ledger", "", "Optional ledger file to update on import")
	fs.Parse(args)

	tmpDir, err := os.MkdirTemp("", "airgap-import-*")
	if err != nil {
		return err
	}
	defer os.RemoveAll(tmpDir)

	if err := extractTar(*inPath, tmpDir); err != nil {
		return err
	}
	metaRaw, err := os.ReadFile(filepath.Join(tmpDir, "bundle-meta.json"))
	if err != nil {
		return err
	}
	var meta BundleMeta
	if err := json.Unmarshal(metaRaw, &meta); err != nil {
		return err
	}

	client := NewRegistryClient(*regURL)
	ledger, err := loadLedger(*ledgerPath)
	if err != nil {
		return err
	}

	// Build map of every repo that needs each blob (supports multi-repo bundles)
	blobRepos := map[string]map[string]bool{}
	for _, m := range meta.Manifests {
		if m.IsIndex {
			continue
		}
		manPath, err := safeJoin(tmpDir, m.FilePath)
		if err != nil {
			return fmt.Errorf("unsafe manifest path %q: %w", m.FilePath, err)
		}
		raw, err := os.ReadFile(manPath)
		if err != nil {
			return err
		}
		var im ImageManifest
		if err := json.Unmarshal(raw, &im); err != nil {
			return err
		}
		addRepo := func(d string) {
			if blobRepos[d] == nil {
				blobRepos[d] = map[string]bool{}
			}
			blobRepos[d][m.Repo] = true
		}
		addRepo(im.Config.Digest)
		for _, l := range im.Layers {
			addRepo(l.Digest)
		}
	}

	var uploadedCount, mountedCount int
	var uploadedBytes int64
	for d, sz := range meta.IncludedBlob {
		hexDigest, err := parseSHA256Digest(d)
		if err != nil {
			return fmt.Errorf("invalid included blob digest: %w", err)
		}
		blobPath, err := safeJoin(tmpDir, filepath.Join("blobs", "sha256", hexDigest))
		if err != nil {
			return err
		}
		repos := blobRepos[d]
		if len(repos) == 0 && meta.BlobRepos[d] != "" {
			repos = map[string]bool{meta.BlobRepos[d]: true}
		}
		firstRepo := ""
		for repo := range repos {
			if firstRepo != "" {
				if ok, _ := client.MountBlob(repo, firstRepo, d); ok {
					mountedCount++
					continue
				}
			}
			if err := client.UploadBlobFromFile(repo, d, blobPath); err != nil {
				return fmt.Errorf("upload blob %s to %s: %w", d, repo, err)
			}
			if firstRepo == "" {
				firstRepo = repo
			}
		}
		uploadedCount++
		uploadedBytes += sz
		ledger.Digests[d] = sz
		if firstRepo != "" && ledger.DigestRepos[d] == "" {
			ledger.DigestRepos[d] = firstRepo
		}
	}

	// Cross-repository mount any skipped blobs that exist in a sibling repo in the target registry
	knownRepos := map[string]bool{}
	for _, r := range ledger.DigestRepos {
		if r != "" {
			knownRepos[r] = true
		}
	}
	for d := range meta.SkippedBlobs {
		for destRepo := range blobRepos[d] {
			exists, err := client.HeadBlob(destRepo, d)
			if err != nil {
				return fmt.Errorf("head skipped blob %s in %s: %w", d, destRepo, err)
			}
			if exists {
				continue
			}
			mounted := false
			if srcRepo := ledger.DigestRepos[d]; srcRepo != "" {
				if ok, _ := client.MountBlob(destRepo, srcRepo, d); ok {
					mounted = true
					mountedCount++
				}
			}
			if !mounted {
				for srcRepo := range knownRepos {
					if ok, _ := client.MountBlob(destRepo, srcRepo, d); ok {
						mounted = true
						mountedCount++
						if ledger.DigestRepos[d] == "" {
							ledger.DigestRepos[d] = srcRepo
						}
						break
					}
				}
			}
			if !mounted {
				return fmt.Errorf("skipped blob %s not found in %s and cross-repo mount failed", d, destRepo)
			}
		}
	}

	// Push non-index manifests first, then index manifests
	for _, passIndex := range []bool{false, true} {
		for _, m := range meta.Manifests {
			if m.IsIndex != passIndex {
				continue
			}
			manPath, err := safeJoin(tmpDir, m.FilePath)
			if err != nil {
				return fmt.Errorf("unsafe manifest path %q: %w", m.FilePath, err)
			}
			raw, err := os.ReadFile(manPath)
			if err != nil {
				return err
			}
			if err := client.PutManifest(m.Repo, m.Reference, m.MediaType, raw); err != nil {
				return fmt.Errorf("put manifest %s:%s: %w", m.Repo, m.Reference, err)
			}
		}
	}

	if *ledgerPath != "" {
		if err := saveLedger(*ledgerPath, ledger); err != nil {
			return err
		}
	}

	fmt.Printf("=== Air-Gap OCI Delta Import Complete ===\n")
	fmt.Printf("Destination:     %s\n", *regURL)
	fmt.Printf("Images Imported: %s\n", strings.Join(meta.Images, ", "))
	fmt.Printf("Blobs Uploaded:  %d (%s)\n", uploadedCount, humanBytes(uploadedBytes))
	fmt.Printf("Blobs Reused:    %d (cross-repo mounted: %d)\n", len(meta.SkippedBlobs), mountedCount)
	return nil
}

func createTar(srcDir, dstPath string, useGzip bool) error {
	if err := os.MkdirAll(filepath.Dir(dstPath), 0o755); err != nil && filepath.Dir(dstPath) != "." {
		return err
	}
	f, err := os.Create(dstPath)
	if err != nil {
		return err
	}
	defer f.Close()

	var w io.Writer = f
	var gzw *gzip.Writer
	if useGzip {
		gzw = gzip.NewWriter(f)
		defer gzw.Close()
		w = gzw
	}
	tw := tar.NewWriter(w)
	defer tw.Close()

	return filepath.Walk(srcDir, func(path string, info os.FileInfo, err error) error {
		if err != nil || path == srcDir {
			return err
		}
		rel, err := filepath.Rel(srcDir, path)
		if err != nil {
			return err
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
		in, err := os.Open(path)
		if err != nil {
			return err
		}
		defer in.Close()
		_, err = io.Copy(tw, in)
		return err
	})
}

func extractTar(srcPath, dstDir string) error {
	absBase, err := filepath.Abs(dstDir)
	if err != nil {
		return err
	}
	f, err := os.Open(srcPath)
	if err != nil {
		return err
	}
	defer f.Close()

	var r io.Reader = f
	magic := make([]byte, 2)
	if _, err := io.ReadFull(f, magic); err == nil {
		if _, seekErr := f.Seek(0, io.SeekStart); seekErr != nil {
			return seekErr
		}
		if magic[0] == 0x1f && magic[1] == 0x8b {
			gzr, err := gzip.NewReader(f)
			if err != nil {
				return err
			}
			defer gzr.Close()
			r = gzr
		}
	} else {
		if _, seekErr := f.Seek(0, io.SeekStart); seekErr != nil {
			return seekErr
		}
	}

	tr := tar.NewReader(r)
	for {
		hdr, err := tr.Next()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return err
		}
		target, err := safeJoin(absBase, hdr.Name)
		if err != nil {
			return fmt.Errorf("unsafe tar path %q: %w", hdr.Name, err)
		}
		if target == absBase {
			continue
		}
		switch hdr.Typeflag {
		case tar.TypeDir:
			if err := os.MkdirAll(target, 0o755); err != nil {
				return err
			}
			continue
		case tar.TypeSymlink, tar.TypeLink:
			return fmt.Errorf("unsafe tar link entry %q", hdr.Name)
		case tar.TypeReg, tar.TypeRegA:
		default:
			continue
		}
		if err := os.MkdirAll(filepath.Dir(target), 0o755); err != nil {
			return err
		}
		out, err := os.Create(target)
		if err != nil {
			return err
		}
		n, copyErr := io.Copy(out, io.LimitReader(tr, maxTarEntryBytes+1))
		closeErr := out.Close()
		if copyErr != nil {
			return copyErr
		}
		if closeErr != nil {
			return closeErr
		}
		if n > maxTarEntryBytes {
			return fmt.Errorf("tar entry %q exceeds max size (%d bytes)", hdr.Name, maxTarEntryBytes)
		}
	}
	return nil
}

func main() {
	if len(os.Args) < 2 {
		fmt.Fprintf(os.Stderr, "Usage: airgap-sync <inspect|export|import> [flags]\n")
		os.Exit(2)
	}
	var err error
	switch os.Args[1] {
	case "inspect":
		err = cmdInspect(os.Args[2:])
	case "export":
		err = cmdExport(os.Args[2:])
	case "import":
		err = cmdImport(os.Args[2:])
	default:
		err = fmt.Errorf("unknown subcommand %q", os.Args[1])
	}
	if err != nil {
		fmt.Fprintf(os.Stderr, "ERROR: %v\n", err)
		os.Exit(1)
	}
}
