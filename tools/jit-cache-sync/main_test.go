package main

import (
	"archive/tar"
	"bytes"
	"compress/gzip"
	"os"
	"path/filepath"
	"testing"
)

func buildTarGz(t *testing.T, entries []struct {
	name     string
	typeflag byte
	body     string
	linkname string
}) []byte {
	t.Helper()
	var buf bytes.Buffer
	gzw := gzip.NewWriter(&buf)
	tw := tar.NewWriter(gzw)
	for _, e := range entries {
		hdr := &tar.Header{
			Name:     e.name,
			Typeflag: e.typeflag,
			Mode:     0o644,
			Size:     int64(len(e.body)),
			Linkname: e.linkname,
		}
		if e.typeflag == tar.TypeDir {
			hdr.Mode = 0o755
			hdr.Size = 0
		}
		if err := tw.WriteHeader(hdr); err != nil {
			t.Fatalf("write tar header: %v", err)
		}
		if e.typeflag == tar.TypeReg && len(e.body) > 0 {
			if _, err := tw.Write([]byte(e.body)); err != nil {
				t.Fatalf("write tar body: %v", err)
			}
		}
	}
	if err := tw.Close(); err != nil {
		t.Fatalf("close tar: %v", err)
	}
	if err := gzw.Close(); err != nil {
		t.Fatalf("close gzip: %v", err)
	}
	return buf.Bytes()
}

func TestSafeJoinRejectsTraversal(t *testing.T) {
	base := t.TempDir()
	if _, err := safeJoin(base, "nv/kernel.cubin"); err != nil {
		t.Fatalf("expected valid relative path, got error: %v", err)
	}
	bad := []string{
		"",
		"../escape.txt",
		"sub/../../escape.txt",
		"/etc/passwd",
		"\\windows\\evil",
		"bad\x00name",
	}
	for _, p := range bad {
		if _, err := safeJoin(base, p); err == nil {
			t.Errorf("expected safeJoin(%q) to fail, but it succeeded", p)
		}
	}
}

func TestExtractTarGzSecurity(t *testing.T) {
	// 1. Valid archive extracts cleanly
	valid := buildTarGz(t, []struct {
		name     string
		typeflag byte
		body     string
		linkname string
	}{
		{name: "nv", typeflag: tar.TypeDir},
		{name: "nv/shader.bin", typeflag: tar.TypeReg, body: "compiled-kernel"},
	})
	dst := t.TempDir()
	n, err := extractTarGz(bytes.NewReader(valid), dst)
	if err != nil || n != 1 {
		t.Fatalf("expected 1 extracted file, got n=%d err=%v", n, err)
	}
	got, err := os.ReadFile(filepath.Join(dst, "nv", "shader.bin"))
	if err != nil || string(got) != "compiled-kernel" {
		t.Fatalf("unexpected extracted content: %q err=%v", string(got), err)
	}

	// 2. Zip Slip traversal rejected
	traversal := buildTarGz(t, []struct {
		name     string
		typeflag byte
		body     string
		linkname string
	}{
		{name: "../../evil.txt", typeflag: tar.TypeReg, body: "pwn"},
	})
	if _, err := extractTarGz(bytes.NewReader(traversal), t.TempDir()); err == nil {
		t.Fatal("expected Zip Slip path traversal to fail")
	}

	// 3. Symlink entry rejected
	symlink := buildTarGz(t, []struct {
		name     string
		typeflag byte
		body     string
		linkname string
	}{
		{name: "link", typeflag: tar.TypeSymlink, linkname: "/etc/passwd"},
	})
	if _, err := extractTarGz(bytes.NewReader(symlink), t.TempDir()); err == nil {
		t.Fatal("expected symlink tar entry to fail")
	}
}

func TestResolveURLPreventsSSRF(t *testing.T) {
	base := "http://airgap-registry:5000"
	got, err := resolveURL(base, "/v2/ai-jit-cache/blobs/uploads/abc")
	if err != nil || got != "http://airgap-registry:5000/v2/ai-jit-cache/blobs/uploads/abc" {
		t.Fatalf("expected relative upload URL to resolve, got %q err=%v", got, err)
	}
	got, err = resolveURL(base, "http://airgap-registry:5000/v2/ai-jit-cache/blobs/uploads/xyz")
	if err != nil || got != "http://airgap-registry:5000/v2/ai-jit-cache/blobs/uploads/xyz" {
		t.Fatalf("expected same-host upload URL to resolve, got %q err=%v", got, err)
	}
	if _, err := resolveURL(base, "http://169.254.169.254/latest/meta-data/"); err == nil {
		t.Fatal("expected cross-host upload URL to be rejected")
	}
	if _, err := resolveURL(base, "file:///etc/passwd"); err == nil {
		t.Fatal("expected non-HTTP scheme to be rejected")
	}
}

func TestValidateDigestAndRepo(t *testing.T) {
	goodDigest := "sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
	if err := validateDigest(goodDigest); err != nil {
		t.Fatalf("expected valid digest, got %v", err)
	}
	if err := validateDigest("sha256:../../../etc/passwd"); err == nil {
		t.Fatal("expected traversal digest to fail")
	}
	if err := validateRepo("ai/airlith-zero-sdk"); err != nil {
		t.Fatalf("expected valid repo, got %v", err)
	}
	if err := validateRepo("../admin"); err == nil {
		t.Fatal("expected traversal repo to fail")
	}
}
