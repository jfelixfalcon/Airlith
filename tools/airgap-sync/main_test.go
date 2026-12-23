package main

import (
	"archive/tar"
	"os"
	"path/filepath"
	"testing"
)

func writeTestTar(t *testing.T, path string, entries []struct {
	name     string
	typeflag byte
	body     string
	linkname string
}) {
	t.Helper()
	f, err := os.Create(path)
	if err != nil {
		t.Fatalf("create tar: %v", err)
	}
	defer f.Close()
	tw := tar.NewWriter(f)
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
			t.Fatalf("write header: %v", err)
		}
		if e.typeflag == tar.TypeReg && len(e.body) > 0 {
			if _, err := tw.Write([]byte(e.body)); err != nil {
				t.Fatalf("write body: %v", err)
			}
		}
	}
	if err := tw.Close(); err != nil {
		t.Fatalf("close tar: %v", err)
	}
}

func TestSafeJoinAndDigestValidation(t *testing.T) {
	base := t.TempDir()
	if _, err := safeJoin(base, "manifests/sha256_abc.json"); err != nil {
		t.Fatalf("expected valid manifest path, got %v", err)
	}
	for _, bad := range []string{"", "../outside", "a/../../outside", "/etc/shadow", "a\x00b"} {
		if _, err := safeJoin(base, bad); err == nil {
			t.Errorf("expected safeJoin(%q) to fail", bad)
		}
	}

	good := "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
	if hexVal, err := parseSHA256Digest(good); err != nil || len(hexVal) != 64 {
		t.Fatalf("expected valid digest, got hex=%q err=%v", hexVal, err)
	}
	for _, bad := range []string{"", "sha256:short", "sha256:../../../etc/passwd", "md5:aaaa"} {
		if _, err := parseSHA256Digest(bad); err == nil {
			t.Errorf("expected parseSHA256Digest(%q) to fail", bad)
		}
	}
}

func TestExtractTarRejectsZipSlipAndSymlinks(t *testing.T) {
	tmp := t.TempDir()

	// 1. Valid bundle extracts cleanly
	validTar := filepath.Join(tmp, "valid.tar")
	writeTestTar(t, validTar, []struct {
		name     string
		typeflag byte
		body     string
		linkname string
	}{
		{name: "bundle-meta.json", typeflag: tar.TypeReg, body: `{"images":[]}`},
	})
	dst := filepath.Join(tmp, "out-valid")
	if err := extractTar(validTar, dst); err != nil {
		t.Fatalf("expected valid tar to extract, got %v", err)
	}

	// 2. Zip Slip path rejected
	slipTar := filepath.Join(tmp, "slip.tar")
	writeTestTar(t, slipTar, []struct {
		name     string
		typeflag byte
		body     string
		linkname string
	}{
		{name: "../../escape.txt", typeflag: tar.TypeReg, body: "evil"},
	})
	if err := extractTar(slipTar, filepath.Join(tmp, "out-slip")); err == nil {
		t.Fatal("expected Zip Slip tar to fail")
	}

	// 3. Symlink entry rejected
	symTar := filepath.Join(tmp, "sym.tar")
	writeTestTar(t, symTar, []struct {
		name     string
		typeflag byte
		body     string
		linkname string
	}{
		{name: "bundle-meta.json", typeflag: tar.TypeSymlink, linkname: "/etc/passwd"},
	})
	if err := extractTar(symTar, filepath.Join(tmp, "out-sym")); err == nil {
		t.Fatal("expected symlink tar to fail")
	}
}

func TestResolveLocationPreventsSSRF(t *testing.T) {
	base := "http://localhost:5002"
	got, err := resolveLocation(base, "/v2/ai/airlith/blobs/uploads/123")
	if err != nil || got != "http://localhost:5002/v2/ai/airlith/blobs/uploads/123" {
		t.Fatalf("expected relative location to resolve, got %q err=%v", got, err)
	}
	if _, err := resolveLocation(base, "http://169.254.169.254/latest/meta-data"); err == nil {
		t.Fatal("expected cross-host location to fail")
	}
	if _, err := resolveLocation(base, "file:///etc/hosts"); err == nil {
		t.Fatal("expected non-http scheme to fail")
	}
}
