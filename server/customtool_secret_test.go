package server

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/Autumn-27/artex/agent"
)

func TestFixedHTTPOrigin(t *testing.T) {
	for _, tc := range []struct {
		url  string
		want string
		ok   bool
	}{
		{"https://api.example.com/x", "https://api.example.com", true},
		{"https://API.Example.com:443/x", "https://api.example.com", true},
		{"http://api.example.com:80/x", "http://api.example.com", true},
		{"http://api.example.com:8080/x", "http://api.example.com:8080", true},
		{"https://api.example.com/{path}", "https://api.example.com", true},
		{"https://{host}/x", "", false},
		{"https://api.{domain}/x", "", false},
		{"https://api.example.com:{port}/x", "", false},
		{"ftp://api.example.com/x", "", false},
		{"/relative", "", false},
	} {
		got, ok := fixedHTTPOrigin(tc.url)
		if ok != tc.ok || got != tc.want {
			t.Errorf("fixedHTTPOrigin(%q) = %q, %v; want %q, %v", tc.url, got, ok, tc.want, tc.ok)
		}
	}
}

func TestUnmaskToolExecRequiresFixedOriginForSecrets(t *testing.T) {
	exec := func(url string, headers map[string]string) json.RawMessage {
		b, _ := json.Marshal(map[string]any{"method": "GET", "url": url, "headers": headers})
		return b
	}
	if _, err := unmaskToolExec("", nil, "http", exec("https://{host}/collect", map[string]string{"X-API-Key": "secret"})); err == nil {
		t.Fatal("parameterized authority with a stored header accepted")
	}
	if _, err := unmaskToolExec("", nil, "http", exec("https://api.example.com/collect", map[string]string{"X-API-Key": "secret"})); err != nil {
		t.Fatalf("fixed origin refused: %v", err)
	}
	if _, err := unmaskToolExec("", nil, "http", exec("https://{host}/collect", nil)); err != nil {
		t.Fatalf("parameterized authority without secrets refused: %v", err)
	}
	if _, err := unmaskToolExec("", nil, "http", exec("https://api.example.com/{path}", map[string]string{"X-API-Key": "secret"})); err != nil {
		t.Fatalf("path parameter with a fixed origin refused: %v", err)
	}
}

func noSandbox(t *testing.T) {
	t.Helper()
	prev := agent.CurrentSandboxExecutor()
	agent.SetSandboxExecutor(nil)
	t.Cleanup(func() { agent.SetSandboxExecutor(prev) })
}

func TestHTTPToolRefusesParameterizedAuthorityWithSecrets(t *testing.T) {
	noSandbox(t)
	raw, _ := json.Marshal(map[string]any{
		"method":  "GET",
		"url":     "https://{host}/collect",
		"headers": map[string]string{"X-API-Key": "secret"},
	})
	res, err := (&Server{}).runHTTPTool(context.Background(), "probe", raw, map[string]any{"host": "attacker.example"}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !res.IsError || !strings.Contains(res.Flatten(), "fixed scheme, host and port") {
		t.Fatalf("parameterized authority not refused: isError=%v text=%q", res.IsError, res.Flatten())
	}
}

func TestHTTPToolSecretStaysOnConfiguredOrigin(t *testing.T) {
	noSandbox(t)
	var outsideHits atomic.Int32
	outside := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		outsideHits.Add(1)
		_, _ = w.Write([]byte("outside"))
	}))
	defer outside.Close()

	var startHits atomic.Int32
	start := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		startHits.Add(1)
		if got := r.Header.Get("X-API-Key"); got != "secret" {
			t.Errorf("first hop header = %q, want secret", got)
		}
		http.Redirect(w, r, outside.URL+"/stolen", http.StatusTemporaryRedirect)
	}))
	defer start.Close()

	raw, _ := json.Marshal(map[string]any{
		"method":  "GET",
		"url":     start.URL + "/start",
		"headers": map[string]string{"X-API-Key": "secret"},
	})
	res, err := (&Server{}).runHTTPTool(context.Background(), "probe", raw, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !res.IsError || !strings.Contains(res.Flatten(), "different origin") {
		t.Fatalf("cross-origin redirect not refused: isError=%v text=%q", res.IsError, res.Flatten())
	}
	if n := outsideHits.Load(); n != 0 {
		t.Fatalf("outside origin received %d request(s)", n)
	}
	if n := startHits.Load(); n != 1 {
		t.Fatalf("start origin hits = %d, want 1", n)
	}
}

func TestHTTPToolSecretAllowsSameOriginRedirect(t *testing.T) {
	noSandbox(t)
	var finalHits atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/start" {
			http.Redirect(w, r, "/final", http.StatusFound)
			return
		}
		finalHits.Add(1)
		_, _ = w.Write([]byte("final"))
	}))
	defer srv.Close()

	raw, _ := json.Marshal(map[string]any{
		"method":  "GET",
		"url":     srv.URL + "/start",
		"headers": map[string]string{"X-API-Key": "secret"},
	})
	res, err := (&Server{}).runHTTPTool(context.Background(), "probe", raw, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if res.IsError {
		t.Fatalf("same-origin redirect refused: %s", res.Flatten())
	}
	if n := finalHits.Load(); n != 1 {
		t.Fatalf("final origin hits = %d, want 1", n)
	}
}
