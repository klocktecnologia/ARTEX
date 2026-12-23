package agent

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"strings"
	"testing"

	"github.com/Autumn-27/norma/llm"

	"github.com/Autumn-27/artex/llmrec"
)

const anthropicOKReply = `{"type":"message","role":"assistant","content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1}}`

// modelEndpoint stands in for the model API: it keeps the last request it was
// sent and answers with err when set, else with a valid Anthropic message.
type modelEndpoint struct {
	err           error
	body          []byte
	contentLength int64
}

func (m *modelEndpoint) RoundTrip(req *http.Request) (*http.Response, error) {
	if m.err != nil {
		return nil, m.err
	}
	body, err := io.ReadAll(req.Body)
	if err != nil {
		return nil, err
	}
	m.body, m.contentLength = body, req.ContentLength
	return &http.Response{
		StatusCode: http.StatusOK,
		Status:     "200 OK",
		Header:     http.Header{"Content-Type": {"application/json"}},
		Body:       io.NopCloser(strings.NewReader(anthropicOKReply)),
		Request:    req,
	}, nil
}

func agentTurn() llm.CompletionRequest {
	return llm.CompletionRequest{
		System:          []string{"you are a worker"},
		DynamicBoundary: 1,
		Messages:        []llm.Message{llm.UserText("probe <a> & <b>")},
		Tools:           []llm.ToolSchema{{Name: "Bash", Description: "run", InputSchema: map[string]any{"type": "object"}}},
	}
}

func completeThrough(ctx context.Context, t *testing.T, endpoint *modelEndpoint, baseURL string, req llm.CompletionRequest) error {
	t.Helper()
	t.Setenv("ANTHROPIC_BASE_URL", "")
	cfg := Config{Format: llm.FormatAnthropic, BaseURL: baseURL, APIKey: "test", Model: "claude-opus-5-5", HTTPTransport: endpoint}
	cfg.Retry.ConnectAttempts = -1
	provider, err := cfg.NewProvider()
	if err != nil {
		t.Fatalf("provider: %v", err)
	}
	_, _, _, err = provider.Complete(ctx, req)
	return err
}

func decodeBody(t *testing.T, raw []byte) map[string]any {
	t.Helper()
	var body map[string]any
	if err := json.Unmarshal(raw, &body); err != nil {
		t.Fatalf("the endpoint received invalid JSON: %v", err)
	}
	return body
}

// Without a top-level cache_control the API caches only tools and system, and
// bills the whole conversation again on every turn of the agent loop.
func TestAgentTurnCachesConversation(t *testing.T) {
	endpoint := &modelEndpoint{}
	if err := completeThrough(context.Background(), t, endpoint, "", agentTurn()); err != nil {
		t.Fatalf("complete: %v", err)
	}

	body := decodeBody(t, endpoint.body)
	cache, ok := body["cache_control"].(map[string]any)
	if !ok || cache["type"] != "ephemeral" {
		t.Fatalf("top-level cache_control = %v, want type ephemeral", body["cache_control"])
	}
	if endpoint.contentLength != int64(len(endpoint.body)) {
		t.Fatalf("Content-Length %d does not match the %d bytes sent", endpoint.contentLength, len(endpoint.body))
	}
	message := body["messages"].([]any)[0].(map[string]any)
	if text := message["content"].([]any)[0].(map[string]any)["text"]; text != "probe <a> & <b>" {
		t.Fatalf("message text changed on the wire: %q", text)
	}
	system := body["system"].([]any)[0].(map[string]any)
	if system["cache_control"] == nil {
		t.Fatal("the system prompt lost its own cache breakpoint")
	}
}

func TestConversationCacheIsNotRequested(t *testing.T) {
	oneShot := agentTurn()
	oneShot.Tools = nil

	cases := []struct {
		name    string
		baseURL string
		req     llm.CompletionRequest
	}{
		{"one-shot call without tools, never read back", "", oneShot},
		{"Anthropic-compatible gateway", "https://gateway.example.com", agentTurn()},
		{"host that only starts like the official one", "https://api.anthropic.com.example.com", agentTurn()},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			endpoint := &modelEndpoint{}
			if err := completeThrough(context.Background(), t, endpoint, c.baseURL, c.req); err != nil {
				t.Fatalf("complete: %v", err)
			}
			if got, present := decodeBody(t, endpoint.body)["cache_control"]; present {
				t.Fatalf("unexpected top-level cache_control %v", got)
			}
		})
	}
}

func TestRecordedRequestIsTheOneSent(t *testing.T) {
	endpoint := &modelEndpoint{}
	ctx, capt := llmrec.NewCapture(context.Background())
	if err := completeThrough(ctx, t, endpoint, "", agentTurn()); err != nil {
		t.Fatalf("complete: %v", err)
	}
	if capt.RawRequest() != string(endpoint.body) {
		t.Fatalf("recorded request differs from the one sent:\nrecorded %s\nsent     %s", capt.RawRequest(), endpoint.body)
	}
}

func TestCachedTurnReportsEndpointFailure(t *testing.T) {
	refused := errors.New("connection refused")
	err := completeThrough(context.Background(), t, &modelEndpoint{err: refused}, "", agentTurn())
	if !errors.Is(err, refused) {
		t.Fatalf("got %v, want the endpoint's own error", err)
	}
}
