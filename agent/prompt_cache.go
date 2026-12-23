package agent

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
)

// anthropicAPIHost is the only host known to accept a top-level cache_control.
// Anthropic-compatible gateways may reject the field, so they never get it.
const anthropicAPIHost = "api.anthropic.com"

// conversationCacheTransport asks the Anthropic API to cache the conversation of
// an agent loop. Norma marks only the system prompt, which leaves the growing
// message history billed in full on every turn. The top-level cache_control makes
// the API keep a breakpoint on the last block and move it forward each turn.
type conversationCacheTransport struct{ base http.RoundTripper }

// RoundTrip sends req through the base transport, with the conversation cache
// requested when req is an agent turn. It returns the base transport's response
// and error, or an error when the request body cannot be read or rebuilt.
func (t conversationCacheTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	if req.URL.Host != anthropicAPIHost || req.Body == nil {
		return t.base.RoundTrip(req)
	}
	raw, err := io.ReadAll(req.Body)
	_ = req.Body.Close()
	if err != nil {
		return nil, fmt.Errorf("read model request: %w", err)
	}
	body, err := withConversationCache(raw)
	if err != nil {
		return nil, err
	}
	out := req.Clone(req.Context())
	out.Body = io.NopCloser(bytes.NewReader(body))
	out.GetBody = func() (io.ReadCloser, error) { return io.NopCloser(bytes.NewReader(body)), nil }
	out.ContentLength = int64(len(body))
	return t.base.RoundTrip(out)
}

// withConversationCache returns the Messages request raw with a top-level
// cache_control. A request without tools is a one-shot call whose prefix is never
// read back, so it is returned unchanged and pays no cache write. It returns an
// error when raw is not a JSON object.
func withConversationCache(raw []byte) ([]byte, error) {
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(raw, &fields); err != nil {
		return nil, fmt.Errorf("decode model request: %w", err)
	}
	if _, isAgentTurn := fields["tools"]; !isAgentTurn {
		return raw, nil
	}
	fields["cache_control"] = json.RawMessage(`{"type":"ephemeral"}`)
	body, err := json.Marshal(fields)
	if err != nil {
		return nil, fmt.Errorf("encode model request: %w", err)
	}
	return body, nil
}
