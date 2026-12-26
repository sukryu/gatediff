package scanner

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"strings"
	"time"
)

// LLMConfig configures the optional Stage-2 LLM witness cross-verifier.
type LLMConfig struct {
	URL       string
	APIKey    string
	Model     string
	Timeout   time.Duration
	WipeAfter bool
}

// LocalEngineReceipt captures zero-egress & hardware VRAM amnesia telemetry returned by cart-engine serve-v2.
type LocalEngineReceipt struct {
	Engine             string  `json:"engine,omitempty"`
	Model              string  `json:"model,omitempty"`
	Backend            string  `json:"backend,omitempty"`
	ZeroMultiply       bool    `json:"zero_multiply,omitempty"`
	DecodeTokPerSec    float64 `json:"decode_tok_per_sec,omitempty"`
	PromptTokens       int     `json:"prompt_tokens,omitempty"`
	GeneratedTokens    int     `json:"generated_tokens,omitempty"`
	GPUVramWipedBytes  int64   `json:"gpu_vram_wiped_bytes,omitempty"`
	GPUResidualOr      uint32  `json:"gpu_residual_or"`
	VramWipeVerified   bool    `json:"vram_wipe_verified,omitempty"`
	MountedCartridgeID string  `json:"mounted_cartridge_id,omitempty"`
}

// ApplyLocalEngine configures LLMConfig to target a local cart-engine serve-v2 daemon
// with per-request hardware GPU VRAM amnesia enabled.
func ApplyLocalEngine(cfg LLMConfig, endpoint string) LLMConfig {
	ep := strings.TrimRight(strings.TrimSpace(endpoint), "/")
	if ep == "" {
		return cfg
	}
	if !strings.HasSuffix(ep, "/v1/chat/completions") {
		ep += "/v1/chat/completions"
	}
	cfg.URL = ep
	cfg.WipeAfter = true
	cfg.Timeout = 60 * time.Second
	if cfg.Model == "" || cfg.Model == "default" {
		cfg.Model = "local-tbase2"
	}
	return cfg
}

// LLMConfigFromEnv reads optional OpenAI-compatible LLM settings from environment variables.
func LLMConfigFromEnv() LLMConfig {
	url := strings.TrimSpace(os.Getenv("GATEDIFF_LLM_URL"))
	model := strings.TrimSpace(os.Getenv("GATEDIFF_LLM_MODEL"))
	if model == "" {
		model = "default"
	}
	cfg := LLMConfig{
		URL:     url,
		APIKey:  strings.TrimSpace(os.Getenv("GATEDIFF_LLM_KEY")),
		Model:   model,
		Timeout: 12 * time.Second,
	}
	if cfg.URL == "" {
		if localEp := strings.TrimSpace(os.Getenv("GATEDIFF_LOCAL_ENGINE")); localEp != "" {
			cfg = ApplyLocalEngine(cfg, localEp)
		}
	}
	return cfg
}

// Enabled reports whether an external/local OpenAI-compatible LLM verifier is configured.
func (c LLMConfig) Enabled() bool {
	return strings.TrimSpace(c.URL) != ""
}

type chatRequest struct {
	Model          string        `json:"model"`
	Temperature    float64       `json:"temperature"`
	MaxTokens      int           `json:"max_tokens"`
	Messages       []chatMessage `json:"messages"`
	ResponseFormat any           `json:"response_format,omitempty"`
	WipeAfter      bool          `json:"wipe_after,omitempty"`
}

type chatMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type chatResponse struct {
	Choices []struct {
		Message struct {
			Content string `json:"content"`
		} `json:"message"`
	} `json:"choices"`
	CartTelemetry *LocalEngineReceipt `json:"cart_telemetry,omitempty"`
}

type witnessDecision struct {
	Verdict string `json:"verdict"`
	Witness string `json:"witness"`
	Patch   string `json:"patch"`
}

// VerifyWithLLM cross-checks Stage-1 findings against an OpenAI-compatible endpoint (local SLM or cloud API).
// Returns (confirmedFindings, droppedCount, anySuccess). Falls back gracefully on errors.
func VerifyWithLLM(ctx context.Context, cfg LLMConfig, findings []Finding, rawDiff string) ([]Finding, int, bool) {
	verified, dropped, anyOK, _ := VerifyWithLLMTelemetry(ctx, cfg, findings, rawDiff)
	return verified, dropped, anyOK
}

// VerifyWithLLMTelemetry cross-checks Stage-1 findings and also aggregates local cart-engine telemetry
// (zero-multiply backend, throughput, hardware-verified GPU VRAM wipe bytes and residual OR).
func VerifyWithLLMTelemetry(ctx context.Context, cfg LLMConfig, findings []Finding, rawDiff string) ([]Finding, int, bool, *LocalEngineReceipt) {
	if !cfg.Enabled() || len(findings) == 0 {
		return findings, 0, false, nil
	}
	timeout := cfg.Timeout
	if timeout <= 0 {
		timeout = 12 * time.Second
	}
	client := &http.Client{Timeout: timeout}

	diffPreview := rawDiff
	if len(diffPreview) > 4000 {
		diffPreview = diffPreview[:4000] + "\n...[truncated]"
	}

	verified := make([]Finding, 0, len(findings))
	dropped := 0
	anyOK := false
	var aggReceipt *LocalEngineReceipt

	for _, f := range findings {
		dec, tel, err := verifySingleFinding(ctx, client, cfg, f, diffPreview)
		if tel != nil {
			if aggReceipt == nil {
				cp := *tel
				aggReceipt = &cp
			} else {
				aggReceipt.GPUVramWipedBytes += tel.GPUVramWipedBytes
				aggReceipt.GPUResidualOr |= tel.GPUResidualOr
				aggReceipt.VramWipeVerified = aggReceipt.VramWipeVerified && tel.VramWipeVerified
				aggReceipt.PromptTokens += tel.PromptTokens
				aggReceipt.GeneratedTokens += tel.GeneratedTokens
				if tel.DecodeTokPerSec > 0 {
					aggReceipt.DecodeTokPerSec = tel.DecodeTokPerSec
				}
			}
		}
		if err != nil {
			// Fail safe: keep deterministic Stage-1 finding if LLM is offline/times out.
			verified = append(verified, f)
			continue
		}
		anyOK = true
		if strings.EqualFold(strings.TrimSpace(dec.Verdict), "FALSE_POSITIVE") {
			dropped++
			continue
		}
		f.VerifiedBy = "stage2_llm_witness"
		if strings.TrimSpace(dec.Witness) != "" {
			f.Witness = strings.TrimSpace(dec.Witness)
		}
		if strings.TrimSpace(dec.Patch) != "" {
			f.FixSuggestion = strings.TrimSpace(dec.Patch)
		}
		verified = append(verified, f)
	}
	return verified, dropped, anyOK, aggReceipt
}

func verifySingleFinding(ctx context.Context, client *http.Client, cfg LLMConfig, f Finding, diffPreview string) (witnessDecision, *LocalEngineReceipt, error) {
	prompt := fmt.Sprintf(
		"You are a strict security & critical-bug PR verifier. Never emit style nits.\n"+
			"Candidate finding:\n- Rule: %s\n- File: %s:%d\n- Snippet: %s\n- Reason: %s\n\n"+
			"Diff context:\n```diff\n%s\n```\n\n"+
			"Reply ONLY as compact JSON: {\"verdict\":\"CONFIRMED\"|\"FALSE_POSITIVE\",\"witness\":\"1-sentence exploit/failure trigger\",\"patch\":\"1-sentence minimal fix\"}",
		f.RuleID, f.File, f.Line, f.CodeSnippet, f.WhyBlocker, diffPreview,
	)

	reqBody := chatRequest{
		Model:       cfg.Model,
		Temperature: 0.0,
		MaxTokens:   220,
		Messages: []chatMessage{
			{Role: "system", Content: "Respond only with valid JSON matching the requested schema."},
			{Role: "user", Content: prompt},
		},
		WipeAfter: cfg.WipeAfter,
	}
	raw, err := json.Marshal(reqBody)
	if err != nil {
		return witnessDecision{}, nil, err
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, cfg.URL, bytes.NewReader(raw))
	if err != nil {
		return witnessDecision{}, nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	if cfg.APIKey != "" {
		req.Header.Set("Authorization", "Bearer "+cfg.APIKey)
	}

	resp, err := client.Do(req)
	if err != nil {
		return witnessDecision{}, nil, err
	}
	defer resp.Body.Close()

	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return witnessDecision{}, nil, fmt.Errorf("llm http %d", resp.StatusCode)
	}
	body, err := io.ReadAll(io.LimitReader(resp.Body, 64*1024))
	if err != nil {
		return witnessDecision{}, nil, err
	}
	var parsed chatResponse
	if err := json.Unmarshal(body, &parsed); err != nil || len(parsed.Choices) == 0 {
		return witnessDecision{}, nil, fmt.Errorf("invalid llm response")
	}

	content := strings.TrimSpace(parsed.Choices[0].Message.Content)
	content = strings.TrimPrefix(content, "```json")
	content = strings.TrimPrefix(content, "```")
	content = strings.TrimSuffix(content, "```")
	content = strings.TrimSpace(content)

	var dec witnessDecision
	if err := json.Unmarshal([]byte(content), &dec); err != nil {
		start := strings.Index(content, "{")
		end := strings.LastIndex(content, "}")
		if start >= 0 && end > start {
			if err2 := json.Unmarshal([]byte(content[start:end+1]), &dec); err2 != nil {
				return witnessDecision{}, parsed.CartTelemetry, err2
			}
		} else {
			return witnessDecision{}, parsed.CartTelemetry, err
		}
	}
	if strings.TrimSpace(dec.Verdict) == "" {
		return witnessDecision{}, parsed.CartTelemetry, fmt.Errorf("empty verdict in llm json")
	}
	return dec, parsed.CartTelemetry, nil
}
