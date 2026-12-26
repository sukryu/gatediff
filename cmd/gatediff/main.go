package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"strings"

	"gatediff/internal/githubpr"
	"gatediff/internal/scanner"
)

func main() {
	diffPath := flag.String("diff", "", "Path to unified diff file (reads stdin if omitted and --pr-url is empty)")
	prURL := flag.String("pr-url", "", "Public GitHub PR URL (https://github.com/owner/repo/pull/123)")
	format := flag.String("format", "markdown", "Output format: markdown or json")
	exitOnBlocker := flag.Bool("exit-on-blocker", false, "Exit with code 1 when >=1 merge-blocker is found")
	localEngine := flag.String("local-engine", "", "Local cart-engine serve-v2 base URL for 100% offline Stage-2 witness verification (e.g. http://127.0.0.1:8097)")
	flag.Parse()

	ctx := context.Background()
	var rawDiff string
	var err error

	switch {
	case strings.TrimSpace(*prURL) != "":
		rawDiff, err = githubpr.FetchDiff(ctx, *prURL)
		if err != nil {
			fmt.Fprintf(os.Stderr, "gatediff error: %v\n", err)
			os.Exit(2)
		}
	case strings.TrimSpace(*diffPath) != "":
		b, readErr := os.ReadFile(*diffPath)
		if readErr != nil {
			fmt.Fprintf(os.Stderr, "gatediff error: %v\n", readErr)
			os.Exit(2)
		}
		rawDiff = string(b)
	default:
		b, readErr := io.ReadAll(io.LimitReader(os.Stdin, 4<<20))
		if readErr != nil {
			fmt.Fprintf(os.Stderr, "gatediff error: %v\n", readErr)
			os.Exit(2)
		}
		rawDiff = string(b)
	}

	llmCfg := scanner.LLMConfigFromEnv()
	if strings.TrimSpace(*localEngine) != "" {
		llmCfg = scanner.ApplyLocalEngine(llmCfg, *localEngine)
	}
	report := scanner.Scan(ctx, rawDiff, llmCfg)

	if strings.EqualFold(*format, "json") {
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		_ = enc.Encode(report)
	} else {
		fmt.Println(report.Markdown)
	}

	if *exitOnBlocker && len(report.Findings) > 0 {
		os.Exit(1)
	}
}
