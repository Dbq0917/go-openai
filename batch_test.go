package openai_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/sashabaranov/go-openai"
	"github.com/sashabaranov/go-openai/internal/test/checks"
)

// batchChunkReader caps every Read at size bytes so callers can force line
// framing across artificial chunk boundaries, regardless of the underlying
// reader (a temporary file, strings.Reader, or an HTTP body).
type batchChunkReader struct {
	reader io.Reader
	size   int
}

func (r *batchChunkReader) Read(p []byte) (int, error) {
	buffer := p
	if r.size > 0 && r.size < len(p) {
		buffer = p[:r.size]
	}
	return r.reader.Read(buffer)
}

func collectBatchResults(t *testing.T, reader *openai.BatchResultReader) []*openai.BatchResult {
	t.Helper()
	results := make([]*openai.BatchResult, 0)
	err := reader.ForEach(func(result *openai.BatchResult) error {
		results = append(results, result)
		return nil
	})
	checks.NoErrorF(t, err, "BatchResultReader iteration error")
	return results
}

func batchResultIDs(results []*openai.BatchResult) []string {
	ids := make([]string, 0, len(results))
	for _, result := range results {
		ids = append(ids, result.CustomID)
	}
	return ids
}

func TestBatchResultReaderEmptyInputs(t *testing.T) {
	reader := openai.NewBatchResultReader(nil, nil)
	result, err := reader.Next()
	if !errors.Is(err, io.EOF) {
		t.Fatalf("expected io.EOF from empty reader, got result=%v err=%v", result, err)
	}
	if result != nil {
		t.Fatalf("expected nil result at EOF, got %+v", result)
	}
	if len(reader.BadLines()) != 0 {
		t.Fatalf("expected no bad lines, got %+v", reader.BadLines())
	}
}

func TestBatchResultReaderAlignsOutputAndErrorByCustomID(t *testing.T) {
	outputJSONL := strings.Join([]string{
		`{"id":"out_req_a","custom_id":"req-a","response":{"status_code":200,"request_id":"rid-a","body":{"ok":true}}}`,
		`{"id":"out_req_b","custom_id":"req-b","response":{"status_code":200,"request_id":"rid-b","body":{"ok":true}}}`,
		`{"id":"out_req_c","custom_id":"req-c","response":{"status_code":200,"request_id":"rid-c","body":{"ok":true}}}`,
	}, "\n") + "\n"
	// The error file is intentionally in a different order and contains a 413
	// body whose message carries an escaped line fold.
	errorJSONL := strings.Join([]string{
		`{"custom_id":"req-c","error":{"code":"413","message":"Request Entity Too Large\nfolded body line two"}}`,
		`{"custom_id":"req-a","error":{"code":"rate_limit_exceeded","message":"slow down"}}`,
		`{"custom_id":"req-d","error":{"code":"invalid_request_error","message":"missing field"}}`,
	}, "\n") + "\n"

	reader := openai.NewBatchResultReader(strings.NewReader(outputJSONL), strings.NewReader(errorJSONL))
	results := collectBatchResults(t, reader)

	wantIDs := []string{"req-a", "req-b", "req-c", "req-d"}
	if got := batchResultIDs(results); !reflect.DeepEqual(got, wantIDs) {
		t.Fatalf("aligned ids = %v, want %v", got, wantIDs)
	}

	first := results[0]
	if first.Source != openai.BatchResultSourceError {
		t.Errorf("req-a source = %q, want %q", first.Source, openai.BatchResultSourceError)
	}
	if first.Error == nil || first.Error.Code != "rate_limit_exceeded" {
		t.Errorf("req-a should win the error record: %+v", first)
	}
	if first.Output != nil {
		t.Errorf("error winner must not retain the output record: %+v", first.Output)
	}
	if first.LineNumber != 2 {
		t.Errorf("req-a error line number = %d, want 2", first.LineNumber)
	}

	second := results[1]
	if second.Source != openai.BatchResultSourceOutput || second.Output == nil {
		t.Errorf("req-b should come from the output file: %+v", second)
	}
	if second.Output.Response == nil || second.Output.Response.StatusCode != http.StatusOK {
		t.Errorf("req-b response not decoded: %+v", second.Output.Response)
	}
	if second.LineNumber != 2 {
		t.Errorf("req-b output line number = %d, want 2", second.LineNumber)
	}

	third := results[2]
	if third.Source != openai.BatchResultSourceError || third.Error == nil || third.Error.Code != "413" {
		t.Fatalf("req-c should be overridden by the 413 error record: %+v", third)
	}
	if !strings.Contains(third.Error.Message, "\nfolded body line two") {
		t.Errorf("folded 413 message was not preserved after JSON decode: %q", third.Error.Message)
	}
	if third.LineNumber != 1 {
		t.Errorf("req-c error line number = %d, want 1", third.LineNumber)
	}

	fourth := results[3]
	if fourth.Source != openai.BatchResultSourceError || fourth.Error == nil {
		t.Errorf("req-d should be emitted as an error-only key: %+v", fourth)
	} else if fourth.Error.Code != "invalid_request_error" {
		t.Errorf("req-d error code = %q, want invalid_request_error", fourth.Error.Code)
	}
	if fourth.LineNumber != 3 {
		t.Errorf("req-d error line number = %d, want 3", fourth.LineNumber)
	}

	if badLines := reader.BadLines(); len(badLines) != 0 {
		t.Errorf("expected no bad lines, got %+v", badLines)
	}
}

// TestBatchResultReaderBadLineCrossesChunkBoundaryInFile writes a real JSONL
// file, feeds it through a 5-byte chunking reader, and places a long
// malformed line across many chunks between valid lines. The bad line must be
// reported with its physical line number and reassembled raw bytes, while
// every valid line after it is still produced.
func TestBatchResultReaderBadLineCrossesChunkBoundaryInFile(t *testing.T) {
	badLine := `{"custom_id":"req-bad","error":{"code":"413","message":"` + strings.Repeat("x", 256) + `"`
	lines := []string{
		`{"custom_id":"req-before-1","response":{"status_code":200,"body":{"n":1}}}`,
		`{"custom_id":"req-before-2","response":{"status_code":200,"body":{"n":2}}}`,
		badLine,
		`{"custom_id":"req-after-1","response":{"status_code":200,"body":{"n":3}}}`,
		`{"custom_id":"req-after-2","response":{"status_code":200,"body":{"n":4}}}`,
	}
	content := strings.Join(lines, "\n") + "\n"

	path := filepath.Join(t.TempDir(), "batch-output.jsonl")
	if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
		t.Fatalf("write batch fixture file: %v", err)
	}
	file, err := os.Open(path)
	if err != nil {
		t.Fatalf("open batch fixture file: %v", err)
	}
	defer func() { _ = file.Close() }()

	handlerBadLines := make([]openai.BatchBadLine, 0, 1)
	reader := openai.NewBatchResultReader(
		&batchChunkReader{reader: file, size: 5},
		nil,
		openai.WithBatchBadLineHandler(func(badLine openai.BatchBadLine) {
			handlerBadLines = append(handlerBadLines, badLine)
		}),
	)

	results := collectBatchResults(t, reader)
	wantIDs := []string{"req-before-1", "req-before-2", "req-after-1", "req-after-2"}
	if got := batchResultIDs(results); !reflect.DeepEqual(got, wantIDs) {
		t.Fatalf("produced ids after bad line = %v, want %v", got, wantIDs)
	}

	for index, result := range results {
		if result.Output == nil || result.Output.Response == nil || result.Output.Response.StatusCode != http.StatusOK {
			t.Errorf("result %d (%s) was not fully decoded: %+v", index, result.CustomID, result)
		}
	}

	badLines := reader.BadLines()
	if len(badLines) != 1 {
		t.Fatalf("expected exactly one bad line, got %d: %+v", len(badLines), badLines)
	}
	bad := badLines[0]
	if bad.Source != openai.BatchResultSourceOutput {
		t.Errorf("bad line source = %q, want %q", bad.Source, openai.BatchResultSourceOutput)
	}
	if bad.LineNumber != 3 {
		t.Errorf("bad line number = %d, want 3", bad.LineNumber)
	}
	if bad.Err == nil {
		t.Error("bad line should carry the decode error")
	}
	if string(bad.Raw) != badLine {
		t.Errorf("reassembled bad line = %d bytes, want %d bytes; cross-chunk carry failed", len(bad.Raw), len(badLine))
	}

	if len(handlerBadLines) != 1 {
		t.Fatalf("bad-line handler received %d events, want 1: %+v", len(handlerBadLines), handlerBadLines)
	}
	if handlerBadLines[0].LineNumber != bad.LineNumber || handlerBadLines[0].Source != bad.Source {
		t.Errorf("handler event mismatch: %+v vs recorded %+v", handlerBadLines[0], bad)
	}
}

func TestBatchResultReaderStripsCRLFAcrossChunkBoundaries(t *testing.T) {
	crlfContent := strings.Join([]string{
		`{"custom_id":"req-crlf-1","response":{"status_code":200}}`,
		`{"custom_id":"req-crlf-2","response":{"status_code":201}}`,
	}, "\r\n") + "\r\n"

	chunkSizes := []int{1, 2, 3, 7, 64}
	for _, chunkSize := range chunkSizes {
		t.Run(fmt.Sprintf("chunk-size-%d", chunkSize), func(t *testing.T) {
			assertCRLFChunkProducesRecords(t, crlfContent, chunkSize)
		})
	}
}

func assertCRLFChunkProducesRecords(t *testing.T, content string, chunkSize int) {
	t.Helper()
	reader := openai.NewBatchResultReader(
		&batchChunkReader{reader: strings.NewReader(content), size: chunkSize},
		nil,
		openai.WithBatchChunkSize(4096),
	)
	results := collectBatchResults(t, reader)
	if len(results) != 2 {
		t.Fatalf("chunk size %d: expected 2 results, got %d", chunkSize, len(results))
	}
	for _, result := range results {
		if strings.ContainsRune(string(result.Raw), '\r') {
			t.Errorf("chunk size %d: carriage return leaked into JSON line for %s: %q", chunkSize, result.CustomID, result.Raw)
		}
		if result.Output == nil || result.Output.Response == nil {
			t.Fatalf("chunk size %d: record %s not decoded: %+v", chunkSize, result.CustomID, result)
		}
	}
	if results[0].CustomID != "req-crlf-1" || results[0].Output.Response.StatusCode != http.StatusOK {
		t.Errorf("first CRLF record mismatch: %+v", results[0])
	}
	if results[1].CustomID != "req-crlf-2" || results[1].Output.Response.StatusCode != http.StatusCreated {
		t.Errorf("second CRLF record mismatch: %+v", results[1])
	}
	if badLines := reader.BadLines(); len(badLines) != 0 {
		t.Errorf("chunk size %d: unexpected bad lines: %+v", chunkSize, badLines)
	}
}

func TestBatchResultReaderEmitsFinalLineWithoutTerminator(t *testing.T) {
	content := `{"custom_id":"req-first","response":{"status_code":200}}` + "\n" +
		`{"custom_id":"req-last","response":{"status_code":200}}`
	reader := openai.NewBatchResultReader(strings.NewReader(content), nil, openai.WithBatchChunkSize(16))
	results := collectBatchResults(t, reader)
	if len(results) != 2 {
		t.Fatalf("expected 2 results including unterminated final line, got %d", len(results))
	}
	last := results[1]
	if last.CustomID != "req-last" {
		t.Errorf("final custom_id = %q, want req-last", last.CustomID)
	}
	if last.LineNumber != 2 {
		t.Errorf("final line number = %d, want 2", last.LineNumber)
	}
	if last.Output == nil || last.Output.Response == nil || last.Output.Response.StatusCode != http.StatusOK {
		t.Errorf("unterminated final line was not decoded: %+v", last)
	}
	if badLines := reader.BadLines(); len(badLines) != 0 {
		t.Errorf("unexpected bad lines: %+v", badLines)
	}
}

func TestBatchResultReaderBadLineInErrorFileContinues(t *testing.T) {
	errorContent := strings.Join([]string{
		`{"custom_id":"req-err-1","error":{"code":"500","message":"boom"}}`,
		`{"custom_id":"req-err-bad","error":{"code":"413","message":"` + strings.Repeat("z", 128),
		`{"custom_id":"req-err-2","error":{"code":"429","message":"retry later"}}`,
	}, "\n") + "\n"
	outputContent := strings.Join([]string{
		`{"custom_id":"req-err-1","response":{"status_code":200}}`,
		`{"custom_id":"req-err-2","response":{"status_code":200}}`,
		`{"custom_id":"req-ok","response":{"status_code":200}}`,
	}, "\n") + "\n"

	reader := openai.NewBatchResultReader(
		&batchChunkReader{reader: strings.NewReader(outputContent), size: 4},
		&batchChunkReader{reader: strings.NewReader(errorContent), size: 4},
	)
	results := collectBatchResults(t, reader)

	wantIDs := []string{"req-err-1", "req-err-2", "req-ok"}
	if got := batchResultIDs(results); !reflect.DeepEqual(got, wantIDs) {
		t.Fatalf("ids = %v, want %v", got, wantIDs)
	}
	if results[0].Source != openai.BatchResultSourceError || results[0].Error == nil || results[0].Error.Code != "500" {
		t.Errorf("req-err-1 should use error file: %+v", results[0])
	}
	if results[1].Source != openai.BatchResultSourceError || results[1].Error == nil || results[1].Error.Code != "429" {
		t.Errorf("req-err-2 should use error file after the bad error line: %+v", results[1])
	}
	if results[2].Source != openai.BatchResultSourceOutput || results[2].Output == nil {
		t.Errorf("req-ok should remain an output record: %+v", results[2])
	}

	badLines := reader.BadLines()
	if len(badLines) != 1 {
		t.Fatalf("expected one bad error line, got %+v", badLines)
	}
	if badLines[0].Source != openai.BatchResultSourceError || badLines[0].LineNumber != 2 {
		t.Errorf("bad error line mismatch: %+v", badLines[0])
	}
}

func TestBatchResultReaderWithGetFileContentRawStream(t *testing.T) {
	outputJSONL := strings.Join([]string{
		`{"custom_id":"req-http-1","response":{"status_code":200,"body":{"answer":"ok"}}}`,
		`{"custom_id":"req-http-2","response":{"status_code":200,"body":{"answer":"ok"}}}`,
	}, "\n") + "\n"
	errorJSONL := `{"custom_id":"req-http-2","error":{"code":"413","message":"payload too large"}}` + "\n"

	client, server, teardown := setupOpenAITestServer()
	defer teardown()
	server.RegisterHandler("/v1/files/batch-output/content", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet {
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}
		w.Header().Set("Content-Type", "application/jsonl")
		_, _ = fmt.Fprint(w, outputJSONL)
	})
	server.RegisterHandler("/v1/files/batch-error/content", func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/jsonl")
		_, _ = fmt.Fprint(w, errorJSONL)
	})

	outputContent, err := client.GetFileContent(context.Background(), "batch-output")
	checks.NoErrorF(t, err, "GetFileContent output")
	defer func() { _ = outputContent.Close() }()

	errorContent, err := client.GetFileContent(context.Background(), "batch-error")
	checks.NoErrorF(t, err, "GetFileContent error")
	defer func() { _ = errorContent.Close() }()

	reader := openai.NewBatchResultReader(outputContent, errorContent)
	results := collectBatchResults(t, reader)

	if got := batchResultIDs(results); !reflect.DeepEqual(got, []string{"req-http-1", "req-http-2"}) {
		t.Fatalf("http-backed ids = %v", got)
	}
	if results[0].Source != openai.BatchResultSourceOutput || results[0].Output == nil {
		t.Errorf("req-http-1 should come from the raw output stream: %+v", results[0])
	}
	if results[1].Source != openai.BatchResultSourceError || results[1].Error == nil || results[1].Error.Code != "413" {
		t.Errorf("req-http-2 should be overridden by the raw error stream: %+v", results[1])
	}
	if badLines := reader.BadLines(); len(badLines) != 0 {
		t.Errorf("unexpected bad lines from HTTP fixtures: %+v", badLines)
	}
}

func TestUploadBatchFile(t *testing.T) {
	client, server, teardown := setupOpenAITestServer()
	defer teardown()

	server.RegisterHandler("/v1/files", handleCreateFile)
	req := openai.UploadBatchFileRequest{}
	req.AddChatCompletion("req-1", openai.ChatCompletionRequest{
		MaxTokens: 5,
		Model:     openai.GPT3Dot5Turbo,
		Messages: []openai.ChatCompletionMessage{
			{
				Role:    openai.ChatMessageRoleUser,
				Content: "Hello!",
			},
		},
	})
	_, err := client.UploadBatchFile(context.Background(), req)
	checks.NoError(t, err, "UploadBatchFile error")
}

func TestUploadBatchFileRequestAddResponse(t *testing.T) {
	request := &openai.UploadBatchFileRequest{}
	request.AddResponse("req-1", openai.CreateResponseRequest{
		Model: openai.GPT4o,
		Input: "Hello!",
	})

	var line map[string]any
	checks.NoError(t, json.Unmarshal(request.MarshalJSONL(), &line), "unmarshal response batch line")
	if line["custom_id"] != "req-1" || line["method"] != http.MethodPost {
		t.Errorf("unexpected response batch line: %#v", line)
	}
	if line["url"] != string(openai.BatchEndpointResponses) {
		t.Errorf("unexpected response batch endpoint: %v", line["url"])
	}
	body, ok := line["body"].(map[string]any)
	if !ok || body["input"] != "Hello!" || body["model"] != string(openai.GPT4o) {
		t.Errorf("unexpected response batch body: %#v", line["body"])
	}
}

func TestCreateBatch(t *testing.T) {
	client, server, teardown := setupOpenAITestServer()
	defer teardown()

	server.RegisterHandler("/v1/batches", handleBatchEndpoint)
	_, err := client.CreateBatch(context.Background(), openai.CreateBatchRequest{
		InputFileID:      "file-abc",
		Endpoint:         openai.BatchEndpointChatCompletions,
		CompletionWindow: "24h",
	})
	checks.NoError(t, err, "CreateBatch error")
}

func TestCreateBatchWithUploadFile(t *testing.T) {
	client, server, teardown := setupOpenAITestServer()
	defer teardown()
	server.RegisterHandler("/v1/files", handleCreateFile)
	server.RegisterHandler("/v1/batches", handleBatchEndpoint)
	req := openai.CreateBatchWithUploadFileRequest{
		Endpoint: openai.BatchEndpointChatCompletions,
	}
	req.AddChatCompletion("req-1", openai.ChatCompletionRequest{
		MaxTokens: 5,
		Model:     openai.GPT3Dot5Turbo,
		Messages: []openai.ChatCompletionMessage{
			{
				Role:    openai.ChatMessageRoleUser,
				Content: "Hello!",
			},
		},
	})
	_, err := client.CreateBatchWithUploadFile(context.Background(), req)
	checks.NoError(t, err, "CreateBatchWithUploadFile error")
}

func TestRetrieveBatch(t *testing.T) {
	client, server, teardown := setupOpenAITestServer()
	defer teardown()
	server.RegisterHandler("/v1/batches/file-id-1", handleRetrieveBatchEndpoint)
	_, err := client.RetrieveBatch(context.Background(), "file-id-1")
	checks.NoError(t, err, "RetrieveBatch error")
}

func TestCancelBatch(t *testing.T) {
	client, server, teardown := setupOpenAITestServer()
	defer teardown()
	server.RegisterHandler("/v1/batches/file-id-1/cancel", handleCancelBatchEndpoint)
	_, err := client.CancelBatch(context.Background(), "file-id-1")
	checks.NoError(t, err, "RetrieveBatch error")
}

func TestListBatch(t *testing.T) {
	client, server, teardown := setupOpenAITestServer()
	defer teardown()
	server.RegisterHandler("/v1/batches", handleBatchEndpoint)
	after := "batch_abc123"
	limit := 10
	_, err := client.ListBatch(context.Background(), &after, &limit)
	checks.NoError(t, err, "RetrieveBatch error")
}

func TestUploadBatchFileRequest_AddChatCompletion(t *testing.T) {
	type args struct {
		customerID string
		body       openai.ChatCompletionRequest
	}
	tests := []struct {
		name string
		args []args
		want []byte
	}{
		{"", []args{
			{
				customerID: "req-1",
				body: openai.ChatCompletionRequest{
					MaxTokens: 5,
					Model:     openai.GPT3Dot5Turbo,
					Messages: []openai.ChatCompletionMessage{
						{
							Role:    openai.ChatMessageRoleUser,
							Content: "Hello!",
						},
					},
				},
			},
			{
				customerID: "req-2",
				body: openai.ChatCompletionRequest{
					MaxTokens: 5,
					Model:     openai.GPT3Dot5Turbo,
					Messages: []openai.ChatCompletionMessage{
						{
							Role:    openai.ChatMessageRoleUser,
							Content: "Hello!",
						},
					},
				},
			},
		}, []byte("{\"custom_id\":\"req-1\",\"body\":{\"model\":\"gpt-3.5-turbo\",\"messages\":[{\"role\":\"user\",\"content\":\"Hello!\"}],\"max_tokens\":5,\"stream\":false},\"method\":\"POST\",\"url\":\"/v1/chat/completions\"}\n{\"custom_id\":\"req-2\",\"body\":{\"model\":\"gpt-3.5-turbo\",\"messages\":[{\"role\":\"user\",\"content\":\"Hello!\"}],\"max_tokens\":5,\"stream\":false},\"method\":\"POST\",\"url\":\"/v1/chat/completions\"}")}, //nolint:lll
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			r := &openai.UploadBatchFileRequest{}
			for _, arg := range tt.args {
				r.AddChatCompletion(arg.customerID, arg.body)
			}
			got := r.MarshalJSONL()
			if !reflect.DeepEqual(got, tt.want) {
				t.Errorf("Marshal() got = %v, want %v", got, tt.want)
			}
		})
	}
}

func TestUploadBatchFileRequest_AddCompletion(t *testing.T) {
	type args struct {
		customerID string
		body       openai.CompletionRequest
	}
	tests := []struct {
		name string
		args []args
		want []byte
	}{
		{"", []args{
			{
				customerID: "req-1",
				body: openai.CompletionRequest{
					Model: openai.GPT3Dot5Turbo,
					User:  "Hello",
				},
			},
			{
				customerID: "req-2",
				body: openai.CompletionRequest{
					Model: openai.GPT3Dot5Turbo,
					User:  "Hello",
				},
			},
		}, []byte("{\"custom_id\":\"req-1\",\"body\":{\"model\":\"gpt-3.5-turbo\",\"stream\":false,\"user\":\"Hello\"},\"method\":\"POST\",\"url\":\"/v1/completions\"}\n{\"custom_id\":\"req-2\",\"body\":{\"model\":\"gpt-3.5-turbo\",\"stream\":false,\"user\":\"Hello\"},\"method\":\"POST\",\"url\":\"/v1/completions\"}")}, //nolint:lll
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			r := &openai.UploadBatchFileRequest{}
			for _, arg := range tt.args {
				r.AddCompletion(arg.customerID, arg.body)
			}
			got := r.MarshalJSONL()
			if !reflect.DeepEqual(got, tt.want) {
				t.Errorf("Marshal() got = %v, want %v", got, tt.want)
			}
		})
	}
}

func TestUploadBatchFileRequest_AddEmbedding(t *testing.T) {
	type args struct {
		customerID string
		body       openai.EmbeddingRequest
	}
	tests := []struct {
		name string
		args []args
		want []byte
	}{
		{"", []args{
			{
				customerID: "req-1",
				body: openai.EmbeddingRequest{
					Model: openai.GPT3Dot5Turbo,
					Input: []string{"Hello", "World"},
				},
			},
			{
				customerID: "req-2",
				body: openai.EmbeddingRequest{
					Model: openai.AdaEmbeddingV2,
					Input: []string{"Hello", "World"},
				},
			},
		}, []byte("{\"custom_id\":\"req-1\",\"body\":{\"input\":[\"Hello\",\"World\"],\"model\":\"gpt-3.5-turbo\"},\"method\":\"POST\",\"url\":\"/v1/embeddings\"}\n{\"custom_id\":\"req-2\",\"body\":{\"input\":[\"Hello\",\"World\"],\"model\":\"text-embedding-ada-002\"},\"method\":\"POST\",\"url\":\"/v1/embeddings\"}")}, //nolint:lll
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			r := &openai.UploadBatchFileRequest{}
			for _, arg := range tt.args {
				r.AddEmbedding(arg.customerID, arg.body)
			}
			got := r.MarshalJSONL()
			if !reflect.DeepEqual(got, tt.want) {
				t.Errorf("Marshal() got = %v, want %v", got, tt.want)
			}
		})
	}
}

func handleBatchEndpoint(w http.ResponseWriter, r *http.Request) {
	if r.Method == http.MethodPost {
		_, _ = fmt.Fprintln(w, `{
			  "id": "batch_abc123",
			  "object": "batch",
			  "endpoint": "/v1/completions",
			  "errors": null,
			  "input_file_id": "file-abc123",
			  "completion_window": "24h",
			  "status": "completed",
			  "output_file_id": "file-cvaTdG",
			  "error_file_id": "file-HOWS94",
			  "created_at": 1711471533,
			  "in_progress_at": 1711471538,
			  "expires_at": 1711557933,
			  "finalizing_at": 1711493133,
			  "completed_at": 1711493163,
			  "failed_at": null,
			  "expired_at": null,
			  "cancelling_at": null,
			  "cancelled_at": null,
			  "request_counts": {
				"total": 100,
				"completed": 95,
				"failed": 5
			  },
			  "metadata": {
				"customer_id": "user_123456789",
				"batch_description": "Nightly eval job"
			  }
			}`)
	} else if r.Method == http.MethodGet {
		_, _ = fmt.Fprintln(w, `{
			  "object": "list",
			  "data": [
				{
				  "id": "batch_abc123",
				  "object": "batch",
				  "endpoint": "/v1/chat/completions",
				  "errors": null,
				  "input_file_id": "file-abc123",
				  "completion_window": "24h",
				  "status": "completed",
				  "output_file_id": "file-cvaTdG",
				  "error_file_id": "file-HOWS94",
				  "created_at": 1711471533,
				  "in_progress_at": 1711471538,
				  "expires_at": 1711557933,
				  "finalizing_at": 1711493133,
				  "completed_at": 1711493163,
				  "failed_at": null,
				  "expired_at": null,
				  "cancelling_at": null,
				  "cancelled_at": null,
				  "request_counts": {
					"total": 100,
					"completed": 95,
					"failed": 5
				  },
				  "metadata": {
					"customer_id": "user_123456789",
					"batch_description": "Nightly job"
				  }
				}
			  ],
			  "first_id": "batch_abc123",
			  "last_id": "batch_abc456",
			  "has_more": true
			}`)
	}
}

func handleRetrieveBatchEndpoint(w http.ResponseWriter, r *http.Request) {
	if r.Method == http.MethodGet {
		_, _ = fmt.Fprintln(w, `{
		  "id": "batch_abc123",
		  "object": "batch",
		  "endpoint": "/v1/completions",
		  "errors": null,
		  "input_file_id": "file-abc123",
		  "completion_window": "24h",
		  "status": "completed",
		  "output_file_id": "file-cvaTdG",
		  "error_file_id": "file-HOWS94",
		  "created_at": 1711471533,
		  "in_progress_at": 1711471538,
		  "expires_at": 1711557933,
		  "finalizing_at": 1711493133,
		  "completed_at": 1711493163,
		  "failed_at": null,
		  "expired_at": null,
		  "cancelling_at": null,
		  "cancelled_at": null,
		  "request_counts": {
			"total": 100,
			"completed": 95,
			"failed": 5
		  },
		  "metadata": {
			"customer_id": "user_123456789",
			"batch_description": "Nightly eval job"
		  }
		}`)
	}
}

func handleCancelBatchEndpoint(w http.ResponseWriter, r *http.Request) {
	if r.Method == http.MethodPost {
		_, _ = fmt.Fprintln(w, `{
		  "id": "batch_abc123",
		  "object": "batch",
		  "endpoint": "/v1/chat/completions",
		  "errors": null,
		  "input_file_id": "file-abc123",
		  "completion_window": "24h",
		  "status": "cancelling",
		  "output_file_id": null,
		  "error_file_id": null,
		  "created_at": 1711471533,
		  "in_progress_at": 1711471538,
		  "expires_at": 1711557933,
		  "finalizing_at": null,
		  "completed_at": null,
		  "failed_at": null,
		  "expired_at": null,
		  "cancelling_at": 1711475133,
		  "cancelled_at": null,
		  "request_counts": {
			"total": 100,
			"completed": 23,
			"failed": 1
		  },
		  "metadata": {
			"customer_id": "user_123456789",
			"batch_description": "Nightly eval job"
		  }
		}`)
	}
}
