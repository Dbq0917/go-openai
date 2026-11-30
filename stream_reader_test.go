package openai //nolint:testpackage // testing private field

import (
	"bufio"
	"bytes"
	"errors"
	"io"
	"strings"
	"testing"

	utils "github.com/sashabaranov/go-openai/internal"
	"github.com/sashabaranov/go-openai/internal/test"
	"github.com/sashabaranov/go-openai/internal/test/checks"
)

var errTestUnmarshalerFailed = errors.New("test unmarshaler failed")

type failingUnMarshaller struct{}

func (*failingUnMarshaller) Unmarshal(_ []byte, _ any) error {
	return errTestUnmarshalerFailed
}

func TestStreamReaderReturnsUnmarshalerErrors(t *testing.T) {
	stream := &streamReader[ChatCompletionStreamResponse]{
		errAccumulator: utils.NewErrorAccumulator(),
		unmarshaler:    &failingUnMarshaller{},
	}

	respErr := stream.unmarshalError()
	if respErr != nil {
		t.Fatalf("Did not return nil with empty buffer: %v", respErr)
	}

	err := stream.errAccumulator.Write([]byte("{"))
	if err != nil {
		t.Fatalf("%+v", err)
	}

	respErr = stream.unmarshalError()
	if respErr != nil {
		t.Fatalf("Did not return nil when unmarshaler failed: %v", respErr)
	}
}

func TestStreamReaderReturnsErrTooManyEmptyStreamMessages(t *testing.T) {
	stream := &streamReader[ChatCompletionStreamResponse]{
		emptyMessagesLimit: 3,
		reader:             bufio.NewReader(bytes.NewReader([]byte("\n\n\n\n"))),
		errAccumulator:     utils.NewErrorAccumulator(),
		unmarshaler:        &utils.JSONUnmarshaler{},
	}
	_, err := stream.Recv()
	checks.ErrorIs(t, err, ErrTooManyEmptyStreamMessages, "Did not return error when recv failed", err.Error())
}

func TestStreamReaderReturnsErrTestErrorAccumulatorWriteFailed(t *testing.T) {
	stream := &streamReader[ChatCompletionStreamResponse]{
		reader: bufio.NewReader(bytes.NewReader([]byte("\n"))),
		errAccumulator: &utils.DefaultErrorAccumulator{
			Buffer: &test.FailingErrorBuffer{},
		},
		unmarshaler: &utils.JSONUnmarshaler{},
	}
	_, err := stream.Recv()
	checks.ErrorIs(t, err, test.ErrTestErrorAccumulatorWriteFailed, "Did not return error when write failed", err.Error())
}

func TestStreamReaderRecvRaw(t *testing.T) {
	stream := &streamReader[ChatCompletionStreamResponse]{
		reader: bufio.NewReader(bytes.NewReader([]byte("data: {\"key\": \"value\"}\n"))),
	}
	rawLine, err := stream.RecvRaw()
	if err != nil {
		t.Fatalf("Did not return raw line: %v", err)
	}
	if !bytes.Equal(rawLine, []byte("{\"key\": \"value\"}")) {
		t.Fatalf("Did not return raw line: %v", string(rawLine))
	}
}

func TestStreamReaderSkipsSSEMetadataWithoutCountingAsEmpty(t *testing.T) {
	stream := &streamReader[ChatCompletionStreamResponse]{
		emptyMessagesLimit: 1,
		reader: bufio.NewReader(bytes.NewReader([]byte(
			": heartbeat\n\n" +
				"event: message\n" +
				"id: 1\n" +
				"retry: 10\n" +
				"data: {\"key\": \"value\"}\n\n",
		))),
	}

	rawLine, err := stream.RecvRaw()
	if err != nil {
		t.Fatalf("Did not return raw line: %v", err)
	}
	if !bytes.Equal(rawLine, []byte("{\"key\": \"value\"}")) {
		t.Fatalf("Did not return raw line: %v", string(rawLine))
	}
}

func TestStreamReaderCombinesMultilineDataAtEventBoundary(t *testing.T) {
	stream := &streamReader[ChatCompletionStreamResponse]{
		emptyMessagesLimit: 1,
		reader: bufio.NewReader(bytes.NewReader([]byte(
			"data: {\"key\":\n" +
				"data: \"value\",\n" +
				"data: \"other\": \"value\"}\n\n" +
				"data: second\n\n",
		))),
	}

	rawLine, err := stream.RecvRaw()
	if err != nil {
		t.Fatalf("Did not return first event: %v", err)
	}
	expected := []byte("{\"key\":\n\"value\",\n\"other\": \"value\"}")
	if !bytes.Equal(rawLine, expected) {
		t.Fatalf("Unexpected first event: %q; expected %q", rawLine, expected)
	}

	rawLine, err = stream.RecvRaw()
	if err != nil {
		t.Fatalf("Did not return second event: %v", err)
	}
	if !bytes.Equal(rawLine, []byte("second")) {
		t.Fatalf("Unexpected second event: %q", rawLine)
	}
}

func TestStreamReaderUnmarshalsMultilineErrorPayload(t *testing.T) {
	stream := &streamReader[ChatCompletionStreamResponse]{
		emptyMessagesLimit: 1,
		reader: bufio.NewReader(bytes.NewReader([]byte(
			"data: {\"error\":\n" +
				"data: {\"message\":\"The server had an error\",\n" +
				"data: \"type\":\"server_error\",\"param\":null,\"code\":null}}\n\n",
		))),
		errAccumulator: utils.NewErrorAccumulator(),
		unmarshaler:    &utils.JSONUnmarshaler{},
	}

	_, err := stream.Recv()
	var apiErr *APIError
	if !errors.As(err, &apiErr) {
		t.Fatalf("Did not return APIError: %v", err)
	}
	if apiErr.Message != "The server had an error" {
		t.Fatalf("Unexpected APIError message: %q", apiErr.Message)
	}
}

func TestStreamReaderStopsImmediatelyAtDone(t *testing.T) {
	stream := &streamReader[ChatCompletionStreamResponse]{
		emptyMessagesLimit: 1,
		reader: bufio.NewReader(bytes.NewReader([]byte(
			"event: done\n" +
				"data: [DONE]\n" +
				"data: ignored\n\n",
		))),
	}

	_, err := stream.RecvRaw()
	checks.ErrorIs(t, err, io.EOF, "expected [DONE] to finish the stream")
	if !stream.isFinished {
		t.Fatal("stream was not marked finished")
	}
}

func TestStreamReaderSkipsHeartbeatComments(t *testing.T) {
	stream := &streamReader[ChatCompletionStreamResponse]{
		emptyMessagesLimit: 1,
		reader: bufio.NewReader(bytes.NewReader([]byte(
			strings.Repeat(": ping\n\n", 10) + "data: value\n\n",
		))),
	}

	rawLine, err := stream.RecvRaw()
	if err != nil {
		t.Fatalf("Did not return raw line: %v", err)
	}
	if !bytes.Equal(rawLine, []byte("value")) {
		t.Fatalf("Did not return raw line: %v", string(rawLine))
	}
}

// Regression for #1060. When the read aborts (context cancel, network
// reset, etc) and whatever was buffered in errAccumulator happens to
// parse as an ErrorResponse with a nil Error field, the stream used to
// surface a useless "error, <nil>" instead of the real read error.
func TestStreamReaderPropagatesReadErrorWhenErrorResponseIsEmpty(t *testing.T) {
	stream := &streamReader[ChatCompletionStreamResponse]{
		reader:         bufio.NewReader(bytes.NewReader([]byte(""))),
		errAccumulator: utils.NewErrorAccumulator(),
		unmarshaler:    &utils.JSONUnmarshaler{},
	}
	// Prime the accumulator with a payload that unmarshals successfully
	// into ErrorResponse{} but leaves the Error pointer nil. This mirrors
	// what we end up with after a partial SSE frame plus EOF.
	if err := stream.errAccumulator.Write([]byte("{}")); err != nil {
		t.Fatalf("write to accumulator: %v", err)
	}

	_, err := stream.Recv()
	checks.ErrorIs(t, err, io.EOF, "expected the underlying io.EOF to propagate")
}
