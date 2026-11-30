package openai

import (
	"bufio"
	"bytes"
	"fmt"
	"io"
	"net/http"
	"regexp"

	utils "github.com/sashabaranov/go-openai/internal"
)

var (
	headerData  = regexp.MustCompile(`^data:\s*`)
	errorPrefix = regexp.MustCompile(`^data:\s*{"error":`)
)

type streamable interface {
	ChatCompletionStreamResponse | CompletionResponse | ResponseStreamEvent
}

type streamReader[T streamable] struct {
	emptyMessagesLimit uint
	isFinished         bool

	reader         *bufio.Reader
	response       *http.Response
	errAccumulator utils.ErrorAccumulator
	unmarshaler    utils.Unmarshaler

	httpHeader
}

func (stream *streamReader[T]) Recv() (response T, err error) {
	rawLine, err := stream.RecvRaw()
	if err != nil {
		return
	}

	err = stream.unmarshaler.Unmarshal(rawLine, &response)
	if err != nil {
		return
	}
	return response, nil
}

func (stream *streamReader[T]) RecvRaw() ([]byte, error) {
	if stream.isFinished {
		return nil, io.EOF
	}

	return stream.processLines()
}

//nolint:gocognit
func (stream *streamReader[T]) processLines() ([]byte, error) {
	var (
		emptyMessagesCount uint
		hasData            bool
		data               []byte
		hasErrorPrefix     bool
		hasMetadata        bool
	)

	for {
		rawLine, readErr := stream.reader.ReadBytes('\n')
		if readErr != nil && len(rawLine) == 0 {
			if hasData {
				return stream.dispatchEvent(data, hasErrorPrefix)
			}
			return stream.handleReadError(readErr)
		}

		noSpaceLine := bytes.TrimSpace(rawLine)
		if len(noSpaceLine) == 0 {
			if hasData {
				return stream.dispatchEvent(data, hasErrorPrefix)
			}
			if readErr != nil {
				return stream.handleReadError(readErr)
			}

			if hasMetadata {
				hasMetadata = false
				continue
			}

			if writeErr := stream.errAccumulator.Write(nil); writeErr != nil {
				return nil, writeErr
			}
			emptyMessagesCount++
			if emptyMessagesCount > stream.emptyMessagesLimit {
				return nil, ErrTooManyEmptyStreamMessages
			}

			continue
		}

		if isSSEMetadata(noSpaceLine) {
			hasMetadata = true
			if readErr != nil {
				if hasData {
					return stream.dispatchEvent(data, hasErrorPrefix)
				}
				return stream.handleReadError(readErr)
			}
			continue
		}

		hasMetadata = false
		if errorPrefix.Match(noSpaceLine) {
			hasErrorPrefix = true
		}
		if !headerData.Match(noSpaceLine) {
			writeErr := stream.errAccumulator.Write(noSpaceLine)
			if writeErr != nil {
				return nil, writeErr
			}
			emptyMessagesCount++
			if emptyMessagesCount > stream.emptyMessagesLimit {
				return nil, ErrTooManyEmptyStreamMessages
			}

			continue
		}

		noPrefixLine := headerData.ReplaceAll(noSpaceLine, nil)
		if string(noPrefixLine) == "[DONE]" {
			stream.isFinished = true
			return nil, io.EOF
		}

		if hasData {
			data = append(data, '\n')
		}
		data = append(data, noPrefixLine...)
		hasData = true
	}
}

func isSSEMetadata(line []byte) bool {
	return bytes.HasPrefix(line, []byte(":")) ||
		bytes.HasPrefix(line, []byte("event:")) ||
		bytes.HasPrefix(line, []byte("id:")) ||
		bytes.HasPrefix(line, []byte("retry:"))
}

func (stream *streamReader[T]) dispatchEvent(data []byte, hasErrorPrefix bool) ([]byte, error) {
	if !hasErrorPrefix {
		return data, nil
	}

	if err := stream.errAccumulator.Write(data); err != nil {
		return nil, err
	}
	respErr := stream.unmarshalError()
	// respErr.Error can be nil even when respErr itself isn't:
	// any payload that round-trips through unmarshaler.Unmarshal
	// (an empty object, an aborted partial frame after context
	// cancellation, etc.) ends up as a non-nil *ErrorResponse with
	// a nil Error field. Wrapping that produced the famously
	// useless "error, <nil>" message in #1060.
	if respErr != nil && respErr.Error != nil {
		return nil, fmt.Errorf("error, %w", respErr.Error)
	}

	return nil, nil
}

func (stream *streamReader[T]) handleReadError(readErr error) ([]byte, error) {
	respErr := stream.unmarshalError()
	if respErr != nil && respErr.Error != nil {
		return nil, fmt.Errorf("error, %w", respErr.Error)
	}
	return nil, readErr
}

func (stream *streamReader[T]) unmarshalError() (errResp *ErrorResponse) {
	errBytes := stream.errAccumulator.Bytes()
	if len(errBytes) == 0 {
		return
	}

	err := stream.unmarshaler.Unmarshal(errBytes, &errResp)
	if err != nil {
		errResp = nil
	}

	return
}

func (stream *streamReader[T]) Close() error {
	return stream.response.Body.Close()
}
