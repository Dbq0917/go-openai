package openai

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
)

// BatchResultSource identifies the JSONL file that supplied the authoritative
// record of a BatchResult.
type BatchResultSource string

const (
	// BatchResultSourceOutput marks a record read from the batch output file.
	BatchResultSourceOutput BatchResultSource = "output"
	// BatchResultSourceError marks a record read from the batch error file.
	BatchResultSourceError BatchResultSource = "error"
)

const (
	defaultBatchChunkSize = 32768
	batchCR               = '\r'
	batchLF               = '\n'
)

// BatchOutputResponse is the per-request response envelope found in a batch
// output file line.
type BatchOutputResponse struct {
	StatusCode int             `json:"status_code"`
	RequestID  string          `json:"request_id,omitempty"`
	Body       json.RawMessage `json:"body,omitempty"`
}

// BatchErrorPayload is the error object carried by batch error and output
// lines.
type BatchErrorPayload struct {
	Code    string  `json:"code,omitempty"`
	Message string  `json:"message,omitempty"`
	Param   *string `json:"param,omitempty"`
	Line    *int    `json:"line,omitempty"`
}

// BatchOutputLine is one JSON object from a batch output JSONL file.
type BatchOutputLine struct {
	ID       string               `json:"id,omitempty"`
	CustomID string               `json:"custom_id"`
	Response *BatchOutputResponse `json:"response,omitempty"`
	Error    *BatchErrorPayload   `json:"error,omitempty"`
}

// BatchErrorLine is one JSON object from a batch error JSONL file.
type BatchErrorLine struct {
	CustomID string             `json:"custom_id"`
	Error    *BatchErrorPayload `json:"error,omitempty"`
}

// BatchResult is the aligned, authoritative record for one custom_id.
//
// When the same custom_id appears in both the output and the error file, the
// error file record wins and Source is BatchResultSourceError.
type BatchResult struct {
	CustomID   string
	Source     BatchResultSource
	LineNumber int
	Output     *BatchOutputLine
	Error      *BatchErrorPayload
	// Raw is the original JSONL line of the winning record, without its line
	// terminator or a trailing carriage return.
	Raw []byte
}

// Failed reports whether the authoritative record carries an error.
func (r *BatchResult) Failed() bool {
	return r != nil && r.Error != nil
}

// BatchBadLine describes a physical JSONL line that could not be decoded or
// did not carry a custom_id. The reader keeps going after reporting it.
type BatchBadLine struct {
	Source     BatchResultSource
	LineNumber int
	// Raw is the physical line content without its line terminator and
	// without a trailing carriage return.
	Raw []byte
	Err error
}

// BatchResultOption configures a BatchResultReader.
type BatchResultOption func(*batchResultConfig)

type batchResultConfig struct {
	chunkSize      int
	badLineHandler func(BatchBadLine)
}

// WithBatchChunkSize sets the size of the reads used while framing JSONL
// lines. The default is 32 KiB. Smaller values make chunk-boundary handling
// easier to exercise.
func WithBatchChunkSize(size int) BatchResultOption {
	return func(config *batchResultConfig) {
		if size > 0 {
			config.chunkSize = size
		}
	}
}

// WithBatchBadLineHandler registers a callback invoked for every physical
// line that cannot be turned into a batch record. The callback receives the
// file source and the 1-based physical line number.
func WithBatchBadLineHandler(handler func(BatchBadLine)) BatchResultOption {
	return func(config *batchResultConfig) {
		config.badLineHandler = handler
	}
}

// BatchResultReader streams batch output and error JSONL files and aligns
// their records by custom_id.
//
// The error file is indexed by custom_id (it only contains failed requests)
// while the output file is framed and decoded one line at a time, so a
// multi-gigabyte output file never has to be materialized in memory. Lines
// split across reads are reassembled, a final line without a trailing newline
// is still emitted, and CRLF line endings never leave a carriage return inside
// the JSON payload. Malformed lines are reported through BadLines or the
// configured handler with their line number and do not stop iteration.
type BatchResultReader struct {
	output      *batchLineFramer
	errorStream *batchLineFramer
	config      batchResultConfig

	errorIndex  map[string]*batchErrorEntry
	errorOrder  []string
	seenOutput  map[string]struct{}
	errorCursor int
	phase       batchReaderPhase
	badLines    []BatchBadLine
}

type batchReaderPhase int

const (
	batchPhaseIndexErrors batchReaderPhase = iota
	batchPhaseOutput
	batchPhaseErrorOnly
	batchPhaseDone
)

type batchErrorEntry struct {
	lineNumber int
	line       *BatchErrorLine
	raw        []byte
}

// NewBatchResultReader creates a reader aligning outputFile and errorFile by
// custom_id. Either reader may be nil when the corresponding batch file is
// absent. The readers are not closed by the returned reader; the caller keeps
// ownership of any io.Closer, for example a RawResponse from
// Client.GetFileContent.
func NewBatchResultReader(outputFile, errorFile io.Reader, options ...BatchResultOption) *BatchResultReader {
	config := batchResultConfig{chunkSize: defaultBatchChunkSize}
	for _, option := range options {
		option(&config)
	}
	if config.chunkSize <= 0 {
		config.chunkSize = defaultBatchChunkSize
	}

	reader := &BatchResultReader{
		config:     config,
		errorIndex: make(map[string]*batchErrorEntry),
		seenOutput: make(map[string]struct{}),
	}
	if outputFile != nil {
		reader.output = newBatchLineFramer(outputFile, config.chunkSize)
	}
	if errorFile != nil {
		reader.errorStream = newBatchLineFramer(errorFile, config.chunkSize)
	}
	return reader
}

// Next returns the next aligned BatchResult. It returns io.EOF when every
// record from both files has been produced. A non-EOF error indicates a
// failure reading the underlying stream, not a bad JSONL line.
func (r *BatchResultReader) Next() (*BatchResult, error) {
	for {
		switch r.phase {
		case batchPhaseIndexErrors:
			if err := r.indexErrorFile(); err != nil {
				return nil, err
			}
			r.phase = batchPhaseOutput
		case batchPhaseOutput:
			result, err := r.nextOutputResult()
			if errors.Is(err, io.EOF) {
				r.phase = batchPhaseErrorOnly
				continue
			}
			if err != nil {
				return nil, err
			}
			return result, nil
		case batchPhaseErrorOnly:
			result, err := r.nextErrorOnlyResult()
			if errors.Is(err, io.EOF) {
				r.phase = batchPhaseDone
				return nil, io.EOF
			}
			if err != nil {
				return nil, err
			}
			return result, nil
		case batchPhaseDone:
			return nil, io.EOF
		}
	}
}

// ForEach calls fn for every aligned result in production order. Iteration
// stops early when fn returns an error, which ForEach returns unchanged.
func (r *BatchResultReader) ForEach(fn func(*BatchResult) error) error {
	for {
		result, err := r.Next()
		if errors.Is(err, io.EOF) {
			return nil
		}
		if err != nil {
			return err
		}
		if fnErr := fn(result); fnErr != nil {
			return fnErr
		}
	}
}

// BadLines returns every unprocessable physical line encountered so far, in
// encounter order.
func (r *BatchResultReader) BadLines() []BatchBadLine {
	return r.badLines
}

func (r *BatchResultReader) indexErrorFile() error {
	if r.errorStream == nil {
		return nil
	}
	for {
		line, lineNumber, err := r.errorStream.NextLine()
		if errors.Is(err, io.EOF) {
			return nil
		}
		if err != nil {
			return err
		}
		if isBlankBatchLine(line) {
			continue
		}

		var entry BatchErrorLine
		if unmarshalErr := json.Unmarshal(line, &entry); unmarshalErr != nil {
			r.reportBad(BatchBadLine{
				Source:     BatchResultSourceError,
				LineNumber: lineNumber,
				Raw:        cloneBatchBytes(line),
				Err:        fmt.Errorf("decode batch error line %d: %w", lineNumber, unmarshalErr),
			})
			continue
		}
		if entry.CustomID == "" {
			r.reportBad(BatchBadLine{
				Source:     BatchResultSourceError,
				LineNumber: lineNumber,
				Raw:        cloneBatchBytes(line),
				Err:        fmt.Errorf("batch error line %d is missing custom_id", lineNumber),
			})
			continue
		}
		if _, exists := r.errorIndex[entry.CustomID]; exists {
			continue
		}
		r.errorIndex[entry.CustomID] = &batchErrorEntry{
			lineNumber: lineNumber,
			line:       &entry,
			raw:        cloneBatchBytes(line),
		}
		r.errorOrder = append(r.errorOrder, entry.CustomID)
	}
}

func (r *BatchResultReader) nextOutputResult() (*BatchResult, error) {
	if r.output == nil {
		return nil, io.EOF
	}
	for {
		line, lineNumber, err := r.output.NextLine()
		if errors.Is(err, io.EOF) {
			return nil, io.EOF
		}
		if err != nil {
			return nil, err
		}
		if isBlankBatchLine(line) {
			continue
		}

		var output BatchOutputLine
		if unmarshalErr := json.Unmarshal(line, &output); unmarshalErr != nil {
			r.reportBad(BatchBadLine{
				Source:     BatchResultSourceOutput,
				LineNumber: lineNumber,
				Raw:        cloneBatchBytes(line),
				Err:        fmt.Errorf("decode batch output line %d: %w", lineNumber, unmarshalErr),
			})
			continue
		}
		if output.CustomID == "" {
			r.reportBad(BatchBadLine{
				Source:     BatchResultSourceOutput,
				LineNumber: lineNumber,
				Raw:        cloneBatchBytes(line),
				Err:        fmt.Errorf("batch output line %d is missing custom_id", lineNumber),
			})
			continue
		}

		r.seenOutput[output.CustomID] = struct{}{}
		if entry, ok := r.errorIndex[output.CustomID]; ok {
			return &BatchResult{
				CustomID:   output.CustomID,
				Source:     BatchResultSourceError,
				LineNumber: entry.lineNumber,
				Error:      entry.line.Error,
				Raw:        entry.raw,
			}, nil
		}
		return &BatchResult{
			CustomID:   output.CustomID,
			Source:     BatchResultSourceOutput,
			LineNumber: lineNumber,
			Output:     &output,
			Error:      output.Error,
			Raw:        cloneBatchBytes(line),
		}, nil
	}
}

func (r *BatchResultReader) nextErrorOnlyResult() (*BatchResult, error) {
	for r.errorCursor < len(r.errorOrder) {
		customID := r.errorOrder[r.errorCursor]
		r.errorCursor++
		if _, seen := r.seenOutput[customID]; seen {
			continue
		}
		entry := r.errorIndex[customID]
		return &BatchResult{
			CustomID:   customID,
			Source:     BatchResultSourceError,
			LineNumber: entry.lineNumber,
			Error:      entry.line.Error,
			Raw:        entry.raw,
		}, nil
	}
	return nil, io.EOF
}

func (r *BatchResultReader) reportBad(badLine BatchBadLine) {
	r.badLines = append(r.badLines, badLine)
	if r.config.badLineHandler != nil {
		r.config.badLineHandler(badLine)
	}
}

// batchLineFramer turns an arbitrary byte stream into physical lines. A line
// that is only partially available in the current read stays in pending and
// is combined with the next chunk.
type batchLineFramer struct {
	reader  io.Reader
	chunk   []byte
	pending []byte
	lineNo  int
	eof     bool
}

func newBatchLineFramer(reader io.Reader, chunkSize int) *batchLineFramer {
	return &batchLineFramer{
		reader: reader,
		chunk:  make([]byte, chunkSize),
	}
}

// NextLine returns the next physical line with its LF and a possible trailing
// CR removed. Line numbers are 1-based and count every physical line, including
// blank ones. io.EOF is returned once the stream is exhausted and no line
// remains.
func (f *batchLineFramer) NextLine() ([]byte, int, error) {
	for {
		if index := bytes.IndexByte(f.pending, batchLF); index >= 0 {
			line := cloneBatchBytes(f.pending[:index])
			f.pending = cloneBatchBytes(f.pending[index+1:])
			line = trimTrailingCR(line)
			f.lineNo++
			return line, f.lineNo, nil
		}
		if f.eof {
			if len(f.pending) == 0 {
				return nil, f.lineNo, io.EOF
			}
			line := cloneBatchBytes(f.pending)
			f.pending = nil
			line = trimTrailingCR(line)
			f.lineNo++
			return line, f.lineNo, nil
		}

		readCount, readErr := f.reader.Read(f.chunk)
		if readCount > 0 {
			f.pending = append(f.pending, f.chunk[:readCount]...)
		}
		if readErr != nil {
			if errors.Is(readErr, io.EOF) {
				f.eof = true
				continue
			}
			return nil, f.lineNo, readErr
		}
	}
}

func trimTrailingCR(line []byte) []byte {
	if len(line) > 0 && line[len(line)-1] == batchCR {
		return line[:len(line)-1]
	}
	return line
}

func isBlankBatchLine(line []byte) bool {
	return len(bytes.TrimSpace(line)) == 0
}

func cloneBatchBytes(source []byte) []byte {
	return append([]byte(nil), source...)
}
