package openai

import (
	"sort"
	"strings"
)

// ChatCompletionStreamFinalizer reassembles the incremental chunks of a
// ChatCompletionStream into complete, per-candidate results.
//
// A streaming request that opens several candidates (for example n > 1)
// returns all of them in one SSE stream, and a candidate may itself emit
// several parallel tool calls. Fragments of different candidates and calls
// are interleaved on the wire: continuation fragments of a tool call only
// carry the call index and argument deltas, while the candidate is identified
// by the choice index. The finalizer therefore keeps an independent
// accumulator for every (choice index, tool call index) pair and appends
// argument deltas only to the call they belong to.
//
// The finalizer is a frame sink and never reads from or wraps the stream.
// Keep calling ChatCompletionStream.Recv in the usual loop so that every
// chunk is handled as soon as it arrives (the first chunk stays immediately
// visible instead of being held back until the whole stream completes); pass
// each received chunk to Add and call Finalize after Recv returns io.EOF.
// The returned ChatCompletionStreamResponse is the closing frame: its choices
// carry the merged text and complete tool calls, and its Usage is taken only
// from the chunk whose choices array is empty (the stream_options
// include_usage summary frame).
type ChatCompletionStreamFinalizer struct {
	meta    ChatCompletionStreamResponse
	choices map[int]*chatStreamChoiceFinalizer
	usage   *Usage
}

// NewChatCompletionStreamFinalizer creates an empty ChatCompletionStreamFinalizer.
func NewChatCompletionStreamFinalizer() *ChatCompletionStreamFinalizer {
	return &ChatCompletionStreamFinalizer{
		choices: make(map[int]*chatStreamChoiceFinalizer),
	}
}

// Add merges one streamed chunk into the finalizer. Chunks are fed in the
// order returned by ChatCompletionStream.Recv; interleaved candidates and
// tool calls are routed and merged by their indexes.
func (f *ChatCompletionStreamFinalizer) Add(chunk ChatCompletionStreamResponse) {
	f.mergeMetadata(chunk)

	// The usage summary frame is the only chunk with an empty choices array.
	// Usage attached to any other chunk is ignored, even if a provider fills
	// it in.
	if len(chunk.Choices) == 0 {
		if chunk.Usage != nil {
			usage := *chunk.Usage
			f.usage = &usage
		}
		return
	}

	for i := range chunk.Choices {
		f.addChoice(chunk.Choices[i])
	}
}

// Finalize returns the merged closing frame. Choices are ordered by index and
// every choice delta contains the fully reassembled content and tool calls.
// Finalize builds a fresh result on each call and does not consume the
// finalizer.
func (f *ChatCompletionStreamFinalizer) Finalize() ChatCompletionStreamResponse {
	result := f.meta
	result.Choices = f.finalizeChoices()
	result.Usage = f.usage
	return result
}

func (f *ChatCompletionStreamFinalizer) mergeMetadata(chunk ChatCompletionStreamResponse) {
	if chunk.ID != "" {
		f.meta.ID = chunk.ID
	}
	if chunk.Object != "" {
		f.meta.Object = chunk.Object
	}
	if chunk.Created != 0 {
		f.meta.Created = chunk.Created
	}
	if chunk.Model != "" {
		f.meta.Model = chunk.Model
	}
	if chunk.SystemFingerprint != "" {
		f.meta.SystemFingerprint = chunk.SystemFingerprint
	}
	if len(chunk.PromptAnnotations) > 0 {
		f.meta.PromptAnnotations = chunk.PromptAnnotations
	}
	if len(chunk.PromptFilterResults) > 0 {
		f.meta.PromptFilterResults = chunk.PromptFilterResults
	}
}

func (f *ChatCompletionStreamFinalizer) addChoice(choice ChatCompletionStreamChoice) {
	accumulator, ok := f.choices[choice.Index]
	if !ok {
		accumulator = &chatStreamChoiceFinalizer{index: choice.Index}
		f.choices[choice.Index] = accumulator
	}
	accumulator.merge(choice)
}

func (f *ChatCompletionStreamFinalizer) finalizeChoices() []ChatCompletionStreamChoice {
	indexes := make([]int, 0, len(f.choices))
	for index := range f.choices {
		indexes = append(indexes, index)
	}
	sort.Ints(indexes)

	choices := make([]ChatCompletionStreamChoice, 0, len(indexes))
	for _, index := range indexes {
		choices = append(choices, f.choices[index].finalize())
	}
	return choices
}

// chatStreamChoiceFinalizer accumulates all fragments belonging to one
// candidate (one choice index).
type chatStreamChoiceFinalizer struct {
	index                int
	role                 string
	content              strings.Builder
	refusal              strings.Builder
	reasoningContent     strings.Builder
	functionCall         *FunctionCall
	toolCalls            map[int]*ToolCall
	toolCallIndexes      []int
	finishReason         FinishReason
	logprobs             *ChatCompletionStreamChoiceLogprobs
	contentFilterResults ContentFilterResults
}

func (a *chatStreamChoiceFinalizer) merge(choice ChatCompletionStreamChoice) {
	delta := choice.Delta
	if delta.Role != "" {
		a.role = delta.Role
	}
	if delta.Content != "" {
		a.content.WriteString(delta.Content)
	}
	if delta.Refusal != "" {
		a.refusal.WriteString(delta.Refusal)
	}
	if delta.ReasoningContent != "" {
		a.reasoningContent.WriteString(delta.ReasoningContent)
	}
	if delta.FunctionCall != nil {
		a.mergeFunctionCall(delta.FunctionCall)
	}
	for i := range delta.ToolCalls {
		a.mergeToolCall(delta.ToolCalls[i])
	}
	if choice.FinishReason != "" {
		a.finishReason = choice.FinishReason
	}
	if choice.Logprobs != nil {
		a.logprobs = choice.Logprobs
	}
	a.contentFilterResults = choice.ContentFilterResults
}

func (a *chatStreamChoiceFinalizer) mergeFunctionCall(call *FunctionCall) {
	if a.functionCall == nil {
		a.functionCall = &FunctionCall{}
	}
	if call.Name != "" {
		a.functionCall.Name = call.Name
	}
	a.functionCall.Arguments += call.Arguments
}

func (a *chatStreamChoiceFinalizer) mergeToolCall(call ToolCall) {
	key := a.toolCallKey(call)
	slot := a.toolCalls[key]
	if slot == nil {
		callIndex := key
		slot = &ToolCall{Index: &callIndex}
		if a.toolCalls == nil {
			a.toolCalls = make(map[int]*ToolCall)
		}
		a.toolCalls[key] = slot
		a.toolCallIndexes = append(a.toolCallIndexes, key)
	}
	if call.ID != "" {
		slot.ID = call.ID
	}
	if call.Type != "" {
		slot.Type = call.Type
	}
	if call.Function.Name != "" {
		slot.Function.Name = call.Function.Name
	}
	// Argument fragments are deltas of the same call; append them in arrival
	// order. The (choice, call index) key guarantees they never reach another
	// candidate or a parallel call.
	slot.Function.Arguments += call.Function.Arguments
}

func (a *chatStreamChoiceFinalizer) toolCallKey(call ToolCall) int {
	if call.Index != nil {
		return *call.Index
	}
	// Providers that omit the tool-call index on continuation fragments are
	// assumed to keep streaming the most recently opened call.
	if len(a.toolCallIndexes) > 0 {
		return a.toolCallIndexes[len(a.toolCallIndexes)-1]
	}
	return 0
}

func (a *chatStreamChoiceFinalizer) finalize() ChatCompletionStreamChoice {
	choice := ChatCompletionStreamChoice{
		Index:                a.index,
		FinishReason:         a.finishReason,
		Logprobs:             a.logprobs,
		ContentFilterResults: a.contentFilterResults,
		Delta: ChatCompletionStreamChoiceDelta{
			Role:             a.role,
			Content:          a.content.String(),
			Refusal:          a.refusal.String(),
			ReasoningContent: a.reasoningContent.String(),
			FunctionCall:     a.functionCall,
		},
	}
	if len(a.toolCallIndexes) > 0 {
		indexes := append(make([]int, 0, len(a.toolCallIndexes)), a.toolCallIndexes...)
		sort.Ints(indexes)
		toolCalls := make([]ToolCall, 0, len(indexes))
		for _, index := range indexes {
			toolCalls = append(toolCalls, *a.toolCalls[index])
		}
		choice.Delta.ToolCalls = toolCalls
	}
	return choice
}
