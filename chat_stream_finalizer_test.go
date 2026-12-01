package openai_test

import (
	"encoding/json"
	"testing"

	"github.com/sashabaranov/go-openai"
)

func finalizerTestToolIndexPtr(value int) *int {
	return &value
}

func TestChatCompletionStreamFinalizerKeepsParallelCallsOnSameRouteSeparate(t *testing.T) {
	finalizer := openai.NewChatCompletionStreamFinalizer()

	// Two parallel calls share choice index 0 but have different tool-call
	// indexes and IDs. Their first fragments and argument continuations are
	// interleaved inside the same stream.
	frames := []openai.ChatCompletionStreamResponse{
		{
			ID:      "frame-a-start",
			Object:  "chat.completion.chunk",
			Model:   openai.GPT3Dot5Turbo,
			Created: 1,
			Choices: []openai.ChatCompletionStreamChoice{{
				Index: 0,
				Delta: openai.ChatCompletionStreamChoiceDelta{
					ToolCalls: []openai.ToolCall{{
						Index: finalizerTestToolIndexPtr(0),
						ID:    "call-alpha",
						Type:  openai.ToolTypeFunction,
						Function: openai.FunctionCall{
							Name:      "alpha",
							Arguments: `{"k":"a`,
						},
					}},
				},
			}},
		},
		{
			ID:      "frame-b-start",
			Object:  "chat.completion.chunk",
			Model:   openai.GPT3Dot5Turbo,
			Created: 2,
			Choices: []openai.ChatCompletionStreamChoice{{
				Index: 0,
				Delta: openai.ChatCompletionStreamChoiceDelta{
					ToolCalls: []openai.ToolCall{{
						Index: finalizerTestToolIndexPtr(1),
						ID:    "call-beta",
						Type:  openai.ToolTypeFunction,
						Function: openai.FunctionCall{
							Name:      "beta",
							Arguments: `{"k":"b`,
						},
					}},
				},
			}},
		},
		{
			ID:      "frame-b-tail",
			Object:  "chat.completion.chunk",
			Model:   openai.GPT3Dot5Turbo,
			Created: 3,
			Choices: []openai.ChatCompletionStreamChoice{{
				Index: 0,
				Delta: openai.ChatCompletionStreamChoiceDelta{
					ToolCalls: []openai.ToolCall{{
						Index:    finalizerTestToolIndexPtr(1),
						Function: openai.FunctionCall{Arguments: `"}`},
					}},
				},
			}},
		},
		{
			ID:      "frame-a-tail",
			Object:  "chat.completion.chunk",
			Model:   openai.GPT3Dot5Turbo,
			Created: 4,
			Choices: []openai.ChatCompletionStreamChoice{{
				Index: 0,
				Delta: openai.ChatCompletionStreamChoiceDelta{
					ToolCalls: []openai.ToolCall{{
						Index:    finalizerTestToolIndexPtr(0),
						Function: openai.FunctionCall{Arguments: `"}`},
					}},
				},
			}},
		},
		{
			ID:      "frame-finish",
			Object:  "chat.completion.chunk",
			Model:   openai.GPT3Dot5Turbo,
			Created: 5,
			Choices: []openai.ChatCompletionStreamChoice{{
				Index:        0,
				FinishReason: openai.FinishReasonToolCalls,
			}},
		},
	}

	for _, frame := range frames {
		finalizer.Add(frame)
	}

	finalized := finalizer.Finalize()
	if len(finalized.Choices) != 1 {
		t.Fatalf("want one candidate choice, got %d", len(finalized.Choices))
	}
	choice := finalized.Choices[0]
	if choice.Index != 0 || choice.FinishReason != openai.FinishReasonToolCalls {
		t.Fatalf("unexpected finalized choice: %#v", choice)
	}
	if len(choice.Delta.ToolCalls) != 2 {
		t.Fatalf("want two parallel tool calls on the same route, got %d: %#v",
			len(choice.Delta.ToolCalls), choice.Delta.ToolCalls)
	}

	wantCalls := []struct {
		id        string
		name      string
		arguments string
	}{
		{id: "call-alpha", name: "alpha", arguments: `{"k":"a"}`},
		{id: "call-beta", name: "beta", arguments: `{"k":"b"}`},
	}
	for i, want := range wantCalls {
		call := choice.Delta.ToolCalls[i]
		if call.Index == nil || *call.Index != i {
			t.Errorf("call %d index = %v, want %d", i, call.Index, i)
		}
		if call.ID != want.id {
			t.Errorf("call %d ID = %q, want %q", i, call.ID, want.id)
		}
		if call.Function.Name != want.name {
			t.Errorf("call %d name = %q, want %q", i, call.Function.Name, want.name)
		}
		if call.Function.Arguments != want.arguments {
			t.Errorf("call %d arguments = %q, want %q", i, call.Function.Arguments, want.arguments)
		}
		var parsed map[string]string
		if err := json.Unmarshal([]byte(call.Function.Arguments), &parsed); err != nil {
			t.Errorf("call %d arguments invalid JSON: %v", i, err)
		}
	}
}

func TestChatCompletionStreamFinalizerUsageOnlyFromEmptyChoicesFrame(t *testing.T) {
	t.Run("usage on choice frame is ignored", func(t *testing.T) {
		finalizer := openai.NewChatCompletionStreamFinalizer()
		finalizer.Add(openai.ChatCompletionStreamResponse{
			ID:      "with-usage",
			Object:  "chat.completion.chunk",
			Model:   openai.GPT3Dot5Turbo,
			Created: 1,
			Choices: []openai.ChatCompletionStreamChoice{{
				Index: 0,
				Delta: openai.ChatCompletionStreamChoiceDelta{
					Content: "partial",
				},
			}},
			Usage: &openai.Usage{PromptTokens: 99, CompletionTokens: 99, TotalTokens: 198},
		})

		finalized := finalizer.Finalize()
		if finalized.Usage != nil {
			t.Fatalf("usage from a frame carrying choices must be ignored, got %#v", finalized.Usage)
		}
	})

	t.Run("empty choices frame supplies usage", func(t *testing.T) {
		finalizer := openai.NewChatCompletionStreamFinalizer()
		finalizer.Add(openai.ChatCompletionStreamResponse{
			ID:      "choice-frame",
			Object:  "chat.completion.chunk",
			Model:   openai.GPT3Dot5Turbo,
			Created: 1,
			Choices: []openai.ChatCompletionStreamChoice{{
				Index: 0,
				Delta: openai.ChatCompletionStreamChoiceDelta{
					Content: "partial",
				},
			}},
			Usage: &openai.Usage{TotalTokens: 198},
		})
		finalizer.Add(openai.ChatCompletionStreamResponse{
			ID:      "usage-frame",
			Object:  "chat.completion.chunk",
			Model:   openai.GPT3Dot5Turbo,
			Created: 2,
			Choices: []openai.ChatCompletionStreamChoice{},
			Usage: &openai.Usage{
				PromptTokens:     30,
				CompletionTokens: 12,
				TotalTokens:      42,
			},
		})

		finalized := finalizer.Finalize()
		if finalized.Usage == nil {
			t.Fatal("expected usage from the empty-choices frame")
		}
		if finalized.Usage.TotalTokens != 42 ||
			finalized.Usage.PromptTokens != 30 ||
			finalized.Usage.CompletionTokens != 12 {
			t.Fatalf("unexpected usage: %#v", finalized.Usage)
		}
	})
}

func TestChatCompletionStreamFinalizerOrdersChoicesAndMergesText(t *testing.T) {
	finalizer := openai.NewChatCompletionStreamFinalizer()

	// Frames arrive out of index order; text deltas still concatenate per route.
	finalizer.Add(openai.ChatCompletionStreamResponse{
		ID: "c2", Object: "chat.completion.chunk", Model: openai.GPT3Dot5Turbo, Created: 1,
		Choices: []openai.ChatCompletionStreamChoice{{
			Index: 2,
			Delta: openai.ChatCompletionStreamChoiceDelta{Content: "route-two"},
		}},
	})
	finalizer.Add(openai.ChatCompletionStreamResponse{
		ID: "c0a", Object: "chat.completion.chunk", Model: openai.GPT3Dot5Turbo, Created: 2,
		Choices: []openai.ChatCompletionStreamChoice{{
			Index: 0,
			Delta: openai.ChatCompletionStreamChoiceDelta{
				Role:    openai.ChatMessageRoleAssistant,
				Content: "hel",
			},
		}},
	})
	finalizer.Add(openai.ChatCompletionStreamResponse{
		ID: "c1", Object: "chat.completion.chunk", Model: openai.GPT3Dot5Turbo, Created: 3,
		Choices: []openai.ChatCompletionStreamChoice{{
			Index:        1,
			Delta:        openai.ChatCompletionStreamChoiceDelta{Content: "middle"},
			FinishReason: openai.FinishReasonStop,
		}},
	})
	finalizer.Add(openai.ChatCompletionStreamResponse{
		ID: "c0b", Object: "chat.completion.chunk", Model: openai.GPT3Dot5Turbo, Created: 4,
		Choices: []openai.ChatCompletionStreamChoice{{
			Index:        0,
			Delta:        openai.ChatCompletionStreamChoiceDelta{Content: "lo"},
			FinishReason: openai.FinishReasonStop,
		}},
	})

	first := finalizer.Finalize()
	second := finalizer.Finalize()
	if len(first.Choices) != 3 {
		t.Fatalf("want 3 choices, got %d", len(first.Choices))
	}
	for i := range first.Choices {
		if first.Choices[i].Index != i {
			t.Fatalf("choices not ordered by index: position %d has index %d", i, first.Choices[i].Index)
		}
		if second.Choices[i].Delta.Content != first.Choices[i].Delta.Content {
			t.Fatalf("Finalize must be repeatable; choice %d differs between calls", i)
		}
	}
	if got := first.Choices[0].Delta.Content; got != "hello" {
		t.Errorf("route 0 content = %q, want hello", got)
	}
	if first.Choices[0].Delta.Role != openai.ChatMessageRoleAssistant {
		t.Errorf("route 0 role = %q, want assistant", first.Choices[0].Delta.Role)
	}
	if got := first.Choices[1].Delta.Content; got != "middle" {
		t.Errorf("route 1 content = %q, want middle", got)
	}
	if first.Choices[1].FinishReason != openai.FinishReasonStop {
		t.Errorf("route 1 finish reason = %q, want stop", first.Choices[1].FinishReason)
	}
	if got := first.Choices[2].Delta.Content; got != "route-two" {
		t.Errorf("route 2 content = %q, want route-two", got)
	}
}

func TestChatCompletionStreamFinalizerMergesLegacyFunctionCall(t *testing.T) {
	finalizer := openai.NewChatCompletionStreamFinalizer()
	finalizer.Add(openai.ChatCompletionStreamResponse{
		ID: "f0", Object: "chat.completion.chunk", Model: openai.GPT3Dot5Turbo,
		Choices: []openai.ChatCompletionStreamChoice{{
			Index: 0,
			Delta: openai.ChatCompletionStreamChoiceDelta{
				FunctionCall: &openai.FunctionCall{Name: "legacy", Arguments: `{"a":`},
			},
		}},
	})
	finalizer.Add(openai.ChatCompletionStreamResponse{
		ID: "f1", Object: "chat.completion.chunk", Model: openai.GPT3Dot5Turbo,
		Choices: []openai.ChatCompletionStreamChoice{{
			Index: 0,
			Delta: openai.ChatCompletionStreamChoiceDelta{
				FunctionCall: &openai.FunctionCall{Arguments: "1}"},
			},
		}},
	})

	finalized := finalizer.Finalize()
	functionCall := finalized.Choices[0].Delta.FunctionCall
	if functionCall == nil {
		t.Fatal("expected merged legacy function call")
	}
	if functionCall.Name != "legacy" {
		t.Errorf("name = %q, want legacy", functionCall.Name)
	}
	if functionCall.Arguments != `{"a":1}` {
		t.Errorf("arguments = %q, want %q", functionCall.Arguments, `{"a":1}`)
	}
}
