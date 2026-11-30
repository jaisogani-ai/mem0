/// <reference types="jest" />
/**
 * OpenAI LLM — unit tests (mocked openai).
 *
 * Regression tests for #4707: timeout config was silently ignored,
 * causing add() to hang indefinitely on slow LLM responses.
 */

let capturedConstructorArgs: any;
const mockCreate = jest.fn();

jest.mock("openai", () => {
  return jest.fn().mockImplementation((args: any) => {
    capturedConstructorArgs = args;
    return {
      chat: { completions: { create: mockCreate } },
    };
  });
});

import { OpenAILLM } from "../src/llms/openai";

describe("OpenAILLM (unit)", () => {
  beforeEach(() => {
    capturedConstructorArgs = undefined;
    mockCreate.mockClear();
  });

  it("forwards timeout to the OpenAI client constructor", () => {
    new OpenAILLM({
      apiKey: "test-key",
      baseURL: "http://localhost:8080/v1",
      timeout: 5000,
    });

    expect(capturedConstructorArgs).toMatchObject({
      apiKey: "test-key",
      baseURL: "http://localhost:8080/v1",
      timeout: 5000,
    });
  });

  it("forwards timeout: 0 to the OpenAI client (explicit zero is valid)", () => {
    new OpenAILLM({
      apiKey: "test-key",
      baseURL: "http://localhost:8080/v1",
      timeout: 0,
    });

    expect(capturedConstructorArgs.timeout).toBe(0);
  });

  it("omits timeout from the OpenAI client when not configured", () => {
    new OpenAILLM({
      apiKey: "test-key",
      baseURL: "http://localhost:8080/v1",
    });

    expect(capturedConstructorArgs).toMatchObject({
      apiKey: "test-key",
      baseURL: "http://localhost:8080/v1",
    });
    expect(capturedConstructorArgs).not.toHaveProperty("timeout");
  });

  it("generateResponse() returns text content", async () => {
    mockCreate.mockResolvedValueOnce({
      choices: [
        {
          message: {
            content: '{"facts": ["hello"]}',
            role: "assistant",
            tool_calls: null,
          },
        },
      ],
    });

    const llm = new OpenAILLM({ apiKey: "test-key" });
    const result = await llm.generateResponse([
      { role: "user", content: "Hi" },
    ]);

    expect(mockCreate).toHaveBeenCalledTimes(1);
    expect(result).toBe('{"facts": ["hello"]}');
  });

  it("generateResponse() handles tool calls", async () => {
    mockCreate.mockResolvedValueOnce({
      choices: [
        {
          message: {
            content: "",
            role: "assistant",
            tool_calls: [
              {
                function: {
                  name: "get_weather",
                  arguments: '{"city": "London"}',
                },
              },
            ],
          },
        },
      ],
    });

    const llm = new OpenAILLM({ apiKey: "test-key" });
    const result = await llm.generateResponse(
      [{ role: "user", content: "What is the weather?" }],
      undefined,
      [{ type: "function", function: { name: "get_weather" } }],
    );

    expect(result).toEqual({
      content: "",
      role: "assistant",
      toolCalls: [{ name: "get_weather", arguments: '{"city": "London"}' }],
    });
  });

  it("generateChat() returns LLMResponse shape", async () => {
    mockCreate.mockResolvedValueOnce({
      choices: [
        {
          message: { content: "I can help.", role: "assistant" },
        },
      ],
    });

    const llm = new OpenAILLM({ apiKey: "test-key" });
    const result = await llm.generateChat([
      { role: "user", content: "Help me" },
    ]);

    expect(result).toEqual({
      content: "I can help.",
      role: "assistant",
    });
  });
});


describe("OpenAILLM sampling params (#8089)", () => {
  beforeEach(() => {
    capturedConstructorArgs = undefined;
    mockCreate.mockClear();
  });

  const mockTextResponse = () =>
    mockCreate.mockResolvedValueOnce({
      choices: [
        {
          message: {
            content: '{"facts": ["hello"]}',
            role: "assistant",
            tool_calls: null,
          },
        },
      ],
    });

  it("generateResponse() sends max_tokens, temperature and top_p for a non-reasoning model", async () => {
    mockTextResponse();
    const llm = new OpenAILLM({
      apiKey: "test-key",
      model: "gpt-4o-mini",
      maxTokens: 50,
      temperature: 0,
      topP: 0.9,
    });
    await llm.generateResponse([{ role: "user", content: "Hi" }]);

    expect(mockCreate).toHaveBeenCalledTimes(1);
    expect(mockCreate.mock.calls[0][0]).toMatchObject({
      max_tokens: 50,
      temperature: 0,
      top_p: 0.9,
    });
    expect(mockCreate.mock.calls[0][0]).not.toHaveProperty(
      "max_completion_tokens",
    );

  })
  it("generateResponse() sends max_completion_tokens and omits temperature/top_p for gpt-5-mini", async () => {
    mockTextResponse();
    const llm = new OpenAILLM({
      apiKey: "test-key",
      model: "gpt-5-mini",
      maxTokens: 50,
      temperature: 0.5,
      topP: 0.9,
    });
    await llm.generateResponse([{ role: "user", content: "Hi" }]);

    expect(mockCreate.mock.calls[0][0]).toMatchObject({
      max_completion_tokens: 50,
    });
    expect(mockCreate.mock.calls[0][0]).not.toHaveProperty("max_tokens");
    expect(mockCreate.mock.calls[0][0]).not.toHaveProperty("temperature");
    expect(mockCreate.mock.calls[0][0]).not.toHaveProperty("top_p");
  });

  it("generateResponse() keeps temperature/top_p for gpt-5.4-mini (dot variant supports sampling params)", async () => {
    mockTextResponse();
    const llm = new OpenAILLM({
      apiKey: "test-key",
      model: "gpt-5.4-mini",
      maxTokens: 50,
      temperature: 0.5,
      topP: 0.9,
    });
    await llm.generateResponse([{ role: "user", content: "Hi" }]);

    expect(mockCreate.mock.calls[0][0]).toMatchObject({
      max_completion_tokens: 50,
      temperature: 0.5,
      top_p: 0.9,
    });
  });

  it("generateResponse() sends max_tokens and omits temperature/top_p for o1", async () => {
    mockTextResponse();
    const llm = new OpenAILLM({
      apiKey: "test-key",
      model: "o1",
      maxTokens: 50,
      temperature: 0.5,
    });
    await llm.generateResponse([{ role: "user", content: "Hi" }]);

    expect(mockCreate.mock.calls[0][0]).toMatchObject({ max_tokens: 50 });
    expect(mockCreate.mock.calls[0][0]).not.toHaveProperty("temperature");
  });

  it("generateResponse() omits all three sampling params when not configured", async () => {
    mockTextResponse();
    const llm = new OpenAILLM({ apiKey: "test-key", model: "gpt-4o-mini" });
    await llm.generateResponse([{ role: "user", content: "Hi" }]);

    const body = mockCreate.mock.calls[0][0];
    expect(body).not.toHaveProperty("max_tokens");
    expect(body).not.toHaveProperty("max_completion_tokens");
    expect(body).not.toHaveProperty("temperature");
    expect(body).not.toHaveProperty("top_p");
  });

  it("generateChat() sends the sampling params too", async () => {
    mockCreate.mockResolveValueOnce({
      choices: [
        {
          message: { content: "I can help.", role: "assistant"},
        },
      ],
    });

    const llm = new OpenAILLM({
      apiKey: "test-key",
      model: "gpt-4o-mini",
      maxTokens: 100,
      temperature: 0.2,
    });
    await llm.generateChat([{ role: "user", content: "Help me" }]);

    expect(mockCreate.mock.calls[0][0]).toMatchObject({
      max_tokens: 100,
      temperature: 0.2,
    });
  });
});
