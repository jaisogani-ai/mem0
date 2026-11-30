/// <reference types="jest" />
/**
 * OpenAI Structured LLM — unit tests (mocked openai).
 *
 * Sibling fix for #4707: OpenAIStructuredLLM had the same timeout gap.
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

import { OpenAIStructuredLLM } from "../src/llms/openai_structured";

describe("OpenAIStructuredLLM (unit)", () => {
  beforeEach(() => {
    capturedConstructorArgs = undefined;
    mockCreate.mockClear();
  });

  it("forwards timeout to the OpenAI client constructor", () => {
    new OpenAIStructuredLLM({
      apiKey: "test-key",
      timeout: 15000,
    });

    expect(capturedConstructorArgs).toMatchObject({
      apiKey: "test-key",
      timeout: 15000,
    });
  });

  it("forwards timeout: 0 to the OpenAI client (explicit zero is valid)", () => {
    new OpenAIStructuredLLM({
      apiKey: "test-key",
      timeout: 0,
    });

    expect(capturedConstructorArgs.timeout).toBe(0);
  });

  it("omits timeout from the OpenAI client when not configured", () => {
    new OpenAIStructuredLLM({
      apiKey: "test-key",
    });

    expect(capturedConstructorArgs).toMatchObject({
      apiKey: "test-key",
    });
    expect(capturedConstructorArgs).not.toHaveProperty("timeout");
  });
});



describe("OpenAIStructuredLLM sampling params (#8089)", () => {
  beforeEach(() => {
    capturedConstructorArgs = undefined;
    mockCreate.mockClear();
  });

  const mockTextResponse = () =>
    mockCreate.mockResolveValueOnce({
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
    const llm = new OpenAIStructuredLLM({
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
  });

  it("generateResponse() sends max_completion_tokens and omits temperature/top_p for gpt-5-mini", async () => {
    mockTextResponse();
    const llm = new OpenAIStructuredLLM({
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

  it("generateResponse() omits all three sampling params when not configured", async () => {
    mockTextResponse();
    const llm = new OpenAIStructuredLLM({
      apiKey: "test-key",
      model: "gpt-4o-mini",
    });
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

    const llm = new OpenAIStructuredLLM({
      apiKey: "test-key",
      model: "gpt-4o-mini",
      maxTokens: 100,
      temperature: 0.2,
    });
    await llm.generateChat([{ role: "user", content: "Help me"}]);

    expect(mockCreate.mock.calls[0][0]).toMatchObject({
      max_tokens: 100,
      temperature: 0.2,
    });
  });
});
