import OpenAI from "openai";
import { LLM, LLMResponse } from "./base";
import { LLMConfig, Message } from "../types";
export interface SamplingParams {
  maxTokens?: number;
  temperature?: number;
  topP?: number;
}

// Reasoning models (o1/o3, GPT-5, GPT-6) reject client-supplied
// temperature/top_p on the Chat Completions API. Mirrors the Python SDK's
// `BaseLLM._is_reasoning_model` (mem0/llms/base.py).
const REASONING_MODELS = new Set([
  "o1",
  "o1-preview",
  "o3-mini",
  "o3",
  "gpt-5",
  "gpt-5o",
  "gpt-5o-mini",
  "gpt-5o-micro",
  "gpt-6",
]);

function baseModelName(model: string): string {
  // Strip provider prefixes (e.g. "openai/o3-mini" -> "o3-mini").
  return (model || "").toLowerCase().split("/").pop() ?? "";
}

function isReasoningModel(model: string): boolean {
  const base = baseModelName(model);
  if (REASONING_MODELS.has(base)) {
    return true;
  }
  // Match o1/o3 family with prefixes (o1-2024-12-17, o3-2025-04-16).
  if (["o1-", "o1.", "o3-", "o3."].some((prefix) => base.startsWith(prefix))) {
    return true;
  }
  // Bare GPT-5 family (gpt-5-mini, gpt-5-nano, gpt-5-2026-...) rejects
  // client-supplied temperature/top_p. gpt-5.X variants (dot-separated,
  // e.g. gpt-5.4-mini) still support sampling params and fall through.
  if (base.startsWith("gpt-5-")) {
    return true;
  }
  // Entire GPT-6 family (gpt-6.1-terra and successors).
  if (["gpt-6-", "gpt-6."].some((prefix) => base.startsWith(prefix))) {
    return true;
  }
  return false;
}

function usesMaxCompletionTokens(model: string): boolean {
  // The whole GPT-5 family (gpt-5.4-mini, gpt-5.5, ...) and the GPT-6
  // family reject the legacy `max_tokens` parameter and require
  // `max_completion_tokens`. Mirrors `BaseLLM._uses_max_completion_tokens`.
  const base = baseModelName(model);
  return base.startsWith("gpt-5") || base.startsWith("gpt-6");
}

/**
 * Build the sampling params for a Chat Completions request from the
 * configured `maxTokens`/`temperature`/`topP` (#8089). Only params the
 * config actually sets are sent, so an explicit `temperature: 0` is
 * honored while an unset value leaves the provider default alone.
 */
export function buildSamplingParams(
  model: string,
  options: SamplingParams,
): Record<string, number> {
  const params: Record<string, number> = {};

  if (options.maxTokens != null) {
    if (usesMaxCompletionTokens(model)) {
      params.max_completion_tokens = options.maxTokens;
    } else {
      params.max_tokens = options.maxTokens;
    }
  }

  if (!isReasoningModel(model)) {
    if (options.temperature != null) {
      params.temperature = options.temperature;
    }
    if (options.topP != null) {
      params.top_p = options.topP;
    }
  }

  return params;
}

export class OpenAILLM implements LLM {
  private openai: OpenAI;
  private model: string;
  private maxTokens?: number;
  private temperature?: number;
  private topP?: number;

  constructor(config: LLMConfig) {
    this.openai = new OpenAI({
      apiKey: config.apiKey,
      baseURL: config.baseURL,
      ...(config.timeout != null && { timeout: config.timeout }),
    });
    this.model = config.model || "gpt-5-mini";
    this.maxTokens = config.maxTokens;
    this.temperature = config.temperature;
    this.topP = config.topP;
  }

  private samplingParams(): Record<string, number> {
    return buildSamplingParams(this.model, {
      maxTokens: this.maxTokens,
      temperature: this.temperature,
      topP: this.topP,
    });
  }

  async generateResponse(
    messages: Message[],
    responseFormat?: { type: string },
    tools?: any[],
  ): Promise<string | LLMResponse> {
    const completion = await this.openai.chat.completions.create({
      messages: messages.map((msg) => {
        const role = msg.role as "system" | "user" | "assistant";
        return {
          role,
          content:
            typeof msg.content === "string"
              ? msg.content
              : JSON.stringify(msg.content),
        };
      }),
      model: this.model,
      ...this.samplingParams(),
      response_format: responseFormat as { type: "text" | "json_object" },
      ...(tools && { tools, tool_choice: "auto" }),
    });

    const response = completion.choices[0].message;

    if (response.tool_calls) {
      return {
        content: response.content || "",
        role: response.role,
        toolCalls: response.tool_calls.map((call) => ({
          name: call.function.name,
          arguments: call.function.arguments,
        })),
      };
    }

    return response.content || "";
  }

  async generateChat(messages: Message[]): Promise<LLMResponse> {
    const completion = await this.openai.chat.completions.create({
      messages: messages.map((msg) => {
        const role = msg.role as "system" | "user" | "assistant";
        return {
          role,
          content:
            typeof msg.content === "string"
              ? msg.content
              : JSON.stringify(msg.content),
        };
      }),
      model: this.model,
      ...this.samplingParams(),
    });
    const response = completion.choices[0].message;
    return {
      content: response.content || "",
      role: response.role,
    };
  }
}
