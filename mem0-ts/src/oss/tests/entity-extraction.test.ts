import { extractEntities } from "../src/utils/entity_extraction";

describe("extractEntities", () => {
  it("handles product lists, coordinated names, and identifiers", () => {
    const text =
      "User reported top inbound integration pages: OpenClaw 25,443, " +
      "Claude Code 8,916, Codex 2,573, Dify 656. " +
      "User compared Cartesia and Deepgram. " +
      "The email field for Mem0 lives at person.properties.email. " +
      "The qwen endpoint uses person.properties.email. " +
      "Johnson & Johnson was mentioned. " +
      "Glasses around my window. " +
      "On 2026-05-27 there were 90 days of stats.";

    const entityTexts = new Set(
      extractEntities(text).map((entity) => entity.text),
    );
    const normalized = new Set(
      [...entityTexts].map((entityText) => entityText.toLowerCase()),
    );

    for (const expected of [
      "OpenClaw",
      "Claude Code",
      "Codex",
      "Dify",
      "Cartesia",
      "Deepgram",
      "Mem0",
    ]) {
      expect(entityTexts.has(expected)).toBe(true);
    }
    expect(entityTexts.has("person.properties.email")).toBe(true);
    expect(entityTexts.has("qwen endpoint")).toBe(true);
    expect(entityTexts.has("Johnson & Johnson")).toBe(true);
    expect(entityTexts.has("Johnson")).toBe(false);
    expect(normalized.has("top")).toBe(false);
    expect(normalized.has("glasses")).toBe(false);
    expect(entityTexts.has("Cartesia and Deepgram")).toBe(false);
    expect(entityTexts.has("Claude Code 8,916")).toBe(false);
    for (const rejected of ["8,916", "2,573", "656", "2026-05-27", "90"]) {
      expect(entityTexts.has(rejected)).toBe(false);
    }
  });
});

describe("extractEntities substring filter (regression for #8054)", () => {
  // Deterministic generator from #8054: many distinct names and noun phrases.
  const syllables = [
    "ka",
    "lo",
    "mer",
    "vin",
    "tas",
    "ro",
    "bel",
    "dun",
    "shi",
    "pra",
    "gor",
    "ul",
    "zen",
    "ta",
    "fi",
  ];

  function makeText(chars: number): string {
    let seed = 7;
    const rnd = (n: number) => (
      (seed = (seed * 1103515245 + 12345) % 2147483648),
      seed % n
    );
    const word = () =>
      Array.from(
        { length: 2 + rnd(2) },
        () => syllables[rnd(syllables.length)],
      ).join("");
    const cap = (w: string) => w[0].toUpperCase() + w.slice(1);

    let s = "";
    while (s.length < chars)
      s += `${cap(word())} ${cap(word())} reviewed the ${word()} ${word()} report for the ${cap(word())} ${cap(word())} project. `;
    return s.slice(0, chars);
  }

  it("builds one RegExp per entity instead of one per pair", () => {
    const query = makeText(25_000);

    // Count RegExp constructions during the call: the pre-fix filter built
    // one per entity pair (~1.7M on this input); the fix builds one per
    // entity (~1.5k). The bound is deliberately loose — it only has to be
    // far below the per-pair count, so it is stable across machines.
    const OriginalRegExp = globalThis.RegExp;
    let constructions = 0;
    class CountingRegExp extends OriginalRegExp {
      constructor(pattern: string | RegExp, flags?: string) {
        super(pattern, flags);
        constructions += 1;
      }
    }

    let entities: ReturnType<typeofextractEntities>;
    try {
      (globalThis as unknown as { RegExp: typeof RegExp }).RegExp =
        CountingRegExp as unknown as typeof RegExp;
      entities = extractEntities(query);
    } finally {
      (globalThis as unknown as { RegExp: typeof RegExp }).RegExp =
        OriginalRegExp;
    }

    expect(constructions).toBeLessThan(100_000);
    // Same output as the pre-fix code on this input (1,348 entities).
    expect(entities.length).toBe(1348);
  });
});
