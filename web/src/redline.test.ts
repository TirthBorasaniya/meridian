import { describe, expect, it } from "vitest";
import { withChanges } from "./redline";
import type { ReviewEdit, ReviewParagraph, ReviewSegment } from "./types";

type Pair = [ReviewSegment["kind"], string];

function edit(start: number, pairs: Pair[], change: Partial<ReviewEdit> = {}): ReviewEdit {
  const segments = pairs.map(([kind, text]) => ({ kind, text }));
  const text = pairs.filter(([kind]) => kind !== "deleted").map(([, words]) => words);
  return {
    where: "",
    paragraph: 0,
    start,
    new_paragraph: false,
    text: text.join(""),
    segments,
    hints: [],
    ...change,
  };
}

const paragraph = (...pieces: [string, string?][]): ReviewParagraph => ({
  label: "1.",
  page: null,
  pieces: pieces.map(([text, place]) => ({ text, places: place ? [place] : [] })),
});

/** Writes a paragraph as one line: [-struck-], [+new+], and passages in angle brackets. */
const lines = (paragraphs: ReviewParagraph[], edits: ReviewEdit[]) =>
  withChanges(paragraphs, edits).map(({ pieces }) =>
    pieces
      .map(({ kind, text, places }) => {
        const words = kind === "kept" ? text : kind === "deleted" ? `[-${text}-]` : `[+${text}+]`;
        return places.length > 0 ? `<${words}>` : words;
      })
      .join(""),
  );

describe("changes in the text", () => {
  it("cuts the pieces where a change starts and ends", () => {
    const text = [paragraph(["Before. "], ["Texas law", "a"], [" applies."])];
    const change = edit(8, [
      ["deleted", "Texas"],
      ["inserted", "Ohio"],
      ["kept", " law"],
    ]);
    expect(lines(text, [change])).toEqual(["Before. <[-Texas-]>[+Ohio+]< law> applies."]);
    expect(lines(text, [])).toEqual(["Before. <Texas law> applies."]);
  });

  it("counts characters like the server", () => {
    const change = edit(2, [
      ["deleted", "𝔄𝔅"],
      ["inserted", "C"],
    ]);
    expect(lines([paragraph(["𝔎 𝔄𝔅."])], [change])).toEqual(["𝔎 [-𝔄𝔅-][+C+]."]);
  });

  it("puts two changes into one passage", () => {
    const text = [paragraph(["It runs 5 years. End.", "a"])];
    const value = edit(0, [
      ["kept", "It runs "],
      ["deleted", "5"],
      ["inserted", "1"],
      ["kept", " years."],
    ]);
    const added = edit(0, [
      ["kept", "It runs 5 years."],
      ["inserted", " We may stop."],
    ]);
    const expected = "<It runs ><[-5-]>[+1+]< years.>[+ We may stop.+]< End.>";
    expect(lines(text, [value, added])).toEqual([expected]);
    expect(lines(text, [added, value])).toEqual([expected]);
  });

  it("strikes words over several pieces and adds some at the start", () => {
    const text = [paragraph(["One "], ["two ", "a"], ["three"])];
    const change = edit(0, [
      ["inserted", "Zero "],
      ["kept", "One"],
      ["deleted", " two three"],
    ]);
    expect(lines(text, [change])).toEqual(["[+Zero +]One[- -]<[-two -]>[-three-]"]);
  });

  it("adds a paragraph behind the one that a change names", () => {
    const text = [paragraph(["One."]), paragraph(["Two."])];
    const added = edit(0, [["inserted", "New."]], { new_paragraph: true, text: "New." });
    expect(lines(text, [added])).toEqual(["One.", "[+New.+]", "Two."]);
    expect(withChanges(text, [added]).map(({ key }) => key)).toEqual(["0", "0+", "1"]);
  });
});
