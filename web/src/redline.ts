import type { Piece, ReviewClause, ReviewEdit, ReviewParagraph } from "./types";

export interface ShownPiece extends Piece {
  kind: "kept" | "deleted" | "inserted";
}

/** A paragraph of the contract with the accepted changes in it, or one that a change adds. */
export interface ShownParagraph extends Omit<ReviewParagraph, "pieces"> {
  key: string;
  pieces: ShownPiece[];
}

/** Words that a change strikes, and the words that stand behind them instead. */
export interface Hunk {
  start: number;
  end: number;
  text: string;
}

/** Returns what an edit strikes and adds, by the characters of its paragraph. */
export function hunksOf(edit: ReviewEdit): Hunk[] {
  const hunks: Hunk[] = [];
  let at = edit.start;
  for (const { kind, text } of edit.segments) {
    const last = hunks.at(-1);
    if (kind === "inserted") {
      if (last?.end === at && last.text === "") last.text = text;
      else hunks.push({ start: at, end: at, text });
      continue;
    }
    // the server counts characters, and a string counts some of them twice
    const end = at + Array.from(text).length;
    if (kind === "deleted") hunks.push({ start: at, end, text: "" });
    at = end;
  }
  return hunks;
}

/** Returns the pieces of a paragraph, cut where a change starts or ends. */
function changedPieces(pieces: Piece[], hunks: Hunk[]): ShownPiece[] {
  const shown: ShownPiece[] = [];
  const add = (position: number) => {
    for (const { end, text } of hunks) {
      if (text && end === position) shown.push({ text, places: [], kind: "inserted" });
    }
  };
  add(0);
  let at = 0;
  for (const { text, places } of pieces) {
    const letters = Array.from(text);
    const edges = hunks
      .flatMap((hunk) => [hunk.start - at, hunk.end - at])
      .filter((edge) => edge > 0 && edge < letters.length);
    let from = 0;
    for (const to of [...new Set([...edges, letters.length])].sort((a, b) => a - b)) {
      const first = at + from;
      const isStruck = hunks.some((hunk) => hunk.start <= first && first < hunk.end);
      const kind = isStruck ? "deleted" : "kept";
      shown.push({ text: letters.slice(from, to).join(""), places, kind });
      add(at + to);
      from = to;
    }
    at += letters.length;
  }
  return shown;
}

/** Returns the changes that the reviewer accepted or wrote. */
export function acceptedEdits(clauses: ReviewClause[]): ReviewEdit[] {
  return clauses.flatMap(({ decision }) =>
    decision?.edit && !decision.outdated ? [decision.edit] : [],
  );
}

/** Returns where the text shows an edit, as the key of its paragraph. */
export function keyOf(edit: ReviewEdit): string {
  return edit.new_paragraph ? `${edit.paragraph}+` : `${edit.paragraph}`;
}

/** Returns the contract as the Word file will show it: with struck and with new words. */
export function withChanges(paragraphs: ReviewParagraph[], edits: ReviewEdit[]): ShownParagraph[] {
  return paragraphs.flatMap((paragraph, index) => {
    const own = edits.filter((edit) => edit.paragraph === index);
    const hunks = own.filter((edit) => !edit.new_paragraph).flatMap(hunksOf);
    const added = own.filter((edit) => edit.new_paragraph);
    const changed: ShownParagraph[] = [
      { ...paragraph, key: `${index}`, pieces: changedPieces(paragraph.pieces, hunks) },
    ];
    if (added.length > 0) {
      const text = added.map((edit) => edit.text).join("\n");
      changed.push({
        key: `${index}+`,
        label: "",
        page: paragraph.page,
        pieces: [{ text, places: [], kind: "inserted" }],
      });
    }
    return changed;
  });
}
