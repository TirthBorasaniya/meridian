import type { ReviewApi } from "../src/api";
import { hunksOf } from "../src/redline";
import type { Choice, Review, ReviewClause, ReviewEdit, ReviewSegment } from "../src/types";

/** What the browser keeps about a decision. Everything else follows from the review. */
interface Saved {
  clause: string;
  choice: Choice;
  text: string;
  decided: string;
}

export interface DemoApi extends ReviewApi {
  /** Forgets every decision. */
  reset: () => void;
}

const WORD = /\s+|\S+/g;

/** Returns what differs between two texts: the words between their equal start and equal end. */
function segmentsOf(before: string, after: string): ReviewSegment[] {
  const [old, next] = [before.match(WORD) ?? [], after.match(WORD) ?? []];
  const shorter = Math.min(old.length, next.length);
  let start = 0;
  while (start < shorter && old[start] === next[start]) start += 1;
  let end = 0;
  while (end < shorter - start && old.at(-1 - end) === next.at(-1 - end)) end += 1;
  const segments: ReviewSegment[] = [
    { kind: "kept", text: old.slice(0, start).join("") },
    { kind: "deleted", text: old.slice(start, old.length - end).join("") },
    { kind: "inserted", text: next.slice(start, next.length - end).join("") },
    { kind: "kept", text: old.slice(old.length - end).join("") },
  ];
  return segments.filter((segment) => segment.text !== "");
}

/** Returns the change that a decision asks for. The server refuses the same ones. */
function editOf(clause: ReviewClause, { choice, text }: Saved): ReviewEdit | null {
  if (choice === "reject") return null;
  if (choice === "accept") return clause.suggestion;
  const words = text.trim();
  const { target, old } = clause;
  if (!target) return null;
  if (target.new_paragraph && words === "") throw new Error("A new paragraph needs words.");
  if (!target.new_paragraph && words === old) {
    throw new Error("These are the words of the contract, so nothing would change.");
  }
  const segments: ReviewSegment[] = target.new_paragraph
    ? [{ kind: "inserted", text: words }]
    : segmentsOf(old, words);
  return { ...target, text: words, segments, hints: [] };
}

/** Returns whether two changes touch the same words. New paragraphs can share a place. */
function isOverlap(one: ReviewEdit, two: ReviewEdit): boolean {
  if (one.new_paragraph || two.new_paragraph || one.paragraph !== two.paragraph) return false;
  const [a, b] = [hunksOf(one), hunksOf(two)];
  const starts = [a[0]?.start ?? 0, b[0]?.start ?? 0] as const;
  const ends = [a.at(-1)?.end ?? 0, b.at(-1)?.end ?? 0] as const;
  return starts[0] <= ends[1] && starts[1] <= ends[0];
}

/** Returns a review with one more decision, or throws the reason why it cannot be taken. */
export function withDecision(review: Review, saved: Saved): Review {
  const clause = review.clauses.find((item) => item.clause === saved.clause);
  if (!clause) throw new Error("This clause type is not checked.");
  const edit = editOf(clause, saved);
  for (const other of review.clauses) {
    const taken = other.decision?.edit;
    if (edit && taken && other !== clause && isOverlap(edit, taken)) {
      throw new Error(
        `This change overlaps the one for “${other.title}”. Reject one of them, or write both into one change.`,
      );
    }
  }
  const { choice, decided } = saved;
  const clauses = review.clauses.map((item) =>
    item === clause
      ? { ...item, decision: { choice, note: "", decided, outdated: false, edit } }
      : item,
  );
  return { ...review, clauses, open: clauses.filter((item) => !item.decision).length };
}

/** Answers what the screen asks from one finished review, and keeps the decisions in the browser. */
export function demoApi(finished: Review, key: string, storage: Storage | null): DemoApi {
  let savedList: Saved[] = [];
  let review = finished;

  const keep = () => {
    // a browser can refuse to store something, and then the decisions last as long as the page
    try {
      storage?.setItem(key, JSON.stringify(savedList));
    } catch {}
  };

  try {
    for (const saved of JSON.parse(storage?.getItem(key) ?? "[]") as Saved[]) {
      review = withDecision(review, saved);
      savedList.push(saved);
    }
  } catch {
    savedList = [];
    review = finished;
  }

  return {
    getReview: async () => review,
    decide: async (_id, clause, choice, _note, text) => {
      const saved: Saved = { clause, choice, text, decided: new Date().toISOString() };
      review = withDecision(review, saved);
      savedList = [...savedList.filter((item) => item.clause !== clause), saved];
      keep();
      return review;
    },
    reset: () => {
      savedList = [];
      review = finished;
      keep();
    },
  };
}
