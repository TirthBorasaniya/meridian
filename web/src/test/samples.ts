import type { ContractList, Review, ReviewClause } from "../types";

function clause(value: Partial<ReviewClause> & Pick<ReviewClause, "clause">): ReviewClause {
  return {
    title: value.clause,
    state: "found",
    outcome: "you_decide",
    reason: "This position needs a person to compare it.",
    places: [],
    standard: "The standard.",
    fallback: "The fallback.",
    unacceptable: "What we refuse.",
    wording: "The approved wording.",
    if_missing: "Add our wording.",
    decision: null,
    ...value,
  };
}

const LAW = "The laws of the State of Texas apply.";
const RENEWAL = "It renews every year";

export function sampleReview(change: Partial<Review> = {}): Review {
  return {
    id: "c1",
    name: "msa.docx",
    uploaded: "2026-12-29T18:00:00Z",
    progress: "done",
    parts_read: 2,
    parts: 2,
    open: 4,
    seconds_left: null,
    problem: "",
    notices: ["This file has hidden text."],
    paragraphs: [
      { label: "1.", page: null, pieces: [{ text: "Law <b>bold</b>", places: [] }] },
      {
        label: "1.1",
        page: null,
        pieces: [
          { text: "𝔎 ", places: [] },
          { text: LAW, places: ["0-20"] },
        ],
      },
      {
        label: "2.",
        page: null,
        pieces: [
          { text: RENEWAL, places: ["1-60", "2-60"] },
          { text: " unless notice is given.", places: ["2-60"] },
        ],
      },
    ],
    clauses: [
      clause({
        clause: "Governing Law",
        title: "Governing law",
        outcome: "fallback",
        reason: "Texas is on the fallback list (any US state).",
        places: [{ id: "0-20", quote: LAW, where: "Section 1.1", sure: true }],
      }),
      clause({
        clause: "Renewal Term",
        title: "Renewal",
        places: [{ id: "1-60", quote: RENEWAL, where: "Section 2", sure: true }],
      }),
      clause({
        clause: "Notice",
        title: "Notice",
        state: "unsure",
        places: [
          {
            id: "2-60",
            quote: `${RENEWAL} unless notice is given.`,
            where: "Section 2",
            sure: false,
          },
        ],
      }),
      clause({
        clause: "Insurance",
        state: "not_found",
        outcome: "confirm_missing",
        reason: "The model found no such clause. Check that it is missing.",
      }),
    ],
    not_checked: ["Exclusivity", "Non-Compete"],
    playbook: "Sample playbook",
    playbook_version: 3,
    ...change,
  };
}

export function sampleList(review: Review | null): ContractList {
  const contracts = review
    ? [
        {
          id: review.id,
          name: review.name,
          uploaded: review.uploaded,
          progress: review.progress,
          parts_read: review.parts_read,
          parts: review.parts,
          open: review.open,
        },
      ]
    : [];
  return { contracts, upload_megabytes: 1, problem: "" };
}

export interface Request {
  method: string;
  path: string;
  headers: Record<string, string>;
  body: unknown;
}

/** Answers requests from `routes`, keyed by method and path, and keeps what was asked. */
export function fakeServer(routes: Record<string, (request: Request) => [number, unknown]>) {
  const requests: Request[] = [];
  const fetch = async (path: string, init: RequestInit = {}) => {
    const request: Request = {
      method: init.method ?? "GET",
      path,
      headers: (init.headers ?? {}) as Record<string, string>,
      body: typeof init.body === "string" ? JSON.parse(init.body) : init.body,
    };
    requests.push(request);
    const route = routes[`${request.method} ${path}`];
    if (!route) throw new TypeError(`no route for ${request.method} ${path}`);
    const [status, body] = route(request);
    return new Response(JSON.stringify(body), { status });
  };
  return { fetch, requests };
}
