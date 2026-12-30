import type {
  Choice,
  ContractList,
  ContractSummary,
  DecisionRequest,
  PartiesRequest,
  Review,
} from "./types";

/** What the screen of one contract needs. The demo page answers this without a server. */
export interface ReviewApi {
  getReview: (id: string) => Promise<Review>;
  /** Saves a decision. `text` holds the new words, and nothing when the contract stays as it is. */
  decide: (
    id: string,
    clause: string,
    choice: Choice,
    note: string,
    text: string,
  ) => Promise<Review>;
}

/** An answer of the server that is no success. The message is written for the reviewer. */
export class ApiError extends Error {}

async function request(path = "", init?: RequestInit): Promise<Response> {
  let response: Response;
  try {
    response = await fetch(`/v1/contracts${path}`, init);
  } catch {
    throw new ApiError("The server cannot be reached. Check that it is running.");
  }
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    const reason = typeof body?.detail === "string" ? body.detail : null;
    throw new ApiError(reason ?? `The server answered with an error (${response.status}).`);
  }
  return response;
}

async function call<T>(path = "", init?: RequestInit): Promise<T> {
  return (await request(path, init)).json();
}

function send<T>(method: string, path: string, body: unknown): Promise<T> {
  return call(path, {
    method,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

const pathOf = (id: string) => `/${encodeURIComponent(id)}`;

export function listContracts(): Promise<ContractList> {
  return call();
}

export const serverApi: ReviewApi = {
  getReview: (id) => call(pathOf(id)),
  decide: (id, clause, choice, note, text) => {
    const body: DecisionRequest = { clause, choice, note, text };
    return send("POST", `${pathOf(id)}/decisions`, body);
  },
};

export function uploadContract(file: File): Promise<ContractSummary> {
  // a header holds only plain characters, so the name is encoded
  return call("", {
    method: "POST",
    headers: { "X-File-Name": encodeURIComponent(file.name) },
    body: file,
  });
}

export function setParties(id: string, names: PartiesRequest): Promise<Review> {
  return send("PUT", `${pathOf(id)}/parties`, names);
}

/** Returns the Word file with the accepted changes. */
export async function getWordFile(id: string): Promise<Blob> {
  return (await request(`${pathOf(id)}/word`)).blob();
}
