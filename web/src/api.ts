import type { Choice, ContractList, ContractSummary, DecisionRequest, Review } from "./types";

/** An answer of the server that is no success. The message is written for the reviewer. */
export class ApiError extends Error {}

async function call<T>(path = "", init?: RequestInit): Promise<T> {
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
  return response.json();
}

export function listContracts(): Promise<ContractList> {
  return call();
}

export function getReview(id: string): Promise<Review> {
  return call(`/${encodeURIComponent(id)}`);
}

export function uploadContract(file: File): Promise<ContractSummary> {
  // a header holds only plain characters, so the name is encoded
  return call("", {
    method: "POST",
    headers: { "X-File-Name": encodeURIComponent(file.name) },
    body: file,
  });
}

export function decide(id: string, clause: string, choice: Choice, note: string): Promise<Review> {
  const body: DecisionRequest = { clause, choice, note };
  return call(`/${encodeURIComponent(id)}/decisions`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}
