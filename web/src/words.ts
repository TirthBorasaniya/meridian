import type { ContractSummary, Outcome, Progress } from "./types";

export const OUTCOME_WORDS: Record<Outcome, string> = {
  standard: "Standard",
  fallback: "Fallback",
  unacceptable: "Unacceptable",
  you_decide: "You decide",
  confirm_missing: "Not found",
  waiting: "Reading",
  not_checked: "Not checked",
};

/** Whether the server still works on a contract. */
export function isOpen(progress: Progress): boolean {
  return progress === "waiting" || progress === "reading";
}

export function progressWords(contract: ContractSummary): string {
  switch (contract.progress) {
    case "waiting":
      return "Waiting to be read";
    case "reading":
      return contract.parts > 0
        ? `Reading part ${Math.min(contract.parts_read + 1, contract.parts)} of ${contract.parts}`
        : "Reading";
    case "done":
      return contract.open > 0 ? `${contract.open} to decide` : "All decided";
    case "failed":
      return "Could not be checked";
    case "not_checked":
      return "Not checked";
  }
}

export function timeWords(seconds: number): string {
  const minutes = Math.round(seconds / 60);
  if (minutes < 1) return "less than a minute left";
  return `about ${minutes} ${minutes === 1 ? "minute" : "minutes"} left`;
}

export function dateWords(value: string): string {
  return new Date(value).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
}
