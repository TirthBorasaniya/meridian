// Written by scripts/export_contract_types.py from the models of the API. Do not edit.

export type Choice = "accept" | "change" | "reject";

export interface ContractList {
  contracts: ContractSummary[];
  upload_megabytes: number;
  problem: string;
}

export interface ContractSummary {
  id: string;
  name: string;
  uploaded: string;
  progress: Progress;
  parts_read: number;
  parts: number;
  open: number;
}

export interface DecisionRequest {
  clause: string;
  choice: Choice;
  note?: string;
  text?: string;
}

export type Outcome = "standard" | "fallback" | "unacceptable" | "you_decide" | "confirm_missing" | "waiting" | "not_checked";

export interface PartiesRequest {
  we: string;
  they: string;
}

export interface Piece {
  text: string;
  places: string[];
}

export type Progress = "waiting" | "reading" | "done" | "failed" | "not_checked";

export interface Review {
  id: string;
  name: string;
  uploaded: string;
  progress: Progress;
  parts_read: number;
  parts: number;
  open: number;
  seconds_left: number | null;
  problem: string;
  notices: string[];
  paragraphs: ReviewParagraph[];
  clauses: ReviewClause[];
  parties: ReviewParties;
  file: ReviewFile;
  not_checked: string[];
  playbook: string;
  playbook_version: number;
}

export interface ReviewClause {
  clause: string;
  title: string;
  state: State;
  outcome: Outcome;
  reason: string;
  places: ReviewPlace[];
  standard: string;
  fallback: string;
  unacceptable: string;
  wording: string;
  if_missing: string;
  target: ReviewTarget | null;
  old: string;
  offer: string;
  refusal: string;
  suggestion: ReviewEdit | null;
  needs_names: boolean;
  decision: ReviewDecision | null;
}

export interface ReviewDecision {
  choice: Choice;
  note: string;
  decided: string;
  outdated: boolean;
  edit: ReviewEdit | null;
}

export interface ReviewEdit {
  where: string;
  paragraph: number;
  start: number;
  new_paragraph: boolean;
  text: string;
  segments: ReviewSegment[];
  hints: string[];
}

export interface ReviewFile {
  name: string;
  changes: number;
  author: string;
  problem: string;
}

export interface ReviewParagraph {
  label: string;
  page: number | null;
  pieces: Piece[];
}

export interface ReviewParties {
  we: string;
  they: string;
  known: string[];
}

export interface ReviewPlace {
  id: string;
  quote: string;
  where: string;
  sure: boolean;
}

export interface ReviewSegment {
  kind: "kept" | "deleted" | "inserted";
  text: string;
}

export interface ReviewTarget {
  where: string;
  paragraph: number;
  start: number;
  new_paragraph: boolean;
}

export type State = "waiting" | "found" | "unsure" | "not_found" | "not_checked";
