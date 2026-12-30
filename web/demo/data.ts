import type { Review } from "../src/types";
import json from "./review.json?raw";

/** What scripts/export_demo.py writes: the review, where the contract comes from, and how it was read. */
export interface DemoData {
  source: {
    parties: string;
    filing: string;
    dataset: string;
    dataset_url: string;
    publisher: string;
    license: string;
    license_url: string;
  };
  made: { date: string; commit: string; model: string };
  review: Review;
}

export const DATA: DemoData = JSON.parse(json);
