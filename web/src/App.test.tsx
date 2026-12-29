import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { App } from "./App";
import { fakeServer, sampleList, sampleReview } from "./test/samples";
import type { Review } from "./types";

function open(review: Review = sampleReview(), more: Parameters<typeof fakeServer>[0] = {}) {
  const server = fakeServer({
    "GET /v1/contracts": () => [200, sampleList(review)],
    "GET /v1/contracts/c1": () => [200, review],
    ...more,
  });
  vi.stubGlobal("fetch", server.fetch);
  const user = userEvent.setup({ applyAccept: false });
  render(<App />);
  return { user, ...server };
}

const card = (name: string) => screen.findByRole("article", { name });

describe("the review", () => {
  it("shows the text as it is, with its numbers and its marked passages", async () => {
    open();
    const text = await screen.findByRole("region", { name: "Contract text" });
    // markup in a contract is text
    expect(within(text).getByText("Law <b>bold</b>")).toBeInTheDocument();
    expect(within(text).getByText("1.1")).toBeInTheDocument();
    expect(text).toHaveTextContent("𝔎 The laws of the State of Texas apply.");
    const law = within(text).getByRole("button", { name: "The laws of the State of Texas apply." });
    expect(law).toHaveClass("mark");
    expect(law).not.toHaveClass("unsure");
    // where a sure and an unsure passage overlap, the sure one decides the look
    expect(within(text).getByText("It renews every year")).not.toHaveClass("unsure");
    expect(within(text).getByText("unless notice is given.")).toHaveClass("unsure");
    expect(within(text).getByText("This file has hidden text.")).toBeInTheDocument();
  });

  it("says for every clause how it compares and where it stands", async () => {
    open();
    const law = await card("Governing law");
    expect(law).toHaveTextContent("Fallback");
    expect(law).toHaveTextContent("Texas is on the fallback list (any US state).");
    expect(within(law).getByRole("button", { name: /Section 1.1/ })).toHaveTextContent("Texas");
    expect(await card("Notice")).toHaveTextContent("Unsure");
    const insurance = await card("Insurance");
    expect(insurance).toHaveTextContent("Not found");
    expect(insurance).toHaveTextContent("If it is missing: Add our wording.");
  });

  it("never calls a type absent that nobody looked for", async () => {
    open();
    const summary = await screen.findByText("2 other clause types were not checked");
    const group = summary.closest("details") as HTMLElement;
    expect(group).toHaveTextContent("Exclusivity");
    expect(group).toHaveTextContent("The contract can have them.");
    expect(group).not.toHaveTextContent("Not found");
  });

  it("leads from a clause to its passage and back", async () => {
    const { user } = open();
    const quote = within(await card("Governing law")).getByRole("button", { name: /Section 1.1/ });
    await user.click(quote);
    const text = screen.getByRole("region", { name: "Contract text" });
    expect(within(text).getByRole("button", { pressed: true })).toHaveTextContent("Texas");
    expect(Element.prototype.scrollIntoView).toHaveBeenCalled();

    // two clauses share these words, and a second click moves on to the next one
    const shared = within(text).getByText("It renews every year");
    await user.click(shared);
    expect(await card("Renewal")).toHaveClass("selected");
    await user.click(shared);
    expect(await card("Notice")).toHaveClass("selected");
    expect(await card("Renewal")).not.toHaveClass("selected");
  });

  it("opens a passage with the keyboard", async () => {
    const { user } = open();
    const law = await screen.findByRole("button", {
      name: "The laws of the State of Texas apply.",
    });
    law.focus();
    await user.keyboard("{Enter}");
    expect(await card("Governing law")).toHaveClass("selected");
  });
});

describe("decisions", () => {
  it("saves a choice with its note", async () => {
    const decided = sampleReview({ open: 3 });
    const law = decided.clauses[0];
    if (law) {
      law.decision = {
        choice: "change",
        note: "Ask for Delaware.",
        decided: "2026-12-29T19:00:00Z",
        outdated: false,
      };
    }
    const { user, requests } = open(sampleReview(), {
      "POST /v1/contracts/c1/decisions": () => [201, decided],
    });
    const before = await card("Governing law");
    await user.type(within(before).getByLabelText("Note about Governing law"), "Ask for Delaware.");
    await user.click(within(before).getByRole("button", { name: "Needs a change" }));
    const after = await card("Governing law");
    await waitFor(() => expect(after).toHaveTextContent(/Saved on/));
    expect(within(after).getByRole("button", { name: "Needs a change" })).toHaveAttribute(
      "aria-pressed",
      "true",
    );
    expect(screen.getByText("1 of 4 decided")).toBeInTheDocument();
    expect(requests.find((request) => request.method === "POST")?.body).toEqual({
      clause: "Governing Law",
      choice: "change",
      note: "Ask for Delaware.",
    });
  });

  it("keeps the note and says why when a decision is not saved", async () => {
    const { user } = open(sampleReview(), {
      "POST /v1/contracts/c1/decisions": () => [409, { detail: "Not read to the end yet." }],
    });
    const law = await card("Governing law");
    await user.type(within(law).getByLabelText("Note about Governing law"), "Mine");
    await user.click(within(law).getByRole("button", { name: "No change needed" }));
    expect(await within(law).findByRole("alert")).toHaveTextContent("Not read to the end yet.");
    expect(within(law).getByLabelText("Note about Governing law")).toHaveValue("Mine");
  });

  it("asks again after the playbook changed", async () => {
    const review = sampleReview();
    const law = review.clauses[0];
    if (law) {
      law.decision = {
        choice: "no_change",
        note: "",
        decided: "2026-12-01T10:00:00Z",
        outdated: true,
      };
    }
    open(review);
    const shown = await card("Governing law");
    expect(shown).toHaveTextContent("please decide again");
    expect(within(shown).getByRole("button", { name: "No change needed" })).toHaveAttribute(
      "aria-pressed",
      "false",
    );
  });
});

describe("reading", () => {
  it("shows how far it is and follows it to the end", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    let review = sampleReview({ progress: "reading", parts_read: 1, parts: 4, seconds_left: 95 });
    open(review, {
      "GET /v1/contracts": () => [200, sampleList(review)],
      "GET /v1/contracts/c1": () => [200, review],
    });
    const status = await screen.findByText(/about 2 minutes left/);
    expect(status).toHaveTextContent("Reading part 2 of 4, about 2 minutes left.");
    // nobody decides about a contract that is half read
    expect(screen.queryByText("Your decision")).not.toBeInTheDocument();
    review = sampleReview();
    await vi.advanceTimersByTimeAsync(2000);
    expect(await screen.findByText("0 of 4 decided")).toBeInTheDocument();
    expect(screen.getAllByText("Your decision")).toHaveLength(4);
  });

  it("redraws a passage that becomes sure", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    const change = { progress: "reading", parts_read: 1, parts: 4 } as const;
    let review = sampleReview(change);
    open(review, { "GET /v1/contracts/c1": () => [200, review] });
    const words = "unless notice is given.";
    expect(await screen.findByText(words)).toHaveClass("unsure");
    review = sampleReview(change);
    for (const place of review.clauses[2]?.places ?? []) place.sure = true;
    await vi.advanceTimersByTimeAsync(2000);
    await waitFor(() => expect(screen.getByText(words)).not.toHaveClass("unsure"));
  });

  it("says why nothing was checked", async () => {
    open(sampleReview({ progress: "not_checked", problem: "No clause model is set up." }));
    expect(await screen.findByRole("alert")).toHaveTextContent("No clause model is set up.");
    expect(screen.queryByText("Your decision")).not.toBeInTheDocument();
  });

  it("recovers when the server is back", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    let isBack = false;
    open(sampleReview(), {
      "GET /v1/contracts": () => {
        if (!isBack) throw new TypeError("offline");
        return [200, sampleList(sampleReview())];
      },
    });
    expect(await screen.findByRole("alert")).toHaveTextContent("The server cannot be reached.");
    isBack = true;
    await vi.advanceTimersByTimeAsync(2000);
    expect(await card("Governing law")).toBeInTheDocument();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });
});

describe("uploads", () => {
  const word = (name: string, size = 10) => new File([new Uint8Array(size)], name);

  it("sends the file with its name and opens the contract", async () => {
    const review = sampleReview();
    let isThere = false;
    const { user, requests } = open(review, {
      "GET /v1/contracts": () => [200, sampleList(isThere ? review : null)],
      "POST /v1/contracts": () => {
        isThere = true;
        return [201, sampleList(review).contracts[0]];
      },
    });
    expect(await screen.findByText("Upload a contract to begin")).toBeInTheDocument();
    await user.upload(screen.getByLabelText("Contract file"), word("Übersicht 1.docx"));
    expect(await card("Governing law")).toBeInTheDocument();
    const sent = requests.find((request) => request.method === "POST");
    expect(sent?.headers["X-File-Name"]).toBe("%C3%9Cbersicht%201.docx");
    expect(window.location.hash).toBe("#c1");
  });

  it("names the file and the reason when it cannot be used", async () => {
    const { user, requests } = open(sampleReview(), {
      "POST /v1/contracts": () => [422, { detail: "This PDF has no text. It may be a scan." }],
    });
    const input = await screen.findByLabelText("Contract file");
    await screen.findByText(/up to 1 MB/);
    await user.upload(input, word("scan.pdf"));
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "scan.pdf: This PDF has no text. It may be a scan.",
    );
    // a file over the limit is not even sent
    await user.upload(input, word("large.pdf", 2 ** 20 + 1));
    expect(await screen.findByText("large.pdf is larger than 1 MB.")).toBeInTheDocument();
    expect(requests.filter((request) => request.method === "POST")).toHaveLength(1);
  });
});
