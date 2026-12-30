import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { App } from "./App";
import { DELAWARE, decidedReview, fakeServer, sampleList, sampleReview } from "./test/samples";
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
  const DECISIONS = "POST /v1/contracts/c1/decisions";
  const sent = (requests: { method: string; body: unknown }[], method = "POST") =>
    requests.filter((request) => request.method === method).map((request) => request.body);

  it("shows what a suggestion strikes and what is new", async () => {
    open();
    const law = await card("Governing law");
    expect(law).toHaveTextContent("Suggested change");
    expect(within(law).getByText("Texas").tagName).toBe("DEL");
    expect(within(law).getByText("Delaware").tagName).toBe("INS");
    expect(law).toHaveTextContent("The clause also stands in Exhibit A.");
  });

  it("accepts a suggestion with the words that it showed", async () => {
    const { user, requests } = open(sampleReview(), {
      [DECISIONS]: () => [201, decidedReview({ edit: DELAWARE, note: "Fine." })],
    });
    const before = await card("Governing law");
    await user.type(within(before).getByLabelText("Note about Governing law"), "Fine.");
    await user.click(within(before).getByRole("button", { name: "Accept" }));
    const after = await card("Governing law");
    await waitFor(() => expect(after).toHaveTextContent(/Saved on/));
    expect(within(after).getByRole("button", { pressed: true })).toHaveTextContent("Accept");
    expect(after).toHaveTextContent("Your change");
    expect(screen.getByText("1 of 4 decided")).toBeInTheDocument();
    expect(sent(requests)).toEqual([
      { clause: "Governing Law", choice: "accept", note: "Fine.", text: DELAWARE.text },
    ]);
    // a later note leaves the accepted words as they are
    await user.type(within(after).getByLabelText("Note about Governing law"), " Really.");
    await user.click(within(after).getByRole("button", { name: "Save note" }));
    expect(sent(requests)[1]).toEqual({
      clause: "Governing Law",
      choice: "accept",
      note: "Fine. Really.",
      text: DELAWARE.text,
    });
  });

  it("rejects a suggestion and keeps the words of the contract", async () => {
    const { user, requests } = open(sampleReview(), {
      [DECISIONS]: () => [201, decidedReview({ choice: "reject" })],
    });
    await user.click(within(await card("Governing law")).getByRole("button", { name: "Reject" }));
    const law = await card("Governing law");
    expect(await within(law).findByRole("button", { pressed: true })).toHaveTextContent("Reject");
    expect(sent(requests)[0]).toMatchObject({ choice: "reject", text: "" });
  });

  it("takes the reviewer's own words, from the suggestion or from the contract", async () => {
    const { user, requests } = open(sampleReview(), {
      [DECISIONS]: () => [201, sampleReview()],
    });
    const law = await card("Governing law");
    await user.click(within(law).getByRole("button", { name: "Change" }));
    const field = within(law).getByLabelText("New words for Governing law");
    expect(field).toHaveValue(DELAWARE.text);
    expect(field).toHaveFocus();
    await user.type(field, " Always.");
    await user.click(within(law).getByRole("button", { name: "Save change" }));
    expect(sent(requests)[0]).toMatchObject({
      choice: "change",
      text: `${DELAWARE.text} Always.`,
    });

    // without a suggestion, the words of the contract are the start
    const renewal = await card("Renewal");
    await user.click(within(renewal).getByRole("button", { name: "Change" }));
    const other = within(renewal).getByLabelText("New words for Renewal");
    expect(other).toHaveValue("It renews every year");
    // where our wording is not offered, the editor does not hand it out either
    expect(within(renewal).queryByRole("button", { name: "Use our wording" })).toBeNull();
    await user.clear(other);
    expect(renewal).toHaveTextContent("the whole passage is deleted");
    await user.click(within(renewal).getByRole("button", { name: "Cancel" }));
    expect(within(renewal).queryByLabelText("New words for Renewal")).not.toBeInTheDocument();

    // a clause that is not there can only be added
    const insurance = await card("Insurance");
    await user.click(within(insurance).getByRole("button", { name: "Add a clause" }));
    expect(insurance).toHaveTextContent("New paragraph after Section 2");
    expect(within(insurance).getByLabelText("New words for Insurance")).toHaveValue(
      "Insurance. The approved wording.",
    );
  });

  it("keeps the words and the note and says why when a decision is not saved", async () => {
    const { user } = open(sampleReview(), {
      [DECISIONS]: () => [409, { detail: "This change overlaps the one for “Renewal”." }],
    });
    const law = await card("Governing law");
    await user.type(within(law).getByLabelText("Note about Governing law"), "Mine");
    await user.click(within(law).getByRole("button", { name: "Change" }));
    await user.type(within(law).getByLabelText("New words for Governing law"), "!");
    await user.click(within(law).getByRole("button", { name: "Save change" }));
    expect(await within(law).findByRole("alert")).toHaveTextContent("overlaps");
    expect(within(law).getByLabelText("New words for Governing law")).toHaveValue(
      `${DELAWARE.text}!`,
    );
    expect(within(law).getByLabelText("Note about Governing law")).toHaveValue("Mine");
  });

  it("says why our wording is not offered", async () => {
    open();
    const renewal = await card("Renewal");
    expect(renewal).toHaveTextContent("The renewal is our choice here.");
    expect(within(renewal).queryByRole("button", { name: "Accept" })).not.toBeInTheDocument();
  });

  it("shows an accepted change in the contract", async () => {
    const { user } = open(sampleReview(), {
      [DECISIONS]: () => [201, decidedReview({ edit: DELAWARE })],
    });
    const text = await screen.findByRole("region", { name: "Contract text" });
    expect(text.querySelector("del, ins")).toBeNull();
    await user.click(within(await card("Governing law")).getByRole("button", { name: "Accept" }));
    await waitFor(() => expect(within(text).getByText("Texas").tagName).toBe("DEL"));
    expect(within(text).getByText("Delaware").tagName).toBe("INS");
    expect(text).toHaveTextContent("𝔎 The laws of the State of TexasDelaware apply.");
  });

  it.each([
    ["leads to the words that changed where the text stands beside the clauses", true],
    ["stays at the clause where the text stands below it", false],
  ])("%s", async (_name, isWide) => {
    vi.stubGlobal("matchMedia", (query: string) => ({
      matches: isWide && query.includes("min-width"),
    }));
    const { user } = open(sampleReview(), {
      [DECISIONS]: () => [201, decidedReview({ edit: DELAWARE })],
    });
    await user.click(within(await card("Governing law")).getByRole("button", { name: "Accept" }));
    await screen.findByText(/Saved on/);
    const scrolled = () =>
      (vi.mocked(Element.prototype.scrollIntoView).mock.contexts as Element[]).map(
        (element) => element.textContent,
      );
    if (isWide) await waitFor(() => expect(scrolled()).toEqual(["Texas"]));
    // long enough for a scroll that must not come
    else await new Promise((done) => setTimeout(done, 100));
    expect(scrolled()).toEqual(isWide ? ["Texas"] : []);
  });

  it("keeps the new words in sight behind a long passage that is struck", async () => {
    const review = sampleReview();
    const law = review.clauses[0];
    const struck = `Start ${"middle ".repeat(80)}end.`;
    if (law) {
      const segments = [
        { kind: "deleted" as const, text: struck },
        { kind: "inserted" as const, text: "New words." },
      ];
      law.suggestion = { ...DELAWARE, segments };
    }
    open(review);
    const shown = within(await card("Governing law")).getByText(/^Start/);
    expect(shown).toHaveTextContent(/^Start (middle )+…( ?middle)+ end\.$/);
    expect(shown.textContent?.length).toBeLessThan(200);
  });

  it("asks again after the playbook changed", async () => {
    open(decidedReview({ outdated: true, decided: "2026-12-01T10:00:00Z" }));
    const law = await card("Governing law");
    expect(law).toHaveTextContent("please decide again");
    expect(within(law).queryByRole("button", { pressed: true })).not.toBeInTheDocument();
  });

  it("offers our wording without calling it a finding where a person has to judge", async () => {
    const review = sampleReview();
    const renewal = review.clauses[1];
    if (renewal) renewal.suggestion = { ...DELAWARE, text: "Ours." };
    open(review);
    const shown = await card("Renewal");
    expect(shown).toHaveTextContent("Our wording, if the passage does not meet our position");
    expect(shown).not.toHaveTextContent("Suggested change");
  });

  it("waits for the names of the parties", async () => {
    const review = sampleReview({ parties: { we: "", they: "", known: ["Acme"] } });
    const law = review.clauses[0];
    if (law) law.needs_names = true;
    const { user, requests } = open(review, {
      "PUT /v1/contracts/c1/parties": () => [200, sampleReview()],
    });
    expect(
      within(await card("Governing law")).getByRole("button", { name: "Accept" }),
    ).toBeDisabled();
    expect(await card("Governing law")).toHaveTextContent("enter the names of the parties");
    await user.type(screen.getByLabelText("We are"), "Customer");
    await user.type(screen.getByLabelText("They are"), "Acme");
    await user.click(screen.getByRole("button", { name: "Save names" }));
    await waitFor(async () =>
      expect(
        within(await card("Governing law")).getByRole("button", { name: "Accept" }),
      ).toBeEnabled(),
    );
    expect(sent(requests, "PUT")).toEqual([{ we: "Customer", they: "Acme" }]);
    expect(screen.queryByRole("button", { name: "Save names" })).not.toBeInTheDocument();
  });
});

describe("the Word file", () => {
  const withFile = (change: Partial<Review["file"]>) => {
    const review = sampleReview();
    return { ...review, file: { ...review.file, ...change } };
  };

  it("is there as soon as a change is accepted", async () => {
    const saved: string[] = [];
    vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(function (
      this: HTMLAnchorElement,
    ) {
      saved.push(`${this.download} from ${this.href}`);
    });
    URL.createObjectURL = vi.fn(() => "blob:x");
    const { user } = open(withFile({ changes: 2 }), {
      "GET /v1/contracts/c1/word": () => [200, "bytes"],
    });
    expect(await screen.findByText(/under the name “Ana Reviewer”/)).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Word file with 2 changes" }));
    await waitFor(() => expect(saved).toEqual(["msa (changes).docx from blob:x"]));
  });

  it("is not offered without a change", async () => {
    open();
    expect(
      await screen.findByRole("button", { name: "Word file: no change accepted yet" }),
    ).toBeDisabled();
  });

  it("says why there is none", async () => {
    open(withFile({ changes: 1, problem: "A PDF cannot hold tracked changes." }));
    expect(await screen.findByText("A PDF cannot hold tracked changes.")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /Word file/ })).not.toBeInTheDocument();
  });

  it("says why it could not be written", async () => {
    const { user } = open(withFile({ changes: 1 }), {
      "GET /v1/contracts/c1/word": () => [409, { detail: "The file has a digital signature." }],
    });
    await user.click(await screen.findByRole("button", { name: "Word file with 1 change" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("digital signature");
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
    expect(screen.queryByRole("button", { name: "Accept" })).not.toBeInTheDocument();
    expect(screen.queryByLabelText("We are")).not.toBeInTheDocument();
    review = sampleReview();
    await vi.advanceTimersByTimeAsync(2000);
    expect(await screen.findByText("0 of 4 decided")).toBeInTheDocument();
    expect(screen.getAllByText("Your decision")).toHaveLength(3);
    expect(screen.getAllByText("Suggested change")).toHaveLength(1);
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
