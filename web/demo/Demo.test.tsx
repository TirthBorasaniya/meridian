import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { Demo } from "./Demo";
import { DATA } from "./data";
import { demoApi } from "./decisions";

const KEY = "demo-test";

function open(storage: Storage | null = window.localStorage) {
  const user = userEvent.setup();
  const view = render(<Demo data={DATA} api={demoApi(DATA.review, KEY, storage)} />);
  return { user, ...view };
}

const card = (name: string) => screen.findByRole("article", { name });
const press = async (user: ReturnType<typeof userEvent.setup>, title: string, name: string) =>
  user.click(within(await card(title)).getByRole("button", { name }));
const text = () => screen.getByRole("region", { name: "Contract text" });

beforeEach(() => {
  window.localStorage.clear();
  // any request would be one too many
  vi.stubGlobal("fetch", () => {
    throw new Error("the demo asked a server");
  });
});

describe("the demo page", () => {
  it("names the source of the contract and its license", async () => {
    open();
    await card("Governing law");
    expect(text()).toHaveTextContent("Virtual Item Processing Systems, Inc. (VIP)");
    expect(text()).toHaveTextContent("filed with the SEC on March 30, 2007");
    const link = (name: string) => within(text()).getByRole("link", { name });
    expect(link("CUAD v1")).toHaveAttribute("href", "https://www.atticusprojectai.org/cuad");
    expect(link("CC BY 4.0")).toHaveAttribute(
      "href",
      "https://creativecommons.org/licenses/by/4.0/",
    );
  });

  it("shows a finished review and none of what needs the program", async () => {
    open();
    await card("Governing law");
    expect(DATA.review.progress).toBe("done");
    expect(DATA.review.clauses).toHaveLength(8);
    expect(screen.getAllByRole("article")).toHaveLength(8);
    // no upload, no Word file, no names to enter, no notes, and nobody's name
    expect(document.querySelector("input, textarea")).toBeNull();
    expect(document.body).not.toHaveTextContent("Word file with");
    expect(DATA.review.file.author).toBe("Reviewer");
  });

  it("puts an accepted change into the contract and takes it out again", async () => {
    const { user } = open();
    await press(user, "Governing law", "Accept");
    await waitFor(() => expect(within(text()).getByText("Delaware").tagName).toBe("INS"));
    expect(within(text()).getByText("Oklahoma").tagName).toBe("DEL");
    expect(screen.getByText("1 change is in the contract now.")).toBeInTheDocument();
    expect(screen.getByText("1 of 8 decided")).toBeInTheDocument();
    await press(user, "Governing law", "Reject");
    await waitFor(() => expect(text().querySelector("ins, del")).toBeNull());
    expect(screen.getByText("1 of 8 decided")).toBeInTheDocument();
  });

  it("takes every suggestion together, also two in one passage", async () => {
    const { user } = open();
    const suggested = DATA.review.clauses.filter((clause) => clause.suggestion);
    expect(suggested.length).toBeGreaterThanOrEqual(4);
    for (const clause of suggested) await press(user, clause.title, "Accept");
    await waitFor(() =>
      expect(
        screen.getByText(`${suggested.length} changes are in the contract now.`),
      ).toBeInTheDocument(),
    );
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    // without the changes, the text is the contract again
    const kept = text().querySelector(".contract")?.cloneNode(true) as HTMLElement;
    for (const added of kept.querySelectorAll("ins, .page, .label")) added.remove();
    const original = DATA.review.paragraphs.flatMap(({ pieces }) => pieces.map((p) => p.text));
    expect(kept.textContent).toBe(original.join(""));
  });

  it("takes the visitor's own words and shows what differs", async () => {
    const { user } = open();
    await press(user, "Governing law", "Change");
    const field = screen.getByLabelText("New words for Governing law");
    await user.clear(field);
    await user.type(
      field,
      "This Agreement and performance hereunder shall be governed by the laws of the State of Texas.",
    );
    await press(user, "Governing law", "Save change");
    await waitFor(() => expect(text().querySelector("ins")).toHaveTextContent("Texas."));
    expect(text().querySelector("del")).toHaveTextContent("Oklahoma without regard to");
    // the words that both share stay
    expect(text().querySelector("ins")?.textContent).not.toContain("governed");
  });

  it("refuses what the program refuses", async () => {
    const { user } = open();
    // the notice and the renewal stand in one sentence
    await press(user, "Notice to stop a renewal", "Accept");
    await press(user, "Renewal", "Change");
    await user.clear(screen.getByLabelText("New words for Renewal"));
    await press(user, "Renewal", "Save change");
    expect(await within(await card("Renewal")).findByRole("alert")).toHaveTextContent(
      "This change overlaps the one for “Notice to stop a renewal”.",
    );
    await press(user, "Renewal", "Cancel");
    await press(user, "Renewal", "Change");
    await press(user, "Renewal", "Save change");
    expect(await within(await card("Renewal")).findByRole("alert")).toHaveTextContent(
      "nothing would change",
    );
  });

  it("keeps the decisions in this browser until the visitor starts again", async () => {
    const { user, unmount } = open();
    await press(user, "Governing law", "Accept");
    await screen.findByText("1 change is in the contract now.");
    unmount();
    const again = open();
    expect(await screen.findByText("1 change is in the contract now.")).toBeInTheDocument();
    await again.user.click(screen.getByRole("button", { name: "Start again" }));
    expect(await screen.findByText("Accepted changes appear in the contract.")).toBeInTheDocument();
    expect(screen.getByText("0 of 8 decided")).toBeInTheDocument();
    expect(JSON.parse(window.localStorage.getItem(KEY) ?? "")).toEqual([]);
  });

  it("works where the browser stores nothing or something else", async () => {
    window.localStorage.setItem(KEY, '[{"clause":"Unknown","choice":"accept"}]');
    const { user, unmount } = open();
    expect(await screen.findByText("0 of 8 decided")).toBeInTheDocument();
    unmount();
    open(null);
    await press(user, "Governing law", "Accept");
    expect(await screen.findByText("1 change is in the contract now.")).toBeInTheDocument();
  });
});
