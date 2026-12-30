import { type ReactNode, useCallback, useMemo, useRef, useState } from "react";
import type { ReviewApi } from "./api";
import { ClauseCard } from "./ClauseCard";
import { ContractText, type PlaceInfo } from "./ContractText";
import { acceptedEdits, keyOf, withChanges } from "./redline";
import type { Review } from "./types";
import { usePolled } from "./usePolled";
import { isOpen, progressWords, timeWords } from "./words";

interface Props {
  id: string;
  api: ReviewApi;
  /** Where the contract comes from; it stands under its name. */
  origin: (review: Review) => ReactNode;
  /** What the changes have in common; it stands above the clauses. */
  top: (review: Review, onReview: (review: Review) => void) => ReactNode;
  /** What stands below the clauses. */
  bottom?: ReactNode;
  /** Whether the reviewer can write a note about a clause. */
  hasNotes?: boolean;
  /** Called when the contract changed, so that the list can follow. */
  onChange?: () => void;
}

const goesOn = (review: Review) => isOpen(review.progress);

/** Scrolls to an element, at once for people who asked for less movement. */
function reveal(element: Element | null | undefined) {
  const isCalm = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
  element?.scrollIntoView({ block: "center", behavior: isCalm ? "auto" : "smooth" });
}

/** One contract: its text on one side, and what was found on the other. */
export function ReviewScreen(props: Props) {
  const { id, api, origin, top, bottom, hasNotes = true, onChange } = props;
  const load = useCallback(() => api.getReview(id), [api, id]);
  const { value: review, error, setValue } = usePolled(load, goesOn);
  const [selected, setSelected] = useState<string | null>(null);
  const screen = useRef<HTMLDivElement>(null);

  const places = useMemo(() => {
    const known = new Map<string, PlaceInfo>();
    for (const clause of review?.clauses ?? []) {
      for (const place of clause.places) {
        known.set(place.id, { title: clause.title, sure: place.sure });
      }
    }
    return known;
  }, [review]);

  const paragraphs = useMemo(
    () => (review ? withChanges(review.paragraphs, acceptedEdits(review.clauses)) : []),
    [review],
  );

  const showInText = useCallback((place: string) => {
    setSelected(place);
    reveal(screen.current?.querySelector(`[data-places~="${CSS.escape(place)}"]`));
  }, []);

  const showCard = useCallback((place: string) => {
    setSelected(place);
    // the card is marked after this change is drawn
    requestAnimationFrame(() => reveal(screen.current?.querySelector(".card.selected")));
  }, []);

  /** Shows an accepted change in the contract, where that does not take the clause away. */
  const showChange = (next: Review, name: string) => {
    const edit = next.clauses.find((clause) => clause.clause === name)?.decision?.edit;
    if (!edit || !window.matchMedia?.("(min-width: 761px)").matches) return;
    const words = edit.segments.find((segment) => segment.kind !== "kept")?.text ?? "";
    requestAnimationFrame(() => {
      const paragraph = screen.current?.querySelector(`[data-paragraph="${keyOf(edit)}"]`);
      // a paragraph can be longer than the window, and it can have several changes
      const changed = [...(paragraph?.querySelectorAll("ins, del") ?? [])];
      reveal(changed.find((mark) => words.startsWith(mark.textContent ?? " ")) ?? paragraph);
    });
  };

  if (review === null) {
    return (
      <p className="empty" role="status">
        {error || "Loading the contract…"}
      </p>
    );
  }
  const decided = review.clauses.length - review.open;
  return (
    <div className="review" ref={screen}>
      {/* biome-ignore lint/a11y/noNoninteractiveTabindex: the keyboard scrolls it */}
      <section className="text" aria-label="Contract text" tabIndex={0}>
        <header>
          <h2>{review.name}</h2>
          <p className="meta">{origin(review)}</p>
          <ReadingState review={review} />
          {error && (
            <p role="alert" className="problem">
              {error}
            </p>
          )}
          {review.notices.map((notice) => (
            <p key={notice} className="notice">
              {notice}
            </p>
          ))}
        </header>
        <ContractText
          paragraphs={paragraphs}
          places={places}
          selected={selected}
          onPick={showCard}
        />
      </section>
      <section className="clauses" aria-label="Clauses">
        <header>
          <h2>Clauses</h2>
          <p className="meta">
            {review.progress === "done"
              ? `${decided} of ${review.clauses.length} decided`
              : progressWords(review)}
          </p>
        </header>
        {review.progress === "done" && top(review, setValue)}
        {review.clauses.map((clause) => (
          <ClauseCard
            key={clause.clause}
            clause={clause}
            selected={selected}
            canDecide={review.progress === "done"}
            hasNotes={hasNotes}
            onShow={showInText}
            onDecide={async (choice, note, text) => {
              const next = await api.decide(id, clause.clause, choice, note, text);
              setValue(next);
              onChange?.();
              showChange(next, clause.clause);
            }}
          />
        ))}
        {review.not_checked.length > 0 && (
          <details className="unchecked">
            <summary>{review.not_checked.length} other clause types were not checked</summary>
            <p>Nobody has looked for these. The contract can have them.</p>
            <ul>
              {review.not_checked.map((name) => (
                <li key={name}>{name}</li>
              ))}
            </ul>
          </details>
        )}
        <p className="meta">
          Compared with version {review.playbook_version} of “{review.playbook}”.
        </p>
        {bottom}
      </section>
    </div>
  );
}

function ReadingState({ review }: { review: Review }) {
  if (review.problem) {
    return (
      <p role="alert" className="problem">
        {review.problem}
      </p>
    );
  }
  if (!isOpen(review.progress)) return null;
  const left = review.seconds_left === null ? "" : `, ${timeWords(review.seconds_left)}`;
  return (
    <div className="reading">
      <progress
        aria-label="Parts read"
        max={Math.max(review.parts, 1)}
        value={review.progress === "waiting" ? 0 : review.parts_read}
      />
      <p role="status">
        {progressWords(review)}
        {left}. Clauses appear as they are found.
      </p>
    </div>
  );
}
