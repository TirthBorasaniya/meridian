import { useCallback, useMemo, useRef, useState } from "react";
import { decide, getReview } from "./api";
import { Changes } from "./Changes";
import { ClauseCard } from "./ClauseCard";
import { ContractText, type PlaceInfo } from "./ContractText";
import type { Review } from "./types";
import { usePolled } from "./usePolled";
import { dateWords, isOpen, progressWords, timeWords } from "./words";

interface Props {
  id: string;
  /** Called when the contract changed, so that the list can follow. */
  onChange: () => void;
}

const goesOn = (review: Review) => isOpen(review.progress);

/** Scrolls to an element, at once for people who asked for less movement. */
function reveal(element: Element | null | undefined) {
  const isCalm = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
  element?.scrollIntoView({ block: "center", behavior: isCalm ? "auto" : "smooth" });
}

/** One contract: its text on one side, and what was found on the other. */
export function ReviewScreen({ id, onChange }: Props) {
  const load = useCallback(() => getReview(id), [id]);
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

  const showInText = useCallback((place: string) => {
    setSelected(place);
    reveal(screen.current?.querySelector(`[data-places~="${CSS.escape(place)}"]`));
  }, []);

  const showCard = useCallback((place: string) => {
    setSelected(place);
    // the card is marked after this change is drawn
    requestAnimationFrame(() => reveal(screen.current?.querySelector(".card.selected")));
  }, []);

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
      <section className="text" aria-label="Contract text">
        <header>
          <h2>{review.name}</h2>
          <p className="meta">Uploaded on {dateWords(review.uploaded)}</p>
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
          paragraphs={review.paragraphs}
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
        {review.progress === "done" && <Changes review={review} onReview={setValue} />}
        {review.clauses.map((clause) => (
          <ClauseCard
            key={clause.clause}
            clause={clause}
            selected={selected}
            canDecide={review.progress === "done"}
            onShow={showInText}
            onDecide={async (choice, note, text) => {
              setValue(await decide(id, clause.clause, choice, note, text));
              onChange();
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
