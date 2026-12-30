import { useState } from "react";
import { Decision, type OnDecide } from "./Decision";
import type { ReviewClause } from "./types";
import { OUTCOME_WORDS } from "./words";

interface CardProps {
  clause: ReviewClause;
  selected: string | null;
  canDecide: boolean;
  hasNotes: boolean;
  onShow: (place: string) => void;
  onDecide: OnDecide;
}

/** One clause type: the verdict, the passages, our position, the change, and the decision. */
export function ClauseCard(props: CardProps) {
  const { clause, selected, canDecide, hasNotes, onShow, onDecide } = props;
  const isSelected = clause.places.some((place) => place.id === selected);
  const headingId = `heading-${clause.clause.replaceAll(" ", "-")}`;
  return (
    <article
      className={isSelected ? "card selected" : "card"}
      data-clause={clause.clause}
      aria-labelledby={headingId}
    >
      <header>
        <h3 id={headingId}>{clause.title}</h3>
        <span className={`outcome ${clause.outcome}`}>{OUTCOME_WORDS[clause.outcome]}</span>
      </header>
      <p className="reason">{clause.reason}</p>
      {clause.places.map((place) => (
        <button
          key={place.id}
          type="button"
          className={place.sure ? "quote" : "quote unsure"}
          aria-pressed={place.id === selected}
          onClick={() => onShow(place.id)}
        >
          <span className="where">
            {place.where}
            {!place.sure && <span className="tag">Unsure</span>}
          </span>
          <span className="passage">{place.quote}</span>
        </button>
      ))}
      {clause.outcome === "confirm_missing" && (
        <p className="missing">If it is missing: {clause.if_missing}</p>
      )}
      <Position clause={clause} />
      {canDecide && <Decision clause={clause} hasNotes={hasNotes} onDecide={onDecide} />}
    </article>
  );
}

function Position({ clause }: { clause: ReviewClause }) {
  const [copied, setCopied] = useState(false);
  return (
    <details className="position">
      <summary>Our position</summary>
      <dl>
        <dt>Standard</dt>
        <dd>{clause.standard}</dd>
        <dt>Fallback</dt>
        <dd>{clause.fallback}</dd>
        <dt>Unacceptable</dt>
        <dd>{clause.unacceptable}</dd>
        <dt>Approved wording</dt>
        <dd className="wording">{clause.wording}</dd>
      </dl>
      <button
        type="button"
        onClick={async () => {
          await navigator.clipboard.writeText(clause.wording);
          setCopied(true);
        }}
      >
        {copied ? "Copied" : "Copy wording"}
      </button>
    </details>
  );
}
