import { useState } from "react";
import type { Choice, ReviewClause } from "./types";
import { dateWords, OUTCOME_WORDS } from "./words";

interface CardProps {
  clause: ReviewClause;
  selected: string | null;
  canDecide: boolean;
  onShow: (place: string) => void;
  onDecide: (choice: Choice, note: string) => Promise<void>;
}

/** One clause type: the verdict, the passages, the position of the playbook, and the decision. */
export function ClauseCard({ clause, selected, canDecide, onShow, onDecide }: CardProps) {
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
      {canDecide && <Decision clause={clause} onDecide={onDecide} />}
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

const CHOICES: [Choice, string][] = [
  ["no_change", "No change needed"],
  ["change", "Needs a change"],
];

function Decision({ clause, onDecide }: Pick<CardProps, "clause" | "onDecide">) {
  const saved = clause.decision;
  const [note, setNote] = useState(saved?.note ?? "");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  const save = async (choice: Choice) => {
    setBusy(true);
    setError("");
    try {
      await onDecide(choice, note);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : String(reason));
    }
    setBusy(false);
  };

  return (
    <fieldset className="decision" disabled={busy}>
      <legend>Your decision</legend>
      <div className="choices">
        {CHOICES.map(([choice, words]) => (
          <button
            key={choice}
            type="button"
            aria-pressed={saved?.choice === choice && !saved.outdated}
            onClick={() => save(choice)}
          >
            {words}
          </button>
        ))}
      </div>
      <textarea
        aria-label={`Note about ${clause.title}`}
        placeholder="Note"
        rows={2}
        maxLength={2000}
        value={note}
        onChange={(event) => setNote(event.target.value)}
      />
      {saved && note.trim() !== saved.note && (
        <button type="button" className="save" onClick={() => save(saved.choice)}>
          Save note
        </button>
      )}
      {saved && (
        <p className="saved">
          {saved.outdated
            ? `Decided on ${dateWords(saved.decided)}. The playbook or the model has changed since, so please decide again.`
            : `Saved on ${dateWords(saved.decided)}.`}
        </p>
      )}
      {error && (
        <p role="alert" className="problem">
          {error}
        </p>
      )}
    </fieldset>
  );
}
