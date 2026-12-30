import { useState } from "react";
import type { Choice, ReviewClause, ReviewEdit } from "./types";
import { dateWords } from "./words";

export type OnDecide = (choice: Choice, note: string, text: string) => Promise<void>;

interface Props {
  clause: ReviewClause;
  hasNotes: boolean;
  onDecide: OnDecide;
}

/** The suggested change of one clause, and what the reviewer makes of it. */
export function Decision({ clause, hasNotes, onDecide }: Props) {
  const saved = clause.decision;
  const current = saved?.outdated ? null : saved;
  const [note, setNote] = useState(saved?.note ?? "");
  // the reviewer's own words while they are written
  const [draft, setDraft] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  const save = async (choice: Choice, text = "") => {
    setBusy(true);
    setError("");
    try {
      await onDecide(choice, note, text);
      setDraft(null);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : String(reason));
    }
    setBusy(false);
  };

  const { suggestion } = clause;
  const shown = current?.edit ?? suggestion;
  const isNew = clause.old === "";
  const isPressed = (choice: Choice) => current?.choice === choice;
  return (
    <fieldset className="decision" disabled={busy}>
      <legend>{legendOf(clause, current?.edit ?? null)}</legend>
      {draft === null && shown && <Change edit={shown} />}
      {draft === null && !shown && clause.refusal && <p className="refusal">{clause.refusal}</p>}
      {draft === null ? (
        <div className="choices">
          {suggestion && (
            <button
              type="button"
              aria-pressed={isPressed("accept")}
              disabled={clause.needs_names}
              onClick={() => save("accept", suggestion.text)}
            >
              Accept
            </button>
          )}
          <button
            type="button"
            aria-pressed={isPressed("change")}
            onClick={() =>
              setDraft(shown?.text ?? (clause.offer || clause.old || `${clause.title}. `))
            }
          >
            {suggestion || !isNew ? "Change" : "Add a clause"}
          </button>
          <button type="button" aria-pressed={isPressed("reject")} onClick={() => save("reject")}>
            {suggestion ? "Reject" : "No change needed"}
          </button>
        </div>
      ) : (
        <Editor
          clause={clause}
          draft={draft}
          onDraft={setDraft}
          onSave={() => save("change", draft)}
          onCancel={() => {
            setDraft(null);
            setError("");
          }}
        />
      )}
      {clause.needs_names && draft === null && !current && (
        <p className="hint">To accept it, enter the names of the parties at the top.</p>
      )}
      {error && (
        <p role="alert" className="problem">
          {error}
        </p>
      )}
      {hasNotes && (
        <textarea
          aria-label={`Note about ${clause.title}`}
          placeholder="Note for us; it is not in the Word file"
          rows={1}
          maxLength={2000}
          value={note}
          onChange={(event) => setNote(event.target.value)}
        />
      )}
      {current && note.trim() !== current.note && draft === null && (
        <button
          type="button"
          className="save"
          onClick={() => save(current.choice, current.edit?.text)}
        >
          Save note
        </button>
      )}
      {saved && (
        <p className="saved">
          {saved.outdated
            ? `Decided on ${dateWords(saved.decided)}. The names, the playbook, or the model have changed since, so please decide again.`
            : `Saved on ${dateWords(saved.decided)}.`}
        </p>
      )}
    </fieldset>
  );
}

function legendOf(clause: ReviewClause, decided: ReviewEdit | null): string {
  if (decided) return "Your change";
  if (!clause.suggestion) return "Your decision";
  // nobody has judged the passage yet, so our wording is only an offer
  return clause.outcome === "you_decide"
    ? "Our wording, if the passage does not meet our position"
    : "Suggested change";
}

interface EditorProps {
  clause: ReviewClause;
  draft: string;
  onDraft: (text: string) => void;
  onSave: () => void;
  onCancel: () => void;
}

function Editor({ clause, draft, onDraft, onSave, onCancel }: EditorProps) {
  const isNew = clause.old === "";
  return (
    <div className="editor">
      <p className="where">{clause.target?.where}</p>
      <textarea
        aria-label={`New words for ${clause.title}`}
        // biome-ignore lint/a11y/noAutofocus: the reviewer asked for this field with the button
        autoFocus
        rows={7}
        maxLength={20000}
        value={draft}
        onChange={(event) => onDraft(event.target.value)}
      />
      {!isNew && draft.trim() === "" && (
        <p className="hint">Without words, the whole passage is deleted.</p>
      )}
      <div className="choices">
        <button type="button" className="primary" onClick={onSave}>
          Save change
        </button>
        <button type="button" onClick={onCancel}>
          Cancel
        </button>
      </div>
      <div className="starts">
        {clause.offer && (
          <button type="button" className="link" onClick={() => onDraft(clause.offer)}>
            Use our wording
          </button>
        )}
        {!isNew && (
          <button type="button" className="link" onClick={() => onDraft(clause.old)}>
            Use the contract’s words
          </button>
        )}
      </div>
    </div>
  );
}

const KEPT_LENGTH = 90;

/** Cuts long words of the contract to what stands next to a change. The text has them in full. */
function shortened(text: string, isFirst = false, isLast = false): string {
  if (text.length <= 2 * KEPT_LENGTH) return text;
  const start = text.slice(0, KEPT_LENGTH).replace(/\S*$/, "");
  const end = text.slice(-KEPT_LENGTH).replace(/^\S*/, "");
  if (isFirst) return `…${end}`;
  return isLast ? `${start}…` : `${start}…${end}`;
}

/** Words of the contract with what is struck and what is new, as the Word file shows them. */
function Change({ edit }: { edit: ReviewEdit }) {
  let start = 0;
  return (
    <>
      <p className="where">{edit.where}</p>
      {/* biome-ignore lint/a11y/noNoninteractiveTabindex: a long change scrolls with the keyboard */}
      <p className="change" tabIndex={0}>
        {edit.segments.map((segment, index) => {
          const key = start;
          start += segment.text.length + 1;
          // the new words have to be in sight, also behind a long passage that is struck
          if (segment.kind === "deleted") return <del key={key}>{shortened(segment.text)}</del>;
          if (segment.kind === "inserted") return <ins key={key}>{segment.text}</ins>;
          const isLast = index === edit.segments.length - 1;
          return <span key={key}>{shortened(segment.text, index === 0, isLast)}</span>;
        })}
      </p>
      {edit.hints.map((hint) => (
        <p key={hint} className="hint">
          {hint}
        </p>
      ))}
    </>
  );
}
