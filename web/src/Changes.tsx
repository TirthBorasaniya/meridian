import { type FormEvent, useState } from "react";
import { getWordFile, setParties } from "./api";
import type { Review, ReviewParties } from "./types";

const wordsOf = (reason: unknown) => (reason instanceof Error ? reason.message : String(reason));

interface Props {
  review: Review;
  onReview: (review: Review) => void;
}

/** What the changes of a contract have in common: the names in them, and the Word file. */
export function Changes({ review, onReview }: Props) {
  return (
    <div className="changes">
      <WordFile review={review} />
      <Names
        // the form starts anew when the server has other names
        key={`${review.parties.we}|${review.parties.they}`}
        id={review.id}
        parties={review.parties}
        onReview={onReview}
      />
    </div>
  );
}

function save(blob: Blob, name: string) {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = name;
  link.click();
  // the browser needs the address until it has started to save
  window.setTimeout(() => URL.revokeObjectURL(link.href), 10_000);
}

function WordFile({ review }: { review: Review }) {
  const { changes, author, name, problem } = review.file;
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  if (problem) return <p className="notice">{problem}</p>;

  const download = async () => {
    setBusy(true);
    setError("");
    try {
      save(await getWordFile(review.id), name);
    } catch (reason) {
      setError(wordsOf(reason));
    }
    setBusy(false);
  };

  return (
    <>
      <button type="button" className="primary" disabled={busy || changes === 0} onClick={download}>
        {changes === 0
          ? "Word file: no change accepted yet"
          : `Word file with ${changes} ${changes === 1 ? "change" : "changes"}`}
      </button>
      <p className="hint">
        The changes are tracked under the name “{author}”. Everyone who gets the file sees it.
      </p>
      {error && (
        <p role="alert" className="problem">
          {error}
        </p>
      )}
    </>
  );
}

interface NamesProps {
  id: string;
  parties: ReviewParties;
  onReview: (review: Review) => void;
}

function Names({ id, parties, onReview }: NamesProps) {
  const [we, setWe] = useState(parties.we);
  const [they, setThey] = useState(parties.they);
  const [error, setError] = useState("");
  const isChanged = we.trim() !== parties.we || they.trim() !== parties.they;

  const submit = async (event: FormEvent) => {
    event.preventDefault();
    setError("");
    try {
      onReview(await setParties(id, { we, they }));
    } catch (reason) {
      setError(wordsOf(reason));
    }
  };

  return (
    <form className="names" onSubmit={submit}>
      <label>
        We are
        <input
          list="known-names"
          maxLength={100}
          placeholder="Not found"
          value={we}
          onChange={(event) => setWe(event.target.value)}
        />
      </label>
      <label>
        They are
        <input
          list="known-names"
          maxLength={100}
          placeholder="Not found"
          value={they}
          onChange={(event) => setThey(event.target.value)}
        />
      </label>
      <datalist id="known-names">
        {parties.known.map((name) => (
          <option key={name} value={name} />
        ))}
      </datalist>
      {isChanged && <button type="submit">Save names</button>}
      <p className="hint">
        The suggestions depend on these names. Check that they are the right way round.
      </p>
      {error && (
        <p role="alert" className="problem">
          {error}
        </p>
      )}
    </form>
  );
}
