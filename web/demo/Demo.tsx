import { useState } from "react";
import { ReviewScreen } from "../src/ReviewScreen";
import { acceptedEdits } from "../src/redline";
import type { Review } from "../src/types";
import type { DemoData } from "./data";
import type { DemoApi } from "./decisions";

const CODE_URL = "https://github.com/TirthBorasaniya/meridian";

interface Props {
  data: DemoData;
  api: DemoApi;
}

/** The public demo: one finished review, with the screen of the program and without a server. */
export function Demo({ data, api }: Props) {
  // a new number starts the screen again after a reset
  const [round, setRound] = useState(0);
  return (
    <div className="app demo">
      <header className="bar">
        <h1>Contract review</h1>
        <p>
          A language model has read this public contract and looked for eight kinds of clauses. A
          sample playbook says what the customer accepts. Now you decide: accept, change, or reject.
          Nothing you do leaves your browser. Not legal advice.
        </p>
        <a href={CODE_URL}>Program and code on GitHub</a>
      </header>
      <main>
        <ReviewScreen
          key={round}
          id={data.review.id}
          api={api}
          hasNotes={false}
          origin={() => <Origin source={data.source} />}
          top={(review) => (
            <Summary
              review={review}
              onReset={() => {
                api.reset();
                setRound(round + 1);
              }}
            />
          )}
          bottom={<About made={data.made} />}
        />
      </main>
    </div>
  );
}

/** Where the contract comes from. The license asks for this, so it stands above the text. */
function Origin({ source }: { source: DemoData["source"] }) {
  return (
    <>
      Between {source.parties}. {source.filing}. Text from{" "}
      <a href={source.dataset_url}>{source.dataset}</a> by {source.publisher}, licensed under{" "}
      <a href={source.license_url}>{source.license}</a>. The marks and the suggestions are ours.
    </>
  );
}

function Summary({ review, onReset }: { review: Review; onReset: () => void }) {
  const count = acceptedEdits(review.clauses).length;
  const isUntouched = review.clauses.every((clause) => !clause.decision);
  return (
    <div className="summary">
      <p>
        You work for <strong>{review.parties.we}</strong>, the customer. The other party is{" "}
        <strong>{review.parties.they}</strong>.
      </p>
      <p role="status">
        {count === 0
          ? "Accepted changes appear in the contract."
          : `${count} ${count === 1 ? "change is" : "changes are"} in the contract now.`}
      </p>
      {!isUntouched && (
        <button type="button" onClick={onReset}>
          Start again
        </button>
      )}
    </div>
  );
}

function About({ made }: { made: DemoData["made"] }) {
  return (
    <details className="unchecked about">
      <summary>What is real here, and what is missing</summary>
      <p>
        A language model chose the passages and marked some of them as unsure. The verdicts and the
        suggestions come from the rules of the program (commit {made.commit}, read on {made.date}).
        Nothing was corrected by hand, so you can see mistakes.
      </p>
      <p>
        The program runs on your own computer. It reads your own contracts, and it writes the
        accepted changes into the Word file as tracked changes. This page does neither.
      </p>
    </details>
  );
}
