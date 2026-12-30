import { useCallback, useEffect, useState } from "react";
import { listContracts, serverApi } from "./api";
import { Changes } from "./Changes";
import { ReviewScreen } from "./ReviewScreen";
import type { ContractList, ContractSummary } from "./types";
import { Upload } from "./Upload";
import { usePolled } from "./usePolled";
import { dateWords, isOpen, progressWords } from "./words";

const goesOn = (list: ContractList) => list.contracts.some((item) => isOpen(item.progress));

/** Keeps the open contract in the address, so that a reload shows it again. */
function useOpenContract(): [string, (id: string) => void] {
  const [id, setId] = useState(() => window.location.hash.slice(1));
  useEffect(() => {
    const follow = () => setId(window.location.hash.slice(1));
    window.addEventListener("hashchange", follow);
    return () => window.removeEventListener("hashchange", follow);
  }, []);
  const open = useCallback((next: string) => {
    window.location.hash = next;
    setId(next);
  }, []);
  return [id, open];
}

export function App() {
  const { value: list, error, refresh } = usePolled(listContracts, goesOn);
  const [openId, open] = useOpenContract();
  const contracts = list?.contracts ?? [];
  const shownId = openId || contracts[0]?.id;

  const showUploaded = useCallback(
    (contract: ContractSummary) => {
      open(contract.id);
      refresh();
    },
    [open, refresh],
  );

  return (
    <div className="app">
      <header className="bar">
        <h1>Contract review</h1>
        <p>
          Not legal advice. The model misses clauses and marks wrong passages, so check the contract
          yourself.
        </p>
      </header>
      <nav aria-label="Contracts" className="rail">
        <Upload megabytes={list?.upload_megabytes ?? null} onUploaded={showUploaded} />
        {error && (
          <p role="alert" className="problem">
            {error}
          </p>
        )}
        <ul>
          {contracts.map((contract) => (
            <li key={contract.id}>
              <button
                type="button"
                className="entry"
                aria-current={contract.id === shownId}
                onClick={() => open(contract.id)}
              >
                <span className="name">{contract.name}</span>
                <span className="meta">{progressWords(contract)}</span>
              </button>
            </li>
          ))}
        </ul>
      </nav>
      <main>
        {shownId ? (
          <ReviewScreen
            key={shownId}
            id={shownId}
            api={serverApi}
            origin={(review) => `Uploaded on ${dateWords(review.uploaded)}`}
            top={(review, onReview) => <Changes review={review} onReview={onReview} />}
            onChange={refresh}
          />
        ) : (
          <div className="empty">
            {list && (
              <>
                <h2>Upload a contract to begin</h2>
                <p>
                  Its clauses are marked in the text and compared with your playbook. The contract
                  stays on this computer.
                </p>
                {list.problem && (
                  <p role="alert" className="problem">
                    {list.problem}
                  </p>
                )}
              </>
            )}
          </div>
        )}
      </main>
    </div>
  );
}
