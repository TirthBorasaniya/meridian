import { useCallback, useEffect, useRef, useState } from "react";
import { uploadContract } from "./api";
import type { ContractSummary } from "./types";

interface Props {
  megabytes: number | null;
  onUploaded: (contract: ContractSummary) => void;
}

/** Uploads a contract from the file dialog, or one that is dropped anywhere on the page. */
export function Upload({ megabytes, onUploaded }: Props) {
  const input = useRef<HTMLInputElement>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  const send = useCallback(
    async (file: File | undefined) => {
      if (!file) return;
      if (megabytes !== null && file.size > megabytes * 2 ** 20) {
        setError(`${file.name} is larger than ${megabytes} MB.`);
        return;
      }
      setBusy(true);
      setError("");
      try {
        onUploaded(await uploadContract(file));
      } catch (reason) {
        setError(`${file.name}: ${reason instanceof Error ? reason.message : reason}`);
      }
      setBusy(false);
    },
    [megabytes, onUploaded],
  );

  useEffect(() => {
    // without this, the browser leaves the page and opens the file
    const allow = (event: DragEvent) => event.preventDefault();
    const drop = (event: DragEvent) => {
      event.preventDefault();
      send(event.dataTransfer?.files[0]);
    };
    window.addEventListener("dragover", allow);
    window.addEventListener("drop", drop);
    return () => {
      window.removeEventListener("dragover", allow);
      window.removeEventListener("drop", drop);
    };
  }, [send]);

  return (
    <div className="upload">
      <button
        type="button"
        className="primary"
        disabled={busy}
        onClick={() => input.current?.click()}
      >
        {busy ? "Uploading…" : "Upload contract"}
      </button>
      <input
        ref={input}
        type="file"
        accept=".docx,.pdf"
        aria-label="Contract file"
        className="hidden"
        tabIndex={-1}
        onChange={(event) => {
          send(event.target.files?.[0]);
          // the same file can be chosen again
          event.target.value = "";
        }}
      />
      <p className="hint">
        Word (.docx) or PDF{megabytes === null ? "" : `, up to ${megabytes} MB`}. You can also drop
        a file here.
      </p>
      {error && (
        <p role="alert" className="problem">
          {error}
        </p>
      )}
    </div>
  );
}
