import { useCallback, useEffect, useRef, useState } from "react";

const POLL_MS = 1500;

export interface Polled<T> {
  value: T | null;
  error: string;
  /** Loads again now. */
  refresh: () => void;
  /** Replaces the value, for example with the answer to a change. */
  setValue: (value: T) => void;
}

/**
 * Loads a value, and loads it again while `goesOn` says that it still changes.
 *
 * After an error it keeps trying, so the screen recovers when the server is back. `load` and
 * `goesOn` have to stay the same between renders.
 */
export function usePolled<T>(load: () => Promise<T>, goesOn: (value: T) => boolean): Polled<T> {
  const [value, setValue] = useState<T | null>(null);
  const [error, setError] = useState("");
  const run = useRef(() => {});

  useEffect(() => {
    let turn = 0;
    let timer = 0;
    run.current = async () => {
      window.clearTimeout(timer);
      turn += 1;
      const own = turn;
      let again = true;
      let problem = "";
      try {
        const next = await load();
        // a newer request or the end of the component makes this answer useless
        if (own !== turn) return;
        setValue(next);
        again = goesOn(next);
      } catch (reason) {
        if (own !== turn) return;
        problem = reason instanceof Error ? reason.message : String(reason);
      }
      setError(problem);
      if (again) timer = window.setTimeout(() => run.current(), POLL_MS);
    };
    run.current();
    return () => {
      turn += 1;
      window.clearTimeout(timer);
    };
  }, [load, goesOn]);

  const refresh = useCallback(() => run.current(), []);
  return { value, error, refresh, setValue };
}
