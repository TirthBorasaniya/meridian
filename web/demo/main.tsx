import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { Demo } from "./Demo";
import { DATA } from "./data";
import { demoApi } from "./decisions";
import "../src/styles.css";
import "./demo.css";

/** Returns the storage of the browser, or null where it is switched off. */
function storageOf(): Storage | null {
  try {
    return window.localStorage;
  } catch {
    return null;
  }
}

const root = document.getElementById("root");
if (root) {
  // decisions belong to one reading of the contract
  const api = demoApi(DATA.review, `meridian-demo-${DATA.made.commit}`, storageOf());
  createRoot(root).render(
    <StrictMode>
      <Demo data={DATA} api={api} />
    </StrictMode>,
  );
}
