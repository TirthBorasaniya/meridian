import "@testing-library/jest-dom/vitest";
import { cleanup } from "@testing-library/react";
import { afterEach, vi } from "vitest";

// jsdom draws nothing, so it cannot scroll
Element.prototype.scrollIntoView = vi.fn();
window.CSS ??= {} as typeof CSS;
window.CSS.escape ??= (value: string) => value.replace(/["\\]/g, "\\$&");

afterEach(() => {
  cleanup();
  vi.mocked(Element.prototype.scrollIntoView).mockClear();
  window.location.hash = "";
  vi.unstubAllGlobals();
  vi.useRealTimers();
});
