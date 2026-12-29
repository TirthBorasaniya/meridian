import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

// The build goes into the Python package, and the server of the contract review serves it. In
// development, `npm run dev` serves the screen and passes API requests on to that server.
export default defineConfig({
  plugins: [react()],
  build: { outDir: "../src/meridian/contracts/ui", emptyOutDir: true },
  server: { proxy: { "/v1": "http://127.0.0.1:8010" } },
  test: { environment: "jsdom", setupFiles: ["src/test/setup.ts"] },
});
