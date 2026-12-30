import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// The public demo: one finished review as a static page. The addresses in it are relative, because
// GitHub Pages serves it from a folder.
export default defineConfig({
  root: "demo",
  base: "./",
  plugins: [react()],
  build: { outDir: "../dist-demo", emptyOutDir: true },
});
